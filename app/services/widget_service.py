"""Embeddable web chat widget configuration CRUD, origin verification, and visitor rate limiting."""

from __future__ import annotations

import json
import secrets
import sqlite3
from typing import Any
from urllib.parse import urlsplit
import uuid

from fastapi import HTTPException, status

from app.config import Settings
from app.core.security import TeamRateLimiter
from app.db import Database, utc_now_iso
from app.schemas import (
    SupportContacts,
    WidgetConfigListResponse,
    WidgetConfigResponse,
    WidgetCreate,
    WidgetUpdate,
)

DEFAULT_WIDGET_QUICK_REPLIES = [
    "Tư vấn sản phẩm nổi bật",
    "Chính sách giao hàng & phí ship",
    "Tôi muốn đặt hàng",
]


def generate_widget_key() -> str:
    """Generate a public widget identifier key with the ``wgt_`` prefix."""
    return f"wgt_{secrets.token_urlsafe(24)}"


def _parse_json_list(raw: Any) -> list[str]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except json.JSONDecodeError:
        pass
    return []


def _sanitize_quick_replies(raw: Any) -> list[str]:
    parsed = _parse_json_list(raw)
    if not parsed:
        return []
    cleaned: list[str] = []
    had_placeholder = False
    for item in parsed:
        text = item.strip()
        if text.lower() == "string":
            had_placeholder = True
            continue
        if text:
            cleaned.append(text)
    if not cleaned and had_placeholder:
        return list(DEFAULT_WIDGET_QUICK_REPLIES)
    return cleaned


def _parse_support_contacts(raw: Any) -> dict[str, str]:
    defaults = {"hotline": "", "zalo_url": "", "messenger_url": "", "email": ""}
    if not raw or not isinstance(raw, str):
        return defaults
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {
                "hotline": str(parsed.get("hotline", "") or ""),
                "zalo_url": str(parsed.get("zalo_url", "") or ""),
                "messenger_url": str(parsed.get("messenger_url", "") or ""),
                "email": str(parsed.get("email", "") or ""),
            }
    except json.JSONDecodeError:
        pass
    return defaults


def _extract_request_origin(
    origin_header: str | None,
    referer_header: str | None,
) -> tuple[str, str, int] | None:
    """Extract normalized ``(scheme, host, effective_port)`` from Origin or Referer."""
    origin_raw = (origin_header or "").strip()
    if origin_raw:
        if origin_raw.lower() == "null":
            return None
        parsed = urlsplit(origin_raw)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return None
        if (
            parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
    else:
        referer_raw = (referer_header or "").strip()
        if not referer_raw:
            return None
        parsed = urlsplit(referer_raw)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return None

    try:
        explicit_port = parsed.port
    except ValueError:
        return None
    effective_port = (
        explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    )
    return (scheme, hostname, effective_port)


def _origin_matches_pattern(req_origin: tuple[str, str, int], pattern: str) -> bool:
    """Match normalized request origin against exact or wildcard ``scheme://*.domain[:port]``."""
    cleaned = (pattern or "").strip().rstrip("/")
    if not cleaned:
        return False
    if cleaned == "*":
        return True

    parsed = urlsplit(cleaned)
    p_scheme = parsed.scheme.lower()
    if p_scheme not in {"http", "https"}:
        return False
    p_host = (parsed.hostname or "").lower()
    if not p_host:
        return False
    try:
        p_explicit_port = parsed.port
    except ValueError:
        return False
    p_port = p_explicit_port if p_explicit_port is not None else (443 if p_scheme == "https" else 80)

    req_scheme, req_host, req_port = req_origin
    if req_scheme != p_scheme or req_port != p_port:
        return False

    if p_host.startswith("*."):
        domain = p_host[2:]
        if not domain:
            return False
        suffix = f".{domain}"
        if not req_host.endswith(suffix):
            return False
        sub_label = req_host[: -len(suffix)]
        return (
            bool(sub_label)
            and not sub_label.startswith(".")
            and not sub_label.endswith(".")
            and ".." not in sub_label
        )

    return req_host == p_host


def _is_origin_allowed(
    allowed_origins: list[str],
    origin_header: str | None,
    referer_header: str | None,
) -> bool:
    """Return True only when allowlist contains '*' or matches Origin/Referer (fail-closed if empty)."""
    if not allowed_origins:
        return False
    if "*" in allowed_origins:
        return True
    req_origin = _extract_request_origin(origin_header, referer_header)
    if req_origin is None:
        return False
    return any(_origin_matches_pattern(req_origin, pat) for pat in allowed_origins)


class WidgetVisitorRateLimiter(TeamRateLimiter):
    """In-memory sliding-window rate limiter for public widget visitors."""

    def __init__(self, *, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        super().__init__(max_requests=max_requests, window_seconds=window_seconds)

    def allow_visitor(self, resolved_key: str, client_ip: str) -> bool:
        return self.allow(f"{resolved_key}:{client_ip}")


class WidgetService:
    """Manages team-scoped web chat widget configurations and public widget resolution."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    @staticmethod
    def _row_to_response(row: sqlite3.Row) -> WidgetConfigResponse:
        contacts = _parse_support_contacts(row["support_contacts_json"])
        return WidgetConfigResponse(
            id=str(row["id"]),
            team_id=str(row["team_id"]),
            widget_key=str(row["widget_key"]),
            name=str(row["name"]),
            is_active=bool(row["is_active"]),
            allowed_origins=_parse_json_list(row["allowed_origins_json"]),
            title=str(row["title"]),
            subtitle=str(row["subtitle"]),
            primary_color=str(row["primary_color"]),
            position=str(row["position"]),  # type: ignore[arg-type]
            avatar_url=str(row["avatar_url"]),
            welcome_message=str(row["welcome_message"]),
            teaser_text=str(row["teaser_text"]),
            placeholder=str(row["placeholder"]),
            quick_replies=_sanitize_quick_replies(row["quick_replies_json"]),
            support_contacts=SupportContacts(**contacts),
            show_sources=bool(row["show_sources"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _row_to_public_config(self, row: sqlite3.Row) -> dict[str, Any]:
        stored_welcome = str(row["welcome_message"] or "").strip()
        welcome_message = stored_welcome or self.settings.first_time_greeting_text
        return {
            "title": str(row["title"]),
            "subtitle": str(row["subtitle"]),
            "primary_color": str(row["primary_color"]),
            "position": str(row["position"]),
            "avatar_url": str(row["avatar_url"]),
            "welcome_message": welcome_message,
            "teaser_text": str(row["teaser_text"]),
            "placeholder": str(row["placeholder"]),
            "quick_replies": _sanitize_quick_replies(row["quick_replies_json"]),
            "support_contacts": _parse_support_contacts(row["support_contacts_json"]),
            "show_sources": bool(row["show_sources"]),
        }

    def _default_public_config(self) -> dict[str, Any]:
        return {
            "title": "DT Food",
            "subtitle": "Trợ lý AI hỗ trợ 24/7",
            "primary_color": "#0F766E",
            "position": "bottom-right",
            "avatar_url": "",
            "welcome_message": self.settings.first_time_greeting_text,
            "teaser_text": "Cần tư vấn sản phẩm? Nhắn em ngay nhé!",
            "placeholder": "Nhập câu hỏi của anh/chị...",
            "quick_replies": list(DEFAULT_WIDGET_QUICK_REPLIES),
            "support_contacts": {
                "hotline": "",
                "zalo_url": "",
                "messenger_url": "",
                "email": "",
            },
            "show_sources": False,
        }

    def list_widgets(self, team_id: str) -> WidgetConfigListResponse:
        """List all widget configurations owned by ``team_id``."""
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM widget_configs
                    WHERE team_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    """,
                    (team_id,),
                ).fetchall()
                items = [self._row_to_response(r) for r in rows]
                return WidgetConfigListResponse(
                    team_id=team_id,
                    total=len(items),
                    items=items,
                )
            finally:
                self.db._close_conn(conn)

    def create_widget(self, team_id: str, payload: WidgetCreate) -> WidgetConfigResponse:
        """Create and persist a new widget configuration for ``team_id``."""
        widget_id = str(uuid.uuid4())
        widget_key = generate_widget_key()
        now = utc_now_iso()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO widget_configs (
                        id, team_id, widget_key, name, is_active, allowed_origins_json,
                        title, subtitle, primary_color, position, avatar_url,
                        welcome_message, teaser_text, placeholder,
                        quick_replies_json, support_contacts_json, show_sources,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        widget_id,
                        team_id,
                        widget_key,
                        payload.name,
                        1 if payload.is_active else 0,
                        json.dumps(payload.allowed_origins, ensure_ascii=False),
                        payload.title,
                        payload.subtitle,
                        payload.primary_color,
                        payload.position,
                        payload.avatar_url,
                        payload.welcome_message,
                        payload.teaser_text,
                        payload.placeholder,
                        json.dumps(payload.quick_replies, ensure_ascii=False),
                        json.dumps(payload.support_contacts.model_dump(), ensure_ascii=False),
                        1 if payload.show_sources else 0,
                        now,
                        now,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM widget_configs WHERE id = ? AND team_id = ?",
                    (widget_id, team_id),
                ).fetchone()
                return self._row_to_response(row)
            finally:
                self.db._close_conn(conn)

    def get_widget(self, team_id: str, widget_id: str) -> WidgetConfigResponse | None:
        """Fetch a single widget configuration scoped to ``team_id``."""
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM widget_configs WHERE id = ? AND team_id = ?",
                    (widget_id, team_id),
                ).fetchone()
                return self._row_to_response(row) if row is not None else None
            finally:
                self.db._close_conn(conn)

    def update_widget(
        self, team_id: str, widget_id: str, payload: WidgetUpdate
    ) -> WidgetConfigResponse | None:
        """Partially or fully update a widget configuration owned by ``team_id``."""
        updates: dict[str, Any] = {}
        if payload.name is not None:
            updates["name"] = payload.name
        if payload.is_active is not None:
            updates["is_active"] = 1 if payload.is_active else 0
        if payload.allowed_origins is not None:
            updates["allowed_origins_json"] = json.dumps(
                payload.allowed_origins, ensure_ascii=False
            )
        if payload.title is not None:
            updates["title"] = payload.title
        if payload.subtitle is not None:
            updates["subtitle"] = payload.subtitle
        if payload.primary_color is not None:
            updates["primary_color"] = payload.primary_color
        if payload.position is not None:
            updates["position"] = payload.position
        if payload.avatar_url is not None:
            updates["avatar_url"] = payload.avatar_url
        if payload.welcome_message is not None:
            updates["welcome_message"] = payload.welcome_message
        if payload.teaser_text is not None:
            updates["teaser_text"] = payload.teaser_text
        if payload.placeholder is not None:
            updates["placeholder"] = payload.placeholder
        if payload.quick_replies is not None:
            updates["quick_replies_json"] = json.dumps(payload.quick_replies, ensure_ascii=False)
        if payload.support_contacts is not None:
            updates["support_contacts_json"] = json.dumps(
                payload.support_contacts.model_dump(), ensure_ascii=False
            )
        if payload.show_sources is not None:
            updates["show_sources"] = 1 if payload.show_sources else 0

        with self.db._lock:
            conn = self.db._connect()
            try:
                existing = conn.execute(
                    "SELECT * FROM widget_configs WHERE id = ? AND team_id = ?",
                    (widget_id, team_id),
                ).fetchone()
                if existing is None:
                    return None

                if updates:
                    updates["updated_at"] = utc_now_iso()
                    assignments = ", ".join(f"{col} = ?" for col in updates)
                    params = [*updates.values(), widget_id, team_id]
                    conn.execute(
                        f"UPDATE widget_configs SET {assignments} WHERE id = ? AND team_id = ?",
                        params,
                    )
                    conn.commit()
                    existing = conn.execute(
                        "SELECT * FROM widget_configs WHERE id = ? AND team_id = ?",
                        (widget_id, team_id),
                    ).fetchone()
                return self._row_to_response(existing)
            finally:
                self.db._close_conn(conn)

    def delete_widget(self, team_id: str, widget_id: str) -> bool:
        """Delete a widget configuration owned by ``team_id``."""
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM widget_configs WHERE id = ? AND team_id = ?",
                    (widget_id, team_id),
                )
                conn.commit()
                return cur.rowcount == 1
            finally:
                self.db._close_conn(conn)

    def rotate_widget_key(self, team_id: str, widget_id: str) -> WidgetConfigResponse | None:
        """Issue a fresh ``wgt_...`` key for an existing widget, invalidating the old key."""
        new_key = generate_widget_key()
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE widget_configs
                    SET widget_key = ?, updated_at = ?
                    WHERE id = ? AND team_id = ?
                    """,
                    (new_key, now, widget_id, team_id),
                )
                conn.commit()
                if cur.rowcount != 1:
                    return None
                row = conn.execute(
                    "SELECT * FROM widget_configs WHERE id = ? AND team_id = ?",
                    (widget_id, team_id),
                ).fetchone()
                return self._row_to_response(row) if row is not None else None
            finally:
                self.db._close_conn(conn)

    def lookup_team_by_widget_key(self, widget_key: str) -> str | None:
        """Return ``team_id`` for a ``widget_key``, or ``None`` if not found."""
        cleaned = (widget_key or "").strip()
        if not cleaned or cleaned == "default":
            return None
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT team_id FROM widget_configs WHERE widget_key = ?",
                    (cleaned,),
                ).fetchone()
                return str(row["team_id"]) if row is not None else None
            finally:
                self.db._close_conn(conn)

    def resolve_public_widget(
        self,
        widget_key: str | None,
        origin_header: str | None,
        referer_header: str | None,
    ) -> tuple[str, dict[str, Any], str]:
        """Resolve widget key & origin policy into ``(team_id, public_config, resolved_key)``."""
        cleaned_key = (widget_key or "").strip()
        if not cleaned_key or cleaned_key == "default":
            if (
                self.settings.allow_default_widget_fallback
                and not self.settings.require_auth_for_chat
                and self.settings.app_env.strip().lower() != "production"
            ):
                return self.settings.default_team_id, self._default_public_config(), "default"
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Widget key required",
            )

        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM widget_configs WHERE widget_key = ?",
                    (cleaned_key,),
                ).fetchone()
            finally:
                self.db._close_conn(conn)

        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Widget not found",
            )
        if not bool(row["is_active"]):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Widget is disabled",
            )

        allowed_origins = _parse_json_list(row["allowed_origins_json"])
        if not _is_origin_allowed(allowed_origins, origin_header, referer_header):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Origin not allowed for this widget",
            )

        return str(row["team_id"]), self._row_to_public_config(row), cleaned_key
