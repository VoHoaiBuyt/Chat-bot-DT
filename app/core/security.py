"""Team API key hashing (for high-entropy random keys), rotation, revocation, and rate limiting."""

from __future__ import annotations

from collections import defaultdict, deque
import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid
from typing import Any

from fastapi import HTTPException, status

from app.db import Database, utc_now_iso


def generate_high_entropy_api_key(prefix: str = "dtk") -> str:
    """Generate a high-entropy (>=256-bit) random API key."""
    return f"{prefix}_{secrets.token_urlsafe(32)}"


def hash_api_key(raw_key: str) -> str:
    """Compute SHA-256 hex digest for a high-entropy random API key (not for user passwords)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class TeamAPIKeyService:
    """Manages team-scoped hashed API keys in SQLite ``team_api_keys``."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_key(self, team_id: str, *, label: str = "") -> dict[str, Any]:
        """Create a new high-entropy API key, storing only its SHA-256 hash."""
        raw_key = generate_high_entropy_api_key()
        key_hash = hash_api_key(raw_key)
        key_prefix = raw_key[:10]
        key_id = str(uuid.uuid4())
        now = utc_now_iso()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO team_api_keys (
                        id, team_id, key_prefix, key_hash, label, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (key_id, team_id, key_prefix, key_hash, label.strip(), now),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

        return {
            "id": key_id,
            "team_id": team_id,
            "key_prefix": key_prefix,
            "label": label.strip(),
            "api_key": raw_key,  # Returned once on creation; never stored in plaintext
            "created_at": now,
        }

    def verify_key(self, raw_key: str) -> str | None:
        """Verify an API key against active hashed keys and return its ``team_id``."""
        if not raw_key or not raw_key.strip():
            return None
        key_hash = hash_api_key(raw_key.strip())
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    """
                    SELECT id, team_id FROM team_api_keys
                    WHERE key_hash = ? AND revoked_at IS NULL
                    """,
                    (key_hash,),
                ).fetchone()
                if row is None:
                    return None
                conn.execute(
                    "UPDATE team_api_keys SET last_used_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
                conn.commit()
                return str(row["team_id"])
            finally:
                self.db._close_conn(conn)

    def list_keys(self, team_id: str) -> list[dict[str, Any]]:
        """List non-secret metadata for a team's API keys."""
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, team_id, key_prefix, label, created_at, last_used_at, revoked_at
                    FROM team_api_keys
                    WHERE team_id = ?
                    ORDER BY created_at DESC
                    """,
                    (team_id,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def revoke_key(self, team_id: str, key_id: str) -> bool:
        """Revoke an active API key owned by ``team_id``."""
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE team_api_keys
                    SET revoked_at = ?
                    WHERE id = ? AND team_id = ? AND revoked_at IS NULL
                    """,
                    (now, key_id, team_id),
                )
                conn.commit()
                return cur.rowcount == 1
            finally:
                self.db._close_conn(conn)

    def rotate_key(self, team_id: str, old_key_id: str, *, label: str = "") -> dict[str, Any] | None:
        """Revoke ``old_key_id`` (if active and owned by ``team_id``) and issue a replacement key."""
        if not self.revoke_key(team_id, old_key_id):
            return None
        return self.create_key(team_id, label=label or f"rotated-from:{old_key_id[:8]}")


class TeamRateLimiter:
    """In-memory per-team sliding-window rate limiter."""

    def __init__(self, *, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        self.max_requests = int(max_requests)
        self.window_seconds = max(1.0, float(window_seconds))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, team_id: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets[team_id]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


def validate_external_conversation_id(conversation_id: str) -> None:
    """Reject internal reserved Messenger conversation ID prefixes from external REST/widget clients."""
    if (conversation_id or "").strip().lower().startswith("fb:"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Conversation ID prefix 'fb:' is reserved for Messenger",
        )


def resolve_visitor_session_secret(settings: Any) -> str:
    """Resolve signing secret for visitor session tokens without failing on unconfigured test instances."""
    explicit = str(getattr(settings, "visitor_session_secret", "") or "").strip()
    if explicit:
        return explicit
    seed_parts = [
        str(getattr(settings, "app_api_keys", "") or "").strip(),
        str(getattr(settings, "app_api_key", "") or "").strip(),
        str(getattr(settings, "groq_api_key", "") or "").strip(),
    ]
    if any(seed_parts):
        return hmac.new(
            b"dt-chatbot-visitor-session-v1",
            "|".join(seed_parts).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
    return secrets.token_urlsafe(32)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


class VisitorSessionTokenService:
    """Issues and verifies HMAC-SHA256 signed visitor session tokens bound to a conversation."""

    def __init__(self, *, secret: str, ttl_seconds: int = 2_592_000) -> None:
        self._secret = secret.encode("utf-8")
        self.ttl_seconds = max(60, int(ttl_seconds))

    def issue_token(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        channel: str,
        widget_key: str = "",
    ) -> str:
        payload = {
            "v": 1,
            "tid": team_id,
            "uid": user_id,
            "cid": conversation_id,
            "ch": channel,
            "wkey": widget_key,
            "exp": int(time.time()) + self.ttl_seconds,
        }
        payload_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        sig_b64 = _b64url_encode(
            hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        )
        return f"{payload_b64}.{sig_b64}"

    def verify_token(
        self,
        token: str,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        channel: str,
        widget_key: str = "",
    ) -> bool:
        if not token or not isinstance(token, str):
            return False
        parts = token.strip().split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return False
        payload_b64, sig_b64 = parts
        try:
            expected_sig_b64 = _b64url_encode(
                hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
            )
            if not hmac.compare_digest(sig_b64, expected_sig_b64):
                return False
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception:
            return False
        if not isinstance(payload, dict):
            return False
        if payload.get("v") != 1:
            return False
        exp = payload.get("exp")
        if not isinstance(exp, int) or isinstance(exp, bool) or exp < int(time.time()):
            return False
        return (
            payload.get("tid") == team_id
            and payload.get("uid") == user_id
            and payload.get("cid") == conversation_id
            and payload.get("ch") == channel
            and payload.get("wkey") == widget_key
        )
