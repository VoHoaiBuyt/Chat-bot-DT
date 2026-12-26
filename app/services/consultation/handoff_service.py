"""Stage 5 HandoffService: structured 6-part human handoff persistence and status lifecycle."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import uuid
from typing import Any

from app.db import Database, utc_now_iso

VALID_HANDOFF_STATUSES = {"pending_agent", "accepted", "closed"}


_FORMATTED_VN_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)"
)


def _mask_pii(text: str) -> str:
    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        # Skip dates like 01-12-2026 (8 digits) or barcodes
        if raw.startswith("+84") or raw.startswith("84"):
            if 10 <= len(digits) <= 12:
                return "[SĐT]"
            return raw
        if digits.startswith("0") and 9 <= len(digits) <= 11:
            return "[SĐT]"
        return raw

    return _FORMATTED_VN_PHONE_RE.sub(_replace_phone, text or "").strip()


def _safe_json_load(raw: Any) -> list[Any]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


class HandoffService:
    """Manages team-scoped human handoff requests with deduplication and 6-part summaries."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def build_handoff_summary(
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        customer_need: str,
        related_products: list[dict[str, Any]] | None = None,
        confirmed_info: list[str] | None = None,
        open_questions: list[str] | None = None,
        reason: str = "",
    ) -> str:
        """Build a structured 6-section summary for DT Food support staff without leaking PII."""
        prods = related_products or []
        prod_lines = (
            ", ".join(
                f"{p.get('name', 'Chưa rõ')} (SKU: {p.get('sku') or 'N/A'}, Quy cách: {p.get('spec_unit') or 'N/A'})"
                for p in prods
            )
            if prods
            else "Chưa xác định"
        )
        conf_str = "; ".join(_mask_pii(str(c)) for c in (confirmed_info or [])) or "Chưa có"
        open_str = "; ".join(_mask_pii(str(q)) for q in (open_questions or [])) or "Không"
        clean_need = _mask_pii(customer_need) or "Khách cần hỗ trợ"
        clean_reason = _mask_pii(reason) or "Chuyển nhân viên kiểm tra"

        return (
            "1. Thông tin khách hàng:\n"
            f"- Sender ID: {user_id}\n"
            f"- Conversation ID: {conversation_id}\n"
            f"- Team ID: {team_id}\n"
            "2. Nhu cầu khách hàng:\n"
            f"- {clean_need}\n"
            "3. Sản phẩm liên quan:\n"
            f"- {prod_lines}\n"
            "4. Thông tin đã xác nhận:\n"
            f"- {conf_str}\n"
            "5. Thông tin còn thiếu / cần kiểm tra:\n"
            f"- {open_str}\n"
            "6. Lý do chuyển nhân viên:\n"
            f"- {clean_reason}"
        )

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        return {
            "id": str(row["id"]),
            "team_id": str(row["team_id"]),
            "user_id": str(row["user_id"]),
            "conversation_id": str(row["conversation_id"]),
            "idempotency_key": str(row["idempotency_key"]),
            "customer_need": str(row["customer_need"]),
            "related_products": _safe_json_load(row["related_products_json"]),
            "summary": str(row["summary"]),
            "confirmed_info": _safe_json_load(row["confirmed_info_json"]),
            "open_questions": _safe_json_load(row["open_questions_json"]),
            "reason": str(row["reason"]),
            "status": str(row["status"]),
            "accepted_by": row["accepted_by"] if "accepted_by" in keys else None,
            "accepted_at": row["accepted_at"] if "accepted_at" in keys else None,
            "closed_by": row["closed_by"] if "closed_by" in keys else None,
            "closed_at": row["closed_at"] if "closed_at" in keys else None,
            "close_reason": row["close_reason"] if "close_reason" in keys else None,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    @staticmethod
    def _insert_event(
        conn: Any,
        *,
        team_id: str,
        handoff_id: str,
        event_type: str,
        actor_role: str,
        actor_id: str = "",
        detail: str = "",
        now: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO handoff_events (
                team_id, handoff_id, event_type, actor_role, actor_id, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (team_id, handoff_id, event_type, actor_role, actor_id, _mask_pii(detail), now or utc_now_iso()),
        )

    @staticmethod
    def _build_idempotency_key(
        team_id: str,
        explicit_key: str | None = None,
    ) -> str:
        if explicit_key and explicit_key.strip():
            digest = hashlib.sha256(explicit_key.strip().encode("utf-8")).hexdigest()[:24]
            return f"ho:{team_id.strip()}:evt:{digest}"
        return f"ho:{team_id.strip()}:req:{uuid.uuid4().hex}"

    def create_handoff(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        customer_need: str,
        reason: str,
        related_products: list[dict[str, Any]] | None = None,
        confirmed_info: list[str] | None = None,
        open_questions: list[str] | None = None,
        idempotency_key: str | None = None,
        event_ids: list[str] | None = None,
        reuse_open_pending: bool = False,
        max_per_hour: int = 0,
        duplicate_cooldown_seconds: int = 0,
        pending_reuse_ttl_hours: float = 12.0,
    ) -> dict[str, Any]:
        """Create a deduplicated pending_agent handoff request with per-mid batch idempotency."""
        clean_need = _mask_pii(customer_need) or "Cần nhân viên hỗ trợ"
        clean_reason = _mask_pii(reason) or "Chuyển nhân viên"
        prods = list(related_products or [])
        conf = [_mask_pii(str(x)) for x in (confirmed_info or []) if str(x).strip()]
        opens = [_mask_pii(str(x)) for x in (open_questions or []) if str(x).strip()]

        clean_event_ids = [str(eid).strip() for eid in (event_ids or []) if str(eid).strip()]
        if not clean_event_ids and idempotency_key and idempotency_key.strip():
            clean_event_ids = [idempotency_key.strip()]

        summary = self.build_handoff_summary(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
            customer_need=clean_need,
            related_products=prods,
            confirmed_info=conf,
            open_questions=opens,
            reason=clean_reason,
        )
        now = utc_now_iso()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")

                unseen_event_ids: list[str] = []
                first_existing_handoff_id: str | None = None

                for eid in clean_event_ids:
                    mid_key = f"ho_mid:{team_id.strip()}:{eid}"
                    seen_row = conn.execute(
                        "SELECT result_json FROM tool_executions WHERE idempotency_key = ? AND status = 'completed'",
                        (mid_key,),
                    ).fetchone()
                    if seen_row is not None and seen_row["result_json"]:
                        if first_existing_handoff_id is None:
                            first_existing_handoff_id = str(seen_row["result_json"])
                    else:
                        unseen_event_ids.append(eid)

                # If all event_ids in this batch were already processed -> return existing handoff (no duplicate!)
                if clean_event_ids and not unseen_event_ids and first_existing_handoff_id:
                    existing = conn.execute(
                        "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                        (team_id, first_existing_handoff_id),
                    ).fetchone()
                    if existing is not None:
                        conn.commit()
                        out = self._row_to_dict(existing)
                        out["duplicate"] = True
                        out["rate_limited"] = False
                        out["spam_throttled"] = False
                        return out

                # Reuse an already-open pending_agent handoff for this conversation when requested
                if reuse_open_pending:
                    open_pending = conn.execute(
                        """
                        SELECT * FROM handoff_requests
                        WHERE team_id = ? AND user_id = ? AND conversation_id = ? AND status = 'pending_agent'
                        ORDER BY created_at DESC
                        LIMIT 1
                        """,
                        (team_id, user_id, conversation_id),
                    ).fetchone()
                    if open_pending is not None:
                        existing_id = str(open_pending["id"])
                        stale_pending = False
                        if pending_reuse_ttl_hours and pending_reuse_ttl_hours > 0:
                            ttl_cutoff = (
                                datetime.now(timezone.utc) - timedelta(hours=float(pending_reuse_ttl_hours))
                            ).isoformat()
                            last_ts = str(open_pending["updated_at"] or open_pending["created_at"] or "")
                            if last_ts and last_ts < ttl_cutoff:
                                stale_pending = True

                        if stale_pending:
                            conn.execute(
                                """
                                UPDATE handoff_requests
                                SET status = 'closed', closed_by = 'system', closed_at = ?,
                                    close_reason = 'Tự động đóng phiếu chờ quá hạn trước khi mở yêu cầu mới',
                                    updated_at = ?
                                WHERE team_id = ? AND id = ?
                                """,
                                (now, now, team_id, existing_id),
                            )
                            self._insert_event(
                                conn,
                                team_id=team_id,
                                handoff_id=existing_id,
                                event_type="closed",
                                actor_role="system",
                                actor_id="system",
                                detail="Tự động đóng phiếu chờ quá hạn (>12h) để mở yêu cầu mới",
                                now=now,
                            )
                        else:
                            spam_throttled = False
                            if duplicate_cooldown_seconds and duplicate_cooldown_seconds > 0:
                                cooldown_cutoff = (
                                    datetime.now(timezone.utc) - timedelta(seconds=int(duplicate_cooldown_seconds))
                                ).isoformat()
                                recent_notes = conn.execute(
                                    """
                                    SELECT COUNT(*) FROM handoff_events
                                    WHERE team_id = ? AND handoff_id = ?
                                      AND event_type = 'note_added' AND created_at >= ?
                                    """,
                                    (team_id, existing_id, cooldown_cutoff),
                                ).fetchone()
                                if recent_notes is not None and int(recent_notes[0] or 0) >= 1:
                                    spam_throttled = True

                            if not spam_throttled:
                                merged_opens = _safe_json_load(open_pending["open_questions_json"])
                                if clean_need and clean_need not in merged_opens:
                                    merged_opens.append(clean_need)
                                for q_item in opens:
                                    if q_item not in merged_opens:
                                        merged_opens.append(q_item)
                                conn.execute(
                                    """
                                    UPDATE handoff_requests
                                    SET open_questions_json = ?, updated_at = ?
                                    WHERE team_id = ? AND id = ?
                                    """,
                                    (json.dumps(merged_opens[-10:], ensure_ascii=False), now, team_id, existing_id),
                                )

                            for eid in unseen_event_ids:
                                mid_key = f"ho_mid:{team_id.strip()}:{eid}"
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO tool_executions (
                                        idempotency_key, team_id, conversation_id, tool_name,
                                        status, result_json, error_text, created_at, updated_at
                                    ) VALUES (?, ?, ?, 'handoff_mid', 'completed', ?, NULL, ?, ?)
                                    """,
                                    (mid_key, team_id, conversation_id, existing_id, now, now),
                                )

                            if not spam_throttled:
                                self._insert_event(
                                    conn,
                                    team_id=team_id,
                                    handoff_id=existing_id,
                                    event_type="note_added",
                                    actor_role="user",
                                    actor_id=user_id,
                                    detail=clean_need,
                                    now=now,
                                )

                            updated_row = conn.execute(
                                "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                                (team_id, existing_id),
                            ).fetchone()
                            conn.commit()
                            out = self._row_to_dict(updated_row)
                            out["duplicate"] = True
                            out["rate_limited"] = False
                            out["spam_throttled"] = spam_throttled
                            return out

                idem_source = "|".join(unseen_event_ids) if unseen_event_ids else idempotency_key
                idem = self._build_idempotency_key(team_id, idem_source)

                if idem_source and idem_source.strip():
                    existing = conn.execute(
                        """
                        SELECT * FROM handoff_requests
                        WHERE team_id = ? AND idempotency_key = ?
                        LIMIT 1
                        """,
                        (team_id, idem),
                    ).fetchone()
                    if existing is not None:
                        conn.commit()
                        out = self._row_to_dict(existing)
                        out["duplicate"] = True
                        out["rate_limited"] = False
                        out["spam_throttled"] = False
                        return out

                # Anti-spam: limit total new handoff tickets created per user per hour (prevents create->cancel->create loop)
                if max_per_hour and max_per_hour > 0:
                    hour_cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
                    recent_cnt_row = conn.execute(
                        """
                        SELECT COUNT(*) FROM handoff_requests
                        WHERE team_id = ? AND user_id = ? AND created_at >= ?
                        """,
                        (team_id, user_id, hour_cutoff),
                    ).fetchone()
                    if recent_cnt_row is not None and int(recent_cnt_row[0] or 0) >= int(max_per_hour):
                        latest_row = conn.execute(
                            """
                            SELECT * FROM handoff_requests
                            WHERE team_id = ? AND user_id = ?
                            ORDER BY created_at DESC
                            LIMIT 1
                            """,
                            (team_id, user_id),
                        ).fetchone()
                        conn.commit()
                        if latest_row is not None:
                            out = self._row_to_dict(latest_row)
                            out["duplicate"] = True
                            out["rate_limited"] = True
                            out["spam_throttled"] = False
                            return out

                date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
                handoff_id = f"HO-{date_part}-{uuid.uuid4().hex[:8].upper()}"
                conn.execute(
                    """
                    INSERT INTO handoff_requests (
                        id, team_id, user_id, conversation_id, idempotency_key,
                        customer_need, related_products_json, summary,
                        confirmed_info_json, open_questions_json, reason,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_agent', ?, ?)
                    """,
                    (
                        handoff_id,
                        team_id,
                        user_id,
                        conversation_id,
                        idem,
                        clean_need,
                        json.dumps(prods, ensure_ascii=False),
                        summary,
                        json.dumps(conf, ensure_ascii=False),
                        json.dumps(opens, ensure_ascii=False),
                        clean_reason,
                        now,
                        now,
                    ),
                )

                for eid in unseen_event_ids:
                    mid_key = f"ho_mid:{team_id.strip()}:{eid}"
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO tool_executions (
                            idempotency_key, team_id, conversation_id, tool_name,
                            status, result_json, error_text, created_at, updated_at
                        ) VALUES (?, ?, ?, 'handoff_mid', 'completed', ?, NULL, ?, ?)
                        """,
                        (mid_key, team_id, conversation_id, handoff_id, now, now),
                    )

                self._insert_event(
                    conn,
                    team_id=team_id,
                    handoff_id=handoff_id,
                    event_type="created",
                    actor_role="user",
                    actor_id=user_id,
                    detail=clean_reason,
                    now=now,
                )
                row = conn.execute(
                    "SELECT * FROM handoff_requests WHERE id = ? AND team_id = ?",
                    (handoff_id, team_id),
                ).fetchone()
                conn.commit()
                out = self._row_to_dict(row)
                out["duplicate"] = False
                out["rate_limited"] = False
                out["spam_throttled"] = False
                return out
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def get_handoff(self, team_id: str, handoff_id: str) -> dict[str, Any] | None:
        clean_id = (handoff_id or "").strip().upper()
        if not clean_id:
            return None
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, clean_id),
                ).fetchone()
                return self._row_to_dict(row) if row is not None else None
            finally:
                self.db._close_conn(conn)

    def get_pending_handoffs(self, team_id: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM handoff_requests
                    WHERE team_id = ? AND status = 'pending_agent'
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (team_id, limit),
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def get_customer_handoffs(
        self,
        team_id: str,
        user_id: str,
        *,
        conversation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["team_id = ?", "user_id = ?"]
        params: list[Any] = [team_id, user_id]
        if conversation_id is not None:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM handoff_requests WHERE {' AND '.join(clauses)} ORDER BY created_at DESC",
                    params,
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def update_handoff_status(
        self,
        team_id: str,
        handoff_id: str,
        *,
        new_status: str,
        actor_id: str = "system",
        actor_role: str = "staff",
        reason: str = "",
    ) -> dict[str, Any] | None:
        if new_status not in VALID_HANDOFF_STATUSES:
            raise ValueError(f"Invalid handoff status: {new_status!r}")
        clean_id = (handoff_id or "").strip().upper()
        if not clean_id:
            return None
        now = utc_now_iso()
        clean_actor = (actor_id or "").strip() or actor_role
        clean_reason = _mask_pii(reason)
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, clean_id),
                ).fetchone()
                if existing is None:
                    conn.commit()
                    return None
                prev_status = str(existing["status"])
                if new_status == "accepted":
                    conn.execute(
                        """
                        UPDATE handoff_requests
                        SET status = 'accepted',
                            accepted_by = COALESCE(accepted_by, ?),
                            accepted_at = COALESCE(accepted_at, ?),
                            updated_at = ?
                        WHERE team_id = ? AND id = ?
                        """,
                        (clean_actor, now, now, team_id, clean_id),
                    )
                elif new_status == "closed":
                    conn.execute(
                        """
                        UPDATE handoff_requests
                        SET status = 'closed',
                            closed_by = COALESCE(closed_by, ?),
                            closed_at = COALESCE(closed_at, ?),
                            close_reason = COALESCE(close_reason, ?),
                            updated_at = ?
                        WHERE team_id = ? AND id = ?
                        """,
                        (clean_actor, now, clean_reason or "Đã đóng yêu cầu hỗ trợ", now, team_id, clean_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE handoff_requests
                        SET status = ?, updated_at = ?
                        WHERE team_id = ? AND id = ?
                        """,
                        (new_status, now, team_id, clean_id),
                    )
                if prev_status != new_status:
                    self._insert_event(
                        conn,
                        team_id=team_id,
                        handoff_id=clean_id,
                        event_type=new_status if new_status in {"accepted", "closed"} else "status_updated",
                        actor_role=actor_role,
                        actor_id=clean_actor,
                        detail=clean_reason or f"Chuyển trạng thái {prev_status} -> {new_status}",
                        now=now,
                    )
                row = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, clean_id),
                ).fetchone()
                conn.commit()
                return self._row_to_dict(row) if row is not None else None
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def get_active_handoff(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> dict[str, Any] | None:
        """Return active handoff prioritizing 'accepted' takeover over 'pending_agent'."""
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM handoff_requests
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                      AND status IN ('accepted', 'pending_agent')
                    ORDER BY CASE WHEN status = 'accepted' THEN 0 ELSE 1 END, updated_at DESC
                    LIMIT 1
                    """,
                    (team_id, user_id, conversation_id),
                ).fetchone()
                return self._row_to_dict(row) if row is not None else None
            finally:
                self.db._close_conn(conn)

    def list_handoffs(
        self,
        team_id: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if status is not None and status not in VALID_HANDOFF_STATUSES:
            raise ValueError(f"Invalid handoff status: {status!r}")
        clauses = ["team_id = ?"]
        params: list[Any] = [team_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        params.append(max(1, min(200, int(limit))))
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM handoff_requests WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?",
                    params,
                ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def list_events(self, team_id: str, handoff_id: str) -> list[dict[str, Any]]:
        clean_id = (handoff_id or "").strip().upper()
        if not clean_id:
            return []
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, team_id, handoff_id, event_type, actor_role, actor_id, detail, created_at
                    FROM handoff_events
                    WHERE team_id = ? AND handoff_id = ?
                    ORDER BY id ASC
                    """,
                    (team_id, clean_id),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def accept_handoff(
        self,
        team_id: str,
        handoff_id: str,
        *,
        staff_id: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically claim a pending_agent handoff for a staff member.

        Returns ``(handoff_dict, error_code)`` where error_code is None, 'not_found', or 'conflict'.
        """
        handoff_id = (handoff_id or "").strip().upper()
        if not handoff_id:
            return None, "not_found"
        clean_staff = (staff_id or "").strip() or "staff"
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, handoff_id),
                ).fetchone()
                if existing is None:
                    conn.commit()
                    return None, "not_found"
                if str(existing["status"]) != "pending_agent":
                    conn.commit()
                    return self._row_to_dict(existing), "conflict"

                cur = conn.execute(
                    """
                    UPDATE handoff_requests
                    SET status = 'accepted',
                        accepted_by = ?,
                        accepted_at = ?,
                        updated_at = ?
                    WHERE team_id = ? AND id = ? AND status = 'pending_agent'
                    """,
                    (clean_staff, now, now, team_id, handoff_id),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    refreshed = conn.execute(
                        "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                        (team_id, handoff_id),
                    ).fetchone()
                    return (self._row_to_dict(refreshed) if refreshed else None), "conflict"

                self._insert_event(
                    conn,
                    team_id=team_id,
                    handoff_id=handoff_id,
                    event_type="accepted",
                    actor_role="staff",
                    actor_id=clean_staff,
                    detail="Nhân viên tiếp nhận hội thoại",
                    now=now,
                )
                updated = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, handoff_id),
                ).fetchone()
                conn.commit()
                return self._row_to_dict(updated), None
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def close_handoff(
        self,
        team_id: str,
        handoff_id: str,
        *,
        closed_by: str,
        reason: str = "",
        actor_role: str = "staff",
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Atomically close a pending_agent or accepted handoff without mutating already-closed records."""
        handoff_id = (handoff_id or "").strip().upper()
        if not handoff_id:
            return None, "not_found"
        clean_actor = (closed_by or "").strip() or actor_role
        clean_reason = _mask_pii(reason) or "Đã đóng yêu cầu hỗ trợ"
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, handoff_id),
                ).fetchone()
                if existing is None:
                    conn.commit()
                    return None, "not_found"
                if str(existing["status"]) == "closed":
                    conn.commit()
                    return self._row_to_dict(existing), "already_closed"

                cur = conn.execute(
                    """
                    UPDATE handoff_requests
                    SET status = 'closed',
                        closed_by = ?,
                        closed_at = ?,
                        close_reason = ?,
                        updated_at = ?
                    WHERE team_id = ? AND id = ? AND status IN ('pending_agent', 'accepted')
                    """,
                    (clean_actor, now, clean_reason, now, team_id, handoff_id),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    refreshed = conn.execute(
                        "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                        (team_id, handoff_id),
                    ).fetchone()
                    return (self._row_to_dict(refreshed) if refreshed else None), "already_closed"

                self._insert_event(
                    conn,
                    team_id=team_id,
                    handoff_id=handoff_id,
                    event_type="customer_cancelled" if actor_role == "user" else "closed",
                    actor_role=actor_role,
                    actor_id=clean_actor,
                    detail=clean_reason,
                    now=now,
                )
                updated = conn.execute(
                    "SELECT * FROM handoff_requests WHERE team_id = ? AND id = ?",
                    (team_id, handoff_id),
                ).fetchone()
                conn.commit()
                return self._row_to_dict(updated), None
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def record_staff_message(
        self,
        team_id: str,
        handoff_id: str,
        *,
        staff_id: str,
        content: str,
    ) -> dict[str, Any]:
        """Persist a staff reply with role='staff' in chat_messages and log handoff_events."""
        handoff_id = (handoff_id or "").strip().upper()
        clean_staff = (staff_id or "").strip() or "staff"
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Staff message content must not be empty")
        ho = self.get_handoff(team_id, handoff_id)
        if ho is None:
            raise LookupError("Handoff not found")
        if ho["status"] != "accepted":
            raise RuntimeError(f"Handoff must be accepted before staff replies (status={ho['status']})")
        saved = self.db.append_message(
            team_id=team_id,
            user_id=ho["user_id"],
            conversation_id=ho["conversation_id"],
            role="staff",
            content=clean_content,
        )
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                self._insert_event(
                    conn,
                    team_id=team_id,
                    handoff_id=handoff_id,
                    event_type="staff_message",
                    actor_role="staff",
                    actor_id=clean_staff,
                    detail=clean_content[:200],
                    now=now,
                )
                conn.execute(
                    "UPDATE handoff_requests SET updated_at = ? WHERE team_id = ? AND id = ?",
                    (now, team_id, handoff_id),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)
        return saved
