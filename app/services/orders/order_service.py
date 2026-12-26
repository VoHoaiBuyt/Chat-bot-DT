"""Transactional order creation (orders + order_outbox + close order_drafts in 1 SQLite tx)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import uuid
from typing import Any

from app.config import Settings
from app.db import Database, utc_now_iso
from app.services.validators import validate_address, validate_phone_number


@dataclass(frozen=True)
class OrderCreateResult:
    """Result of atomic internal order creation."""

    success: bool
    order_id: str | None = None
    duplicate: bool = False
    outbox_ids: tuple[int, ...] = ()
    error: str | None = None
    normalized_phone: str = ""


class OrderService:
    """Handles atomic order persistence, outbox event generation, and reconciliation."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    @staticmethod
    def generate_order_id() -> str:
        date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
        return f"DT-{date_part}-{uuid.uuid4().hex[:8].upper()}"

    @staticmethod
    def build_order_idempotency_key(
        *,
        team_id: str,
        conversation_id: str,
        normalized_phone: str,
        product_name: str,
        quantity: int,
        address: str,
        draft_order_id: str | None = None,
    ) -> str:
        clean_draft = (draft_order_id or "").strip()
        if clean_draft:
            return f"ord:{team_id.strip()}:draft:{clean_draft}"
        raw = "|".join(
            [
                team_id.strip(),
                conversation_id.strip(),
                normalized_phone.strip(),
                product_name.strip().lower(),
                str(int(quantity)),
                address.strip().lower(),
            ]
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"ord:{team_id}:{digest}"

    def _configured_destinations(self) -> list[str]:
        if not self.settings.order_sync_enabled:
            return []
        provider = (self.settings.order_sink_provider or "google_sheet").strip().lower()
        destinations: list[str] = []
        if provider in {"google_sheet", "both"} and self.settings.enable_google_sheet:
            destinations.append("google_sheet")
        if provider in {"webhook", "both"} and self.settings.order_webhook_url.strip():
            destinations.append("webhook")
        return destinations

    def create_order_atomic(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        customer_name: str,
        phone_number: str,
        address: str,
        product_name: str,
        quantity: int,
        total_amount: str,
        payment_method: str = "",
        draft_order_id: str | None = None,
        destinations_override: list[str] | None = None,
        items: list[dict[str, Any]] | None = None,
    ) -> OrderCreateResult:
        """Validate and atomically commit orders + order_outbox + close matching order_draft."""
        phone_res = validate_phone_number(phone_number)
        if not phone_res.is_valid:
            return OrderCreateResult(success=False, error=phone_res.error)

        addr_res = validate_address(address)
        if not addr_res.is_valid:
            return OrderCreateResult(success=False, error=addr_res.error)

        norm_items = [dict(it) for it in (items or []) if isinstance(it, dict)]
        clean_qty = int(quantity)
        if clean_qty <= 0 and norm_items:
            clean_qty = sum(int(it.get("quantity", 0) or 0) for it in norm_items)
        if clean_qty <= 0 or clean_qty > 1000:
            return OrderCreateResult(success=False, error="Số lượng đặt hàng không hợp lệ.")

        clean_name = customer_name.strip()
        if not clean_name:
            return OrderCreateResult(success=False, error="Tên khách hàng không được để trống.")
        clean_addr = address.strip()
        clean_prod = product_name.strip()
        if not clean_prod and norm_items:
            clean_prod = " + ".join(
                f"{int(it.get('quantity', 1) or 1)}x {str(it.get('product_name', '')).strip()}"
                for it in norm_items
                if str(it.get("product_name", "")).strip()
            )
        if not clean_prod:
            return OrderCreateResult(success=False, error="Tên sản phẩm không được để trống.")
        clean_total = str(total_amount).strip()
        clean_pay = payment_method.strip() or "Chưa xác định"
        norm_phone = phone_res.normalized
        clean_draft_id = (draft_order_id or "").strip() or None

        idem_key = self.build_order_idempotency_key(
            team_id=team_id,
            conversation_id=conversation_id,
            normalized_phone=norm_phone,
            product_name=clean_prod,
            quantity=clean_qty,
            address=clean_addr,
            draft_order_id=clean_draft_id,
        )
        destinations = (
            list(destinations_override)
            if destinations_override is not None
            else self._configured_destinations()
        )
        now = utc_now_iso()
        sync_status = "pending" if destinations else "local_only"

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")

                existing = conn.execute(
                    "SELECT order_id FROM orders WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
                if existing is not None:
                    conn.commit()
                    return OrderCreateResult(
                        success=True,
                        order_id=str(existing["order_id"]),
                        duplicate=True,
                        normalized_phone=norm_phone,
                    )

                order_id = self.generate_order_id()
                conn.execute(
                    """
                    INSERT INTO orders (
                        order_id, team_id, user_id, conversation_id, idempotency_key,
                        draft_order_id, customer_name, phone_number, address, product_name, quantity,
                        total_amount, payment_method, status, sync_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_approval', ?, ?, ?)
                    """,
                    (
                        order_id,
                        team_id,
                        user_id,
                        conversation_id,
                        idem_key,
                        clean_draft_id,
                        clean_name,
                        norm_phone,
                        clean_addr,
                        clean_prod,
                        clean_qty,
                        clean_total,
                        clean_pay,
                        sync_status,
                        now,
                        now,
                    ),
                )

                payload = {
                    "order_id": order_id,
                    "team_id": team_id,
                    "customer_name": clean_name,
                    "phone_number": norm_phone,
                    "address": clean_addr,
                    "product_name": clean_prod,
                    "quantity": clean_qty,
                    "total_amount": clean_total,
                    "payment_method": clean_pay,
                    "created_at": now,
                }
                if norm_items:
                    payload["items"] = norm_items
                payload_json = json.dumps(payload, ensure_ascii=False)

                outbox_ids: list[int] = []
                for dest in destinations:
                    outbox_idem = f"{order_id}:{dest}"
                    cur = conn.execute(
                        """
                        INSERT INTO order_outbox (
                            order_id, team_id, destination, event_type, idempotency_key,
                            payload_json, status, attempt_count, max_attempts,
                            next_retry_at, created_at, updated_at
                        ) VALUES (?, ?, ?, 'order_created', ?, ?, 'pending', 0, 5, ?, ?, ?)
                        """,
                        (order_id, team_id, dest, outbox_idem, payload_json, now, now, now),
                    )
                    if cur.lastrowid is not None:
                        outbox_ids.append(int(cur.lastrowid))

                open_drafts = conn.execute(
                    """
                    SELECT team_id, user_id, conversation_id, payload_json FROM order_drafts
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ? AND status = 'open'
                    """,
                    (team_id, user_id, conversation_id),
                ).fetchall()
                for dr in open_drafts:
                    should_close = True
                    if clean_draft_id is not None:
                        try:
                            dp = json.loads(dr["payload_json"])
                        except json.JSONDecodeError:
                            dp = {}
                        existing_did = str((dp or {}).get("draft_order_id", "") or "").strip()
                        if existing_did and existing_did != clean_draft_id:
                            should_close = False
                    if should_close:
                        conn.execute(
                            """
                            UPDATE order_drafts
                            SET status = 'committed', updated_at = ?
                            WHERE team_id = ? AND user_id = ? AND conversation_id = ? AND status = 'open'
                            """,
                            (now, team_id, user_id, conversation_id),
                        )

                conn.commit()
                return OrderCreateResult(
                    success=True,
                    order_id=order_id,
                    duplicate=False,
                    outbox_ids=tuple(outbox_ids),
                    normalized_phone=norm_phone,
                )
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def get_order_with_outbox(self, team_id: str, order_id: str) -> dict[str, Any] | None:
        """Fetch an order and its per-destination outbox statuses for reconciliation."""
        clean_id = (order_id or "").strip().upper()
        if not clean_id:
            return None
        with self.db._lock:
            conn = self.db._connect()
            try:
                order_row = conn.execute(
                    "SELECT * FROM orders WHERE team_id = ? AND order_id = ?",
                    (team_id, clean_id),
                ).fetchone()
                if order_row is None:
                    return None
                outbox_rows = conn.execute(
                    "SELECT * FROM order_outbox WHERE team_id = ? AND order_id = ? ORDER BY id ASC",
                    (team_id, clean_id),
                ).fetchall()
                order_dict = dict(order_row)
                order_dict["outbox"] = [dict(r) for r in outbox_rows]
                return order_dict
            finally:
                self.db._close_conn(conn)

    def list_orders_with_outbox(
        self,
        team_id: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List recent team orders along with their outbox sync status."""
        clauses = ["team_id = ?"]
        params: list[Any] = [team_id]
        if status is not None and status.strip():
            clauses.append("status = ?")
            params.append(status.strip())
        params.append(limit)
        with self.db._lock:
            conn = self.db._connect()
            try:
                order_rows = conn.execute(
                    f"SELECT * FROM orders WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT ?",
                    params,
                ).fetchall()
                results: list[dict[str, Any]] = []
                for row in order_rows:
                    item = dict(row)
                    ob_rows = conn.execute(
                        "SELECT id, destination, status, attempt_count, last_error, delivered_at "
                        "FROM order_outbox WHERE team_id = ? AND order_id = ? ORDER BY id ASC",
                        (team_id, row["order_id"]),
                    ).fetchall()
                    item["outbox"] = [dict(r) for r in ob_rows]
                    results.append(item)
                return results
            finally:
                self.db._close_conn(conn)

    def approve_order(
        self,
        team_id: str,
        order_id: str,
        *,
        approved_by: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Transition a pending_approval order to confirmed atomically.

        Returns ``(order_dict, error_code)`` where error_code is None, 'not_found',
        'already_confirmed', or 'cancelled'.
        """
        _ = approved_by
        clean_id = (order_id or "").strip().upper()
        if not clean_id:
            return None, "not_found"
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM orders WHERE team_id = ? AND order_id = ?",
                    (team_id, clean_id),
                ).fetchone()
                if row is None:
                    conn.commit()
                    return None, "not_found"
                cur_status = str(row["status"] or "")
                if cur_status == "confirmed":
                    conn.commit()
                    return dict(row), "already_confirmed"
                if cur_status == "cancelled":
                    conn.commit()
                    return dict(row), "cancelled"
                conn.execute(
                    "UPDATE orders SET status = 'confirmed', updated_at = ? WHERE team_id = ? AND order_id = ?",
                    (now, team_id, clean_id),
                )
                updated = conn.execute(
                    "SELECT * FROM orders WHERE team_id = ? AND order_id = ?",
                    (team_id, clean_id),
                ).fetchone()
                conn.commit()
                return dict(updated), None
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def cancel_order(
        self,
        team_id: str,
        order_id: str,
        *,
        cancelled_by: str,
        reason: str = "",
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Transition an order to cancelled atomically.

        Returns ``(order_dict, error_code)`` where error_code is None, 'not_found',
        or 'already_cancelled'.
        """
        _ = (cancelled_by, reason)
        clean_id = (order_id or "").strip().upper()
        if not clean_id:
            return None, "not_found"
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM orders WHERE team_id = ? AND order_id = ?",
                    (team_id, clean_id),
                ).fetchone()
                if row is None:
                    conn.commit()
                    return None, "not_found"
                if str(row["status"] or "") == "cancelled":
                    conn.commit()
                    return dict(row), "already_cancelled"
                conn.execute(
                    "UPDATE orders SET status = 'cancelled', updated_at = ? WHERE team_id = ? AND order_id = ?",
                    (now, team_id, clean_id),
                )
                updated = conn.execute(
                    "SELECT * FROM orders WHERE team_id = ? AND order_id = ?",
                    (team_id, clean_id),
                ).fetchone()
                conn.commit()
                return dict(updated), None
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)
