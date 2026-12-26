"""Google Sheets & Webhook order sink implementations and LangChain order tool."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from langchain_core.tools import BaseTool, tool

from app.config import Settings
from app.services.providers.order_sink import (
    OrderDeliveryResult,
    OrderSink,
    OrderSinkCapabilities,
)
from app.services.validators import validate_address, validate_phone_number

logger = logging.getLogger(__name__)


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_sheet_cell(value: Any) -> str:
    """Neutralize spreadsheet formula-injection prefixes on untrusted string values."""
    text = str(value if value is not None else "").strip()
    if text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def _is_retryable_sink_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(tok in msg for tok in ("401", "403", "404", "invalid", "permission", "worksheetnotfound", "not found")):
        return False
    return True


class GoogleSheetOrderSink(OrderSink):
    """Google Sheets order sink preserving 9 legacy columns and adding column 10 MaDonHang."""

    ORDER_ID_HEADER = "MaDonHang"

    def __init__(self, *, sheet_id: str, credentials_path: str = "", credentials_json: str = "") -> None:
        self._sheet_id = sheet_id
        self._credentials_path = credentials_path
        self._credentials_json = credentials_json
        self._caps = OrderSinkCapabilities(
            provider_name="google_sheet",
            destination_name="google_sheet",
            is_paid=False,
            requires_network=True,
            supports_idempotency=True,
            supports_lookup=True,
            notes="Preserves 9 existing columns and uses column 10 MaDonHang for order_id lookup.",
        )

    @property
    def capabilities(self) -> OrderSinkCapabilities:
        return self._caps

    def _open_worksheet(self) -> tuple[Any, str | None]:
        import gspread

        if self._credentials_json.strip() and self._sheet_id:
            cred_dict = parse_google_credentials_json(self._credentials_json)
            gc = gspread.service_account_from_dict(cred_dict)
        else:
            cred_file = Path(self._credentials_path)
            if not self._sheet_id or not cred_file.exists():
                return None, "Thiếu GOOGLE_SHEET_ID hoặc credentials.json."
            gc = gspread.service_account(filename=str(cred_file))
        sh = gc.open_by_key(self._sheet_id)
        try:
            ws = sh.worksheet("DonHang")
            return ws, None
        except gspread.exceptions.WorksheetNotFound:
            available = [s.title for s in sh.worksheets()]
            return None, f"Không tìm thấy tab 'DonHang' (các tab hiện có: {', '.join(available)})."

    def _find_order_id_col(self, worksheet: Any) -> int | None:
        """Return 1-based column index for MaDonHang, adding header at col 10 if safe."""
        if not hasattr(worksheet, "row_values"):
            return None
        try:
            headers = [str(h).strip() for h in worksheet.row_values(1)]
        except Exception:
            return None

        for idx, name in enumerate(headers, start=1):
            if name.lower() in {"madonhang", "order_id", "ma don hang"}:
                return idx

        if len(headers) <= 9 and hasattr(worksheet, "update_cell"):
            try:
                worksheet.update_cell(1, 10, self.ORDER_ID_HEADER)
                return 10
            except Exception as exc:
                logger.warning("Could not add MaDonHang header at column 10: %s", exc)
        return None

    def check_order_exists(self, order_id: str) -> bool | None:
        if not order_id:
            return False
        try:
            ws, err = self._open_worksheet()
            if ws is None:
                return None
            col_idx = self._find_order_id_col(ws)
            if col_idx is None or not hasattr(ws, "col_values"):
                return None
            values = [str(v).strip() for v in ws.col_values(col_idx)]
            return order_id in values[1:]
        except Exception:
            return None

    def send_order(
        self,
        order_payload: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> OrderDeliveryResult:
        order_id = str(order_payload.get("order_id", "")).strip()
        try:
            ws, err = self._open_worksheet()
            if ws is None:
                return OrderDeliveryResult(success=False, retryable=False, error=err)

            col_idx = self._find_order_id_col(ws)
            if col_idx is not None and order_id and hasattr(ws, "col_values"):
                existing_ids = {str(v).strip() for v in ws.col_values(col_idx)[1:]}
                if order_id in existing_ids:
                    return OrderDeliveryResult(
                        success=True,
                        already_delivered=True,
                        external_ref=order_id,
                    )
            elif col_idx is None:
                logger.warning(
                    "Google Sheet DonHang lacks MaDonHang column lookup; delivery is at-least-once only for order=%s",
                    order_id,
                )

            now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
            phone = str(order_payload.get("phone_number", "")).strip()
            row_data = [
                now_str,
                _sanitize_sheet_cell(order_payload.get("customer_name", "")),
                _sanitize_sheet_cell(phone),
                _sanitize_sheet_cell(order_payload.get("address", "")),
                _sanitize_sheet_cell(order_payload.get("product_name", "")),
                int(order_payload.get("quantity", 1)),
                _sanitize_sheet_cell(order_payload.get("total_amount", "")),
                _sanitize_sheet_cell(order_payload.get("payment_method", "")) or "Chưa xác định",
                "Mới",
            ]
            if order_id:
                row_data.append(order_id)
            ws.append_row(row_data, value_input_option="RAW")
            return OrderDeliveryResult(success=True, external_ref=order_id or idempotency_key)
        except Exception as exc:
            logger.exception("GoogleSheetOrderSink failed for order=%s", order_id)
            return OrderDeliveryResult(
                success=False,
                retryable=_is_retryable_sink_error(exc),
                error=str(exc),
            )


class WebhookOrderSink(OrderSink):
    """HTTP Webhook order sink using per-thread requests.Session and Idempotency-Key."""

    def __init__(
        self,
        *,
        webhook_url: str,
        webhook_secret: str = "",
        timeout_seconds: float = 10.0,
    ) -> None:
        self._webhook_url = webhook_url.strip()
        self._webhook_secret = webhook_secret.strip()
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._thread_local = threading.local()
        self._caps = OrderSinkCapabilities(
            provider_name="webhook",
            destination_name="webhook",
            is_paid=False,
            requires_network=True,
            supports_idempotency=True,
            supports_lookup=False,
            notes="Sends Idempotency-Key header and optional HMAC-SHA256 signature; receiver must deduplicate.",
        )

    @property
    def capabilities(self) -> OrderSinkCapabilities:
        return self._caps

    def _get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def send_order(
        self,
        order_payload: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> OrderDeliveryResult:
        if not self._webhook_url:
            return OrderDeliveryResult(
                success=False,
                retryable=False,
                error="Missing ORDER_WEBHOOK_URL.",
            )

        body_bytes = json.dumps(order_payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
        }
        if self._webhook_secret:
            sig = hmac.new(
                self._webhook_secret.encode("utf-8"),
                body_bytes,
                hashlib.sha256,
            ).hexdigest()
            headers["X-Webhook-Signature"] = f"sha256={sig}"

        try:
            resp = self._get_session().post(
                self._webhook_url,
                data=body_bytes,
                headers=headers,
                timeout=self._timeout_seconds,
            )
            if 200 <= resp.status_code < 300:
                return OrderDeliveryResult(success=True, external_ref=idempotency_key)
            if resp.status_code == 409:
                return OrderDeliveryResult(
                    success=True,
                    already_delivered=True,
                    external_ref=idempotency_key,
                )
            retryable = resp.status_code == 429 or resp.status_code >= 500
            return OrderDeliveryResult(
                success=False,
                retryable=retryable,
                error=f"HTTP {resp.status_code}",
            )
        except Exception as exc:
            return OrderDeliveryResult(
                success=False,
                retryable=True,
                error=str(exc),
            )


def parse_google_credentials_json(raw: str) -> dict[str, Any]:
    """Parse Google service-account credentials from a raw JSON or base64-encoded JSON string."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ValueError("Empty credentials JSON string")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    if cleaned.startswith("{"):
        try:
            parsed = json.loads(cleaned, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    try:
        b64_compact = "".join(cleaned.split())
        decoded = base64.b64decode(b64_compact, validate=True).decode("utf-8")
        parsed = json.loads(decoded)
        if isinstance(parsed, dict):
            return parsed
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("GOOGLE_CREDENTIALS_JSON is neither valid JSON nor base64-encoded JSON") from exc

    raise ValueError("GOOGLE_CREDENTIALS_JSON must decode to a JSON object")


def _resolve_gspread_credentials(
    settings: Settings,
) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    """Resolve Google Sheet credentials as ``(cred_dict, cred_path, error_code)``."""
    raw_json = (settings.google_credentials_json or "").strip()
    if raw_json:
        try:
            cred_dict = parse_google_credentials_json(raw_json)
            return (cred_dict, None, None)
        except ValueError as exc:
            logger.warning("Invalid GOOGLE_CREDENTIALS_JSON: %s", exc)
            return (None, None, "invalid_credentials_json")

    cred_path_str = (settings.google_credentials_path or "").strip()
    if not cred_path_str:
        return (None, None, "not_configured")

    credentials_path = Path(cred_path_str)
    if not credentials_path.exists():
        return (None, None, "credentials_not_found")

    return (None, credentials_path, None)


def get_google_sheet_credentials_status(settings: Settings) -> dict[str, Any]:
    """Return non-sensitive Google Sheet configuration and credentials status."""
    cred_dict, credentials_path, err = _resolve_gspread_credentials(settings)
    if cred_dict is not None:
        source = "env_json"
    elif credentials_path is not None:
        source = "file"
    else:
        source = "none"
    return {
        "sheet_id_configured": bool((settings.google_sheet_id or "").strip()),
        "configured": bool(err is None),
        "source": source,
        "error": err,
    }


def _open_gspread_client(
    gspread_module: Any,
    cred_dict: dict[str, Any] | None,
    cred_path: Path | None,
) -> Any:
    """Create an authenticated gspread client from an in-memory dict or credentials file."""
    if cred_dict is not None:
        return gspread_module.service_account_from_dict(cred_dict)
    return gspread_module.service_account(filename=str(cred_path))


def build_order_tool(settings: Settings) -> BaseTool | None:
    """Build the Google Sheet order creation tool when enabled and configured."""
    if not settings.enable_google_sheet:
        return None
    if not settings.google_sheet_id:
        return None

    cred_dict, credentials_path, err = _resolve_gspread_credentials(settings)
    if err is not None:
        if err == "credentials_not_found":
            logger.warning(
                "Google Sheet integration enabled, but credentials file was not found at %s",
                settings.google_credentials_path,
            )
        return None

    sink = GoogleSheetOrderSink(
        sheet_id=settings.google_sheet_id,
        credentials_path=str(credentials_path) if credentials_path else "",
        credentials_json=settings.google_credentials_json,
    )

    @tool
    def create_order_in_sheet(
        customer_name: str,
        phone_number: str,
        address: str,
        product_name: str,
        quantity: int,
        total_amount: str,
        payment_method: str = "",
    ) -> str:
        """
        Ghi đơn hàng mới vào Google Sheet sau khi khách hàng đã xem tóm tắt và xác nhận đồng ý đặt đơn.
        Chỉ gọi hàm này khi khách đã xác nhận đồng ý.
        """
        phone_res = validate_phone_number(phone_number)
        if not phone_res.is_valid:
            return f"LỖI: {phone_res.error}"

        addr_res = validate_address(address)
        if not addr_res.is_valid:
            return f"LỖI: {addr_res.error}"

        result = sink.send_order(
            {
                "order_id": "",
                "customer_name": customer_name.strip(),
                "phone_number": phone_res.normalized,
                "address": address.strip(),
                "product_name": product_name.strip(),
                "quantity": int(quantity),
                "total_amount": str(total_amount).strip(),
                "payment_method": payment_method.strip() or "Chưa xác định",
            },
            idempotency_key="",
        )
        if result.success:
            return "THÀNH CÔNG: Đã ghi đơn hàng vào hệ thống với trạng thái Mới."
        return f"LỖI HỆ THỐNG: Không thể ghi vào Sheet ({result.error})."

    return create_order_in_sheet


SUPPORT_SHEET_HEADERS = [
    "Thời gian",
    "Mã khách",
    "Mã hội thoại",
    "Kênh",
    "Lý do",
    "Nội dung & tóm tắt",
    "Trạng thái",
]


def update_order_status_in_sheet(
    settings: Settings,
    *,
    order_id: str,
    new_status: str,
) -> tuple[bool, str | None]:
    """Best-effort update of column 9 (Trạng thái) on the DonHang sheet matching ``order_id``."""
    clean_id = (order_id or "").strip()
    if not settings.enable_google_sheet or not settings.google_sheet_id or not clean_id:
        return False, None
    _, credentials_path, err = _resolve_gspread_credentials(settings)
    if err is not None:
        return False, err
    try:
        sink = GoogleSheetOrderSink(
            sheet_id=settings.google_sheet_id,
            credentials_path=str(credentials_path) if credentials_path else "",
            credentials_json=settings.google_credentials_json,
        )
        ws, open_err = sink._open_worksheet()
        if ws is None:
            return False, open_err
        col_idx = sink._find_order_id_col(ws)
        if col_idx is None or not hasattr(ws, "col_values") or not hasattr(ws, "update_cell"):
            return False, "MaDonHang column unavailable"
        values = [str(v).strip() for v in ws.col_values(col_idx)]
        for row_idx, val in enumerate(values[1:], start=2):
            if val == clean_id:
                ws.update_cell(row_idx, 9, new_status)
                return True, None
        return False, "order_id not found in sheet"
    except Exception as exc:
        logger.warning("Failed updating Google Sheet status for order=%s: %s", clean_id, exc)
        return False, str(exc)


def append_support_request_to_sheet(
    settings: Settings,
    *,
    user_id: str,
    conversation_id: str,
    channel: str,
    reason_label: str,
    content_and_summary: str,
    status: str = "Chờ xử lý",
) -> tuple[bool, str]:
    """Append a customer support escalation row to the configured Google Sheet tab."""
    if not settings.enable_google_sheet:
        return (False, "disabled")
    if not settings.google_sheet_id:
        return (False, "not_configured")

    cred_dict, credentials_path, err = _resolve_gspread_credentials(settings)
    if err is not None:
        if err == "credentials_not_found":
            logger.warning(
                "Google Sheet support integration enabled, but credentials file was not found at %s",
                settings.google_credentials_path,
            )
        return (False, err)

    try:
        import gspread

        gc = _open_gspread_client(gspread, cred_dict, credentials_path)
        sh = gc.open_by_key(settings.google_sheet_id)
        sheet_name = (settings.google_support_sheet_name or "Cần hỗ trợ").strip() or "Cần hỗ trợ"

        try:
            worksheet = sh.worksheet(sheet_name)
        except gspread.exceptions.WorksheetNotFound:
            worksheet = sh.add_worksheet(
                title=sheet_name,
                rows=1000,
                cols=len(SUPPORT_SHEET_HEADERS),
            )
            worksheet.append_row(SUPPORT_SHEET_HEADERS, value_input_option="RAW")
        else:
            if not worksheet.row_values(1):
                worksheet.append_row(SUPPORT_SHEET_HEADERS, value_input_option="RAW")

        now_str = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        row_data = [
            now_str,
            _sanitize_sheet_cell(user_id),
            _sanitize_sheet_cell(conversation_id),
            _sanitize_sheet_cell(channel),
            _sanitize_sheet_cell(reason_label),
            _sanitize_sheet_cell(content_and_summary),
            _sanitize_sheet_cell(status),
        ]
        worksheet.append_row(row_data, value_input_option="RAW")
        return (True, "")
    except Exception as exc:
        logger.exception("Failed to append support request to Google Sheet")
        return (False, str(exc))


def update_support_status_in_sheet(
    settings: Settings,
    *,
    handoff_id: str,
    new_status: str,
) -> tuple[bool, str | None]:
    """Best-effort update of column 7 (Trạng thái) on the support sheet matching ``[handoff_id]``."""
    clean_id = (handoff_id or "").strip()
    if not settings.enable_google_sheet or not settings.google_sheet_id or not clean_id:
        return False, None
    cred_dict, credentials_path, err = _resolve_gspread_credentials(settings)
    if err is not None:
        return False, err
    try:
        import gspread

        gc = _open_gspread_client(gspread, cred_dict, credentials_path)
        sh = gc.open_by_key(settings.google_sheet_id)
        sheet_name = (settings.google_support_sheet_name or "Cần hỗ trợ").strip() or "Cần hỗ trợ"
        ws = sh.worksheet(sheet_name)
        if not hasattr(ws, "col_values") or not hasattr(ws, "update_cell"):
            return False, "worksheet does not support status update"
        marker = f"[{clean_id}]"
        values = [str(v or "") for v in ws.col_values(6)]
        # Walk bottom-up so the most recent matching escalation row gets updated first.
        for row_idx in range(len(values), 1, -1):
            if marker in values[row_idx - 1]:
                ws.update_cell(row_idx, 7, new_status)
                return True, None
        return False, "handoff_id not found in support sheet"
    except Exception as exc:
        logger.warning("Failed updating support sheet status for handoff=%s: %s", clean_id, exc)
        return False, str(exc)
