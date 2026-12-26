"""Customer support escalation detection, marker parsing, and logging service."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import Settings
from app.db import Database
from app.schemas import EscalationReason
from app.services.integrations.google_sheet import append_support_request_to_sheet

logger = logging.getLogger(__name__)

REASON_HUMAN_REQUEST: EscalationReason = "human_request"
REASON_COMPLAINT: EscalationReason = "complaint"
REASON_UNCERTAIN: EscalationReason = "uncertain"

REASON_LABELS: dict[str, str] = {
    REASON_HUMAN_REQUEST: "Khách yêu cầu gặp nhân viên",
    REASON_COMPLAINT: "Khách phàn nàn",
    REASON_UNCERTAIN: "Bot không chắc chắn",
}

DIRECT_HUMAN_HANDOFF_REPLY = (
    "Dạ, em đã chuyển cho nhân viên hỗ trợ rồi ạ. "
    "Nhân viên bên DT Food sẽ liên hệ và hỗ trợ anh/chị trong thời gian sớm nhất nhé!"
)

_IDENTITY_EXCLUSION_RE = re.compile(
    r"(?:"
    r"(?:người(?:\s+thật)?|nguoi(?:\s+that)?|nhân\s+viên|nhan\s+vien)"
    r"\s+hay\s+(?:ai|bot|máy|may|chatbot|robot)"
    r"|(?:ai|bot|máy|may|chatbot|robot)"
    r"\s+hay\s+(?:người(?:\s+thật)?|nguoi(?:\s+that)?|nhân\s+viên|nhan\s+vien)"
    r"|(?:bạn|ban|em|shop)\s+(?:là|la)\s+(?:ai|(?:người|nguoi|nhân\s+viên|nhan\s+vien)\s+hay\s+ai)"
    r")",
    flags=re.IGNORECASE,
)

_DIRECT_HUMAN_REQUEST_PHRASES: tuple[str, ...] = (
    "gặp nhân viên",
    "gap nhan vien",
    "gặp người thật",
    "gap nguoi that",
    "nói chuyện với nhân viên",
    "noi chuyen voi nhan vien",
    "nói chuyện với người thật",
    "noi chuyen voi nguoi that",
    "kết nối nhân viên",
    "ket noi nhan vien",
    "kết nối với nhân viên",
    "ket noi voi nhan vien",
    "kết nối tôi với nhân viên",
    "ket noi toi voi nhan vien",
    "kết nối em với nhân viên",
    "ket noi em voi nhan vien",
    "kết nối anh với nhân viên",
    "ket noi anh voi nhan vien",
    "kết nối chị với nhân viên",
    "ket noi chi voi nhan vien",
    "kết nối mình với nhân viên",
    "ket noi minh voi nhan vien",
    "cần nhân viên hỗ trợ",
    "can nhan vien ho tro",
    "cho tôi nói chuyện với người thật",
    "cho toi noi chuyen voi nguoi that",
    "cho tôi gặp người thật",
    "cho toi gap nguoi that",
    "chuyển nhân viên",
    "chuyen nhan vien",
    "chuyển cho nhân viên",
    "chuyen cho nhan vien",
    "chuyển qua nhân viên",
    "chuyen qua nhan vien",
    "chuyển sang nhân viên",
    "chuyen sang nhan vien",
    "gặp tư vấn viên",
    "gap tu van vien",
    "gặp chủ shop",
    "gap chu shop",
    "gặp quản lý",
    "gap quan ly",
    "gặp tổng đài",
    "gap tong dai",
    "gặp cskh",
    "gap cskh",
    "gặp hỗ trợ viên",
    "gap ho tro vien",
    "gặp nhân viên hỗ trợ",
    "gap nhan vien ho tro",
    "gặp nhân viên tư vấn",
    "gap nhan vien tu van",
    "muốn gặp nhân viên",
    "muon gap nhan vien",
    "cho gặp nhân viên",
    "cho gap nhan vien",
    "cần gặp nhân viên",
    "can gap nhan vien",
    "cho em gặp nhân viên",
    "cho tôi gặp nhân viên",
    "cho anh gặp nhân viên",
    "cho chị gặp nhân viên",
    "gặp nv",
    "gap nv",
    "cho gặp nv",
    "cho gap nv",
    "cần nv hỗ trợ",
    "can nv ho tro",
    "talk to a human",
    "speak to a human",
    "human agent",
    "talk to staff",
    "gặp staff",
    "gap staff",
    "live agent",
)

_ESCALATION_MARKER_RE = re.compile(
    r"\s*\[ESCALATE\s*:\s*(human_request|complaint|uncertain)\]\s*",
    flags=re.IGNORECASE,
)

ESCALATION_SYSTEM_INSTRUCTION = """# ESCALATION
Chỉ gắn 1 mã cuối câu khi cần chuyển nhân viên (nói rõ "Em đã chuyển cho nhân viên hỗ trợ..." kèm CSKH `0258.222.6999` / PKD `0833.41.6868` khi phù hợp):
- `[ESCALATE:complaint]`: khiếu nại hàng lỗi/giao sai/chậm/bồi thường.
- `[ESCALATE:uncertain]`: hỏi về DT Food nhưng thiếu dữ liệu xác minh.
- `[ESCALATE:human_request]`: muốn gặp người thật.
KHÔNG gắn mã nếu ngoài phạm vi, hỏi chữa bệnh, chỉ số GI/chuẩn hóa, đã dẫn liên hệ PKD/CSKH, hoặc đã đủ dữ liệu trả lời."""


def detect_direct_human_request(question: str) -> bool:
    """Return True when the customer explicitly asks to speak with human staff."""
    if not question or not question.strip():
        return False
    normalized = " ".join(question.strip().lower().split())
    if _IDENTITY_EXCLUSION_RE.search(normalized):
        return False
    if detect_handoff_cancel_request(question):
        return False
    return any(phrase in normalized for phrase in _DIRECT_HUMAN_REQUEST_PHRASES)


def detect_handoff_cancel_request(question: str) -> bool:
    """Return True when customer explicitly cancels a pending human-support request (not an order)."""
    if not question or not question.strip():
        return False
    from app.services.rag_service import strip_vietnamese_accents

    ascii_norm = " ".join(strip_vietnamese_accents(question).lower().split())
    if any(k in ascii_norm for k in ("huy don", "bo don", "huy san pham", "bo san pham")):
        return False
    cancel_phrases = (
        "khong can nhan vien nua",
        "thoi khong can nhan vien",
        "khong can gap nhan vien",
        "huy yeu cau ho tro",
        "huy ho tro",
        "huy gap nhan vien",
        "khong can chuyen nhan vien",
        "huy chuyen nhan vien",
        "tu tu van voi chatbot",
        "tu van voi bot duoc roi",
        "chatbot tu van tiep di",
        "khong can nguoi that nua",
        "khong can nv nua",
        "thoi khong can nv",
        "khong can gap nv",
        "huy gap nv",
        "de bot tv tiep",
        "de bot tu van tiep",
        "don't need human",
        "dont need human",
        "no need staff",
    )
    return any(p in ascii_norm for p in cancel_phrases)


def detect_handoff_keep_waiting(question: str) -> bool:
    """Return True when customer explicitly confirms keeping the pending handoff open."""
    if not question or not question.strip():
        return False
    from app.services.rag_service import strip_vietnamese_accents

    ascii_norm = " ".join(strip_vietnamese_accents(question).lower().split())
    keep_phrases = (
        "van muon cho nhan vien",
        "van muon nhan vien",
        "van can nhan vien",
        "tiep tuc cho nhan vien",
        "cho nhan vien xac nhan",
        "van cho nhan vien",
    )
    return any(p in ascii_norm for p in keep_phrases)


def detect_ambiguous_handoff_cancel(question: str) -> bool:
    """Return True for ambiguous cancel wording ('thôi không cần nữa') while handoff is pending."""
    if not question or not question.strip():
        return False
    if detect_handoff_cancel_request(question):
        return False
    from app.services.rag_service import strip_vietnamese_accents

    ascii_norm = " ".join(strip_vietnamese_accents(question).lower().strip(" .!?").split())
    if any(k in ascii_norm for k in ("don hang", "don nay", "san pham")):
        return False
    return ascii_norm in {
        "thoi khong can nua",
        "khong can nua",
        "thoi khoi",
        "thoi khoi di",
        "huy di",
        "thoi huy",
    }


def parse_escalation_marker(text: str) -> tuple[str, EscalationReason | None]:
    """Extract escalation reason from [ESCALATE:...] markers and strip all occurrences."""
    if not text:
        return "", None
    matches = list(_ESCALATION_MARKER_RE.finditer(text))
    reason: EscalationReason | None = None
    if matches:
        raw_reason = matches[-1].group(1).lower()
        if raw_reason == REASON_HUMAN_REQUEST:
            reason = REASON_HUMAN_REQUEST
        elif raw_reason == REASON_COMPLAINT:
            reason = REASON_COMPLAINT
        elif raw_reason == REASON_UNCERTAIN:
            reason = REASON_UNCERTAIN
    cleaned = _ESCALATION_MARKER_RE.sub("", text).strip()
    return cleaned, reason


def ensure_escalation_notice(answer: str, reason: EscalationReason) -> str:
    """Guarantee that an escalated reply informs the customer of the staff handoff without duplicating notices."""
    if reason == REASON_HUMAN_REQUEST and not answer.strip():
        return DIRECT_HUMAN_HANDOFF_REPLY
    lowered = answer.lower()
    already_notified = any(
        phrase in lowered
        for phrase in (
            "chuyển cho nhân viên",
            "chuyển sang nhân viên",
            "chuyển thông tin cho nhân viên",
            "chuyển thông tin để nhân viên",
            "chuyển yêu cầu của anh/chị cho nhân viên",
            "chuyển yêu cầu của quý khách",
            "chuyển yêu cầu của bạn",
            "chuyển sang bộ phận cskh",
            "chuyển cho bộ phận cskh",
        )
    )
    if not already_notified:
        if not answer.strip():
            if reason == REASON_COMPLAINT:
                return (
                    "Dạ, em rất xin lỗi vì sự bất tiện này ạ. "
                    "Em đã chuyển cho nhân viên hỗ trợ để kiểm tra và liên hệ anh/chị trong thời gian sớm nhất nhé!"
                )
            if reason == REASON_UNCERTAIN:
                return (
                    "Dạ, hiện tại em chưa có đủ thông tin chắc chắn về vấn đề này ạ. "
                    "Em đã chuyển cho nhân viên hỗ trợ kiểm tra và phản hồi anh/chị trong thời gian sớm nhất nhé!"
                )
            return DIRECT_HUMAN_HANDOFF_REPLY
        return (
            f"{answer.rstrip()} Em đã chuyển cho nhân viên hỗ trợ để kiểm tra "
            "và liên hệ anh/chị trong thời gian sớm nhất ạ!"
        )
    return answer


def detect_channel(conversation_id: str, explicit_channel: str | None = None) -> str:
    """Resolve support channel from explicit override or conversation ID prefix."""
    if explicit_channel and explicit_channel.strip():
        return explicit_channel.strip()
    return "Messenger" if (conversation_id or "").startswith("fb:") else "API"


def build_escalation_summary(
    question: str,
    recent_rows: list[dict[str, Any]],
    max_chars: int = 900,
    *,
    handoff_id: str | None = None,
    related_products: list[dict[str, Any]] | None = None,
    draft_payload: dict[str, Any] | None = None,
) -> str:
    """Build a scannable summary with customer message, product/draft context, and last 4 turns."""
    clean_question = " ".join((question or "").split())
    header = f"[{handoff_id}] Khách nhắn: {clean_question}" if handoff_id else f"Khách nhắn: {clean_question}"
    parts = [header]

    if related_products:
        prod_labels: list[str] = []
        for p in related_products[:3]:
            if isinstance(p, dict):
                pname = str(p.get("name") or "").strip()
                psku = str(p.get("sku") or "").strip()
                if pname and psku:
                    prod_labels.append(f"{pname} ({psku})")
                elif pname or psku:
                    prod_labels.append(pname or psku)
        if prod_labels:
            parts.append("Sản phẩm liên quan: " + ", ".join(prod_labels))

    if isinstance(draft_payload, dict) and draft_payload:
        draft_bits: list[str] = []
        dp_items = draft_payload.get("items") if isinstance(draft_payload.get("items"), list) else []
        dp_name = str(draft_payload.get("product_name") or "").strip()
        dp_qty = draft_payload.get("quantity")
        dp_total = draft_payload.get("total_amount")
        dp_phone = str(draft_payload.get("phone") or draft_payload.get("phone_number") or "").strip()
        dp_addr = str(draft_payload.get("address") or "").strip()
        if len(dp_items) >= 2:
            item_labels = [
                f"{int(it.get('quantity', 1) or 1)}x {str(it.get('product_name') or '').strip()}"
                for it in dp_items
                if isinstance(it, dict) and str(it.get("product_name") or "").strip()
            ]
            if item_labels:
                draft_bits.append(" + ".join(item_labels))
        elif dp_name:
            draft_bits.append(f"{dp_name} x {dp_qty}" if dp_qty else dp_name)
        if dp_total:
            if isinstance(dp_total, (int, float)) and not isinstance(dp_total, bool):
                draft_bits.append(f"Tổng: {int(dp_total):,}đ")
            else:
                draft_bits.append(f"Tổng: {dp_total}")
        if dp_phone:
            draft_bits.append(f"SĐT: {dp_phone}")
        if dp_addr:
            draft_bits.append(f"Đ/C: {dp_addr}")
        if draft_bits:
            parts.append("Đơn nháp: " + " | ".join(draft_bits))

    context_items: list[str] = []
    for row in recent_rows[-4:]:
        content = " ".join(str(row.get("content", "") or "").split())
        if not content:
            continue
        role = row.get("role")
        if role == "assistant" and len(content) > 140:
            content = content[:137].rstrip() + "..."
        elif role == "user" and len(content) > 180:
            content = content[:177].rstrip() + "..."
        speaker = "Khách" if role == "user" else ("Bot" if role == "assistant" else str(role or "Khác"))
        context_items.append(f"{speaker}: {content}")

    if context_items:
        parts.append(f"Ngữ cảnh gần nhất: {' | '.join(context_items)}")

    summary = "\n".join(parts)
    if max_chars <= 0:
        return ""
    if len(summary) > max_chars:
        if max_chars <= 3:
            return summary[:max_chars]
        return summary[: max_chars - 3].rstrip() + "..."
    return summary


def parse_staff_messenger_psids(raw_psids: str) -> list[str]:
    """Parse comma/semicolon-separated Messenger PSIDs configured for staff notifications."""
    if not raw_psids:
        return []
    seen: list[str] = []
    for part in re.split(r"[,;\s]+", raw_psids.strip()):
        clean = part.strip()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def notify_staff_via_messenger(
    settings: Settings,
    *,
    handoff_id: str | None,
    user_id: str,
    conversation_id: str,
    channel: str,
    reason_label: str,
    customer_message: str,
) -> tuple[int, str | None]:
    """Send a handoff alert to all configured STAFF_MESSENGER_PSIDS via Graph API.

    Returns ``(sent_count, last_error)``. Never raises so customer replies are never blocked.
    """
    staff_psids = parse_staff_messenger_psids(getattr(settings, "staff_messenger_psids", ""))
    token = (getattr(settings, "page_access_token", "") or "").strip()
    if not staff_psids or not token:
        return 0, None

    from app.services.integrations import messenger as messenger_mod

    ho_ref = handoff_id or "(chưa có mã)"
    snippet = " ".join((customer_message or "").split())[:260]
    alert_text = (
        f"[CẦN HỖ TRỢ] {reason_label}\n"
        f"- Mã phiếu: {ho_ref}\n"
        f"- Khách hàng: {user_id} ({channel})\n"
        f"- Nội dung: {snippet}\n\n"
        "Anh/chị vào Facebook Page Inbox trả lời (AI sẽ tự dừng), "
        f"hoặc nhắn lệnh tại đây:\n/nhan {ho_ref}\n/tl {ho_ref} <nội dung>\n/dong {ho_ref}"
    )

    sent = 0
    last_err: str | None = None
    for psid in staff_psids:
        try:
            resp = messenger_mod.requests.post(
                messenger_mod.GRAPH_MESSAGES_URL,
                json={
                    "messaging_type": "RESPONSE",
                    "recipient": {"id": psid},
                    "message": {"text": alert_text},
                },
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
                timeout=10,
            )
            if getattr(resp, "status_code", 0) == 200:
                sent += 1
            else:
                last_err = f"status={getattr(resp, 'status_code', 'unknown')}: {str(getattr(resp, 'text', ''))[:160]}"
                logger.warning("Failed notifying staff PSID=%s via Messenger: %s", psid, last_err)
        except Exception as exc:
            last_err = str(exc)
            logger.warning("Exception notifying staff PSID=%s via Messenger: %s", psid, exc)
    return sent, last_err


def notify_staff_new_order_via_messenger(
    settings: Settings,
    *,
    order_id: str,
    user_id: str,
    conversation_id: str,
    channel: str,
    customer_name: str,
    phone_number: str,
    address: str,
    product_name: str,
    quantity: int,
    total_amount: str,
    payment_method: str,
) -> tuple[int, str | None]:
    """Send a new pending-approval order alert to all configured STAFF_MESSENGER_PSIDS via Graph API.

    Returns ``(sent_count, last_error)``. Never raises so order creation is never blocked.
    """
    staff_psids = parse_staff_messenger_psids(getattr(settings, "staff_messenger_psids", ""))
    token = (getattr(settings, "page_access_token", "") or "").strip()
    if not staff_psids or not token:
        return 0, None

    from app.services.integrations import messenger as messenger_mod

    alert_text = (
        "[ĐƠN HÀNG MỚI - CHỜ DUYỆT]\n"
        f"- Mã đơn: {order_id}\n"
        f"- Khách hàng: {customer_name} (ID: {user_id}, kênh: {channel})\n"
        f"- SĐT: {phone_number}\n"
        f"- Địa chỉ: {address}\n"
        f"- Sản phẩm: {product_name} x {quantity}\n"
        f"- Tổng tiền: {total_amount}\n"
        f"- Thanh toán: {payment_method}\n\n"
        f"Anh/chị nhắn `/duyet {order_id}` để duyệt đơn (tự báo khách), "
        f"`/huy_don {order_id} [lý do]` để hủy, hoặc vào Facebook Page Inbox trả lời trực tiếp (AI sẽ tự dừng)."
    )

    sent = 0
    last_err: str | None = None
    for psid in staff_psids:
        try:
            resp = messenger_mod.requests.post(
                messenger_mod.GRAPH_MESSAGES_URL,
                json={
                    "messaging_type": "RESPONSE",
                    "recipient": {"id": psid},
                    "message": {"text": alert_text},
                },
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
                timeout=10,
            )
            if getattr(resp, "status_code", 0) == 200:
                sent += 1
            else:
                last_err = f"status={getattr(resp, 'status_code', 'unknown')}: {str(getattr(resp, 'text', ''))[:160]}"
                logger.warning("Failed notifying staff PSID=%s of new order %s: %s", psid, order_id, last_err)
        except Exception as exc:
            last_err = str(exc)
            logger.warning("Exception notifying staff PSID=%s of new order %s: %s", psid, order_id, exc)
    return sent, last_err


class EscalationService:
    """Coordinates cooldown deduplication, Google Sheet sync, Messenger staff alerts, and SQLite persistence."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def record_escalation(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        reason: EscalationReason,
        customer_message: str,
        recent_rows: list[dict[str, Any]],
        channel: str | None = None,
        handoff_id: str | None = None,
        related_products: list[dict[str, Any]] | None = None,
        draft_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Deduplicate within cooldown window, sync to Google Sheet (Method 1), notify staff on Messenger (Method 2), and store in SQLite."""
        cooldown_minutes = max(0, int(self.settings.escalation_cooldown_minutes))
        messenger_dedup = False
        if cooldown_minutes > 0:
            since_iso = (
                datetime.now(timezone.utc) - timedelta(minutes=cooldown_minutes)
            ).isoformat()
            sheet_dedup = self.db.has_recent_escalation(
                team_id,
                user_id,
                conversation_id,
                since_iso=since_iso,
                only_sheet_synced=bool(self.settings.enable_google_sheet),
            )
            messenger_dedup = self.db.has_recent_escalation(
                team_id,
                user_id,
                conversation_id,
                since_iso=since_iso,
                only_sheet_synced=False,
            )
            if sheet_dedup:
                logger.info(
                    "Deduplicated escalation for team=%s user=%s conv=%s reason=%s",
                    team_id,
                    user_id,
                    conversation_id,
                    reason,
                )
                return {"deduplicated": True, "sheet_synced": False, "messenger_notified": 0}

        resolved_channel = detect_channel(conversation_id, explicit_channel=channel)
        reason_label = REASON_LABELS.get(reason, reason)
        summary = build_escalation_summary(
            customer_message,
            recent_rows,
            handoff_id=handoff_id,
            related_products=related_products,
            draft_payload=draft_payload,
        )

        # Method 1: Append to Google Sheet ('Cần hỗ trợ' tab)
        try:
            sheet_synced, sheet_error = append_support_request_to_sheet(
                self.settings,
                user_id=user_id,
                conversation_id=conversation_id,
                channel=resolved_channel,
                reason_label=reason_label,
                content_and_summary=summary,
            )
        except Exception as exc:
            logger.exception("Unexpected error syncing support escalation to Google Sheet")
            sheet_synced, sheet_error = False, str(exc)

        # Method 2: Push instant alert to configured STAFF_MESSENGER_PSIDS
        # Guarded independently of sheet_synced so Google Sheet failures never spam staff Messenger.
        if messenger_dedup:
            logger.info(
                "Skipped duplicate Messenger staff alert for team=%s user=%s conv=%s (cooldown active despite sheet retry)",
                team_id,
                user_id,
                conversation_id,
            )
            messenger_notified, messenger_error = 0, None
        else:
            messenger_notified, messenger_error = notify_staff_via_messenger(
                self.settings,
                handoff_id=handoff_id,
                user_id=user_id,
                conversation_id=conversation_id,
                channel=resolved_channel,
                reason_label=reason_label,
                customer_message=customer_message,
            )

        record = self.db.create_support_escalation(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
            channel=resolved_channel,
            reason=reason,
            customer_message=customer_message,
            summary=summary,
            sheet_synced=sheet_synced,
            sheet_error=sheet_error,
        )
        return {
            "deduplicated": False,
            "sheet_synced": sheet_synced,
            "sheet_error": sheet_error,
            "messenger_notified": messenger_notified,
            "messenger_error": messenger_error,
            "record": record,
        }
