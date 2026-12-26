"""Facebook Messenger webhook router backed by SQLite persistent queue."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import TYPE_CHECKING, Any

import requests  # noqa: F401  # Preserved for test monkeypatching & per-thread dispatch compatibility
from fastapi import APIRouter, HTTPException, Request, Response

from app.config import Settings
from app.services.integrations.google_sheet import (
    update_order_status_in_sheet,
    update_support_status_in_sheet,
)

if TYPE_CHECKING:
    from app.services.chat_service import ChatService
    from app.services.queue.dispatcher import MessengerDispatcher
    from app.services.queue.message_queue import MessengerQueueStore
    from app.services.queue.worker import MessengerQueueWorker

logger = logging.getLogger(__name__)

GRAPH_MESSAGES_URL = "https://graph.facebook.com/v21.0/me/messages"


def _parse_staff_psids(raw_psids: str) -> set[str]:
    if not raw_psids:
        return set()
    return {p.strip() for p in raw_psids.replace(";", ",").split(",") if p.strip()}


def _send_direct_messenger_reply(
    settings: Settings,
    dispatcher: MessengerDispatcher | None,
    recipient_id: str,
    text: str,
) -> None:
    """Send a direct Messenger text (uses dispatcher to record bot mid when available)."""
    if dispatcher is not None:
        dispatcher.send_text(recipient_id, text)
        return
    token = (settings.page_access_token or "").strip()
    if not token:
        return
    try:
        requests.post(
            GRAPH_MESSAGES_URL,
            json={
                "messaging_type": "RESPONSE",
                "recipient": {"id": recipient_id},
                "message": {"text": text},
            },
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=10,
        )
    except Exception:
        logger.warning("Failed sending direct Messenger reply to %s", recipient_id, exc_info=True)


def _claim_webhook_event_once(
    db: Any,
    *,
    team_id: str,
    kind: str,
    conversation_id: str,
    event_mid: str,
) -> str | None:
    """Atomically claim a webhook event (echo or staff command) once to prevent replay attacks."""
    if db is None or not event_mid:
        return None
    idem_key = f"msg_{kind}:{team_id.strip()}:{event_mid}"
    claimed, _ = db.claim_tool_execution(
        idem_key,
        team_id=team_id,
        conversation_id=conversation_id,
        tool_name=f"messenger_{kind}",
    )
    return idem_key if claimed else None


def _handle_page_inbox_echo(
    *,
    settings: Settings,
    handoff_service: Any,
    dispatcher: MessengerDispatcher | None,
    staff_psids: set[str],
    team_id: str,
    messaging_event: dict[str, Any],
    message: dict[str, Any],
) -> None:
    """Auto-takeover when human staff replies from Facebook Page Inbox (is_echo=True)."""
    if handoff_service is None:
        return
    recipient_id = str(messaging_event.get("recipient", {}).get("id") or "").strip()
    if not recipient_id or recipient_id in staff_psids:
        return

    echo_mid = str(message.get("mid") or "").strip()
    echo_app_id = str(message.get("app_id") or "").strip()
    if dispatcher is not None and dispatcher.was_sent_by_bot(echo_mid):
        return
    configured_app_id = (settings.messenger_app_id or "").strip()
    if configured_app_id and echo_app_id == configured_app_id:
        return

    conv_id = f"fb:{recipient_id}"
    echo_text = str(message.get("text") or "").strip()

    try:
        active_ho = handoff_service.get_active_handoff(team_id, recipient_id, conv_id)
        if echo_text.lower() in {"/bot", "/dong", "/close"}:
            if active_ho is not None:
                ho_id_close = str(active_ho["id"])
                handoff_service.close_handoff(
                    team_id,
                    ho_id_close,
                    closed_by="page_inbox_staff",
                    reason="Nhân viên bật lại chatbot từ Page Inbox",
                    actor_role="staff",
                )
                update_support_status_in_sheet(settings, handoff_id=ho_id_close, new_status="Đã xử lý")
            return

        if active_ho is None:
            ho = handoff_service.create_handoff(
                team_id=team_id,
                user_id=recipient_id,
                conversation_id=conv_id,
                customer_need="(Nhân viên chủ động tiếp nhận từ Facebook Page Inbox)",
                reason="Nhân viên chủ động tiếp nhận trên Page Inbox",
                reuse_open_pending=True,
            )
            ho_id = str(ho["id"])
            handoff_service.accept_handoff(team_id, ho_id, staff_id="page_inbox_staff")
            update_support_status_in_sheet(settings, handoff_id=ho_id, new_status="Đang xử lý")
        else:
            ho_id = str(active_ho["id"])
            if active_ho.get("status") == "pending_agent":
                handoff_service.accept_handoff(team_id, ho_id, staff_id="page_inbox_staff")
                update_support_status_in_sheet(settings, handoff_id=ho_id, new_status="Đang xử lý")

        if echo_text:
            handoff_service.record_staff_message(
                team_id,
                ho_id,
                staff_id="page_inbox_staff",
                content=echo_text,
            )
    except Exception:
        logger.exception("Failed handling Page Inbox human echo for recipient=%s", recipient_id)


def _handle_staff_messenger_command(
    *,
    settings: Settings,
    handoff_service: Any,
    order_service: Any = None,
    dispatcher: MessengerDispatcher | None,
    team_id: str,
    staff_psid: str,
    text: str,
) -> bool:
    """Handle slash commands (/ds, /nhan, /tl, /dong, /don, /duyet, /huy_don) from a configured STAFF_MESSENGER_PSIDS account."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return False

    parts = stripped.split(maxsplit=2)
    cmd = parts[0].lower()
    if cmd not in {"/ds", "/nhan", "/tl", "/dong", "/don", "/duyet", "/huy_don"}:
        return False

    staff_tag = f"fb_staff:{staff_psid}"

    if cmd == "/don":
        if order_service is None:
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, "Dịch vụ đơn hàng chưa sẵn sàng.")
            return True
        pending_orders = order_service.list_orders_with_outbox(team_id, status="pending_approval", limit=10)
        if not pending_orders:
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, "Hiện không có đơn hàng nào đang chờ duyệt.")
            return True
        lines = ["Danh sách đơn hàng chờ duyệt:"]
        for o in pending_orders:
            lines.append(
                f"• {o['order_id']} | {o['customer_name']} ({o['phone_number']}) | "
                f"{o['product_name']} x {o['quantity']} | {o['total_amount']}"
            )
        lines.append("\nNhắn `/duyet <MãĐơn>` để duyệt hoặc `/huy_don <MãĐơn> [lý do]` để hủy.")
        _send_direct_messenger_reply(settings, dispatcher, staff_psid, "\n".join(lines))
        return True

    if cmd in {"/duyet", "/huy_don"}:
        if order_service is None:
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, "Dịch vụ đơn hàng chưa sẵn sàng.")
            return True
        if len(parts) < 2:
            _send_direct_messenger_reply(
                settings,
                dispatcher,
                staff_psid,
                "Cú pháp: /don | /duyet <MãĐơn> | /huy_don <MãĐơn> [lý do]",
            )
            return True
        order_id = parts[1].strip().upper()
        if cmd == "/duyet":
            order, err = order_service.approve_order(team_id, order_id, approved_by=staff_tag)
            if err == "not_found":
                _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Không tìm thấy đơn hàng {order_id}.")
            elif err == "already_confirmed":
                _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Đơn hàng {order_id} đã được duyệt trước đó.")
            elif err == "cancelled":
                _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Đơn hàng {order_id} đã bị hủy trước đó, không thể duyệt.")
            else:
                update_order_status_in_sheet(settings, order_id=order_id, new_status="Đã duyệt")
                conv_id = str(order.get("conversation_id") or "")
                customer_msg_note = ""
                if conv_id.startswith("fb:"):
                    customer_psid = conv_id[3:]
                    if customer_psid:
                        _send_direct_messenger_reply(
                            settings,
                            dispatcher,
                            customer_psid,
                            (
                                f"Dạ đơn hàng {order_id} ({order['product_name']} x {order['quantity']}, "
                                f"tổng {order['total_amount']}) của anh/chị đã được nhân viên DT Food xác nhận duyệt "
                                "và sẽ sớm tiến hành giao hàng ạ. Cảm ơn anh/chị!"
                            ),
                        )
                        customer_msg_note = " Đã gửi thông báo xác nhận tới khách hàng."
                _send_direct_messenger_reply(
                    settings,
                    dispatcher,
                    staff_psid,
                    f"Đã duyệt đơn hàng {order_id} ({order['customer_name']} - {order['phone_number']}).{customer_msg_note}",
                )
            return True

        reason = parts[2].strip() if len(parts) >= 3 else ""
        order, err = order_service.cancel_order(team_id, order_id, cancelled_by=staff_tag, reason=reason)
        if err == "not_found":
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Không tìm thấy đơn hàng {order_id}.")
        elif err == "already_cancelled":
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Đơn hàng {order_id} đã được hủy trước đó.")
        else:
            update_order_status_in_sheet(settings, order_id=order_id, new_status="Đã hủy")
            conv_id = str(order.get("conversation_id") or "")
            customer_msg_note = ""
            if conv_id.startswith("fb:"):
                customer_psid = conv_id[3:]
                if customer_psid:
                    reason_clause = f" Lý do: {reason}." if reason else ""
                    _send_direct_messenger_reply(
                        settings,
                        dispatcher,
                        customer_psid,
                        (
                            f"Dạ đơn hàng {order_id} ({order['product_name']} x {order['quantity']}) của anh/chị "
                            f"đã được nhân viên DT Food cập nhật hủy.{reason_clause} "
                            "Nếu cần hỗ trợ đặt lại hoặc tư vấn thêm, anh/chị nhắn em nhé ạ!"
                        ),
                    )
                    customer_msg_note = " Đã gửi thông báo hủy tới khách hàng."
            _send_direct_messenger_reply(
                settings,
                dispatcher,
                staff_psid,
                f"Đã hủy đơn hàng {order_id}.{customer_msg_note}",
            )
        return True

    if handoff_service is None:
        return False

    if cmd == "/ds":
        pending = handoff_service.list_handoffs(team_id, status="pending_agent", limit=10)
        accepted = handoff_service.list_handoffs(team_id, status="accepted", limit=10)
        lines: list[str] = ["Danh sách phiếu hỗ trợ hiện tại:"]
        if pending:
            lines.append("— Đang chờ tiếp nhận:")
            for h in pending:
                need = str(h.get("customer_need") or "")[:60]
                lines.append(f"• {h['id']} | Khách {h['user_id']}: {need}")
        if accepted:
            lines.append("— Đang được nhân viên xử lý:")
            for h in accepted:
                lines.append(f"• {h['id']} | Khách {h['user_id']} (NV: {h.get('accepted_by')})")
        if not pending and not accepted:
            lines.append("Hiện không có phiếu hỗ trợ nào đang mở.")
        _send_direct_messenger_reply(settings, dispatcher, staff_psid, "\n".join(lines))
        return True

    if len(parts) < 2:
        _send_direct_messenger_reply(
            settings,
            dispatcher,
            staff_psid,
            "Cú pháp: /ds | /nhan <HO-...> | /tl <HO-...> <nội dung> | /dong <HO-...> | /don | /duyet <MãĐơn> | /huy_don <MãĐơn> [lý do]",
        )
        return True

    ho_id = parts[1].strip().upper()

    if cmd == "/nhan":
        ho, err = handoff_service.accept_handoff(team_id, ho_id, staff_id=staff_tag)
        if err == "not_found":
            reply_msg = f"Không tìm thấy phiếu {ho_id}."
        elif err == "conflict":
            reply_msg = f"Phiếu {ho_id} đã được tiếp nhận hoặc đã đóng trước đó."
        else:
            update_support_status_in_sheet(settings, handoff_id=ho_id, new_status="Đang xử lý")
            reply_msg = (
                f"Đã tiếp nhận phiếu {ho_id} (Khách {ho['user_id']}). AI đã tạm dừng cho hội thoại này.\n"
                f"Dùng `/tl {ho_id} <nội dung>` để trả lời khách, hoặc `/dong {ho_id}` để bật lại AI."
            )
        _send_direct_messenger_reply(settings, dispatcher, staff_psid, reply_msg)
        return True

    if cmd == "/dong":
        _, err = handoff_service.close_handoff(
            team_id,
            ho_id,
            closed_by=staff_tag,
            reason="Nhân viên đóng phiếu qua Messenger",
            actor_role="staff",
        )
        if err == "not_found":
            reply_msg = f"Không tìm thấy phiếu {ho_id}."
        elif err == "already_closed":
            reply_msg = f"Phiếu {ho_id} đã được đóng trước đó."
        else:
            update_support_status_in_sheet(settings, handoff_id=ho_id, new_status="Đã xử lý")
            reply_msg = f"Đã đóng phiếu {ho_id}. Chatbot AI đã được bật lại cho khách hàng."
        _send_direct_messenger_reply(settings, dispatcher, staff_psid, reply_msg)
        return True

    if cmd == "/tl":
        if len(parts) < 3 or not parts[2].strip():
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Vui lòng nhập nội dung: /tl {ho_id} <nội dung>")
            return True
        reply_content = parts[2].strip()
        ho = handoff_service.get_handoff(team_id, ho_id)
        if ho is None:
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Không tìm thấy phiếu {ho_id}.")
            return True
        if ho.get("status") == "pending_agent":
            handoff_service.accept_handoff(team_id, ho_id, staff_id=staff_tag)
            update_support_status_in_sheet(settings, handoff_id=ho_id, new_status="Đang xử lý")
        try:
            handoff_service.record_staff_message(team_id, ho_id, staff_id=staff_tag, content=reply_content)
        except RuntimeError:
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Phiếu {ho_id} đã đóng, không thể gửi tin.")
            return True

        conv_id = str(ho.get("conversation_id") or "")
        customer_psid = conv_id[3:] if conv_id.startswith("fb:") else str(ho.get("user_id") or "")
        if conv_id.startswith("fb:") and customer_psid:
            _send_direct_messenger_reply(settings, dispatcher, customer_psid, reply_content)
            _send_direct_messenger_reply(settings, dispatcher, staff_psid, f"Đã gửi tin nhắn tới khách ({ho_id}).")
        else:
            _send_direct_messenger_reply(
                settings,
                dispatcher,
                staff_psid,
                f"Đã lưu tin nhắn nhân viên cho phiếu {ho_id} (kênh API, không phải Messenger).",
            )
        return True

    return False


def create_messenger_router(
    settings: Settings,
    chat_service: ChatService,
    *,
    queue_store_getter: Any = None,
    queue_worker_getter: Any = None,
) -> APIRouter:
    """Create Facebook Messenger webhook router with HMAC verification, persistent queue, and staff handoff controls."""
    router = APIRouter(tags=["Messenger Webhook"])
    app_secret = settings.messenger_app_secret.strip()
    if not app_secret:
        logger.warning(
            "MESSENGER_APP_SECRET is not set; Messenger webhook POST signatures will not be verified"
        )

    @router.get(
        "/webhook",
        summary="Xác minh webhook Messenger",
        description="Endpoint xác thực token (`hub.verify_token`) với Meta khi đăng ký webhook cho Facebook Page.",
    )
    @router.get(
        "/webhook/messenger",
        summary="Xác minh webhook Messenger (đường dẫn phụ)",
        description="Bí danh của `GET /webhook` dùng để xác thực token với Meta khi cấu hình webhook Facebook Messenger.",
    )
    async def verify_webhook(request: Request) -> Response:
        params = request.query_params
        provided_token = (params.get("hub.verify_token") or "").encode("utf-8")
        expected_token = settings.verify_token.encode("utf-8")
        if (
            settings.verify_token
            and params.get("hub.mode") == "subscribe"
            and hmac.compare_digest(provided_token, expected_token)
        ):
            return Response(content=params.get("hub.challenge", ""), media_type="text/plain")
        raise HTTPException(status_code=403, detail="Verification token mismatch")

    @router.post(
        "/webhook",
        summary="Nhận sự kiện tin nhắn Messenger",
        description="Tiếp nhận webhook POST từ Facebook Messenger, kiểm tra chữ ký `X-Hub-Signature-256`, xử lý lệnh nhân viên và đưa tin nhắn vào hàng đợi SQLite.",
    )
    @router.post(
        "/webhook/messenger",
        summary="Nhận sự kiện tin nhắn Messenger (đường dẫn phụ)",
        description="Bí danh của `POST /webhook` để tiếp nhận tin nhắn và sự kiện echo từ Facebook Messenger.",
    )
    async def handle_messages(request: Request) -> Response:
        raw_body = await request.body()
        if not app_secret and settings.app_env.strip().lower() != "test":
            raise HTTPException(
                status_code=503,
                detail="Messenger webhook signature verification is not configured",
            )
        if app_secret:
            sig_header = request.headers.get("X-Hub-Signature-256", "").strip()
            expected_sig = "sha256=" + hmac.new(
                app_secret.encode("utf-8"),
                raw_body,
                hashlib.sha256,
            ).hexdigest()
            if not sig_header or not hmac.compare_digest(sig_header, expected_sig):
                raise HTTPException(status_code=403, detail="Invalid webhook signature")

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

        if body.get("object") != "page":
            raise HTTPException(status_code=404, detail="Not a page event")

        queue_store: MessengerQueueStore | None = (
            queue_store_getter() if callable(queue_store_getter) else getattr(request.app.state, "messenger_queue_store", None)
        )
        queue_worker: MessengerQueueWorker | None = (
            queue_worker_getter() if callable(queue_worker_getter) else getattr(request.app.state, "messenger_queue_worker", None)
        )
        dispatcher: MessengerDispatcher | None = getattr(queue_worker, "dispatcher", None)
        handoff_service = getattr(request.app.state, "handoff_service", None) or getattr(
            chat_service, "handoff_service", None
        )
        order_service = getattr(request.app.state, "order_service", None) or getattr(
            chat_service, "order_service", None
        )
        db = getattr(request.app.state, "db", None)
        if queue_store is None:
            raise HTTPException(status_code=503, detail="Messenger queue not initialized")

        team_id = settings.default_team_id
        staff_psids = _parse_staff_psids(settings.staff_messenger_psids)
        max_age_seconds = max(0, int(getattr(settings, "messenger_webhook_max_age_seconds", 300)))
        enqueued_any = False

        for entry in body.get("entry", []):
            page_id = entry.get("id")
            for messaging_event in entry.get("messaging", []):
                message = messaging_event.get("message")
                if not message:
                    continue

                raw_ts = messaging_event.get("timestamp")
                try:
                    meta_ts = int(raw_ts) if raw_ts is not None else int(time.time() * 1000)
                except (TypeError, ValueError):
                    meta_ts = int(time.time() * 1000)

                if max_age_seconds > 0 and raw_ts is not None:
                    ts_sec = meta_ts / 1000.0 if abs(meta_ts) > 10**11 else float(meta_ts)
                    if abs(time.time() - ts_sec) > max_age_seconds:
                        logger.warning(
                            "Skipping stale Messenger webhook event (meta_ts=%s, max_age_seconds=%s)",
                            meta_ts,
                            max_age_seconds,
                        )
                        continue

                if message.get("is_echo"):
                    recipient_id = str(messaging_event.get("recipient", {}).get("id") or "").strip()
                    echo_text = str(message.get("text") or "").strip()
                    echo_mid = str(message.get("mid") or "").strip() or (
                        "auto-"
                        + hashlib.sha256(
                            f"echo:{recipient_id}:{meta_ts}:{echo_text}".encode("utf-8")
                        ).hexdigest()[:24]
                    )
                    echo_key: str | None = None
                    if db is not None:
                        echo_key = _claim_webhook_event_once(
                            db,
                            team_id=team_id,
                            kind="echo",
                            conversation_id=f"fb:{recipient_id}",
                            event_mid=echo_mid,
                        )
                        if echo_key is None:
                            logger.info("Skipping replayed Messenger echo mid=%s", echo_mid)
                            continue
                    try:
                        _handle_page_inbox_echo(
                            settings=settings,
                            handoff_service=handoff_service,
                            dispatcher=dispatcher,
                            staff_psids=staff_psids,
                            team_id=team_id,
                            messaging_event=messaging_event,
                            message=message,
                        )
                        if db is not None and echo_key is not None:
                            db.complete_tool_execution(echo_key, status="completed", result_json="ok")
                    except Exception as exc:
                        if db is not None and echo_key is not None:
                            db.complete_tool_execution(echo_key, status="failed", error_text=str(exc))
                        raise
                    continue

                sender_id = messaging_event.get("sender", {}).get("id")
                if not sender_id or (page_id and str(sender_id) == str(page_id)):
                    continue

                message_text = str(message.get("text", "")).strip()
                attachments = message.get("attachments") or []
                has_attachment = bool(attachments)
                if not message_text and not has_attachment:
                    continue

                mid = str(message.get("mid") or "").strip()
                if not mid:
                    # Fallback deterministic mid if Meta event omitted mid
                    mid = "auto-" + hashlib.sha256(
                        f"{sender_id}:{meta_ts}:{message_text}".encode("utf-8")
                    ).hexdigest()[:24]

                # Utility command '/id' to help owner/staff easily get their Messenger PSID
                if message_text.lower() == "/id":
                    _send_direct_messenger_reply(
                        settings,
                        dispatcher,
                        str(sender_id),
                        f"PSID Messenger của bạn trên Fanpage này là: {sender_id}",
                    )
                    continue

                # Staff slash commands (/ds, /nhan, /tl, /dong, /don, /duyet, /huy_don) from configured STAFF_MESSENGER_PSIDS
                if str(sender_id) in staff_psids:
                    cmd_token = message_text.split(maxsplit=1)[0].lower() if message_text.startswith("/") else ""
                    if cmd_token in {"/ds", "/nhan", "/tl", "/dong", "/don", "/duyet", "/huy_don"}:
                        staff_key: str | None = None
                        if db is not None:
                            staff_key = _claim_webhook_event_once(
                                db,
                                team_id=team_id,
                                kind="staff",
                                conversation_id=f"fb:{sender_id}",
                                event_mid=mid,
                            )
                            if staff_key is None:
                                logger.info("Skipping replayed Messenger staff command mid=%s", mid)
                                continue
                        try:
                            handled = _handle_staff_messenger_command(
                                settings=settings,
                                handoff_service=handoff_service,
                                order_service=order_service,
                                dispatcher=dispatcher,
                                team_id=team_id,
                                staff_psid=str(sender_id),
                                text=message_text,
                            )
                            if db is not None and staff_key is not None:
                                db.complete_tool_execution(
                                    staff_key,
                                    status="completed",
                                    result_json="handled" if handled else "ignored",
                                )
                            if handled:
                                continue
                        except Exception as exc:
                            if db is not None and staff_key is not None:
                                db.complete_tool_execution(staff_key, status="failed", error_text=str(exc))
                            raise

                inserted, _ = queue_store.enqueue(
                    team_id=team_id,
                    sender_id=str(sender_id),
                    mid=mid,
                    meta_timestamp=meta_ts,
                    payload={
                        "text": message_text,
                        "has_attachment": has_attachment,
                    },
                )
                if inserted:
                    enqueued_any = True

        if (
            enqueued_any
            and settings.app_env.strip().lower() == "test"
            and settings.messenger_sync_drain_in_test
            and queue_worker is not None
        ):
            queue_worker.process_once(ignore_debounce=True)

        return Response(content="EVENT_RECEIVED", status_code=200)

    return router
