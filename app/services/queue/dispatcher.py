"""Messenger batch dispatcher with per-thread requests.Session, 2000-char split, and UX actions."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import requests

from app.config import Settings

if TYPE_CHECKING:
    from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)

GRAPH_MESSAGES_URL = "https://graph.facebook.com/v21.0/me/messages"
_ORIG_REQUESTS_POST = requests.post
_NON_TEXT_ATTACHMENT_REPLY = (
    "Dạ em đã nhận được tệp/hình ảnh anh/chị gửi ạ. "
    "Hiện em hỗ trợ tốt nhất qua tin nhắn chữ, anh/chị có thể nhắn giúp em tên sản phẩm hoặc nội dung cần tư vấn được không ạ?"
)


def split_messenger_text(text: str, max_length: int = 2000) -> list[str]:
    """Split long replies into chunks <= ``max_length`` preserving paragraph/word boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_length:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
        if split_at <= max_length // 3:
            split_at = max_length
        part = remaining[:split_at].strip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class MessengerDispatcher:
    """Dispatches claimed Messenger batches through ChatService and Graph API."""

    def __init__(self, settings: Settings, chat_service: ChatService) -> None:
        self.settings = settings
        self.chat_service = chat_service
        self._thread_local = threading.local()
        self._sent_mids_lock = threading.Lock()
        self._bot_sent_mids: OrderedDict[str, None] = OrderedDict()

    def record_bot_sent_mid(self, mid: str | None) -> None:
        clean = str(mid or "").strip()
        if not clean:
            return
        with self._sent_mids_lock:
            self._bot_sent_mids[clean] = None
            self._bot_sent_mids.move_to_end(clean)
            while len(self._bot_sent_mids) > 500:
                self._bot_sent_mids.popitem(last=False)

    def was_sent_by_bot(self, mid: str | None) -> bool:
        clean = str(mid or "").strip()
        if not clean:
            return False
        with self._sent_mids_lock:
            return clean in self._bot_sent_mids

    def _get_session(self) -> requests.Session:
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def _post_graph(self, payload: dict[str, Any]) -> None:
        if not self.settings.page_access_token:
            logger.warning("Missing PAGE_ACCESS_TOKEN; skipping Messenger Graph API call")
            return

        # Honor monkeypatched app.services.integrations.messenger.requests.post in tests
        from app.services.integrations import messenger as messenger_mod

        post_fn = (
            messenger_mod.requests.post
            if messenger_mod.requests.post is not _ORIG_REQUESTS_POST
            else self._get_session().post
        )

        response = post_fn(
            GRAPH_MESSAGES_URL,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.page_access_token}",
            },
            timeout=15,
        )
        if response.status_code != 200:
            logger.error(
                "Failed Messenger Graph API call (status=%s): %s",
                response.status_code,
                response.text,
            )
            return
        try:
            resp_data = response.json()
            if isinstance(resp_data, dict) and resp_data.get("message_id"):
                self.record_bot_sent_mid(str(resp_data["message_id"]))
        except Exception:
            pass

    def send_sender_action(self, recipient_id: str, action: str) -> None:
        if self.settings.messenger_sync_drain_in_test:
            return
        try:
            self._post_graph(
                {
                    "recipient": {"id": recipient_id},
                    "sender_action": action,
                }
            )
        except Exception:
            logger.debug("Sender action %s failed for %s", action, recipient_id, exc_info=True)

    def send_text(self, recipient_id: str, text: str) -> None:
        for chunk in split_messenger_text(text, max_length=2000):
            self._post_graph(
                {
                    "messaging_type": "RESPONSE",
                    "recipient": {"id": recipient_id},
                    "message": {"text": chunk},
                }
            )

    def dispatch_batch(self, batch: list[dict[str, Any]]) -> None:
        """Process a claimed FIFO batch for a single (team_id, sender_id)."""
        if not batch:
            return

        team_id = str(batch[0]["team_id"])
        sender_id = str(batch[0]["sender_id"])
        conv_id = f"fb:{sender_id}"

        texts: list[str] = []
        has_attachment = False
        for item in batch:
            payload = json.loads(item["payload_json"])
            t = str(payload.get("text", "")).strip()
            if t:
                texts.append(t)
            if payload.get("has_attachment"):
                has_attachment = True

        self.send_sender_action(sender_id, "mark_seen")

        # Hard takeover fence BEFORE attachment auto-reply, typing indicator, or first-time greeting.
        ho_service = getattr(self.chat_service, "handoff_service", None)
        if ho_service is not None:
            try:
                active_ho = ho_service.get_active_handoff(team_id, sender_id, conv_id)
                if active_ho is not None and active_ho.get("status") == "accepted":
                    logger.info(
                        "Silenced Messenger batch due to active human takeover team=%s conv=%s ho=%s",
                        team_id,
                        conv_id,
                        active_ho.get("id"),
                    )
                    return
            except Exception:
                logger.warning("Takeover check failed in dispatcher", exc_info=True)

        if not texts and has_attachment:
            # 0-token polite reply for non-text attachments (image/sticker/voice/file)
            self.send_text(sender_id, _NON_TEXT_ATTACHMENT_REPLY)
            return

        combined_text = "\n".join(texts).strip()
        if not combined_text:
            return

        self.send_sender_action(sender_id, "typing_on")
        batch_event_ids = [str(item.get("mid", "")) for item in batch if item.get("mid")]
        batch_event_id = "|".join(batch_event_ids) or None

        with self.chat_service.get_conversation_lock(team_id, sender_id, conv_id):
            if self.chat_service.is_new_conversation(team_id, sender_id, conv_id):
                if self.chat_service.is_pure_greeting(combined_text):
                    greeting_text = self.settings.first_time_greeting_text
                    self.send_text(sender_id, greeting_text)
                    self.chat_service.record_direct_reply(
                        team_id=team_id,
                        user_id=sender_id,
                        conversation_id=conv_id,
                        question=combined_text,
                        answer=greeting_text,
                    )
                    return

                self.send_text(sender_id, self.settings.first_time_greeting_with_question_text)
                reply = self.chat_service.chat(
                    team_id=team_id,
                    user_id=sender_id,
                    conversation_id=conv_id,
                    question=combined_text,
                    greeting_already_sent=True,
                    event_id=batch_event_id,
                    event_ids=batch_event_ids or None,
                )
                if not reply.handoff_taken_over and reply.answer.strip():
                    self.send_text(sender_id, reply.answer)
                return

            reply = self.chat_service.chat(
                team_id=team_id,
                user_id=sender_id,
                conversation_id=conv_id,
                question=combined_text,
                event_id=batch_event_id,
                event_ids=batch_event_ids or None,
            )
            if not reply.handoff_taken_over and reply.answer.strip():
                self.send_text(sender_id, reply.answer)
