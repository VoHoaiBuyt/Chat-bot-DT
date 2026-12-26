"""Integration tests for Method 1 (Google Sheet) + Method 2 (Messenger staff alert, Auto-Takeover echo, slash commands)."""
from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from conftest import FakeToolCallingChatModel


class _FakeGraphResp:
    def __init__(self, message_id: str = "mid.bot.1") -> None:
        self.status_code = 200
        self.text = "ok"
        self._message_id = message_id

    def json(self) -> dict[str, Any]:
        return {"message_id": self._message_id}


def test_messenger_staff_alert_commands_and_page_inbox_auto_takeover(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    sent_payloads: list[dict[str, Any]] = []
    sheet_calls: list[dict[str, Any]] = []
    mid_counter = [0]

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        mid_counter[0] += 1
        sent_payloads.append(json or {})
        return _FakeGraphResp(message_id=f"mid.bot.{mid_counter[0]}")

    def _fake_sheet_append(settings, **kwargs):
        sheet_calls.append(kwargs)
        return True, ""

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.escalation_service.append_support_request_to_sheet", _fake_sheet_append)

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        messenger_app_secret="",
        messenger_app_id="bot_app_999",
        staff_messenger_psids="staff_psid_1",
        enable_google_sheet=True,
        messenger_sync_drain_in_test=True,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=FakeToolCallingChatModel())

    with TestClient(app) as client:
        # 1. /id utility returns caller's PSID directly without hitting LLM
        r_id = client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 1000, "message": {"mid": "m_id", "text": "/id"}}
                        ],
                    }
                ],
            },
        )
        assert r_id.status_code == 200
        assert any(
            p.get("recipient", {}).get("id") == "staff_psid_1" and "staff_psid_1" in p.get("message", {}).get("text", "")
            for p in sent_payloads
        )
        sent_payloads.clear()

        # 2. Customer requests human -> Method 1 (Google Sheet) + Method 2 (Messenger staff alert) BOTH fire,
        # while customer reply hides internal HO-... ID.
        r_cust = client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {
                                "sender": {"id": "cust_psid_77"},
                                "timestamp": 2000,
                                "message": {"mid": "m_cust_1", "text": "Cho tôi gặp nhân viên hỗ trợ"},
                            }
                        ],
                    }
                ],
            },
        )
        assert r_cust.status_code == 200
        assert len(sheet_calls) == 1
        assert "HO-" in sheet_calls[0]["content_and_summary"]

        staff_alerts = [
            p for p in sent_payloads
            if p.get("recipient", {}).get("id") == "staff_psid_1"
            and "[CẦN HỖ TRỢ]" in p.get("message", {}).get("text", "")
        ]
        assert len(staff_alerts) == 1
        cust_replies = [
            p for p in sent_payloads
            if p.get("recipient", {}).get("id") == "cust_psid_77"
            and "message" in p
        ]
        assert cust_replies and all("HO-" not in p["message"]["text"] for p in cust_replies)

        pending = app.state.handoff_service.list_handoffs("dtfood", status="pending_agent")
        assert len(pending) == 1
        ho_id = pending[0]["id"]
        sent_payloads.clear()

        # 3. Staff uses /ds, /tl (auto-accepts & sends to customer), and /dong from personal Messenger
        for idx, cmd_text in enumerate([
            "/ds",
            f"/tl {ho_id} Chào anh, em là Hải chủ shop trực tiếp hỗ trợ mình ạ.",
        ], start=1):
            res = client.post(
                "/webhook/messenger",
                json={
                    "object": "page",
                    "entry": [
                        {
                            "id": "page_1",
                            "messaging": [
                                {"sender": {"id": "staff_psid_1"}, "timestamp": 3000 + idx, "message": {"mid": f"m_st_{idx}", "text": cmd_text}}
                            ],
                        }
                    ],
                },
            )
            assert res.status_code == 200

        # /ds listed HO-... and /tl forwarded message to cust_psid_77 and switched handoff to accepted
        assert any(p.get("recipient", {}).get("id") == "staff_psid_1" and ho_id in p.get("message", {}).get("text", "") for p in sent_payloads)
        assert any(p.get("recipient", {}).get("id") == "cust_psid_77" and "Chào anh, em là Hải" in p.get("message", {}).get("text", "") for p in sent_payloads)
        ho_now = app.state.handoff_service.get_handoff("dtfood", ho_id)
        assert ho_now is not None and ho_now["status"] == "accepted"

        # Customer messages while accepted -> AI stays silent
        sent_payloads.clear()
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "cust_psid_77"}, "timestamp": 4000, "message": {"mid": "m_cust_2", "text": "Giá yến bao nhiêu?"}}
                        ],
                    }
                ],
            },
        )
        assert not [p for p in sent_payloads if p.get("recipient", {}).get("id") == "cust_psid_77" and "message" in p]

        # 4. Staff closes via /dong -> AI re-enabled
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 4100, "message": {"mid": "m_st_close", "text": f"/dong {ho_id}"}}
                        ],
                    }
                ],
            },
        )
        assert app.state.handoff_service.get_handoff("dtfood", ho_id)["status"] == "closed"

        # 5. Page Inbox human echo (is_echo=True, non-bot app_id) triggers Auto-Takeover, and '/bot' echo closes it
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {
                                "sender": {"id": "page_1"},
                                "recipient": {"id": "cust_psid_88"},
                                "timestamp": 5000,
                                "message": {"mid": "m_human_echo_1", "is_echo": True, "text": "Chào bạn, shop hỗ trợ trực tiếp nhé"},
                            }
                        ],
                    }
                ],
            },
        )
        ho_88 = app.state.handoff_service.get_active_handoff("dtfood", "cust_psid_88", "fb:cust_psid_88")
        assert ho_88 is not None and ho_88["status"] == "accepted"

        # Bot's own echo (matching messenger_app_id) MUST NOT create handoff for cust_psid_99
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {
                                "sender": {"id": "page_1"},
                                "recipient": {"id": "cust_psid_99"},
                                "timestamp": 5100,
                                "message": {"mid": "m_bot_echo_1", "is_echo": True, "app_id": "bot_app_999", "text": "Bot reply"},
                            }
                        ],
                    }
                ],
            },
        )
        assert app.state.handoff_service.get_active_handoff("dtfood", "cust_psid_99", "fb:cust_psid_99") is None

        # Human staff types '/bot' in Page Inbox -> closes accepted handoff and re-enables AI
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {
                                "sender": {"id": "page_1"},
                                "recipient": {"id": "cust_psid_88"},
                                "timestamp": 5200,
                                "message": {"mid": "m_human_echo_2", "is_echo": True, "text": "/bot"},
                            }
                        ],
                    }
                ],
            },
        )
        assert app.state.handoff_service.get_active_handoff("dtfood", "cust_psid_88", "fb:cust_psid_88") is None


def test_escalation_messenger_cooldown_even_when_google_sheet_fails(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    """When Google Sheet previously failed (sheet_synced=0), retry Sheet is allowed,
    but staff Messenger alerts MUST still be deduplicated within cooldown window."""
    from app.services.escalation_service import EscalationService, REASON_HUMAN_REQUEST

    messenger_calls: list[dict[str, Any]] = []
    sheet_calls: list[dict[str, Any]] = []

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        messenger_calls.append(json or {})
        return _FakeGraphResp(message_id=f"mid.esc.{len(messenger_calls)}")

    def _fake_sheet(settings, **kwargs):
        sheet_calls.append(kwargs)
        # First call fails, second call succeeds
        if len(sheet_calls) == 1:
            return False, "sheet_timeout"
        return True, ""

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.escalation_service.append_support_request_to_sheet", _fake_sheet)

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        staff_messenger_psids="staff_psid_1",
        enable_google_sheet=True,
        escalation_cooldown_minutes=30,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=FakeToolCallingChatModel())
    with TestClient(app):
        svc = EscalationService(app.state.db, settings)
        r1 = svc.record_escalation(
            team_id="dtfood",
            user_id="u_spam_sheet",
            conversation_id="fb:u_spam_sheet",
            reason=REASON_HUMAN_REQUEST,
            customer_message="Cho gặp nhân viên lần 1",
            recent_rows=[],
            handoff_id="HO-TEST-001",
        )
        assert r1["sheet_synced"] is False
        assert r1["messenger_notified"] == 1

        r2 = svc.record_escalation(
            team_id="dtfood",
            user_id="u_spam_sheet",
            conversation_id="fb:u_spam_sheet",
            reason=REASON_HUMAN_REQUEST,
            customer_message="Cho gặp nhân viên lần 2",
            recent_rows=[],
            handoff_id="HO-TEST-001",
        )
        # Sheet retry succeeded, but Messenger alert was NOT sent a second time
        assert r2["sheet_synced"] is True
        assert r2["messenger_notified"] == 0
        assert len(sheet_calls) == 2
        assert len(messenger_calls) == 1


def test_handoff_anti_spam_throttling_and_hourly_rate_limit(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    """Test duplicate cooldown throttling (silence on fb: after 1 reminder),
    no event bloat, hourly ticket creation cap, and concise complaint duplicate reply."""
    sent_payloads: list[dict[str, Any]] = []
    sheet_calls: list[dict[str, Any]] = []

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_payloads.append(json or {})
        return _FakeGraphResp(message_id=f"mid.spam.{len(sent_payloads)}")

    def _fake_sheet(settings, **kwargs):
        sheet_calls.append(kwargs)
        return True, ""

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.escalation_service.append_support_request_to_sheet", _fake_sheet)

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        staff_messenger_psids="staff_psid_1",
        enable_google_sheet=True,
        handoff_max_per_hour=2,
        handoff_duplicate_reply_cooldown_seconds=120,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=FakeToolCallingChatModel())
    with TestClient(app) as client:
        u, c = "u_spam", "fb:u_spam"
        # 4 consecutive human requests: 1st creates ticket + alerts staff,
        # 2nd sends short reminder + logs 1 note_added, 3rd & 4th are silently throttled on fb:
        r1 = app.state.chat_service.chat("dtfood", u, c, "Cho tôi gặp nhân viên")
        r2 = app.state.chat_service.chat("dtfood", u, c, "Cho gặp nhân viên đi")
        r3 = app.state.chat_service.chat("dtfood", u, c, "Alo gặp nhân viên")
        r4 = app.state.chat_service.chat("dtfood", u, c, "Gặp nhân viên nhanh")

        ho_id = r1.handoff_id
        assert ho_id and r2.handoff_id == ho_id
        assert r3.handoff_id == ho_id and r4.handoff_id == ho_id
        assert r1.answer
        assert "vẫn đang được chuyển" in r2.answer
        assert r3.answer == ""
        assert r4.answer == ""

        # Exactly 1 Google Sheet call, 1 Messenger staff alert, and at most 1 note_added event
        assert len(sheet_calls) == 1
        assert len(sent_payloads) == 1
        events = app.state.handoff_service.list_events("dtfood", ho_id)
        note_events = [e for e in events if e["event_type"] == "note_added"]
        assert len(note_events) == 1

        # Create -> Cancel -> Create loop capped at handoff_max_per_hour=2
        app.state.handoff_service.close_handoff("dtfood", ho_id, closed_by="user", reason="cancel", actor_role="user")
        r_second_ticket = app.state.chat_service.chat("dtfood", u, c, "Cho gặp nhân viên lại")
        ho_id_2 = r_second_ticket.handoff_id
        assert ho_id_2 and ho_id_2 != ho_id

        app.state.handoff_service.close_handoff("dtfood", ho_id_2, closed_by="user", reason="cancel", actor_role="user")
        r_third_blocked = app.state.chat_service.chat("dtfood", u, c, "Cho gặp nhân viên nữa")
        assert "gửi nhiều yêu cầu hỗ trợ" in r_third_blocked.answer
        assert len(app.state.handoff_service.get_customer_handoffs("dtfood", u, conversation_id=c)) == 2
        assert len(sent_payloads) == 1  # No extra staff Messenger alert for rate-limited request

        # Complaint HANDOFF duplicate reply stays concise and does not re-call record_escalation
        auth_headers = {"Authorization": "Bearer key-dtfood"}
        u2, c2 = "u_cmp", "api:u_cmp"
        rc1 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u2, "conversation_id": c2, "question": "Đơn hàng của mình bị vỡ 2 hũ quên quay clip"})
        rc2 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u2, "conversation_id": c2, "question": "Đơn hàng bị vỡ 2 hũ, đổi liền đi"})
        assert rc1.status_code == 200 and rc2.status_code == 200
        assert rc1.json()["handoff_id"] == rc2.json()["handoff_id"]
        assert "vẫn đang được chuyển" in rc2.json()["answer"]
        assert len(sheet_calls) == 2  # 1 for u_spam + 1 for u_cmp (NOT 2 for u_cmp)


def test_order_approval_staff_messenger_notification_and_commands(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    """Order creation stores status='pending_approval' and alerts staff on Messenger;
    /don lists pending orders, /duyet confirms & notifies customer, /huy_don cancels & notifies customer."""
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    sent_payloads: list[dict[str, Any]] = []
    sheet_status_updates: list[tuple[str, str]] = []

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_payloads.append(json or {})
        return _FakeGraphResp(message_id=f"mid.ord.{len(sent_payloads)}")

    def _fake_update_sheet(settings, *, order_id, new_status):
        sheet_status_updates.append((order_id, new_status))
        return True, None

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.integrations.messenger.update_order_status_in_sheet", _fake_update_sheet)

    class _OrderToolLLM(FakeToolCallingChatModel):
        invocations: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.invocations += 1
            if self.invocations == 1:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_ord_1",
                                        "name": "create_order_in_sheet",
                                        "args": {
                                            "customer_name": "Nguyễn Văn An",
                                            "phone_number": "0399181878",
                                            "address": "12 Trần Phú, Nha Trang, Khánh Hòa",
                                            "product_name": "DTNest - Yến chưng đường phèn 70ml",
                                            "quantity": 2,
                                            "total_amount": "90.000đ",
                                            "payment_method": "COD",
                                        },
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content="Dạ em đã ghi nhận đơn hàng chờ nhân viên duyệt ạ."))
                ]
            )

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        messenger_app_secret="",
        staff_messenger_psids="staff_psid_1",
        order_webhook_url="https://example.test/webhook",
        order_sink_provider="webhook",
        enable_google_sheet=False,
        llm_use_tool_calling=True,
        llm_single_pass_info_rag=False,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=_OrderToolLLM())

    with TestClient(app) as client:
        # Prepare an order draft + prior assistant summary message and trigger customer confirmation
        app.state.order_draft_service.merge_slots(
            "dtfood",
            "cust_ord_1",
            "fb:cust_ord_1",
            {
                "customer_name": "Nguyễn Văn An",
                "phone_number": "0399181878",
                "address": "12 Trần Phú, Nha Trang, Khánh Hòa",
                "product_name": "DTNest - Yến chưng đường phèn 70ml",
                "quantity": 2,
                "unit_price": 45_000,
                "payment_method": "COD",
            },
        )
        app.state.db.append_message(
            team_id="dtfood",
            user_id="cust_ord_1",
            conversation_id="fb:cust_ord_1",
            role="assistant",
            content=(
                "Tóm tắt đơn hàng:\n"
                "- Tên: Nguyễn Văn An\n"
                "- Số điện thoại: 0399181878\n"
                "- Địa chỉ: 12 Trần Phú, Nha Trang, Khánh Hòa\n"
                "- Sản phẩm: DTNest - Yến chưng đường phèn 70ml x 2\n"
                "- Tổng tiền: 90.000đ\n"
                "- Thanh toán: COD\n"
                "Anh/chị xác nhận đặt đơn giúp em nhé?"
            ),
        )
        r_confirm = app.state.chat_service.chat("dtfood", "cust_ord_1", "fb:cust_ord_1", "ok chốt đơn")
        assert r_confirm is not None

        pending_orders = app.state.order_service.list_orders_with_outbox("dtfood", status="pending_approval")
        assert len(pending_orders) == 1
        order_id_1 = pending_orders[0]["order_id"]
        assert pending_orders[0]["status"] == "pending_approval"

        order_alerts = [
            p for p in sent_payloads
            if p.get("recipient", {}).get("id") == "staff_psid_1"
            and "[ĐƠN HÀNG MỚI - CHỜ DUYỆT]" in p.get("message", {}).get("text", "")
            and order_id_1 in p.get("message", {}).get("text", "")
        ]
        assert len(order_alerts) == 1
        sent_payloads.clear()

        # Staff sends /don -> lists pending order_id_1
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 6000, "message": {"mid": "m_don", "text": "/don"}}
                        ],
                    }
                ],
            },
        )
        assert any(
            p.get("recipient", {}).get("id") == "staff_psid_1" and order_id_1 in p.get("message", {}).get("text", "")
            for p in sent_payloads
        )
        sent_payloads.clear()

        # Staff sends /duyet <order_id_1> -> status becomes confirmed + notifies customer + updates sheet
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 6100, "message": {"mid": "m_duyet1", "text": f"/duyet {order_id_1}"}}
                        ],
                    }
                ],
            },
        )
        assert app.state.order_service.get_order_with_outbox("dtfood", order_id_1)["status"] == "confirmed"
        assert sheet_status_updates == [(order_id_1, "Đã duyệt")]
        assert any(
            p.get("recipient", {}).get("id") == "cust_ord_1" and "đã được nhân viên DT Food xác nhận duyệt" in p.get("message", {}).get("text", "")
            for p in sent_payloads
        )
        sent_payloads.clear()

        # Duplicate /duyet reports already approved
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 6200, "message": {"mid": "m_duyet2", "text": f"/duyet {order_id_1}"}}
                        ],
                    }
                ],
            },
        )
        assert any(
            p.get("recipient", {}).get("id") == "staff_psid_1" and "đã được duyệt trước đó" in p.get("message", {}).get("text", "")
            for p in sent_payloads
        )
        sent_payloads.clear()

        # Create a 2nd pending order and cancel via /huy_don <id> Hết hàng
        ord2 = app.state.order_service.create_order_atomic(
            team_id="dtfood",
            user_id="cust_ord_2",
            conversation_id="fb:cust_ord_2",
            customer_name="Trần Thị Bình",
            phone_number="0935246810",
            address="99 Lê Lợi, Nha Trang, Khánh Hòa",
            product_name="DTNest - Yến tươi thố 800g",
            quantity=1,
            total_amount="1.200.000đ",
            payment_method="Chuyển khoản",
        )
        assert ord2.success and ord2.order_id
        order_id_2 = ord2.order_id
        client.post(
            "/webhook/messenger",
            json={
                "object": "page",
                "entry": [
                    {
                        "id": "page_1",
                        "messaging": [
                            {"sender": {"id": "staff_psid_1"}, "timestamp": 6300, "message": {"mid": "m_huy", "text": f"/huy_don {order_id_2} Hết hàng"}}
                        ],
                    }
                ],
            },
        )
        assert app.state.order_service.get_order_with_outbox("dtfood", order_id_2)["status"] == "cancelled"
        assert (order_id_2, "Đã hủy") in sheet_status_updates
        assert any(
            p.get("recipient", {}).get("id") == "cust_ord_2"
            and "đã được nhân viên DT Food cập nhật hủy" in p.get("message", {}).get("text", "")
            and "Hết hàng" in p.get("message", {}).get("text", "")
            for p in sent_payloads
        )


def test_multi_address_order_sequential_guide_and_gift_list_handoff(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    """Two addresses in one message get a 0-token sequential order guide without polluting order_drafts;
    a gift list / >=3 addresses opens 1 HO-... handoff and alerts staff on Messenger."""
    from pathlib import Path
    from app.services.chat_service import ChatService

    # Guardrail: core.md must stay under 2000 chars
    assert len(Path("app/prompts/core.md").read_text(encoding="utf-8")) < 2000

    # Pure policy shipping-time question must NOT trigger multi-address fast-path
    assert ChatService._detect_multi_address_order_mode(
        "Giao đi Nha Trang, TP.HCM, Hà Nội mất mấy ngày?"
    ) == "none"
    assert ChatService._detect_multi_address_order_mode(
        "Giao về 12 Trần Phú và giao về 45 Nguyễn Huệ Q1 mất mấy ngày?"
    ) == "none"

    sent_payloads: list[dict[str, Any]] = []
    sheet_calls: list[dict[str, Any]] = []

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_payloads.append(json or {})
        return _FakeGraphResp(message_id=f"mid.ma.{len(sent_payloads)}")

    def _fake_sheet(settings, **kwargs):
        sheet_calls.append(kwargs)
        return True, ""

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.escalation_service.append_support_request_to_sheet", _fake_sheet)

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        staff_messenger_psids="staff_psid_1",
        enable_google_sheet=True,
    )
    llm = FakeToolCallingChatModel()
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # 1. Two addresses in 1 message -> sequential guide (0 LLM call, no handoff, no draft)
        r_seq = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={
                "user_id": "u_ma_seq",
                "conversation_id": "api:u_ma_seq",
                "question": "Chốt giúp mình 2 hộp quà giao về 12 Trần Phú Nha Trang cho mẹ và giao về 45 Nguyễn Huệ Q1 TP.HCM cho sếp",
            },
        )
        assert r_seq.status_code == 200
        j_seq = r_seq.json()
        assert j_seq["escalated"] is False
        assert j_seq["handoff_id"] is None
        assert "Đơn 1" in j_seq["answer"]
        assert len(llm.calls) == 0
        assert app.state.order_draft_service.get_draft("dtfood", "u_ma_seq", "api:u_ma_seq") is None

        # 2. Gift list / 5 addresses -> HANDOFF (1 ticket, 1 staff Messenger alert, hidden HO-... in customer reply)
        r_ho = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={
                "user_id": "u_ma_list",
                "conversation_id": "api:u_ma_list",
                "question": "Mình muốn đặt quà Tết biếu đối tác giao theo danh sách 5 địa chỉ khác nhau",
            },
        )
        assert r_ho.status_code == 200
        j_ho = r_ho.json()
        assert j_ho["escalated"] is True
        assert j_ho["handoff_id"] is not None and j_ho["handoff_id"].startswith("HO-")
        assert j_ho["handoff_status"] == "pending_agent"
        assert "HO-" not in j_ho["answer"]
        assert len(sent_payloads) == 1
        assert len(sheet_calls) == 1
        assert "[CẦN HỖ TRỢ]" in sent_payloads[0]["message"]["text"]


def test_sensitive_bank_transfer_handoff_never_leaks_account_number(
    make_settings,
    fake_embeddings,
    monkeypatch,
) -> None:
    """Asking for bank account/transfer details MUST hand off to staff without leaking STKs or bank names;
    merely stating 'chuyển khoản' during checkout MUST NOT false-positive as a bank-details handoff."""
    from app.services.consultation.decision_engine import ResponseDecisionEngine

    # Checkout payment method declaration is NOT a sensitive bank-details query
    needs_checkout = ResponseDecisionEngine._detect_query_needs(
        "Lan, 0399181878, 12 Trần Phú Nha Trang, chuyển khoản"
    )
    assert needs_checkout["wants_bank_transfer_details"] is False

    # Explicit bank-details query IS detected
    needs_bank = ResponseDecisionEngine._detect_query_needs(
        "Cho mình xin số tài khoản ngân hàng để chuyển khoản"
    )
    assert needs_bank["wants_bank_transfer_details"] is True

    sent_payloads: list[dict[str, Any]] = []
    sheet_calls: list[dict[str, Any]] = []

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_payloads.append(json or {})
        return _FakeGraphResp(message_id=f"mid.bk.{len(sent_payloads)}")

    def _fake_sheet(settings, **kwargs):
        sheet_calls.append(kwargs)
        return True, ""

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", _fake_post)
    monkeypatch.setattr("app.services.escalation_service.append_support_request_to_sheet", _fake_sheet)

    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-tok",
        staff_messenger_psids="staff_psid_1",
        enable_google_sheet=True,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=FakeToolCallingChatModel())
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={
                "user_id": "u_bank_q",
                "conversation_id": "api:u_bank_q",
                "question": "Cho mình xin số tài khoản ngân hàng để chuyển khoản",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["escalated"] is True
        assert body["handoff_id"] is not None and body["handoff_id"].startswith("HO-")
        assert body["handoff_status"] == "pending_agent"
        ans = body["answer"]
        assert "56766666678" not in ans
        assert "114808088888" not in ans
        assert "vietcombank" not in ans.lower()
        assert "vietinbank" not in ans.lower()
        assert "HO-" not in ans
        assert "0833.41.6868" in ans
        assert ans.count("chuyển cho nhân viên") == 1
        assert len(sent_payloads) == 1
        assert len(sheet_calls) == 1
        assert "[CẦN HỖ TRỢ]" in sent_payloads[0]["message"]["text"]
