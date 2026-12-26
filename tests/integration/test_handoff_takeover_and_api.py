"""Regression tests for BUG-01 Human Handoff takeover fencing and /v1/handoffs management APIs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.main import create_app
from app.services.orders.order_draft import OrderDraftService
from tests.conftest import FakeToolCallingChatModel


def test_handoff_takeover_pauses_ai_and_fences_mid_flight(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    class _CountingLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Dạ em là AI trả lời."))]
            )

    llm = _CountingLLM()
    app = create_app(
        settings=make_settings(llm_use_tool_calling=False, app_api_keys="dtfood:key-dt,other:key-other"),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as client:
        dt_headers = {"X-API-Key": "key-dt"}
        u, c = "u_ho1", "api:u_ho1"
        # Save an open OrderDraft to verify takeover never drops it
        OrderDraftService(app.state.db).merge_slots(
            "dtfood", u, c, {"product_id": "P1", "product_name": "DTNest - Yến tươi thố 800g", "quantity": 2, "unit_price": 1_200_000}
        )

        # 1. Request human staff -> pending_agent
        r1 = client.post("/v1/chat", headers=dt_headers, json={"user_id": u, "conversation_id": c, "question": "Tôi muốn gặp nhân viên tư vấn."})
        assert r1.status_code == 200
        ho_id = r1.json()["handoff_id"]
        assert ho_id and ho_id.startswith("HO-")

        # 2. While pending_agent, AI still answers & keeps draft intact
        calls_before = len(llm.calls)
        r_pending = client.post("/v1/chat", headers=dt_headers, json={"user_id": u, "conversation_id": c, "question": "Yến tươi giá bao nhiêu?"})
        assert r_pending.status_code == 200
        assert r_pending.json()["handoff_taken_over"] is False
        assert r_pending.json()["answer"] != ""
        assert len(llm.calls) == calls_before + 1
        assert app.state.order_draft_service.get_draft("dtfood", u, c)["payload"]["quantity"] == 2

        # 3. Staff accepts takeover atomically; second staff cannot accept the same ticket
        accepted, err1 = app.state.handoff_service.accept_handoff("dtfood", ho_id, staff_id="staff_a")
        assert err1 is None and accepted["status"] == "accepted" and accepted["accepted_by"] == "staff_a"
        _, err2 = app.state.handoff_service.accept_handoff("dtfood", ho_id, staff_id="staff_b")
        assert err2 == "conflict"

        # 4. While accepted, AI MUST NOT call LLM or return an AI answer; user message IS persisted
        calls_accepted = len(llm.calls)
        r_acc1 = client.post("/v1/chat", headers=dt_headers, json={"user_id": u, "conversation_id": c, "question": "Alo anh nhân viên ơi"})
        r_acc2 = client.post("/v1/chat", headers=dt_headers, json={"user_id": u, "conversation_id": c, "question": "Em muốn lấy 2 thố"})
        assert r_acc1.status_code == 200 and r_acc2.status_code == 200
        assert r_acc1.json()["handoff_taken_over"] is True
        assert r_acc1.json()["answer"] == ""
        assert r_acc2.json()["handoff_taken_over"] is True
        assert r_acc2.json()["answer"] == ""
        assert len(llm.calls) == calls_accepted
        msgs = app.state.db.get_recent_messages("dtfood", u, c, limit=20)
        assert any(m["role"] == "user" and m["content"] == "Alo anh nhân viên ơi" for m in msgs)
        assert any(m["role"] == "user" and m["content"] == "Em muốn lấy 2 thố" for m in msgs)
        assert app.state.order_draft_service.get_draft("dtfood", u, c)["payload"]["quantity"] == 2

        # 5. Mid-flight takeover during LLM generation suppresses AI reply (fencing re-check)
        class _MidFlightAcceptLLM(FakeToolCallingChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                app.state.handoff_service.accept_handoff("dtfood", ho_id2, staff_id="staff_race")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="AI reply should be suppressed"))])

        u2, c2 = "u_ho2", "api:u_ho2"
        r2_req = client.post("/v1/chat", headers=dt_headers, json={"user_id": u2, "conversation_id": c2, "question": "Cho tôi gặp nhân viên"})
        ho_id2 = r2_req.json()["handoff_id"]
        app.state.chat_service.llm = _MidFlightAcceptLLM()
        app.state.chat_service._cached_router = None
        r2_race = client.post("/v1/chat", headers=dt_headers, json={"user_id": u2, "conversation_id": c2, "question": "Hỏi nhanh khi vừa bấm nhận"})
        assert r2_race.status_code == 200
        assert r2_race.json()["handoff_taken_over"] is True
        assert r2_race.json()["answer"] == ""
        msgs2 = app.state.db.get_recent_messages("dtfood", u2, c2, limit=20)
        assert not any("suppressed" in m["content"] for m in msgs2)

        # 6. After closing handoff, normal AI responses resume
        closed, c_err = app.state.handoff_service.close_handoff("dtfood", ho_id, closed_by="staff_a", reason="Đã xong")
        assert c_err is None and closed["status"] == "closed"
        app.state.chat_service.llm = llm
        app.state.chat_service._cached_router = None
        r_after = client.post("/v1/chat", headers=dt_headers, json={"user_id": u, "conversation_id": c, "question": "Cảm ơn shop nhé"})
        assert r_after.status_code == 200
        assert r_after.json()["handoff_taken_over"] is False
        assert r_after.json()["answer"] != ""


def test_concurrent_staff_accept_only_one_wins(make_settings: Any, fake_embeddings: Any) -> None:
    app = create_app(settings=make_settings(llm_use_tool_calling=False), embeddings=fake_embeddings, llm=FakeToolCallingChatModel())
    with TestClient(app):
        ho = app.state.handoff_service.create_handoff(
            team_id="dtfood",
            user_id="u_conc",
            conversation_id="fb:u_conc",
            customer_need="Cần hỗ trợ",
            reason="human_request",
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(app.state.handoff_service.accept_handoff, "dtfood", ho["id"], staff_id="s1")
            f2 = pool.submit(app.state.handoff_service.accept_handoff, "dtfood", ho["id"], staff_id="s2")
            r1 = f1.result()
            r2 = f2.result()
        errors = [r1[1], r2[1]]
        assert errors.count(None) == 1
        assert errors.count("conflict") == 1


def test_handoff_management_rest_api_auth_isolation_and_staff_messages(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    app = create_app(
        settings=make_settings(
            llm_use_tool_calling=False,
            app_api_keys="dtfood:key-dt,other:key-other",
        ),
        embeddings=fake_embeddings,
        llm=FakeToolCallingChatModel(),
    )
    dt_headers = {"X-API-Key": "key-dt"}
    other_headers = {"X-API-Key": "key-other"}
    with TestClient(app) as client:
        # Unauthenticated requests rejected
        assert client.get("/v1/handoffs").status_code == 401

        r = client.post("/v1/chat", headers=dt_headers, json={"user_id": "u_api", "conversation_id": "api:u_api", "question": "Tôi muốn gặp nhân viên"})
        assert r.status_code == 200
        ho_id = r.json()["handoff_id"]

        # List & cross-team isolation
        lst_dt = client.get("/v1/handoffs?status=pending_agent", headers=dt_headers)
        assert lst_dt.status_code == 200
        assert any(h["id"] == ho_id for h in lst_dt.json()["handoffs"])
        assert client.get(f"/v1/handoffs/{ho_id}", headers=other_headers).status_code == 404
        assert client.post(f"/v1/handoffs/{ho_id}/accept", json={"staff_id": "x"}, headers=other_headers).status_code == 404

        # Cannot send staff message before accepting
        assert client.post(
            f"/v1/handoffs/{ho_id}/messages",
            json={"staff_id": "nv1", "content": "Chào anh"},
            headers=dt_headers,
        ).status_code == 409

        # Accept -> duplicate accept returns 409
        acc = client.post(f"/v1/handoffs/{ho_id}/accept", json={"staff_id": "nv1"}, headers=dt_headers)
        assert acc.status_code == 200 and acc.json()["status"] == "accepted"
        assert client.post(f"/v1/handoffs/{ho_id}/accept", json={"staff_id": "nv2"}, headers=dt_headers).status_code == 409

        # Staff reply persisted with role='staff'
        msg_resp = client.post(
            f"/v1/handoffs/{ho_id}/messages",
            json={"staff_id": "nv1", "content": "Dạ em là nhân viên DT Food hỗ trợ anh ạ!"},
            headers=dt_headers,
        )
        assert msg_resp.status_code == 201
        assert msg_resp.json()["message"]["role"] == "staff"

        detail = client.get(f"/v1/handoffs/{ho_id}", headers=dt_headers)
        assert detail.status_code == 200
        assert any(m["role"] == "staff" for m in detail.json()["messages"])
        assert any(e["event_type"] == "staff_message" for e in detail.json()["events"])

        # Close -> second close returns 409
        cl = client.post(
            f"/v1/handoffs/{ho_id}/close",
            json={"closed_by": "nv1", "reason": "Đã xử lý xong"},
            headers=dt_headers,
        )
        assert cl.status_code == 200 and cl.json()["status"] == "closed"
        assert client.post(
            f"/v1/handoffs/{ho_id}/close",
            json={"closed_by": "nv1", "reason": "Đóng lại"},
            headers=dt_headers,
        ).status_code == 409
