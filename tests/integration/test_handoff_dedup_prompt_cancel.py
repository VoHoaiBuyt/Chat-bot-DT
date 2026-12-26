"""Regression tests for BUG-06 (pending handoff dedup), BUG-07 (pending prompt), and TC14 (cancel/keep)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.main import create_app
from app.services.orders.order_draft import OrderDraftService
from tests.conftest import FakeToolCallingChatModel


def test_pending_handoff_dedup_prompt_injection_and_cancel_vs_keep(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    captured_prompts: list[str] = []

    class _PromptCaptureLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            captured_prompts.append(str(messages[0].content))
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Dạ yêu cầu đang chờ nhân viên, em vẫn tư vấn được ạ."))]
            )

    app = create_app(
        settings=make_settings(llm_use_tool_calling=False),
        embeddings=fake_embeddings,
        llm=_PromptCaptureLLM(),
    )
    with TestClient(app) as client:
        auth_headers = {"Authorization": "Bearer key-dtfood"}
        u, c = "u_dedup", "api:u_dedup"

        # TC12: 3 consecutive human requests -> EXACTLY 1 pending_agent handoff reused
        r1 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Kết nối tôi với nhân viên đi."})
        r2 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Cho tôi nói chuyện với người thật."})
        r3 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Tôi cần nhân viên hỗ trợ."})
        assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
        ho_id = r1.json()["handoff_id"]
        assert ho_id is not None and ho_id.startswith("HO-")
        assert r2.json()["handoff_id"] == ho_id
        assert r3.json()["handoff_id"] == ho_id
        assert len(app.state.handoff_service.get_customer_handoffs("dtfood", u, conversation_id=c)) == 1

        # BUG-07 / TC13: Pending state injected into prompt with actual HO-... ID
        r_wait = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Tôi đang chờ đúng không?"})
        assert r_wait.status_code == 200
        assert any("# TRẠNG THÁI CHỜ NHÂN VIÊN" in p and ho_id in p and "pending_agent" in p for p in captured_prompts)

        # TC14: Ambiguous cancel asks clarification without closing ticket
        r_amb = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Thôi không cần nữa."})
        assert r_amb.status_code == 200
        assert r_amb.json()["handoff_id"] == ho_id
        assert "HO-" not in r_amb.json()["answer"]
        assert app.state.handoff_service.get_handoff("dtfood", ho_id)["status"] == "pending_agent"

        # Keep waiting keeps ticket open
        r_keep = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Tôi vẫn muốn chờ nhân viên."})
        assert r_keep.status_code == 200
        assert app.state.handoff_service.get_handoff("dtfood", ho_id)["status"] == "pending_agent"

        # Explicit cancel closes handoff WITHOUT deleting existing OrderDraft
        OrderDraftService(app.state.db).merge_slots(
            "dtfood", u, c, {"product_id": "P1", "product_name": "DTNest - Yến tươi thố 800g", "quantity": 2, "unit_price": 1_200_000}
        )
        r_cancel = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Thôi không cần nhân viên nữa."})
        assert r_cancel.status_code == 200
        assert r_cancel.json()["handoff_status"] == "closed"
        assert app.state.handoff_service.get_handoff("dtfood", ho_id)["status"] == "closed"
        assert app.state.order_draft_service.get_draft("dtfood", u, c)["payload"]["quantity"] == 2
