from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import Field

from app.db import Database
from app.services.chat_service import ChatService
from app.services.knowledge_service import KnowledgeService
from app.services.rag_service import RAGService
from tests.conftest import FakeDeterministicEmbeddings, FakeToolCallingChatModel


class _OrderToolTimeoutAfterCommitLLM(FakeToolCallingChatModel):
    """Simulates calling create_order_in_sheet on forced turn and then timing out."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "create_order_in_sheet",
                                "args": {
                                    "customer_name": "Lê Hải",
                                    "phone_number": "0399181878",
                                    "address": "Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
                                    "product_name": "Yến tươi thố 800g",
                                    "quantity": 2,
                                    "total_amount": "2.400.000đ",
                                    "payment_method": "COD",
                                },
                                "id": "call_order_1",
                            }
                        ],
                    )
                )
            ]
        )


def test_tool_side_effect_idempotency_across_retries(tmp_path) -> None:
    db = Database(str(tmp_path / "idem.db"))
    try:
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embedding_model="mini", embeddings=FakeDeterministicEmbeddings())
        ks = KnowledgeService(db=db, rag_service=rag, data_dir=str(tmp_path / "data"), default_team_id="dtfood")
        from app.config import Settings

        settings = Settings(_env_file=None, app_env="test", groq_api_key="fake", db_path=str(tmp_path / "idem.db"))
        cs = ChatService(db=db, knowledge_service=ks, rag_service=rag, settings=settings, llm=_OrderToolTimeoutAfterCommitLLM())

        exec_count = 0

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
            """Create order."""
            nonlocal exec_count
            exec_count += 1
            return "THÀNH CÔNG: Đã ghi đơn hàng vào hệ thống với trạng thái Mới."

        flag = [False]
        wrapped = cs._wrap_idempotent_order_tool(
            create_order_in_sheet,
            team_id="dtfood",
            conversation_id="conv-1",
            committed_flag=flag,
        )
        payload = {
            "customer_name": "Lê Hải",
            "phone_number": "0399181878",
            "address": "Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            "product_name": "Yến tươi thố 800g",
            "quantity": 2,
            "total_amount": "2.400.000đ",
            "payment_method": "COD",
        }

        out1 = wrapped.invoke(payload)
        out2 = wrapped.invoke(payload)
        assert out1.startswith("THÀNH CÔNG")
        assert out2 == out1
        assert exec_count == 1
        assert flag[0] is True
    finally:
        db.close()


def test_direct_rag_toggle_off_vs_on(make_settings, fake_embeddings, tmp_path) -> None:
    from app.main import create_app
    from fastapi.testclient import TestClient

    # Default (OFF): binds tools even on pure info query
    llm_off = FakeToolCallingChatModel()
    app_off = create_app(
        settings=make_settings(llm_single_pass_info_rag=False),
        embeddings=fake_embeddings,
        llm=llm_off,
    )
    with TestClient(app_off) as c_off:
        res_off = c_off.post(
            "/v1/chat",
            json={"user_id": "u1", "conversation_id": "c_off", "question": "Hạt điều giá bao nhiêu?"},
        )
        assert res_off.status_code == 200
        assert "validate_order_info" in llm_off.bound_tool_names

    # ON: pure info query skips tool-binding (single pass Direct RAG), order intent still binds tools
    llm_on = FakeToolCallingChatModel()
    app_on = create_app(
        settings=make_settings(llm_single_pass_info_rag=True),
        embeddings=fake_embeddings,
        llm=llm_on,
    )
    with TestClient(app_on) as c_on:
        res_info = c_on.post(
            "/v1/chat",
            json={"user_id": "u2", "conversation_id": "c_on", "question": "Hạt điều giá bao nhiêu?"},
        )
        assert res_info.status_code == 200
        assert llm_on.bound_tool_names == []

        res_order = c_on.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={"user_id": "u2", "conversation_id": "c_on", "question": "Đặt 2 hộp giao Quận 1, SĐT 0912345678"},
        )
        assert res_order.status_code == 200
        assert "validate_order_info" in llm_on.bound_tool_names
