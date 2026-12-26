"""Regression tests for BUG-02 order slot extraction (TC05 natural multi-turn phrasing)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.main import create_app
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from tests.conftest import FakeToolCallingChatModel


def test_tc05_step_by_step_order_strips_field_labels_and_prevents_duplicates(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    class _OrderConfirmLLM(FakeToolCallingChatModel):
        bound_tool_name: str = ""

        def bind_tools(self, tools, **kwargs):
            name = getattr(tools[0], "name", "") if tools else ""
            return _OrderConfirmLLM(bound_tool_name=name)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            sys_txt = str(messages[0].content)
            user_txt = str(messages[-1].content).lower()
            if self.bound_tool_name and "xác nhận" in user_txt:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "tc05_call_1",
                        "name": self.bound_tool_name,
                        "args": {
                            "customer_name": "Nguyễn Văn An",
                            "phone_number": "0978451236",
                            "address": "123 Lê Lợi, phường Lộc Thọ, Nha Trang, Khánh Hòa",
                            "product_name": "DTNest - Yến tươi thố 800g",
                            "quantity": 2,
                            "total_amount": "2.400.000đ",
                            "payment_method": "COD",
                        },
                    }],
                ))])
            if "đã đủ 6 thông tin" in sys_txt.lower():
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="Dạ em đã đủ thông tin đơn hàng. Anh/chị xác nhận đặt đơn này nhé?"
                ))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ em đã ghi nhận."))])

    app = create_app(
        settings=make_settings(
            llm_use_tool_calling=True,
            enable_google_sheet=True,
            google_sheet_id="fake-sheet-id",
            order_sync_enabled=True,
            order_sink_provider="google_sheet",
            order_sync_dispatch_in_test=False,
        ),
        embeddings=fake_embeddings,
        llm=_OrderConfirmLLM(),
    )
    with TestClient(app) as client:
        app.state.outbox_worker.stop()
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        pid = cat.upsert_product(
            team_id="dtfood",
            sku="DT-YT800",
            name="DTNest - Yến tươi thố 800g",
            product_line="DTNest",
            product_kind="finished_product",
            spec_unit="thố",
            attributes={"package_form": "thố", "weight_g": "800g"},
            aliases=["yến tươi thố 800g", "thố yến"],
        )
        cat.upsert_price_rule(
            team_id="dtfood",
            product_id=pid,
            price_type="retail_vat",
            spec_unit="thố",
            amount_vnd=1_200_000,
            valid_from="2025-01-01",
            valid_to="2099-12-31",
        )

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        u, c = "u_tc05", "c_tc05"
        for q in (
            "Tôi muốn đặt hàng.",
            "Cho tôi 2 thố yến tươi 800g.",
            "Tên tôi là Nguyễn Văn An.",
            "Số điện thoại 0978451236.",
            "Địa chỉ giao hàng 123 Lê Lợi, phường Lộc Thọ, Nha Trang, Khánh Hòa.",
            "Tôi muốn thanh toán khi nhận hàng.",
        ):
            r = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": q})
            assert r.status_code == 200

        dr = app.state.order_draft_service.get_draft("dtfood", u, c)
        assert dr is not None
        p = dr["payload"]
        assert p["product_name"] == "DTNest - Yến tươi thố 800g"
        assert p["quantity"] == 2
        assert p["customer_name"] == "Nguyễn Văn An"
        assert p["phone"] == "0978451236"
        assert p["address"] == "123 Lê Lợi, phường Lộc Thọ, Nha Trang, Khánh Hòa"
        assert p["payment_method"] == "COD"

        # Confirm twice -> exactly 1 order
        r_conf1 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Xác nhận đơn hàng."})
        r_conf2 = client.post("/v1/chat", headers=auth_headers, json={"user_id": u, "conversation_id": c, "question": "Xác nhận đơn hàng."})
        assert r_conf1.status_code == 200 and r_conf2.status_code == 200

        orders = app.state.order_service.list_orders_with_outbox("dtfood")
        assert len(orders) == 1
        assert orders[0]["order_id"].startswith("DT-")
        assert orders[0]["customer_name"] == "Nguyễn Văn An"
        assert orders[0]["phone_number"] == "0978451236"
        assert orders[0]["quantity"] == 2
