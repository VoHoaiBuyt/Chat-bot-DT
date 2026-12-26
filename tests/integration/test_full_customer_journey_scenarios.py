"""Comprehensive End-to-End customer journey tests covering:
- Product inquiries & comparisons (raw vs finished, sugar-free, kids, inventory, 7-jar promo math)
- Delivery & shipping policies (freeship, cold-chain, rural address, incomplete address)
- Return / refund policies & damaged-item complaint handoff
- Full order lifecycle (slot filling, edit/cancel draft, confirmation, GoogleSheet mock outbox, retry/duplicate)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings
from app.main import create_app
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from tests.conftest import FakeToolCallingChatModel, copy_or_seed_dtfood_db
from tests.test_escalation import FakeSpreadsheet, FakeWorksheet, install_fake_gspread


class _JourneySmartMockLLM(FakeToolCallingChatModel):
    """Simulates realistic LLM responses driven by grounded system prompt & tool calls."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        sys_txt = str(messages[0].content)
        last_human = str(messages[-1].content) if messages else ""

        # Forced tool calling on confirmation turn
        if "LƯỢT XÁC NHẬN CHỐT ĐƠN" in sys_txt:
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
                                        "phone_number": "0978654312",
                                        "address": "Đường DT8, Thôn Tân sơn xa Tan Định, Khánh Hòa",
                                        "product_name": "DTNest - Yến tươi thố 800g",
                                        "quantity": 7,
                                        "total_amount": "8,400,000đ",
                                        "payment_method": "Chuyển khoản",
                                    },
                                    "id": f"call_ord_{len(self.calls)}",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                ]
            )

        if "ĐÃ ĐỦ 6 THÔNG TIN" in sys_txt:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "Dạ em xin tóm tắt đơn hàng của anh/chị:\n"
                                "1. Sản phẩm: DTNest - Yến tươi thố 800g (SL mua: 7, tặng 2, tổng nhận: 9)\n"
                                "2. Người nhận: Lê Hải - 0978654312\n"
                                "3. Địa chỉ: Đường DT8, Thôn Tân sơn xa Tan Định, Khánh Hòa\n"
                                "4. Thanh toán: Chuyển khoản | Tổng tiền: 8,400,000đ\n"
                                "Anh/chị xác nhận đặt đơn này nhé?"
                            )
                        )
                    )
                ]
            )

        q_lower = last_human.lower()
        if "yến tươi" in q_lower and "thố 800g" in sys_txt.lower():
            if "tồn kho" in sys_txt.lower() or "còn hàng" in q_lower:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="Dạ DTNest - Yến tươi thố 800g hiện chưa có dữ liệu tồn kho theo thời gian thực ạ, em xin phép chuyển nhân viên kiểm tra giúp anh/chị nhé."
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ DT Food có sản phẩm thành phẩm DTNest - Yến tươi thố 800g (1.200.000đ/thố, đang có CTKM Mua 3 tặng 1 cùng mã), chưa có dữ liệu yến tươi thô tự chưng ạ."
                        )
                    )
                ]
            )
        if "không đường" in q_lower and "không đường" in sys_txt.lower():
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ có dòng DTNest Không đường 70ml (DT-YKD70) dùng đường ăn kiêng Isomalt, phù hợp cho người tiểu đường và ăn kiêng ạ."
                        )
                    )
                ]
            )
        if "đổi trả" in q_lower:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ DT Food hỗ trợ đổi trả trong 48h kể từ khi nhận hàng nếu có Video Unboxing chứng minh sản phẩm lỗi/hư hỏng do nhà sản xuất hoặc vận chuyển ạ."
                        )
                    )
                ]
            )
        if "phí giao hàng" in q_lower or "freeship" in q_lower or "giao hàng" in q_lower:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ đơn hàng từ 500.000đ trở lên được miễn phí vận chuyển (Freeship); Yến tươi thố 800g được đóng thùng xốp cách nhiệt kèm đá gel giữ nhiệt 36–48h ạ."
                        )
                    )
                ]
            )

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=f"Dạ em đã ghi nhận thông tin: {last_human}. Anh/chị cần em hỗ trợ thêm gì ạ?")
                )
            ]
        )


def _seed_fallback_journey_data(app: Any) -> None:
    """Seed isolated catalog and policy records when repo storage/chatbot.db is absent."""
    db = app.state.db
    cat: KnowledgeCatalogService = app.state.knowledge_catalog
    rag = app.state.rag_service

    p1 = cat.upsert_product(
        team_id="dtfood",
        sku="DT-YT800",
        name="DTNest - Yến tươi thố 800g",
        product_line="DTNest",
        product_kind="finished_product",
        spec_unit="thố",
        description="Yến tươi thố 800g (20% yến tươi).",
        source_ref="fallback_journey_seed",
        verification_status="verified",
        attributes={"package_form": "thố", "weight_g": "800g"},
        aliases=["yến tươi thố 800g", "thố yến", "yến tươi"],
    )
    cat.upsert_price_rule(
        team_id="dtfood",
        product_id=p1,
        price_type="retail_vat",
        spec_unit="thố",
        amount_vnd=1_200_000,
        valid_from="2025-01-01",
        valid_to="2099-12-31",
        source_ref="fallback_journey_seed",
        verification_status="verified",
    )
    cat.upsert_promotion(
        team_id="dtfood",
        title="CTKM - DT-YT800",
        description="Mua 3 tặng 1 cùng mã",
        product_id=p1,
        conditions="Mua 3 tặng 1 cùng mã",
        valid_from="2025-01-01",
        valid_to="2099-12-31",
        source_ref="fallback_journey_seed",
        verification_status="verified",
    )
    cat.upsert_product(
        team_id="dtfood",
        sku="DT-YKD70",
        name="DTNest Không đường 70ml",
        product_line="DTNest",
        product_kind="finished_product",
        spec_unit="hũ",
        description="Yến chưng không đường dùng đường ăn kiêng Isomalt, phù hợp cho người tiểu đường.",
        source_ref="fallback_journey_seed",
        verification_status="verified",
        attributes={"package_form": "hũ", "volume_ml": "70ml"},
        aliases=["không đường", "yến không đường"],
    )
    db.create_knowledge_item(
        team_id="dtfood",
        title="Chính sách giao hàng",
        content="Đơn hàng từ 500.000đ trở lên được miễn phí vận chuyển (Freeship); Yến tươi thố 800g được đóng thùng xốp cách nhiệt kèm đá gel giữ nhiệt 36-48h.",
        item_type="policy",
        source="fallback_journey_seed",
    )
    db.create_knowledge_item(
        team_id="dtfood",
        title="Chính sách đổi trả",
        content="DT Food hỗ trợ đổi trả trong 48h kể từ khi nhận hàng nếu có Video Unboxing chứng minh sản phẩm lỗi/hư hỏng.",
        item_type="policy",
        source="fallback_journey_seed",
    )
    rag.rebuild_team_index("dtfood")


def _setup_real_copy_app(
    tmp_path: Path,
    make_settings: Any,
    fake_embeddings: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    db_copy = copy_or_seed_dtfood_db(tmp_path, "chatbot_journey.db")
    has_repo_db = True

    donhang_ws = FakeWorksheet(
        title="DonHang",
        initial_row1=[
            "ThoiGian", "KhachHang", "SDT", "DiaChi", "SanPham",
            "SoLuong", "TongTien", "ThanhToan", "TrangThai", "MaDonHang",
        ],
    )
    support_ws = FakeWorksheet(title="Cần hỗ trợ")
    spreadsheet = FakeSpreadsheet(worksheets={"DonHang": donhang_ws, "Cần hỗ trợ": support_ws})
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)

    cred_file = tmp_path / "creds.json"
    cred_file.write_text('{"type": "service_account", "project_id": "test"}', encoding="utf-8")

    llm = _JourneySmartMockLLM()
    settings = make_settings(
        app_env="test",
        storage_dir=str(tmp_path),
        db_path=str(db_copy),
        faiss_dir=str(tmp_path / "faiss"),
        seed_on_startup=False,
        warmup_on_startup=False,
        llm_use_tool_calling=True,
        enable_google_sheet=True,
        google_sheet_id="sheet-journey-test",
        google_credentials_path=str(cred_file),
        order_sink_provider="google_sheet",
        order_sync_dispatch_in_test=True,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)
    return app, donhang_ws, support_ws, has_repo_db


def test_journey_product_delivery_return_and_complaint_scenarios(
    tmp_path: Path, make_settings: Any, fake_embeddings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _donhang_ws, support_ws, has_repo_db = _setup_real_copy_app(
        tmp_path, make_settings, fake_embeddings, monkeypatch
    )
    with TestClient(app) as client:
        # Ensure real catalog is imported cleanly from copied real knowledge_items
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        if not has_repo_db:
            _seed_fallback_journey_data(app)
        elif not cat.search_products("dtfood", limit=1):
            cat.import_from_knowledge_items("dtfood")

        # 1. Product availability (fresh nest) -> answers DTNest - Yến tươi thố 800g FIRST, notes no raw nest
        r_fresh = client.post("/v1/chat", json={"user_id": "uj1", "conversation_id": "cj1", "question": "Có bán yến tươi không?"})
        assert r_fresh.status_code == 200
        assert "yến tươi thố 800g" in r_fresh.json()["answer"].lower()

        # 2. Sugar-free product inquiry
        r_kd = client.post("/v1/chat", json={"user_id": "uj2", "conversation_id": "cj2", "question": "Có loại không đường cho người tiểu đường không?"})
        assert r_kd.status_code == 200
        assert "không đường" in r_kd.json()["answer"].lower()

        # 3. Inventory question -> must NOT fabricate stock available
        r_inv = client.post("/v1/chat", json={"user_id": "uj3", "conversation_id": "cj3", "question": "Yến tươi thố 800g còn hàng không?"})
        assert r_inv.status_code == 200
        assert "tồn kho" in r_inv.json()["answer"].lower() or "kiểm tra" in r_inv.json()["answer"].lower()

        # 4. Delivery & shipping policy -> routed to policy/RAG, NOT hijacked into price/order
        r_ship = client.post("/v1/chat", json={"user_id": "uj4", "conversation_id": "cj4", "question": "Phí giao hàng sao shop? Đơn 600k có freeship không?"})
        assert r_ship.status_code == 200
        assert "500.000đ" in r_ship.json()["answer"] or "freeship" in r_ship.json()["answer"].lower()

        # 5. Return & refund policy
        r_ret = client.post("/v1/chat", json={"user_id": "uj5", "conversation_id": "cj5", "question": "Chính sách đổi trả hàng thế nào?"})
        assert r_ret.status_code == 200
        assert "đổi trả" in r_ret.json()["answer"].lower()

        # 6. Damaged item complaint -> creates HO-... handoff + support escalation + Sheet row
        r_comp = client.post("/v1/chat", json={"user_id": "uj6", "conversation_id": "cj6", "question": "Hũ yến nhận được bị vỡ nắp, tôi muốn khiếu nại đổi hàng"})
        assert r_comp.status_code == 200
        comp_data = r_comp.json()
        assert comp_data["escalated"] is True
        assert comp_data["handoff_id"] is not None and comp_data["handoff_id"].startswith("HO-")
        assert len(support_ws.rows) == 2  # Header + 1 escalation row


def test_journey_full_order_confirm_to_mock_sheet_and_invalid_cancel_flows(
    tmp_path: Path, make_settings: Any, fake_embeddings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, donhang_ws, _support_ws, has_repo_db = _setup_real_copy_app(
        tmp_path, make_settings, fake_embeddings, monkeypatch
    )
    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        if not has_repo_db:
            _seed_fallback_journey_data(app)
        elif not cat.search_products("dtfood", limit=1):
            cat.import_from_knowledge_items("dtfood")

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # Turn 1: Order 7 thố yến
        r1 = client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo1", "conversation_id": "co1", "question": "bán 7 thố yến"})
        assert r1.status_code == 200
        d1 = app.state.order_draft_service.get_draft("dtfood", "uo1", "co1")["payload"]
        assert d1["product_name"] == "DTNest - Yến tươi thố 800g"
        assert d1["quantity"] == 7 and d1["gift_quantity"] == 2 and d1["total_quantity"] == 9
        assert d1["total_amount"] == 8_400_000

        # Turn 2: Full customer + rural address without house number + payment
        r2 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "uo1", "conversation_id": "co1", "question": "Lê Hải sdt 0978654312 Thôn Tân sơn xa Tan Định, Khánh Hòa chuyen khoan nha em"},
        )
        assert r2.status_code == 200
        assert "xác nhận đặt đơn này nhé" in r2.json()["answer"].lower()

        # Turn 3: Add road DT8 -> still preserves Thôn Tân sơn & shows summary (not Hộp quà / Thạch)
        r3 = client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo1", "conversation_id": "co1", "question": "đường DT8"})
        assert r3.status_code == 200
        assert "hộp quà" not in r3.json()["answer"].lower()
        assert "xác nhận đặt đơn này nhé" in r3.json()["answer"].lower()

        # Turn 4: Confirm order -> atomic SQLite order + Outbox -> Mock Google Sheet DonHang
        r4 = client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo1", "conversation_id": "co1", "question": "xác nhận chốt đơn"})
        assert r4.status_code == 200
        assert "thành công" in r4.json()["answer"].lower()

        orders = [
            o for o in app.state.order_service.list_orders_with_outbox("dtfood")
            if o["user_id"] in {"uo1", "uo2"}
        ]
        assert len(orders) == 1
        assert orders[0]["quantity"] == 7
        assert orders[0]["sync_status"] == "synced"
        assert len(donhang_ws.rows) == 1  # Appended 1 order row to fake DonHang sheet (initial_row1 was separate)
        assert donhang_ws.rows[0][2] == "0978654312"
        assert donhang_ws.rows[0][9] == orders[0]["order_id"]

        # Turn 5: Replaying confirmation does NOT create a duplicate order or duplicate Sheet row
        r5 = client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo1", "conversation_id": "co1", "question": "xác nhận lại"})
        assert r5.status_code == 200
        assert len([o for o in app.state.order_service.list_orders_with_outbox("dtfood") if o["user_id"] in {"uo1", "uo2"}]) == 1
        assert len(donhang_ws.rows) == 1

        # Negative journey: invalid phone / incomplete village does NOT commit any new order
        client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo2", "conversation_id": "co2", "question": "bán 3 thố yến"})
        client.post("/v1/chat", headers=auth_headers, json={"user_id": "uo2", "conversation_id": "co2", "question": "Lê Hải sdt 0123456789 Tôi ở thôn Tân Sơn"})
        d_bad = app.state.order_draft_service.get_draft("dtfood", "uo2", "co2")["payload"]
        assert "phone" not in d_bad
        assert "address" not in d_bad
        assert len([o for o in app.state.order_service.list_orders_with_outbox("dtfood") if o["user_id"] in {"uo1", "uo2"}]) == 1
