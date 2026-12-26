"""Master Audit tests for tool_execution lease fencing/heartbeat, draft_order_id idempotency,
OrderDraft recalculation protection, ToolRegistry strict validation, and E2E customer scenarios.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.services.consultation.promotion_engine import PromotionRule
from app.services.integrations.google_sheet import GoogleSheetOrderSink
from app.services.orders.order_draft import OrderDraftService
from app.services.orders.order_service import OrderService
from app.services.tool_registry import ToolRegistry
from tests.conftest import FakeToolCallingChatModel


def test_tool_execution_fencing_heartbeat_and_crash_recovery(tmp_path) -> None:
    db = Database(str(tmp_path / "fencing.db"))
    try:
        key = "order:dtfood:c1:DRF-FENCE"
        # 1. Claim without explicit owner auto-generates unique UUID owner token
        ok1, row1 = db.claim_tool_execution(
            key,
            team_id="dtfood",
            conversation_id="c1",
            tool_name="create_order_in_sheet",
            lease_seconds=1.0,
        )
        assert ok1 is True
        assert row1 is not None
        owner1 = str(row1["lease_owner"])
        assert len(owner1) >= 16

        # 2. Heartbeat succeeds for active owner and fails for wrong owner
        assert db.heartbeat_tool_execution(key, lease_owner=owner1, lease_seconds=30.0) is True
        assert db.heartbeat_tool_execution(key, lease_owner="wrong-owner", lease_seconds=30.0) is False

        # 3. Expire owner1's lease and let worker2 reclaim -> returns NEW owner token
        with db._connect() as conn:
            conn.execute(
                "UPDATE tool_executions SET lease_expires_at = '2020-01-01T00:00:00+00:00' WHERE idempotency_key = ?",
                (key,),
            )
            conn.commit()
        ok2, row2 = db.claim_tool_execution(
            key,
            team_id="dtfood",
            conversation_id="c1",
            tool_name="create_order_in_sheet",
            lease_seconds=60.0,
        )
        assert ok2 is True
        assert row2 is not None
        owner2 = str(row2["lease_owner"])
        assert owner2 != owner1

        # 4. Fencing: stale owner1 CANNOT heartbeat or complete/fail over owner2
        assert db.heartbeat_tool_execution(key, lease_owner=owner1, lease_seconds=60.0) is False
        assert db.complete_tool_execution(
            key,
            status="failed",
            error_text="stale error",
            lease_owner=owner1,
        ) is False

        # 5. Active owner2 completes cleanly
        assert db.complete_tool_execution(
            key,
            status="completed",
            result_json="THÀNH CÔNG: ORD-1",
            lease_owner=owner2,
        ) is True
        final_row = db.get_tool_execution(key)
        assert final_row is not None
        assert final_row["status"] == "completed"
        assert final_row["result_json"] == "THÀNH CÔNG: ORD-1"
    finally:
        db.close()


def test_two_identical_orders_with_different_draft_ids_create_two_orders(tmp_path) -> None:
    db = Database(str(tmp_path / "two_orders.db"))
    try:
        settings = Settings(_env_file=None, app_env="test", db_path=str(tmp_path / "two_orders.db"))
        svc = OrderService(db, settings)
        drafts = OrderDraftService(db)

        # Draft A -> Order A
        drafts.merge_slots("dtfood", "u1", "c1", {"draft_order_id": "DRF-AAA", "product_name": "Yến tươi thố 800g", "quantity": 7})
        r_a1 = svc.create_order_atomic(
            team_id="dtfood",
            user_id="u1",
            conversation_id="c1",
            customer_name="Lê Hải",
            phone_number="0399181878",
            address="Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            product_name="Yến tươi thố 800g",
            quantity=7,
            total_amount="8.400.000đ",
            payment_method="COD",
            draft_order_id="DRF-AAA",
        )
        assert r_a1.success is True and r_a1.duplicate is False

        # Retry same draft DRF-AAA -> duplicate=True, same order_id (no crash/duplicate)
        r_a2 = svc.create_order_atomic(
            team_id="dtfood",
            user_id="u1",
            conversation_id="c1",
            customer_name="Lê Hải",
            phone_number="0399181878",
            address="Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            product_name="Yến tươi thố 800g",
            quantity=7,
            total_amount="8.400.000đ",
            payment_method="COD",
            draft_order_id="DRF-AAA",
        )
        assert r_a2.success is True and r_a2.duplicate is True and r_a2.order_id == r_a1.order_id

        # New Draft B with IDENTICAL customer/product/qty/phone/address -> MUST create a distinct second order!
        drafts.merge_slots("dtfood", "u1", "c1", {"draft_order_id": "DRF-BBB", "product_name": "Yến tươi thố 800g", "quantity": 7})
        r_b = svc.create_order_atomic(
            team_id="dtfood",
            user_id="u1",
            conversation_id="c1",
            customer_name="Lê Hải",
            phone_number="0399181878",
            address="Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            product_name="Yến tươi thố 800g",
            quantity=7,
            total_amount="8.400.000đ",
            payment_method="COD",
            draft_order_id="DRF-BBB",
        )
        assert r_b.success is True and r_b.duplicate is False
        assert r_b.order_id != r_a1.order_id

        # Closing wrong draft_order_id does not close open DRF-CCC
        drafts.merge_slots("dtfood", "u1", "c1", {"draft_order_id": "DRF-CCC", "product_name": "Yến tươi thố 800g", "quantity": 3})
        assert drafts.close_draft("dtfood", "u1", "c1", draft_order_id="DRF-OTHER") is False
        assert drafts.get_draft("dtfood", "u1", "c1") is not None
    finally:
        db.close()


def test_concurrent_same_draft_order_atomic_creates_single_order(tmp_path) -> None:
    db = Database(str(tmp_path / "conc_order.db"))
    try:
        settings = Settings(_env_file=None, app_env="test", db_path=str(tmp_path / "conc_order.db"))
        svc = OrderService(db, settings)

        def _submit(_i: int):
            return svc.create_order_atomic(
                team_id="dtfood",
                user_id="u_conc",
                conversation_id="c_conc",
                customer_name="Lê Hải",
                phone_number="0399181878",
                address="Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
                product_name="Yến tươi thố 800g",
                quantity=7,
                total_amount="8.400.000đ",
                payment_method="COD",
                draft_order_id="DRF-CONC",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_submit, range(4)))
        order_ids = {r.order_id for r in results}
        assert len(order_ids) == 1
        assert sum(1 for r in results if not r.duplicate) == 1
        assert len(svc.list_orders_with_outbox("dtfood")) == 1
    finally:
        db.close()


def test_draft_recalculate_totals_and_block_arbitrary_llm_total_override(tmp_path) -> None:
    db = Database(str(tmp_path / "recalc.db"))
    try:
        svc = OrderDraftService(db)
        svc.merge_slots(
            "dtfood",
            "u1",
            "c1",
            {
                "product_id": "DT-YT800",
                "product_name": "Yến tươi thố 800g",
                "quantity": 7,
                "unit_price": 1_200_000,
                "gift_quantity": 0,
                "total_amount": 8_400_000,
            },
        )
        # LLM cannot arbitrarily tamper total_amount/gift_quantity during address update
        svc.merge_slots(
            "dtfood",
            "u1",
            "c1",
            {"gift_quantity": 99, "total_amount": 0, "address": "Thôn Tân Sơn, xã Tân Định, Khánh Hòa"},
        )
        p_mid = svc.get_draft("dtfood", "u1", "c1")["payload"]
        assert p_mid["gift_quantity"] == 0
        assert p_mid["total_amount"] == 8_400_000

        # Authoritative recalculation computes 7 purchased + 2 gifts = 9 delivered, 8.400.000đ payable
        rule = PromotionRule(
            promotion_id="PROMO-B3G1",
            promotion_name="Mua 3 tặng 1",
            description="Mua 3 tặng 1",
            promotion_type="buy_x_get_y",
            applicable_products=("DT-YT800",),
            minimum_quantity=3,
            gift_quantity=1,
            start_date="2025-01-01",
            end_date="2099-12-31",
        )
        updated = svc.recalculate_totals("dtfood", "u1", "c1", promotions=[rule], as_of_date="2026-06-01")
        assert updated is not None
        p_done = updated["payload"]
        assert p_done["gift_quantity"] == 2
        assert p_done["total_quantity"] == 9
        assert p_done["total_amount"] == 8_400_000
    finally:
        db.close()


def test_tool_registry_strict_validation_and_confirm_blocks_unregistered_tool(make_settings, fake_embeddings) -> None:
    def _no_schema_tool(customer_name: str, quantity: int) -> str:
        return f"OK {customer_name} {quantity}"

    t_noschema = StructuredTool.from_function(func=_no_schema_tool, name="no_schema", description="No schema")
    t_noschema.args_schema = None  # type: ignore[assignment]
    reg = ToolRegistry([t_noschema])
    # Fail-closed when required arg missing
    res_missing = reg.execute("no_schema", {"customer_name": "Lê Hải"})
    assert res_missing.ok is False and res_missing.error_code == "tool_use_failed"

    def _biz_err_tool(customer_name: str) -> str:
        return "LỖI: Số điện thoại không hợp lệ."

    t_biz = StructuredTool.from_function(func=_biz_err_tool, name="biz_err", description="Biz err")
    reg.register(t_biz)
    res_biz = reg.execute("biz_err", {"customer_name": "Lê Hải"})
    assert res_biz.ok is False and res_biz.error_code == "business_validation_error"

    def _crash_tool(customer_name: str) -> str:
        raise RuntimeError("boom")

    t_crash = StructuredTool.from_function(func=_crash_tool, name="crash_tool", description="Crash")
    reg.register(t_crash)
    res_crash = reg.execute("crash_tool", {"customer_name": "Lê Hải"})
    assert res_crash.ok is False and res_crash.error_code == "tool_execution_error"

    # ChatService during is_order_confirm with unregistered 'create_order_in' MUST NOT fall back to general agent
    class _PrefixHallucinationModel(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"name": "create_order_in", "args": {"customer_name": "Lê Hải"}, "id": "call_1"}],
                        )
                    )
                ]
            )

    llm = _PrefixHallucinationModel()
    settings = make_settings(
        llm_use_tool_calling=True,
        order_sink_provider="webhook",
        order_webhook_url="https://example.invalid/orders",
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        app.state.db.append_message(
            team_id="dtfood",
            user_id="u_pre",
            conversation_id="c_pre",
            role="assistant",
            content="Dạ em xin tóm tắt đơn hàng:\n1. Sản phẩm: Yến tươi thố 800g\nAnh/chị xác nhận nhé?",
        )
        r = client.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={"user_id": "u_pre", "conversation_id": "c_pre", "question": "Xác nhận đặt đơn"},
        )
        assert r.status_code == 200
        assert "thành công" not in r.json()["answer"].lower()
        assert len(llm.calls) == 1  # Did NOT fall back to a second general agent call
        assert app.state.order_service.list_orders_with_outbox("dtfood") == []


def test_e2e_scenario_7_cancel_draft_and_recreate_clean_order(tmp_path) -> None:
    db = Database(str(tmp_path / "cancel_recreate.db"))
    try:
        settings = Settings(_env_file=None, app_env="test", db_path=str(tmp_path / "cancel_recreate.db"))
        drafts = OrderDraftService(db)
        orders = OrderService(db, settings)

        d1 = drafts.merge_slots("dtfood", "u7", "c7", {"product_name": "Sản phẩm cũ", "quantity": 5, "unit_price": 100_000})
        assert drafts.close_draft("dtfood", "u7", "c7", status="cancelled", draft_order_id=d1["payload"]["draft_order_id"]) is True
        assert drafts.get_draft("dtfood", "u7", "c7") is None

        d2 = drafts.merge_slots("dtfood", "u7", "c7", {"product_name": "Yến tươi thố 800g", "quantity": 7, "unit_price": 1_200_000})
        res = orders.create_order_atomic(
            team_id="dtfood",
            user_id="u7",
            conversation_id="c7",
            customer_name="Lê Hải",
            phone_number="0399181878",
            address="Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            product_name=d2["payload"]["product_name"],
            quantity=d2["payload"]["quantity"],
            total_amount="8.400.000đ",
            draft_order_id=d2["payload"]["draft_order_id"],
        )
        assert res.success is True
        saved = orders.get_order_with_outbox("dtfood", res.order_id)
        assert saved is not None and saved["product_name"] == "Yến tươi thố 800g" and saved["quantity"] == 7
    finally:
        db.close()


def test_live_runtime_7_tho_promo_guardrail_blocks_wrong_llm_math_and_recovers_multi_turn_qty(
    make_settings, fake_embeddings
) -> None:
    """Reproduces real chat bug (ID 315-320): LLM says '7+1=8', Guardrail + PromotionCalculator forces 9."""
    from app.services.consultation.knowledge_catalog import KnowledgeCatalogService

    class _WrongPromoMathLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            reply = (
                'Dạ, với thố yến tươi 800g DTNest, anh/chị mua 7 thố thì sẽ nhận được tổng cộng 8 thố ạ. '
                'Lý do là hiện tại shop đang có chương trình "Mua 3 tặng 1". '
                'Khi mua 7 thố, anh/chị sẽ được tặng thêm 1 thố, nên tổng số lượng nhận được là 7 + 1 = 8 thố.'
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    llm = _WrongPromoMathLLM()
    settings = make_settings(llm_use_tool_calling=False)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        pid = cat.upsert_product(
            team_id="dtfood",
            sku="DT-YT800",
            name="DTNest - Yến tươi thố 800g",
            product_line="DTNest",
            product_kind="finished_product",
            spec_unit="thố",
            attributes={"package_form": "thố", "weight_g": "800g"},
            aliases=["yến tươi thố 800g", "thố yến tươi", "yến tươi thố"],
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
        cat.upsert_promotion(
            team_id="dtfood",
            title="CTKM T12/2026 - DT-YT800",
            product_id=pid,
            conditions="Mua 3 tặng 1 cùng mã",
            valid_from="2025-01-01",
            valid_to="2099-12-31",
        )

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # Turn 1: asks "tôi mua 7 thố yến thì tổng sẽ nhận được bao nhiêu"
        r1 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_315", "conversation_id": "c_315", "question": "tôi mua 7 thố yến thì tổng sẽ nhận được bao nhiêu"},
        )
        assert r1.status_code == 200
        a1 = r1.json()["answer"]
        assert "9 thố" in a1
        assert "tặng thêm 2 thố" in a1
        assert "8 thố" not in a1
        assert "8,400,000đ" in a1

        # Multi-turn where Turn 1 specifies 7 thố, Turn 2 clarifies "thố yến tươi đó" without repeating "7"
        client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_319", "conversation_id": "c_319", "question": "tôi mua 7 thố sản phẩm chưa rõ loại"},
        )
        r3 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_319", "conversation_id": "c_319", "question": "thố yến tươi đó"},
        )
        assert r3.status_code == 200
        a3 = r3.json()["answer"]
        assert "9 thố" in a3
        assert "tặng thêm 2 thố" in a3
        assert "8 thố" not in a3


def test_live_order_slot_filling_rural_address_and_dt8_not_hijacked_by_product_understanding(
    make_settings, fake_embeddings
) -> None:
    """Reproduces Messenger bug: 'Lê Hải sdt ... Thôn Tân sơn...' + 'đường DT8' must update OrderDraft cleanly."""
    from app.services.consultation.knowledge_catalog import KnowledgeCatalogService

    class _DraftAwareLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            sys_txt = str(messages[0].content)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ em đã ghi nhận đầy đủ thông tin đơn hàng.\n"
                            + ("ĐÃ ĐỦ 6 THÔNG TIN" if "ĐÃ ĐỦ 6 THÔNG TIN" in sys_txt else "Đang kiểm tra.")
                        )
                    )
                ]
            )

    llm = _DraftAwareLLM()
    app = create_app(settings=make_settings(llm_use_tool_calling=False), embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        p1 = cat.upsert_product(
            team_id="dtfood",
            sku="DT-YT800",
            name="DTNest - Yến tươi thố 800g",
            product_line="DTNest",
            product_kind="finished_product",
            spec_unit="thố",
            attributes={"package_form": "thố", "weight_g": "800g"},
            aliases=["yến tươi thố 800g", "thố yến"],
        )
        cat.upsert_price_rule(team_id="dtfood", product_id=p1, price_type="retail_vat", spec_unit="thố", amount_vnd=1_200_000, valid_from="2025-01-01", valid_to="2099-12-31")
        cat.upsert_promotion(team_id="dtfood", title="CTKM - DT-YT800", product_id=p1, conditions="Mua 3 tặng 1 cùng mã", valid_from="2025-01-01", valid_to="2099-12-31")
        # Distractor product with "đường" in name
        cat.upsert_product(
            team_id="dtfood",
            sku="DT-YKD6",
            name="DTNest - Hộp quà yến chưng không đường (6 hũ)",
            product_line="DTNest",
            product_kind="finished_product",
            spec_unit="hộp",
            attributes={"package_form": "hộp"},
            aliases=["hộp quà không đường"],
        )

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # Turn 1: "bán 7 thố yến" -> locks DTNest - Yến tươi thố 800g (qty=7) in OrderDraft
        assert client.post("/v1/chat", headers=auth_headers, json={"user_id": "u_m", "conversation_id": "c_m", "question": "bán 7 thố yến"}).status_code == 200
        d1 = app.state.order_draft_service.get_draft("dtfood", "u_m", "c_m")
        assert d1 is not None and d1["payload"]["product_name"] == "DTNest - Yến tươi thố 800g"
        assert d1["payload"]["quantity"] == 7
        assert d1["payload"]["gift_quantity"] == 2
        assert d1["payload"]["total_quantity"] == 9
        assert d1["payload"]["total_amount"] == 8_400_000

        # Turn 2: "Lê Hải sdt 0978654312 Thôn Tân sơn xa Tan Định, Khánh Hòa chuyen khoan nha em"
        r2 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_m", "conversation_id": "c_m", "question": "Lê Hải sdt 0978654312 Thôn Tân sơn xa Tan Định, Khánh Hòa chuyen khoan nha em"},
        )
        assert r2.status_code == 200
        assert "ĐÃ ĐỦ 6 THÔNG TIN" in r2.json()["answer"]
        d2 = app.state.order_draft_service.get_draft("dtfood", "u_m", "c_m")["payload"]
        assert d2["customer_name"] == "Lê Hải"
        assert d2["phone"] == "0978654312"
        assert d2["payment_method"] == "Chuyển khoản"
        assert "Thôn Tân sơn" in d2["address"]

        # Turn 3 & 4: "đường DT8" and "ý anh là Đường DT8 để giao hàng á em" MUST NOT trigger product disambiguation!
        for follow in ("đường DT8", "ý anh là Đường DT8 để giao hàng á em"):
            rf = client.post("/v1/chat", headers=auth_headers, json={"user_id": "u_m", "conversation_id": "c_m", "question": follow})
            assert rf.status_code == 200
            ans = rf.json()["answer"]
            assert "Hộp quà" not in ans
            assert "Thạch mềm" not in ans
            assert "ĐÃ ĐỦ 6 THÔNG TIN" in ans

        d4 = app.state.order_draft_service.get_draft("dtfood", "u_m", "c_m")["payload"]
        assert d4["product_name"] == "DTNest - Yến tươi thố 800g"
        assert d4["quantity"] == 7
        assert d4["address_components"]["road_hint"] == "DT8"
        assert "Đường DT8" in d4["address"]


def test_bare_rural_address_missing_zero_phone_and_slot_preservation(make_settings, fake_embeddings):
    """Covers bare rural address ('Lê Hải Tân Sơn Tân Định Khánh Hòa'), '0789653412 COD', and 9-digit phone '789653412 COD'."""
    from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
    from app.services.validators import validate_address

    class _PromptEchoLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            sys_txt = str(messages[0].content)
            tags = []
            if "ĐÃ ĐỦ 6 THÔNG TIN" in sys_txt:
                tags.append("ALL_6_OK")
            if "SĐT CHƯA HỢP LỆ" in sys_txt:
                tags.append("INVALID_PHONE_FLAGGED")
            if "TUYỆT ĐỐI KHÔNG hỏi lại các thông tin đã có" in sys_txt:
                tags.append("NO_REASK_RULE")
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="OK " + ",".join(tags))
                    )
                ]
            )

    llm = _PromptEchoLLM()
    app = create_app(settings=make_settings(llm_use_tool_calling=False), embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        p1 = cat.upsert_product(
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
            product_id=p1,
            price_type="retail_vat",
            spec_unit="thố",
            amount_vnd=1_200_000,
            valid_from="2025-01-01",
            valid_to="2099-12-31",
        )

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # Turn 1: lock product & qty
        assert client.post("/v1/chat", headers=auth_headers, json={"user_id": "u_r", "conversation_id": "c_r", "question": "bán 7 thố yến"}).status_code == 200

        # Turn 2: bare rural address + leading customer name without Thôn/Xã/sdt/commas
        r2 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_r", "conversation_id": "c_r", "question": "Lê Hải Tân Sơn Tân Định Khánh Hòa"},
        )
        assert r2.status_code == 200
        assert "NO_REASK_RULE" in r2.json()["answer"]
        d2 = app.state.order_draft_service.get_draft("dtfood", "u_r", "c_r")["payload"]
        assert d2["customer_name"] == "Lê Hải"
        assert d2["address"] == "Tân Sơn Tân Định Khánh Hòa"
        assert validate_address(d2["address"]).is_valid is True

        # Turn 3: valid phone + COD completes all 6 slots while preserving name & bare address
        r3 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_r", "conversation_id": "c_r", "question": "0789653412 COD"},
        )
        assert r3.status_code == 200
        assert "ALL_6_OK" in r3.json()["answer"]
        d3 = app.state.order_draft_service.get_draft("dtfood", "u_r", "c_r")["payload"]
        assert d3["phone"] == "0789653412"
        assert d3["payment_method"] == "COD"
        assert d3["customer_name"] == "Lê Hải"
        assert d3["address"] == "Tân Sơn Tân Định Khánh Hòa"

        # Turn 4 (new conv): 9-digit phone missing leading 0 + COD -> captures COD & flags missing 0 cleanly
        assert client.post("/v1/chat", headers=auth_headers, json={"user_id": "u_r2", "conversation_id": "c_r2", "question": "bán 7 thố yến"}).status_code == 200
        r4 = client.post(
            "/v1/chat",
            headers=auth_headers,
            json={"user_id": "u_r2", "conversation_id": "c_r2", "question": "789653412 COD"},
        )
        assert r4.status_code == 200
        assert "INVALID_PHONE_FLAGGED" in r4.json()["answer"]
        d4 = app.state.order_draft_service.get_draft("dtfood", "u_r2", "c_r2")["payload"]
        assert d4["payment_method"] == "COD"
        assert not d4.get("phone")


def test_non_confirm_agent_exception_falls_back_to_direct_rag(make_settings, fake_embeddings):
    """Non-confirm turns where create_agent raises a non-auth error must fall back cleanly to _invoke_direct_rag."""

    class _AgentOnlyCrashLLM(FakeToolCallingChatModel):
        def bind_tools(self, tools, **kwargs):
            raise RuntimeError("unexpected schema bind failure")

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Dạ em đã ghi nhận COD, anh/chị bổ sung giúp em số điện thoại 10 chữ số bắt đầu bằng số 0 nhé."
                        )
                    )
                ]
            )

    llm = _AgentOnlyCrashLLM()
    app = create_app(
        settings=make_settings(llm_use_tool_calling=True, llm_max_retries=1),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={"user_id": "u_fb", "conversation_id": "c_fb", "question": "789653412 COD"},
        )
        assert resp.status_code == 200
        ans = resp.json()["answer"]
        assert "đang bận một chút" not in ans
        assert "0" in ans


def test_implicit_context_and_reverse_promo_12_tho_flow(tmp_path: Path):
    """Reproduces Messenger #355->#357->#359: implicit 'thố' follow-up resolves DT-YT800 and computes 9+3=12."""
    from app.db import Database
    from app.services.consultation.decision_engine import ResponseDecisionEngine
    from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
    from app.services.consultation.product_understanding import ProductUnderstandingService
    from app.services.consultation.response_guardrail import ResponseGuardrail

    db = Database(str(tmp_path / "rev_promo.db"))
    try:
        cat = KnowledgeCatalogService(db)
        p_bowl = cat.upsert_product(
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
            product_id=p_bowl,
            price_type="retail_vat",
            spec_unit="thố",
            amount_vnd=1_200_000,
            valid_from="2025-01-01",
            valid_to="2099-12-31",
        )
        cat.upsert_promotion(
            team_id="dtfood",
            title="CTKM T12/2026 - DT-YT800",
            product_id=p_bowl,
            conditions="Mua 3 tặng 1 cùng mã",
            valid_from="2025-01-01",
            valid_to="2099-12-31",
        )
        # Distractor product whose description contains "12" and "can" (mirrors KN-YKC70)
        cat.upsert_product(
            team_id="dtfood",
            sku="KN-YKC70",
            name="KhaNest - Yến chưng trẻ em Canxi 70ml",
            product_line="KhaNest",
            product_kind="finished_product",
            spec_unit="hũ",
            description="Bổ sung canxi cho bé từ 12 tháng tuổi, cần thiết cho phát triển chiều cao.",
            attributes={"package_form": "hũ", "volume_ml": "70ml"},
            aliases=["yến trẻ em canxi"],
        )

        pu = ProductUnderstandingService(db, cat)
        de = ResponseDecisionEngine(cat)

        # Prior turn mentioned DT-YT800 without setting selected_product_id (matches live Messenger context)
        conv_ctx = {"selected_product_id": "", "mentioned_products": [p_bowl]}
        q = "tôi chỉ cần 12 thố thố thôi thì cần mua bao nhiêu thố"

        pu_res = pu.understand(team_id="dtfood", query=q, conversation_context=conv_ctx)
        assert pu_res.status == "matched"
        assert pu_res.matched_product is not None and pu_res.matched_product.sku == "DT-YT800"

        decision = de.decide(team_id="dtfood", query=q, pu_res=pu_res, conv_ctx=conv_ctx, rag_docs=[])
        assert decision.decision == "ANSWER"
        bd = decision.computed_breakdown
        assert bd is not None
        assert bd.purchased_quantity == 9
        assert bd.gift_quantity == 3
        assert bd.total_delivered_quantity == 12
        assert bd.total_payable_vnd == 10_800_000

        llm_reply = (
            "Dạ với chương trình Mua 3 tặng 1, để nhận đủ 12 thố DTNest - Yến tươi thố 800g, "
            "anh/chị chỉ cần mua 9 thố và được tặng 3 thố (tổng thực nhận 12 thố), "
            "tổng tiền thanh toán là 10.800.000đ ạ."
        )
        gr = ResponseGuardrail.validate(llm_reply, decision, query=q)
        assert gr.is_safe is True, f"Unexpected guardrail block: {gr.violations}"
    finally:
        if db._memory_conn is not None:
            db._memory_conn.close()


