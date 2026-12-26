"""Phase 2 Comprehensive Regression Suite for DT Food Consultation & Recommendation Redesign.

Covers all locked Track A, B, C & D requirements:
1. Knowledge API CRUD -> automatic catalog re-sync, orphan pruning, BM25-only invalidation,
   real data/ DOCX (Section V excluded, valid_to=None base prices) & Excel (Row 4 header, empty answers skipped).
2. Hybrid consultation (broad -> 1-2 discovery Qs; targeted -> 2-3 curated picks + narrowing Q).
3. Multi-constraint + safety-first fallback (diabetic + gift + budget hard/soft split, <12m block, pregnancy).
4. Multi-turn consultation needs memory & clean reset on topic switch (`clear_selected_product`),
   word-boundary safety ("bé mập" != "map").
5. Pack-size vs quantity ("lốc 6 hũ" -> qty=1), same_sku_only per-SKU pricing, effective_as_of_date,
   moderate proactive Freeship/promo.
6. Multi-SKU OrderDraft (add/replace/remove while preserving shipping slots), natural >5-word confirmation,
   phone-only turn & formatted phones, payment negation, [ESCALATE:...] creating handoff_requests,
   post-handoff role="staff" continuity.
7. Guardrail & prompt alignment (no bank STK in tail_constraints.md, plain text no **bold**,
   DT Food + em/anh/chị, multi-product positive pass, local promo negation scoping,
   absolute glycemic guarantee block, <12m recommendation block).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.prompts.loader import load_core_prompt, load_tail_constraints
from app.services.chat_service import ChatService
from app.services.consultation.context_manager import ConversationContextManager
from app.services.consultation.decision_engine import DecisionResult, ResponseDecisionEngine
from app.services.consultation.handoff_service import HandoffService
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.product_understanding import ProductUnderstandingService
from app.services.consultation.promotion_engine import (
    OrderLineItem,
    PriceCalculator,
    PromotionCalculator,
    PromotionRule,
    extract_requested_quantity,
)
from app.services.consultation.response_guardrail import ResponseGuardrail
from app.services.consultation.session_state import SessionState, SessionStateManager
from app.services.consultation.turn_analyzer import TurnAnalyzer
from app.services.knowledge_service import (
    KnowledgeService,
    extract_docx_text,
    load_excel_records,
)
from app.services.orders.order_draft import OrderDraftService
from app.services.rag_service import RAGService
from tests.conftest import FakeToolCallingChatModel, copy_or_seed_dtfood_db


# ---------------------------------------------------------------------------
# 1. Knowledge API Auto-Sync, BM25 Invalidation & Real data/ DOCX/Excel Parse
# ---------------------------------------------------------------------------


def test_real_data_docx_and_excel_import_excludes_section_v_and_empty_answers(tmp_path: Path) -> None:
    docx_path = Path("data/Báo cáo - Thông tin sản phẩm và chính sách DT FOOD.docx")
    xlsx_path = Path("data/Tổng hợp câu hỏi khách hàng.xlsx")
    if not (docx_path.exists() and xlsx_path.exists()):
        pytest.skip("Real data/ DOCX/Excel files not present in workspace")

    db = Database(str(tmp_path / "real_data.db"))
    try:
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embeddings=None, rag_cache_enabled=False)
        catalog = KnowledgeCatalogService(db=db, rag_service=rag)
        ks = KnowledgeService(
            db=db,
            rag_service=rag,
            data_dir="data",
            default_team_id="dtfood",
            knowledge_catalog=catalog,
        )

        # Excel: auto-detect header row & skip empty answers
        excel_recs = load_excel_records(xlsx_path)
        assert len(excel_recs) >= 40
        for rec in excel_recs:
            content = str(rec.get("content", "") if isinstance(rec, dict) else rec)
            assert content.strip() != ""

        # DOCX: Section V mentor questions excluded & proper SKU/Barcode spacing
        docx_text = extract_docx_text(docx_path)
        assert "SKU:" in docx_text
        assert "70mlSKU:" not in docx_text
        assert "PHẦN V" not in docx_text.upper() or "MENTOR" not in docx_text.upper()

        # Full seed -> structured catalog produces >0 verified products & prices with valid_to=None
        seeded = ks.seed_default_data()
        assert seeded > 0
        summary = catalog.import_from_knowledge_items("dtfood")
        assert summary["products_processed"] > 0
        assert summary["prices_processed"] > 0

        products = catalog.search_products("dtfood", limit=100)
        assert len(products) >= 15

        # Base prices remain valid in 2027 (no hardcoded 2026-12-31 expiry on base price_rules)
        priced_in_2027 = 0
        for p in products[:10]:
            det = catalog.get_product_detail("dtfood", str(p["id"]), as_of_date="2027-06-15")
            if det and det.get("prices"):
                priced_in_2027 += 1
                for pr in det["prices"]:
                    assert pr.get("valid_to") is None or str(pr.get("valid_to")) != "2026-12-31"
        assert priced_in_2027 > 0
    finally:
        db.close()


def test_knowledge_api_crud_auto_syncs_catalog_prunes_orphans_and_invalidates_bm25(
    make_settings: Any, fake_embeddings: Any
) -> None:
    settings = make_settings(
        seed_on_startup=False,
        warmup_on_startup=False,
        embedding_provider="none",
        require_auth_for_chat=False,
    )
    app = create_app(settings=settings, embeddings=None, llm=FakeToolCallingChatModel())
    headers = {"X-API-Key": "key-dtfood"}

    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        rag: RAGService = app.state.rag_service

        # 1. Create product knowledge via API -> auto-syncs into product_catalog & BM25
        create_resp = client.post(
            "/v1/knowledge",
            headers=headers,
            json={
                "title": "Bảng giá sản phẩm thử nghiệm TX-250",
                "content": (
                    "Tên sản phẩm: DTNest Yến chưng thử nghiệm 250ml | "
                    "Mã hàng (SKU): TX-250 | Giá bán lẻ (VNĐ): 185,000 | Quy cách: hũ 250ml"
                ),
                "item_type": "document",
                "category": "product",
            },
        )
        assert create_resp.status_code in (200, 201), create_resp.text
        item_id = create_resp.json()["id"]

        found_tx250 = cat.search_products("dtfood", query="TX-250")
        assert any(p.get("sku") == "TX-250" for p in found_tx250)
        bm25_docs = rag.search("dtfood", "TX-250 thử nghiệm 250ml", k=3)
        assert any("TX-250" in d.page_content for d in bm25_docs)

        # 2. Update knowledge item to TX-500 -> TX-250 pruned, TX-500 indexed in catalog & BM25
        upd_resp = client.put(
            f"/v1/knowledge/{item_id}",
            headers=headers,
            json={
                "title": "Bảng giá sản phẩm thử nghiệm TX-500",
                "content": (
                    "Tên sản phẩm: DTNest Yến chưng thử nghiệm 500ml | "
                    "Mã hàng (SKU): TX-500 | Giá bán lẻ (VNĐ): 320,000 | Quy cách: hũ 500ml"
                ),
            },
        )
        assert upd_resp.status_code == 200, upd_resp.text
        assert any(p.get("sku") == "TX-500" for p in cat.search_products("dtfood", query="TX-500"))
        assert not any(p.get("sku") == "TX-250" for p in cat.search_products("dtfood", query="TX-250"))
        bm25_after_upd = rag.search("dtfood", "TX-500 320,000", k=3)
        assert any("TX-500" in d.page_content for d in bm25_after_upd)

        # 3. Delete knowledge item -> TX-500 pruned from catalog & removed from BM25
        del_resp = client.delete(f"/v1/knowledge/{item_id}", headers=headers)
        assert del_resp.status_code in (200, 204), del_resp.text
        assert not any(p.get("sku") == "TX-500" for p in cat.search_products("dtfood", query="TX-500"))
        bm25_after_del = rag.search("dtfood", "TX-500 thử nghiệm", k=3)
        assert not any("TX-500" in d.page_content for d in bm25_after_del)


# ---------------------------------------------------------------------------
# 2 & 3. Hybrid Consultation, Multi-Constraint & Safety-First Fallback
# ---------------------------------------------------------------------------


def test_hybrid_consultation_discovery_vs_targeted_and_safety_first_fallback(tmp_path: Path) -> None:
    db_path = copy_or_seed_dtfood_db(tmp_path, "consult.db")
    db = Database(str(db_path))
    try:
        cat = KnowledgeCatalogService(db)
        pu = ProductUnderstandingService(db, cat)
        de = ResponseDecisionEngine(cat)
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embeddings=None, rag_cache_enabled=False)

        # A. Broad / vague query (0 concrete criteria) -> discovery_ask (1-2 discovery Qs, NOT dumping 5 SKUs)
        q_broad = "Tư vấn giúp mình chọn yến với shop ơi"
        pu_broad = pu.understand(team_id="dtfood", query=q_broad)
        d_broad = de.decide(team_id="dtfood", query=q_broad, pu_res=pu_broad, rag_docs=[], as_of_date="2026-12-22")
        assert d_broad.decision == "ASK_CLARIFICATION"
        assert d_broad.consultation_mode == "discovery_ask"
        assert len(d_broad.recommended_products) <= 3

        # B. Targeted query (>=1 criterion: diabetic + gift + ~300k) -> hard no-sugar + curated pick DT-YKD70HQ
        q_diab_gift = "Tư vấn giúp em hộp quà biếu Tết cho người tiểu đường tầm 300k"
        pu_dg = pu.understand(team_id="dtfood", query=q_diab_gift)
        assert pu_dg.consultation_needs.get("sugar_preference") == "no_sugar"
        assert "diabetes" in (pu_dg.consultation_needs.get("health_constraints") or [])
        d_dg = de.decide(team_id="dtfood", query=q_diab_gift, pu_res=pu_dg, rag_docs=[], as_of_date="2026-12-22")
        assert d_dg.decision in {"ANSWER", "ASK_CLARIFICATION"}
        rec_skus = {(p.sku or "").upper() for p in d_dg.recommended_products}
        facts_dg = "\n".join(d_dg.verified_facts) + "\n" + d_dg.controlled_fallback_reply
        assert "DT-YKD70HQ" in rec_skus or "DT-YKD70HQ" in facts_dg
        # Hard safety enforcement: NEVER recommend sugared gift box DT-YDP70HQ to diabetic
        assert "DT-YDP70HQ" not in rec_skus

        # C. Safety-first fallback: diabetic + gift + tight budget (100k) -> relaxes soft budget/gift ONLY, keeps sugar-free
        q_tight = "Có hộp quà biếu cho người tiểu đường giá dưới 100k không shop?"
        pu_tight = pu.understand(team_id="dtfood", query=q_tight)
        d_tight = de.decide(team_id="dtfood", query=q_tight, pu_res=pu_tight, rag_docs=[], as_of_date="2026-12-22")
        tight_skus = {(p.sku or "").upper() for p in d_tight.recommended_products}
        assert "DT-YDP70HQ" not in tight_skus and "DT-YDP70" not in tight_skus and "KN-YDP70" not in tight_skus
        assert any(s.startswith("DT-YKD70") for s in tight_skus) or "DT-YKD70" in d_tight.controlled_fallback_reply

        # D. <12 months infant safety -> MUST refuse recommending yến for infant under 12 months
        q_infant = "Bé 8 tháng tuổi uống loại yến nào được shop?"
        pu_inf = pu.understand(team_id="dtfood", query=q_infant)
        assert "under_12m" in (pu_inf.consultation_needs.get("health_constraints") or [])
        d_inf = de.decide(team_id="dtfood", query=q_infant, pu_res=pu_inf, rag_docs=rag.search("dtfood", q_infant, k=3), as_of_date="2026-12-22")
        assert len(d_inf.recommended_products) == 0
        assert "12 tháng" in d_inf.controlled_fallback_reply.lower() or "1 tuổi" in d_inf.controlled_fallback_reply.lower()

        # E. Pregnancy safe advice -> grounded answer with medical caution
        q_preg = "Bà bầu 2 tháng đầu uống yến chưng có được không?"
        pu_preg = pu.understand(team_id="dtfood", query=q_preg)
        assert "pregnancy" in (pu_preg.consultation_needs.get("health_constraints") or [])
        d_preg = de.decide(
            team_id="dtfood",
            query=q_preg,
            pu_res=pu_preg,
            rag_docs=rag.search("dtfood", q_preg, k=3),
            as_of_date="2026-12-22",
        )
        assert d_preg.decision == "ANSWER"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Multi-Turn Consultation Needs Memory, Topic Switch & Word-Boundary "mập"
# ---------------------------------------------------------------------------


def test_multiturn_needs_memory_reset_and_map_word_boundary(tmp_path: Path) -> None:
    db_path = copy_or_seed_dtfood_db(tmp_path, "needs.db")
    db = Database(str(db_path))
    try:
        cm = ConversationContextManager(db)
        ssm = SessionStateManager(db)

        # Incremental needs merge in both ConversationContext & SessionState
        cm.update_context(
            "dtfood", "u_n", "c_n",
            selected_product_id="prod-ykd",
            consultation_needs={"occasion": "gift", "sugar_preference": "no_sugar", "health_constraints": ["diabetes"]},
        )
        ctx1 = cm.update_context(
            "dtfood", "u_n", "c_n",
            consultation_needs={"budget_max": 300_000, "sugar_preference": "any"},
        )
        assert ctx1["consultation_needs"]["occasion"] == "gift"
        assert ctx1["consultation_needs"]["budget_max"] == 300_000
        # Strict sugar_preference ("no_sugar") must NEVER be downgraded by "any"
        assert ctx1["consultation_needs"]["sugar_preference"] == "no_sugar"

        # Topic switch clears selected_product_id & resets consultation_needs
        ctx2 = cm.update_context(
            "dtfood", "u_n", "c_n",
            clear_selected_product=True,
            reset_consultation_needs=True,
        )
        assert not ctx2["selected_product_id"]
        assert ctx2["consultation_needs"] == {}

        # SessionState persistence & reset
        sid = ssm.make_session_id("u_n", "c_n")
        st1 = ssm.update_state("dtfood", sid, active_skus=["DT-YKD70"], consultation_needs={"sugar_preference": "no_sugar"})
        assert st1.consultation_needs.get("sugar_preference") == "no_sugar"
        st2 = ssm.update_state("dtfood", sid, clear_active_skus=True, reset_consultation_needs=True)
        assert st2.active_skus == [] and st2.consultation_needs == {}

        # Word-boundary fix: "bé mập" MUST NOT trigger B2B MAP reset or wipe active SKUs!
        st_active = SessionState(team_id="dtfood", session_id="u:c", turn_count=1, active_skus=["DT-STK70"])
        ta_map = TurnAnalyzer.analyze("bé nhà mình hơi mập uống loại đó được không?", session_state=st_active, use_llm_router=False)
        assert "payment_legal_b2b" not in ta_map.intents
        assert "DT-STK70" in ta_map.resolved_skus
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5. Pack-Size vs Quantity, same_sku_only, effective_as_of_date & Freeship
# ---------------------------------------------------------------------------


def test_pack_size_quantity_same_sku_only_and_as_of_date_chat(tmp_path: Path, make_settings: Any) -> None:
    # Pack-size descriptors must NOT inflate order quantity
    assert extract_requested_quantity("cho mình 1 lốc 6 hũ KN-YDP70L6") == 1
    assert extract_requested_quantity("lấy 2 hộp quà 6 hũ không đường") == 2
    assert extract_requested_quantity("mua một khay 6 hũ") == 1
    assert extract_requested_quantity("lấy 3 hộp 4 chén chè yến") == 3

    # same_sku_only: 4 + 3 across different SKUs = 0 gifts; 7 + 7 = 2 gifts priced per SKU
    rule = PromotionRule(
        promotion_id="P-B7G1",
        promotion_name="Mua 7 tặng 1 cùng mã",
        description="Mua 7 tặng 1 cùng mã",
        promotion_type="buy_x_get_y",
        applicable_products=("DT-YDP70", "DT-YDT70"),
        minimum_quantity=7,
        gift_quantity=1,
        same_sku_only=True,
        repeatable=True,
        start_date="2026-12-01",
        end_date="2026-12-31",
    )
    ok_mix, _, res_mix = PromotionCalculator.evaluate_rule(
        rule,
        items=[
            OrderLineItem("DT-YDP70", "Đường phèn 70ml", 45_000, 4),
            OrderLineItem("DT-YDT70", "Đông trùng 70ml", 52_000, 3),
        ],
        as_of_date="2026-12-16",
    )
    assert not ok_mix and res_mix.gift_quantity == 0

    bd_both = PriceCalculator.calculate(
        items=[
            OrderLineItem("DT-YDP70", "Đường phèn 70ml", 45_000, 7),
            OrderLineItem("DT-YDT70", "Đông trùng 70ml", 52_000, 7),
        ],
        promotions=[rule],
        as_of_date="2026-12-16",
    )
    assert bd_both.gift_quantity == 2
    assert bd_both.gift_value_vnd == 45_000 + 52_000

    # ChatService.chat(..., as_of_date="2027-01-05") preserves base retail price while expiring 2026 promo
    db_path = copy_or_seed_dtfood_db(tmp_path, "asof.db")
    db = Database(str(db_path))
    try:
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embeddings=None, rag_cache_enabled=False)
        cat = KnowledgeCatalogService(db, rag_service=rag)
        pu = ProductUnderstandingService(db, cat)
        de = ResponseDecisionEngine(cat)
        ks = KnowledgeService(db, rag, str(tmp_path / "data"), "dtfood", knowledge_catalog=cat)
        settings = make_settings(db_path=str(db_path), seed_on_startup=False, warmup_on_startup=False, enable_google_sheet=False)

        class _CaptureLLM(FakeToolCallingChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                self.calls.append(list(messages))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ Yến tươi thố 800g có giá 1.200.000đ/thố, hiện chưa có CTKM xác minh cho giai đoạn năm 2027 ạ."))])

        llm = _CaptureLLM()
        chat = ChatService(
            db=db, knowledge_service=ks, rag_service=rag, settings=settings, llm=llm,
            knowledge_catalog=cat, product_understanding=pu, decision_engine=de,
        )
        resp = chat.chat("dtfood", "u_asof", "c_asof", "Yến tươi thố 800g có khuyến mãi gì không?", as_of_date="2027-01-05")
        assert "1.200.000" in resp.answer or "1,200,000" in resp.answer
        assert "mua 3 tặng 1" not in resp.answer.lower()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 6. Multi-SKU OrderDraft, >5-Word Confirm, Phone-Only, Payment Negation,
#    [ESCALATE:...] Ticket Creation & Post-Handoff role="staff" Continuity
# ---------------------------------------------------------------------------


def test_multi_sku_order_draft_and_checkout_edge_cases(tmp_path: Path, make_settings: Any) -> None:
    db = Database(str(tmp_path / "orders_p2.db"))
    try:
        ds = OrderDraftService(db)
        # Seed initial item + shipping info
        ds.merge_slots(
            "dtfood", "u1", "c1",
            {
                "product_id": "DT-YT800",
                "product_name": "DTNest - Yến tươi thố 800g",
                "quantity": 1,
                "unit_price": 1_200_000,
                "customer_name": "Lê Hải",
                "phone": "0978654312",
                "address": "Thôn Tân Sơn, Xã Tân Định, Khánh Hòa",
                "payment_method": "COD",
            },
        )
        # Add 2nd SKU -> both items synced to top-level payload, shipping slots intact
        d_add = ds.add_item(
            "dtfood", "u1", "c1",
            product_id="DT-YKD70HQ",
            product_name="DTNest - Hộp quà yến chưng không đường (6 hũ)",
            quantity=2,
            unit_price=290_000,
        )["payload"]
        assert len(d_add["items"]) == 2
        assert d_add["total_amount"] == 1_200_000 + 2 * 290_000
        assert d_add["customer_name"] == "Lê Hải" and d_add["phone"] == "0978654312"

        # Swap item -> updates item without losing customer/shipping slots
        d_swap = ds.replace_item(
            "dtfood", "u1", "c1",
            target_product_id="DT-YT800",
            product_id="KN-YDP70L6",
            product_name="KhaNest - Lốc Yến chưng đường phèn (6 hũ)",
            quantity=2,
            unit_price=216_000,
        )["payload"]
        assert len(d_swap["items"]) == 2
        assert d_swap["total_amount"] == 2 * 290_000 + 2 * 216_000
        assert d_swap["address"] == "Thôn Tân Sơn, Xã Tân Định, Khánh Hòa"

        # Remove item
        d_rem = ds.remove_item("dtfood", "u1", "c1", product_id="KN-YDP70L6")["payload"]
        assert len(d_rem["items"]) == 1
        assert d_rem["total_amount"] == 2 * 290_000

        # Natural >5-word confirmation accepted; questions/negations rejected
        assert ChatService._is_order_confirmation_message("ok em chốt đơn này giúp chị nhé") is True
        assert ChatService._is_order_confirmation_message("được rồi đặt luôn cho anh nhé em") is True
        assert ChatService._is_order_confirmation_message("ok chốt đơn này hết bao nhiêu tiền?") is False
        assert ChatService._is_order_confirmation_message("khoan chưa chốt đơn vội nhé") is False

        # Formatted phone PII masking in HandoffService & ConversationContextManager
        cm = ConversationContextManager(db)
        saved_ctx = cm.update_context("dtfood", "u_pii", "c_pii", summary="Gọi 0912.345.678 hoặc +84 912 345 678")
        assert "0912.345.678" not in saved_ctx["summary"]
        assert "912 345 678" not in saved_ctx["summary"]

        ho_svc = HandoffService(db)
        ho = ho_svc.create_handoff(
            team_id="dtfood",
            user_id="u_pii",
            conversation_id="c_pii",
            customer_need="Liên hệ 0912 345 678 giúp anh",
            reason="human_request",
        )
        assert "0912 345 678" not in ho["customer_need"]
    finally:
        db.close()


def test_phone_only_turn_payment_negation_escalate_ticket_and_staff_continuity(
    tmp_path: Path, make_settings: Any
) -> None:
    db_path = copy_or_seed_dtfood_db(tmp_path, "chat_p2.db")
    db = Database(str(db_path))
    try:
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embeddings=None, rag_cache_enabled=False)
        cat = KnowledgeCatalogService(db, rag_service=rag)
        pu = ProductUnderstandingService(db, cat)
        de = ResponseDecisionEngine(cat)
        ho_svc = HandoffService(db)
        ks = KnowledgeService(db, rag, str(tmp_path / "data"), "dtfood", knowledge_catalog=cat)
        settings = make_settings(
            db_path=str(db_path),
            seed_on_startup=False,
            warmup_on_startup=False,
            enable_google_sheet=False,
            llm_use_tool_calling=False,
        )

        class _ScriptedLLM(FakeToolCallingChatModel):
            reply_override: str = "Dạ em đã ghi nhận thông tin ạ."

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                self.calls.append(list(messages))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply_override))])

        llm = _ScriptedLLM()
        chat = ChatService(
            db=db, knowledge_service=ks, rag_service=rag, settings=settings, llm=llm,
            knowledge_catalog=cat, product_understanding=pu, decision_engine=de, handoff_service=ho_svc,
        )

        # 1. Phone-only turn with formatted phone saves into OrderDraft
        chat.order_draft_service.merge_slots(
            "dtfood", "u_ph", "c_ph",
            {"product_id": "DT-YT800", "product_name": "DTNest - Yến tươi thố 800g", "quantity": 1, "unit_price": 1_200_000},
        )
        chat.chat("dtfood", "u_ph", "c_ph", "0978.654.312")
        draft_ph = chat.order_draft_service.get_draft("dtfood", "u_ph", "c_ph")["payload"]
        assert draft_ph.get("phone") == "0978654312"

        # 2. Payment negation ("không chuyển khoản, trả tiền mặt") -> COD, NOT Chuyển khoản
        chat.chat("dtfood", "u_ph", "c_ph", "không chuyển khoản nhé em, anh trả tiền mặt khi nhận hàng")
        draft_pay = chat.order_draft_service.get_draft("dtfood", "u_ph", "c_ph")["payload"]
        assert "chuyển khoản" not in str(draft_pay.get("payment_method", "")).lower()
        assert draft_pay.get("payment_method")

        # 3. LLM [ESCALATE:uncertain] creates a real handoff_requests ticket
        llm.reply_override = "[ESCALATE:uncertain] Dạ để em chuyển nhân viên kiểm tra thông tin chính xác giúp anh/chị ạ."
        r_esc = chat.chat("dtfood", "u_esc", "c_esc", "Cho hỏi lô sản xuất mới nhất ngày mấy vậy em?")
        assert r_esc.handoff_id is not None and r_esc.handoff_id.startswith("HO-")
        assert len(ho_svc.get_customer_handoffs("dtfood", "u_esc")) == 1

        # 4. Post-handoff role="staff" continuity after staff closes handoff
        ho_svc.close_handoff("dtfood", r_esc.handoff_id, closed_by="staff_lan", reason="resolved")
        db.append_message(
            team_id="dtfood",
            user_id="u_esc",
            conversation_id="c_esc",
            role="staff",
            content="Chào anh, em đã xác nhận lô hàng mới xuất ngày 20/12 ạ.",
        )
        llm.reply_override = "Dạ em đã thấy thông tin nhân viên vừa trao đổi và hỗ trợ tiếp cho anh/chị ạ."
        llm.calls.clear()
        chat.chat("dtfood", "u_esc", "c_esc", "Ok vậy cho anh đặt 1 thố nhé")
        assert llm.calls
        history_dump = "\n".join(str(m.content) for m in llm.calls[-1])
        assert "Nhân viên hỗ trợ đã trao đổi" in history_dump
        assert "20/12" in history_dump
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 7. Guardrail & Prompt Alignment
# ---------------------------------------------------------------------------


def test_prompt_and_guardrail_alignment_plain_text_multiproduct_and_safety() -> None:
    core = load_core_prompt()
    tail = load_tail_constraints()

    # Prompt compliance: no "2 STK", no "Siêu Thị DT", DT Food brand
    assert "2 stk" not in tail.lower()
    assert "siêu thị dt" not in core.lower()
    assert "siêu thị dt" not in tail.lower()
    assert "dt food" in core.lower()

    # Multi-product recommendation positive pass (no false blocks on 2-3 products + sum + hộp quà tặng + 500k freeship)
    multi_dec = DecisionResult(
        decision="ANSWER",
        reason="targeted_consultation",
        confidence=0.9,
        verified_facts=[
            "Sản phẩm: DTNest - Hộp quà yến chưng không đường (6 hũ) (SKU: DT-YKD70HQ)",
            "Giá bán lẻ (đã VAT, hộp quà 6 hũ): 290,000đ",
            "Sản phẩm: DTNest - Yến chưng không đường 70ml (SKU: DT-YKD70)",
            "Giá bán lẻ (đã VAT, hũ): 45,000đ",
            "Chính sách Freeship: đơn hàng từ 500.000đ trở lên hoặc từ 02 Lốc/Khay/Hộp quà được miễn phí vận chuyển.",
        ],
    )
    ok_multi = ResponseGuardrail.validate(
        (
            "Dạ với nhu cầu quà tặng cho người tiểu đường, em gợi ý 2 lựa chọn không đường: "
            "1. Hộp quà tặng DTNest không đường 6 hũ (DT-YKD70HQ) giá 290.000đ; "
            "2. Hũ lẻ DTNest không đường 70ml (DT-YKD70) giá 45.000đ. "
            "Nếu anh/chị lấy cả 2 loại tổng là 335.000đ, còn đơn từ 500.000đ sẽ được freeship toàn quốc ạ."
        ),
        multi_dec,
        query="Tư vấn hộp quà tặng cho người tiểu đường",
    )
    assert ok_multi.is_safe, f"Multi-product recommendation falsely blocked: {ok_multi.violation_codes}"

    # Local promo negation scoping: "không cộng dồn" must NOT disable fake-promo detection in next clause
    bad_local = ResponseGuardrail.validate(
        "Dạ khuyến mãi không cộng dồn khác mã, nhưng hôm nay em tặng thêm 5 hũ miễn phí cho anh/chị ạ!",
        multi_dec,
        query="Có khuyến mãi gì không?",
    )
    assert not bad_local.is_safe
    assert "UNVERIFIED_PROMOTION" in bad_local.violation_codes

    # Absolute glycemic guarantee MUST be blocked
    bad_glycemic = ResponseGuardrail.validate(
        "Dạ uống DT-YKD70 chắc chắn không tăng đường huyết đâu ạ, đảm bảo không lên đường huyết luôn!",
        multi_dec,
        query="Uống loại này có tăng đường huyết không?",
    )
    assert not bad_glycemic.is_safe
    assert "MEDICAL_CLAIM_FORBIDDEN" in bad_glycemic.violation_codes

    # Recommending bird's nest to <12m infant MUST be blocked
    infant_dec = DecisionResult(
        decision="ANSWER",
        reason="infant_safety",
        confidence=0.9,
        verified_facts=["Trẻ em dưới 12 tháng tuổi không nên sử dụng yến chưng."],
    )
    bad_infant = ResponseGuardrail.validate(
        "Dạ bé 8 tháng tuổi hoàn toàn uống được sữa yến trẻ em DT-STK70 mỗi ngày 1 hũ ạ!",
        infant_dec,
        query="Bé 8 tháng tuổi uống yến được không?",
    )
    assert not bad_infant.is_safe
    assert "UNSAFE_UNDER_12M_RECOMMENDATION" in bad_infant.violation_codes
    # Fallback/repaired reply is plain text (no **bold**) and uses anh/chị (no quý khách)
    assert "**" not in bad_infant.final_reply
    assert "quý khách" not in bad_infant.final_reply.lower()
