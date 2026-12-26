from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.db import Database
from app.main import create_app
from app.services.consultation import (
    KnowledgeCatalogService,
    ProductUnderstandingService,
    ResponseDecisionEngine,
)
from tests.conftest import FakeToolCallingChatModel


def _build_stage4_env(tmp_path: Path):
    db = Database(str(tmp_path / "s4.db"))
    cat = KnowledgeCatalogService(db=db)
    p_bowl = cat.upsert_product(
        team_id="dtfood", name="DTNest - Yến tươi thố 800g", sku="DT-YT800",
        product_kind="finished_product", product_line="DTNest", spec_unit="18 Thố/Thùng",
        description="Sợi yến tươi nguyên chất 20%", attributes={"package_form": "thố"},
        aliases=["Yến tươi thố 800g", "thố"], source_ref="doc#1",
    )
    cat.upsert_price_rule(
        team_id="dtfood", product_id=p_bowl, price_type="retail_vat",
        spec_unit="thố", amount_vnd=1_200_000, valid_from="2026-12-01", valid_to="2026-12-31",
        source_ref="doc#1",
    )
    cat.upsert_promotion(
        team_id="dtfood", title="CTKM T12/2026 - DT-YT800", description="Mua 3 tặng 1",
        product_id=p_bowl, conditions="Mua 3 tặng 1", valid_from="2026-12-01", valid_to="2026-12-31",
        source_ref="doc#1",
    )
    cat.upsert_promotion(
        team_id="dtfood", title="CTKM Hết Hạn T10", description="Giảm 20%",
        product_id=p_bowl, conditions="Giảm 20%", valid_from="2026-10-01", valid_to="2026-10-31",
        source_ref="doc#1",
    )
    p_jar = cat.upsert_product(
        team_id="dtfood", name="DTNest - Yến chưng đường phèn 70ml", sku="DT-YDP70",
        product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
        description="Yến chưng đường phèn 70ml", attributes={"package_form": "hũ"},
        aliases=["DTNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
    )
    p_kn = cat.upsert_product(
        team_id="dtfood", name="KhaNest - Yến chưng đường phèn 70ml", sku="KN-YDP70",
        product_kind="finished_product", product_line="KhaNest", spec_unit="90 Hũ/Thùng",
        description="KhaNest 3,6g yến tươi", attributes={"package_form": "hũ"},
        aliases=["KhaNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
    )
    p_gs = cat.upsert_product(
        team_id="dtfood", name="DTNest Đường phèn Nhân sâm 70ml", sku="DT-YS70",
        product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
        description="Yến chưng nhân sâm 70ml", attributes={"package_form": "hũ"},
        aliases=["yến nhân sâm"], source_ref="doc#1", verification_status="pending_verification",
    )
    cat.record_conflict(
        team_id="dtfood", entity_type="promotion", entity_ref="DT-YS70",
        conflict_reason="Chưa có trong bảng CTKM T12/2026",
        source_a="MUC_II", value_a="DT-YS70", source_b="MUC_III", value_b="none",
    )
    pu = ProductUnderstandingService(db=db, catalog=cat)
    de = ResponseDecisionEngine(catalog=cat)
    return db, cat, pu, de, p_bowl, p_jar, p_kn


def test_20_decision_engine_scenarios(tmp_path: Path) -> None:
    db, cat, pu, de, p_bowl, p_jar, p_kn = _build_stage4_env(tmp_path)
    try:
        rag_doc = [Document(page_content="Chính sách giao hàng toàn quốc 24-48h.", metadata={"title": "Policy"})]

        # 1. Full data -> ANSWER
        r1 = pu.understand(team_id="dtfood", query="DT-YT800 giá bao nhiêu")
        d1 = de.decide(team_id="dtfood", query="DT-YT800 giá bao nhiêu", pu_res=r1, rag_docs=rag_doc, as_of_date="2026-12-16")
        assert d1.decision == "ANSWER" and any("1,200,000đ" in f for f in d1.verified_facts)

        # 2. Missing data -> PARTIAL_ANSWER
        r2 = pu.understand(team_id="dtfood", query="mì tôm yến")
        d2 = de.decide(team_id="dtfood", query="mì tôm yến", pu_res=r2)
        assert d2.decision == "PARTIAL_ANSWER" and d2.never_conclude_not_sold is True

        # 3 & 4. Ambiguous / Multiple matches -> ASK_CLARIFICATION
        r3 = pu.understand(team_id="dtfood", query="có bán yến tươi không?")
        assert de.decide(team_id="dtfood", query="có bán yến tươi không?", pu_res=r3).decision == "ASK_CLARIFICATION"
        r4 = pu.understand(team_id="dtfood", query="hũ 70ml")
        assert de.decide(team_id="dtfood", query="hũ 70ml", pu_res=r4).decision == "ASK_CLARIFICATION"

        # 5 & 6. Verified price vs Missing price (DT-YDP70 has no price seeded) -> ANSWER vs PARTIAL_ANSWER
        assert d1.decision == "ANSWER" and d1.source_refs
        r6 = pu.understand(team_id="dtfood", query="DT-YDP70 giá bao nhiêu")
        d6 = de.decide(team_id="dtfood", query="DT-YDP70 giá bao nhiêu", pu_res=r6)
        assert d6.decision == "PARTIAL_ANSWER" and "giá bán xác minh" in d6.missing_information

        # 7 & 8. Active promo (Dec) vs Expired promo (Jan)
        r7 = pu.understand(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không")
        d7 = de.decide(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không", pu_res=r7, as_of_date="2026-12-16")
        assert d7.decision == "ANSWER" and any("Mua 3 tặng 1" in f for f in d7.verified_facts)
        assert not any("T10" in f for f in d7.verified_facts)

        d8 = de.decide(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không", pu_res=r7, as_of_date="2027-01-10")
        assert d8.decision == "PARTIAL_ANSWER"

        # 9 & 10. Product with conflict / pending verification on requested promo
        r9 = pu.understand(team_id="dtfood", query="DT-YS70 có khuyến mãi gì")
        d9 = de.decide(team_id="dtfood", query="DT-YS70 có khuyến mãi gì", pu_res=r9, as_of_date="2026-12-16")
        assert d9.decision == "PARTIAL_ANSWER" and "chờ nhân viên xác minh" in d9.controlled_fallback_reply

        # 11. Yến tươi thô -> never conclude not sold
        r11 = pu.understand(team_id="dtfood", query="Yến tươi thô ấy")
        d11 = de.decide(team_id="dtfood", query="Yến tươi thô ấy", pu_res=r11)
        assert d11.decision == "PARTIAL_ANSWER" and d11.never_conclude_not_sold is True

        # 12 & 13. Yến chưng thố & follow-up price from context
        r12 = pu.understand(team_id="dtfood", query="thố 800g")
        assert de.decide(team_id="dtfood", query="thố 800g", pu_res=r12, as_of_date="2026-12-16").decision == "ANSWER"
        r13 = pu.understand(team_id="dtfood", query="loại đó giá bao nhiêu", conversation_context={"selected_product_id": p_bowl})
        d13 = de.decide(team_id="dtfood", query="loại đó giá bao nhiêu", pu_res=r13, as_of_date="2026-12-16")
        assert d13.decision == "ANSWER" and any("1,200,000đ" in f for f in d13.verified_facts)

        # 14. Return policy with NO RAG docs -> PARTIAL_ANSWER (no fabricated policy)
        d14 = de.decide(team_id="dtfood", query="Chính sách đổi trả thế nào?", pu_res=None, rag_docs=[])
        assert d14.decision == "PARTIAL_ANSWER"

        # 15 & 16. Complaint & Human request -> HANDOFF (never claims human accepted)
        d15 = de.decide(team_id="dtfood", query="Hàng giao bị bể vỡ, tôi muốn khiếu nại", pu_res=None)
        assert d15.decision == "HANDOFF"
        d16 = de.decide(team_id="dtfood", query="Cho tôi gặp nhân viên tư vấn", pu_res=None)
        assert d16.decision == "HANDOFF"
        assert "đã tiếp nhận" not in d16.controlled_fallback_reply.lower()

        # 17. Partial question (product known, price missing)
        assert d6.decision == "PARTIAL_ANSWER"

        # 20. Topic shift mid-conversation (bowl -> KhaNest)
        r20 = pu.understand(team_id="dtfood", query="KhaNest đường phèn 70ml", conversation_context={"selected_product_id": p_bowl})
        d20 = de.decide(team_id="dtfood", query="KhaNest đường phèn 70ml", pu_res=r20)
        assert d20.matched_product is not None and d20.matched_product.product_id == p_kn
    finally:
        db.close()


def test_guardrail_blocks_hallucinated_price_fake_handoff_and_not_sold_in_chat(
    make_settings, fake_embeddings
) -> None:
    # 18 & 19 + LLM hallucination guardrail in ChatService
    class _HallucinatingLLM(FakeToolCallingChatModel):
        mode: str = "fake_price"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            if self.mode == "fake_price":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ sản phẩm này giá 999.000đ ạ!"))])
            if self.mode == "fake_handoff":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Nhân viên đã tiếp nhận yêu cầu của anh/chị rồi ạ."))])
            if self.mode == "not_sold":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ công ty không bán yến tươi thô ạ."))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="DT Food xin chào quý khách ạ!"))])

    llm = _HallucinatingLLM()
    app = create_app(
        settings=make_settings(llm_use_tool_calling=False),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as c:
        cat: KnowledgeCatalogService = c.app.state.knowledge_catalog
        cat.upsert_product(
            team_id="dtfood", name="DTNest - Yến chưng đường phèn 70ml", sku="DT-YDP70",
            product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
            attributes={"package_form": "hũ"}, aliases=["DT-YDP70"], source_ref="doc#1",
        )

        # Hallucinated price when DB has no price -> blocked by guardrail!
        llm.mode = "fake_price"
        r_price = c.post("/v1/chat", json={"user_id": "u1", "conversation_id": "c1", "question": "DT-YDP70 giá bao nhiêu?"})
        assert "999.000" not in r_price.json()["answer"]

        # Fake human acceptance on handoff -> blocked by guardrail!
        llm.mode = "fake_handoff"
        r_hoff = c.post("/v1/chat", json={"user_id": "u2", "conversation_id": "c2", "question": "Cho tôi gặp nhân viên"})
        assert "đã tiếp nhận" not in r_hoff.json()["answer"].lower()

        # Concluding "không bán" for raw nest -> blocked by guardrail!
        llm.mode = "not_sold"
        r_raw = c.post("/v1/chat", json={"user_id": "u3", "conversation_id": "c3", "question": "Yến tươi thô giá sao?"})
        assert "không bán" not in r_raw.json()["answer"].lower()

        # 18 & 19: Greeting & thanks small-talk still work smoothly
        llm.mode = "greeting"
        r_g = c.post("/v1/chat", json={"user_id": "u4", "conversation_id": "c4", "question": "helo shop"})
        assert r_g.status_code == 200
        assert (
            c.post(
                "/v1/chat",
                headers={"X-Visitor-Token": r_g.json()["session_token"]},
                json={"user_id": "u4", "conversation_id": "c4", "question": "cảm ơn shop nhé"},
            ).status_code
            == 200
        )
