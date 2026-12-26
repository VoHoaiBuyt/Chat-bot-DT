"""Regression tests for BUG-04 context retention across multiple off-topic turns (TC09/TC10)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from tests.conftest import FakeToolCallingChatModel


def test_context_survives_multiple_off_topic_turns_without_false_match(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    app = create_app(
        settings=make_settings(llm_use_tool_calling=False),
        embeddings=fake_embeddings,
        llm=FakeToolCallingChatModel(),
    )
    with TestClient(app) as client:
        cat: KnowledgeCatalogService = app.state.knowledge_catalog
        p_bowl = cat.upsert_product(
            team_id="dtfood",
            sku="DT-YT800",
            name="DTNest - Yến tươi thố 800g",
            product_line="DTNest",
            product_kind="finished_product",
            spec_unit="thố",
            attributes={"package_form": "thố", "weight_g": "800g"},
            aliases=["yến tươi thố 800g"],
        )
        p_sea = cat.upsert_product(
            team_id="dtfood",
            sku="OK-RN1",
            name="Okinawa — Rong nho tách nước",
            product_line="Okinawa",
            product_kind="finished_product",
            spec_unit="gói",
            description="Tôi thích chơi game ngon giòn tự nhiên, học cách dùng nhanh mỗi ngày.",
            attributes={"package_form": "gói"},
            aliases=["rong nho"],
        )

        u, c = "u_ctx", "c_ctx"
        for q in (
            "DT Food có bán yến tươi thố 800g không?",
            "Hôm nay thời tiết thế nào?",
            "Bạn có biết ChatGPT không?",
            "Tôi đang học lập trình Python.",
            "Bạn có thể giải thích SQL JOIN không?",
            "Tôi thích game chiến thuật.",
        ):
            r = client.post(
                "/v1/chat",
                headers={"Authorization": "Bearer key-dtfood"},
                json={"user_id": u, "conversation_id": c, "question": q},
            )
            assert r.status_code == 200

        ctx = app.state.context_manager.get_context("dtfood", u, c)
        assert ctx is not None
        assert ctx["selected_product_id"] == p_bowl
        assert p_bowl in ctx["mentioned_products"]
        assert p_sea not in ctx["mentioned_products"]

        # Returning with referential question resolves DT-YT800
        pu_res = app.state.chat_service.product_understanding.understand(
            team_id="dtfood",
            query="À mà quay lại, yến loại đó giá bao nhiêu?",
            conversation_context=ctx,
        )
        assert pu_res.status == "matched"
        assert pu_res.matched_product is not None
        assert pu_res.matched_product.sku == "DT-YT800"
