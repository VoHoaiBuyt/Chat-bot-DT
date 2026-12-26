from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.db import Database
from app.main import create_app
from app.services.consultation import ConversationContextManager, KnowledgeCatalogService
from app.services.queue import MessengerDispatcher, MessengerQueueStore, MessengerQueueWorker
from tests.conftest import FakeToolCallingChatModel


def test_context_crud_ttl_corruption_and_isolation(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "ctx.db"))
    try:
        cm = ConversationContextManager(db, default_ttl_hours=6.0)

        # Save & read for user_1 in dtfood
        saved = cm.update_context(
            "dtfood", "user_1", "conv_1",
            current_intent="product_inquiry",
            current_topic="DTNest Yến tươi thố 800g",
            mentioned_products=["prod-1"],
            selected_product_id="prod-1",
            summary="Hỏi thố 800g số 0399181878",
            last_interaction_state="matched",
        )
        assert "[SĐT]" in saved["summary"]
        assert "0399181878" not in saved["summary"]

        # Team & User isolation
        assert cm.get_context("team_b", "user_1", "conv_1") is None
        assert cm.get_context("dtfood", "user_2", "conv_1") is None
        got = cm.get_context("dtfood", "user_1", "conv_1")
        assert got is not None and got["selected_product_id"] == "prod-1"

        # Corrupt JSON resilience
        with db._lock:
            conn = db._connect()
            try:
                conn.execute(
                    "UPDATE conversation_contexts SET mentioned_products_json='BAD_JSON', pending_questions_json='{' WHERE user_id='user_1'"
                )
                conn.commit()
            finally:
                db._close_conn(conn)
        got_corrupt = cm.get_context("dtfood", "user_1", "conv_1")
        assert got_corrupt is not None
        assert got_corrupt["mentioned_products"] == []
        assert got_corrupt["pending_questions"] == []

        # TTL expiration: expired context is never returned
        expired_iso = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
        with db._lock:
            conn = db._connect()
            try:
                conn.execute("UPDATE conversation_contexts SET expires_at = ?", (expired_iso,))
                conn.commit()
            finally:
                db._close_conn(conn)
        assert cm.get_context("dtfood", "user_1", "conv_1") is None
        assert cm.clear_expired_contexts() == 1
    finally:
        db.close()


def _seed_structured_catalog(cat: KnowledgeCatalogService) -> None:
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
    cat.upsert_product(
        team_id="dtfood", name="Okinawa - Rong nho tách nước 100g", sku="DT-RT100",
        product_kind="raw_material", product_line="Okinawa / Thạch", spec_unit="50 Túi/Thùng",
        description="Rong nho tách nước 90%", attributes={"package_form": "túi/gói"},
        aliases=["rong nho", "rong nho tách nước"], source_ref="doc#1",
    )
    cat.record_conflict(
        team_id="dtfood", entity_type="product", entity_ref="DT-YT800",
        conflict_reason="Mã Barcode khác nhau giữa Mục II và Mục III",
        source_a="MUC_II", value_a="8936150492261", source_b="MUC_III", value_b="8938548844386",
    )


def test_chat_service_product_understanding_and_context_integration(
    make_settings, fake_embeddings, monkeypatch
) -> None:
    llm = FakeToolCallingChatModel()
    app = create_app(
        settings=make_settings(enable_messenger=True, page_access_token="tok"),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as c:
        cat: KnowledgeCatalogService = c.app.state.knowledge_catalog
        cm: ConversationContextManager = c.app.state.context_manager
        _seed_structured_catalog(cat)

        auth_headers = {"Authorization": "Bearer key-dtfood"}
        # A. Fresh nest ambiguity -> raw clarification
        r_a1 = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ua", "conversation_id": "ca", "question": "Có bán yến tươi không?"})
        assert r_a1.status_code == 200
        assert cm.get_context("dtfood", "ua", "ca")["last_interaction_state"] == "ambiguous"

        r_a2 = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ua", "conversation_id": "ca", "question": "Yến tươi thô ấy."})
        assert r_a2.status_code == 200
        assert cm.get_context("dtfood", "ua", "ca")["last_interaction_state"] == "not_found_in_verified_catalog"
        assert "TUYỆT ĐỐI KHÔNG tự kết luận công ty không kinh doanh" in str(llm.calls[-1][0].content)

        # B. Follow-up reference: "Có loại thố không?" -> "Loại đó giá bao nhiêu?"
        r_b1 = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ub", "conversation_id": "cb", "question": "Có loại thố không?"})
        assert r_b1.status_code == 200
        ctx_b1 = cm.get_context("dtfood", "ub", "cb")
        assert ctx_b1["last_interaction_state"] == "matched"
        bowl_id = ctx_b1["selected_product_id"]
        assert bowl_id

        r_b2 = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ub", "conversation_id": "cb", "question": "Loại đó giá bao nhiêu?"})
        assert r_b2.status_code == 200
        sys_b2 = str(llm.calls[-1][0].content)
        assert "DT-YT800" in sys_b2
        assert "1,200,000đ" in sys_b2
        assert "LƯU Ý XÁC MINH" in sys_b2  # Pending conflict is surfaced, never ignored!

        # C. Topic shift: bowl -> rong nho
        r_c = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ub", "conversation_id": "cb", "question": "Còn rong nho thì sao?"})
        assert r_c.status_code == 200
        ctx_c = cm.get_context("dtfood", "ub", "cb")
        assert ctx_c["selected_product_id"] != bowl_id
        assert "Rong nho" in ctx_c["current_topic"]

        # D. Missing context -> asks clarification
        r_d = c.post("/v1/chat", headers=auth_headers, json={"user_id": "ud", "conversation_id": "cd", "question": "Loại lúc nãy bao nhiêu tiền?"})
        assert r_d.status_code == 200
        assert cm.get_context("dtfood", "ud", "cd")["last_interaction_state"] == "missing_context"

        # E. Messenger consecutive messages via queue/debounce preserve context
        sent: list[str] = []

        class _Resp:
            status_code = 200
            text = "ok"

        monkeypatch.setattr(
            "app.services.integrations.messenger.requests.post",
            lambda url, params=None, json=None, headers=None, timeout=15: sent.append(json["message"]["text"]) or _Resp(),
        )
        store: MessengerQueueStore = c.app.state.messenger_queue_store
        store.enqueue(team_id="dtfood", sender_id="fb_u1", mid="m_seq_1", meta_timestamp=1000, payload={"text": "Có loại thố không?"})
        store.enqueue(team_id="dtfood", sender_id="fb_u1", mid="m_seq_2", meta_timestamp=2000, payload={"text": "Loại thố 800g ấy"})
        worker = MessengerQueueWorker(store, MessengerDispatcher(c.app.state.settings, c.app.state.chat_service))
        assert worker.process_once(ignore_debounce=True) == 1
        assert cm.get_context("dtfood", "fb_u1", "fb:fb_u1")["last_interaction_state"] == "matched"
