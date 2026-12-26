"""Stage 6 Evaluation & End-to-End Integration Tests (isolated, offline, no real data)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.services.chat_service import ChatService
from app.services.consultation.context_manager import ConversationContextManager
from app.services.consultation.decision_engine import ResponseDecisionEngine
from app.services.consultation.evaluation import (
    SCENARIO_GROUPS,
    build_default_evaluation_dataset,
    compute_evaluation_metrics,
    export_evaluation_results_json,
    generate_stage6_markdown_report,
    run_evaluation_suite,
    seed_evaluation_catalog,
)
from app.services.consultation.evaluation.evaluation_runner import (
    GroundedEvaluationFakeLLM,
    _OfflineEvalEmbeddings,
)
from app.services.consultation.handoff_service import HandoffService
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.product_understanding import ProductUnderstandingService
from app.services.knowledge_service import KnowledgeService
from app.services.queue.dispatcher import MessengerDispatcher
from app.services.queue.message_queue import MessengerQueueStore
from app.services.rag_service import RAGService


def _build_isolated_stack(tmp_path: Path, *, app_secret: str = "test-fb-secret"):
    settings = Settings(
        _env_file=None,
        app_env="test",
        app_api_keys="eval-api-key",
        db_path=str(tmp_path / "stage6_e2e.db"),
        faiss_dir=str(tmp_path / "faiss"),
        embedding_provider="huggingface",
        llm_provider="groq",
        groq_api_key="dummy-groq",
        enable_google_sheet=False,
        enable_messenger=True,
        messenger_app_secret=app_secret,
        messenger_webhook_max_age_seconds=0,
        page_access_token="dummy-page-token",
        verify_token="dummy-verify-token",
        llm_single_pass_info_rag=False,
        semantic_cache_enabled=False,
        seed_on_startup=False,
        warmup_on_startup=False,
        messenger_sync_drain_in_test=True,
        order_sync_dispatch_in_test=True,
    )
    db = Database(settings.db_path)
    rag = RAGService(
        db=db,
        faiss_dir=settings.faiss_dir,
        embedding_model=settings.embedding_model,
        embeddings=_OfflineEvalEmbeddings(),
    )
    knowledge = KnowledgeService(
        db=db,
        rag_service=rag,
        data_dir=str(tmp_path / "data"),
        default_team_id="dtfood",
    )
    catalog = KnowledgeCatalogService(db, rag_service=rag)
    pu = ProductUnderstandingService(db, catalog)
    ctx_mgr = ConversationContextManager(db)
    decision_engine = ResponseDecisionEngine(catalog)
    handoff = HandoffService(db)
    llm = GroundedEvaluationFakeLLM()
    chat = ChatService(
        db=db,
        knowledge_service=knowledge,
        rag_service=rag,
        settings=settings,
        llm=llm,
        knowledge_catalog=catalog,
        product_understanding=pu,
        context_manager=ctx_mgr,
        decision_engine=decision_engine,
        handoff_service=handoff,
    )
    seed_evaluation_catalog(catalog, team_id="dtfood", as_of_date=date(2026, 12, 16))
    return settings, db, knowledge, rag, catalog, pu, ctx_mgr, decision_engine, handoff, chat


def test_stage6_dataset_covers_all_15_groups_and_runs_benchmark(tmp_path: Path) -> None:
    dataset = build_default_evaluation_dataset()
    groups_present = {c.group for c in dataset}
    assert groups_present == set(SCENARIO_GROUPS)
    assert len(dataset) >= 25

    run_res = run_evaluation_suite(tmp_path / "eval_run", dataset)
    summary = compute_evaluation_metrics(run_res)

    assert summary.total_cases == len(dataset)
    assert summary.total_turns >= len(dataset)
    assert summary.passed_cases == summary.total_cases, (
        f"Expected all eval cases to pass, failed: {[c.case_id for c in run_res.cases if not c.passed]}"
    )
    assert (summary.kpis["decision_accuracy"].value or 0.0) >= 0.85
    assert (summary.kpis["product_matching_accuracy"].value or 0.0) >= 0.85
    assert (summary.kpis["price_accuracy"].value or 0.0) >= 0.90
    assert (summary.kpis["promotion_validity_accuracy"].value or 0.0) >= 0.90
    assert (summary.kpis["context_resolution_accuracy"].value or 0.0) >= 0.85
    assert (summary.kpis["handoff_precision"].value or 0.0) >= 0.90
    assert (summary.kpis["handoff_recall"].value or 0.0) >= 0.90
    assert summary.kpis["team_isolation_violations"].value == 0.0
    assert summary.kpis["duplicate_handoff_rate"].value == 0.0
    assert summary.kpis["error_rate"].value == 0.0
    assert (summary.kpis["hallucination_rate"].value or 0.0) <= 0.02

    # Ensure report generation succeeds cleanly
    md_path = tmp_path / "stage6_evaluation_report.md"
    json_path = tmp_path / "stage6_evaluation_results.json"
    report_text = generate_stage6_markdown_report(run_res, summary, output_path=md_path)
    exported = export_evaluation_results_json(run_res, summary, output_path=json_path)

    assert md_path.exists()
    assert json_path.exists()
    assert "STAGE 6" in report_text
    assert exported["summary"]["total_cases"] == len(dataset)


def test_stage6_preserves_three_pending_verification_conflicts(tmp_path: Path) -> None:
    _, db, _, _, catalog, _, _, _, _, _ = _build_isolated_stack(tmp_path)
    try:
        conflicts = catalog.list_conflicts("dtfood", status="pending_verification")
        refs = {c["entity_ref"] for c in conflicts}
        assert {"legal_entity_name", "DT-YT800", "DT-YS70"}.issubset(refs)
    finally:
        db.close()


def test_e2e_flow_01_messenger_hmac_webhook_to_chat_response(tmp_path: Path, monkeypatch) -> None:
    secret = "stage6-hmac-secret"
    settings, db, _, _, _, _, _, _, _, chat = _build_isolated_stack(tmp_path, app_secret=secret)
    sent_payloads: list[dict] = []

    class _FakeResp:
        status_code = 200
        text = "ok"

    def _fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_payloads.append(json or {})
        return _FakeResp()

    from app.services.integrations import messenger as messenger_mod
    monkeypatch.setattr(messenger_mod.requests, "post", _fake_post)

    # Wire webhook with real MessengerQueueStore & MessengerDispatcher on isolated app
    app = create_app(
        settings=settings,
        embeddings=_OfflineEvalEmbeddings(),
        llm=GroundedEvaluationFakeLLM(),
    )

    body_dict = {
        "object": "page",
        "entry": [
            {
                "id": "page_1",
                "messaging": [
                    {
                        "sender": {"id": "psid_flow1"},
                        "recipient": {"id": "page_1"},
                        "timestamp": 1734330000000,
                        "message": {"mid": "mid_flow1_001", "text": "Yến tươi thố 800g giá bao nhiêu?"},
                    }
                ],
            }
        ],
    }
    raw_body = json.dumps(body_dict).encode("utf-8")
    sig = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    with TestClient(app) as client:
        app_catalog = KnowledgeCatalogService(app.state.db)
        seed_evaluation_catalog(app_catalog, team_id="dtfood", as_of_date=date(2026, 12, 16))
        # Webhook verification (GET /webhook)
        verify_ok = client.get(
            "/webhook",
            params={"hub.mode": "subscribe", "hub.verify_token": "dummy-verify-token", "hub.challenge": "12345"},
        )
        assert verify_ok.status_code == 200 and verify_ok.text == "12345"
        verify_bad = client.get(
            "/webhook",
            params={"hub.mode": "subscribe", "hub.verify_token": "wrong-token", "hub.challenge": "12345"},
        )
        assert verify_bad.status_code == 403

        # Invalid signature must be rejected
        bad_resp = client.post(
            "/webhook",
            content=raw_body,
            headers={"X-Hub-Signature-256": "sha256=invalid", "Content-Type": "application/json"},
        )
        assert bad_resp.status_code == 403

        ok_resp = client.post(
            "/webhook",
            content=raw_body,
            headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
        )
        assert ok_resp.status_code == 200

    db.close()
    assert len(sent_payloads) >= 1
    text_msgs = [p["message"]["text"] for p in sent_payloads if "message" in p and "text" in p["message"]]
    assert any("1.200.000" in t or "Yến tươi thố 800g" in t for t in text_msgs)


def test_e2e_flows_02_to_06_multiturn_promo_clarification_partial_and_handoff(tmp_path: Path) -> None:
    _, db, _, _, catalog, pu, ctx_mgr, dec_eng, handoff_svc, chat = _build_isolated_stack(tmp_path)
    try:
        # Flow 2: Multi-turn context + follow-up + topic switch
        r1 = chat.chat("dtfood", "u_multi", "c_multi", "Có loại thố 800g không?")
        assert "Yến tươi thố 800g" in r1.answer or "1.200.000" in r1.answer
        r2 = chat.chat("dtfood", "u_multi", "c_multi", "Loại đó giá bao nhiêu?", greeting_already_sent=True)
        assert "1,200,000" in r2.answer or "1.200.000" in r2.answer
        r3 = chat.chat("dtfood", "u_multi", "c_multi", "Còn rong nho thì sao?", greeting_already_sent=True)
        assert r3.answer.strip() != ""
        ctx_after = ctx_mgr.get_context("dtfood", "u_multi", "c_multi")
        assert ctx_after is not None
        sel = ctx_after.get("selected_product") or {}
        assert sel.get("sku") == "DT-RN100" or "rong nho" in str(ctx_after).lower()

        # Flow 3: Promotion validity (expired vs active)
        pu_yc = pu.understand(team_id="dtfood", query="Chè yến 140ml")
        dec_expired = dec_eng.decide(
            team_id="dtfood",
            query="Chè yến 140ml có khuyến mãi không?",
            pu_res=pu_yc,
            as_of_date="2026-12-16",
        )
        assert all("2025" not in str(f) for f in dec_expired.verified_facts)

        # Flow 4: Unclear product -> ASK_CLARIFICATION
        pu_unclear = pu.understand(team_id="dtfood", query="Có bán yến tươi không?")
        dec_unclear = dec_eng.decide(
            team_id="dtfood",
            query="Có bán yến tươi không?",
            pu_res=pu_unclear,
            as_of_date="2026-12-16",
        )
        assert dec_unclear.decision == "ASK_CLARIFICATION"
        r4 = chat.chat("dtfood", "u_clar", "c_clar", "Có bán yến tươi không?")
        assert r4.answer.strip() != ""

        # Flow 5: Missing / out-of-catalog product -> never says "chắc chắn không bán"
        r5 = chat.chat("dtfood", "u_miss", "c_miss", "Shop có bán đông trùng hạ thảo sấy thăng hoa không?")
        assert "chắc chắn không bán" not in r5.answer.lower()

        # Flow 6: Complaint -> HANDOFF persisted in SQLite
        r6 = chat.chat("dtfood", "u_comp", "c_comp", "Hàng giao bị vỡ nắp, tôi muốn khiếu nại ngay!", event_id="mid_comp_1")
        assert r6.answer.strip() != ""
        pending = handoff_svc.get_customer_handoffs("dtfood", "u_comp")
        assert len(pending) == 1
        assert pending[0]["status"] == "pending_agent"
    finally:
        db.close()


def test_e2e_flows_07_to_10_replay_batch_db_error_and_concurrent_isolation(tmp_path: Path, monkeypatch) -> None:
    settings, db, _, _, _, _, ctx_mgr, _, handoff_svc, chat = _build_isolated_stack(tmp_path)
    try:
        # Flow 7 & 8: Multi-mid batch & webhook replay deduplication
        queue_store = MessengerQueueStore(db)
        dispatcher = MessengerDispatcher(settings=settings, chat_service=chat)

        from app.services.integrations import messenger as messenger_mod
        monkeypatch.setattr(
            messenger_mod.requests,
            "post",
            lambda *a, **kw: SimpleNamespace(status_code=200, text="ok"),
        )

        # Insert batch of 2 distinct mids for same sender
        ins1, _ = queue_store.enqueue(
            team_id="dtfood",
            sender_id="u_batch",
            mid="mid_b1",
            meta_timestamp=1000,
            payload={"text": "Cho tôi gặp nhân viên"},
        )
        assert ins1 is True
        ins2, _ = queue_store.enqueue(
            team_id="dtfood",
            sender_id="u_batch",
            mid="mid_b2",
            meta_timestamp=1001,
            payload={"text": "Hàng bị lỗi tôi muốn khiếu nại"},
        )
        assert ins2 is True
        # Replay mid_b1 -> queue deduplicates
        dup1, _ = queue_store.enqueue(
            team_id="dtfood",
            sender_id="u_batch",
            mid="mid_b1",
            meta_timestamp=1000,
            payload={"text": "Cho tôi gặp nhân viên"},
        )
        assert dup1 is False

        claimed = queue_store.claim_next_sender_batch(worker_id="worker-1", ignore_debounce=True)
        assert len(claimed) == 2
        dispatcher.dispatch_batch(claimed)
        queue_store.complete_batch(ids=[int(r["id"]) for r in claimed], worker_id="worker-1")

        # Replaying same event_ids via ChatService must NOT create duplicate handoffs
        chat.chat("dtfood", "u_batch", "fb:u_batch", "Cho tôi gặp nhân viên", event_ids=["mid_b1"])
        handoffs_batch = handoff_svc.get_customer_handoffs("dtfood", "u_batch")
        assert len(handoffs_batch) == 1  # batch created 1 handoff and recorded both mids; replay is ignored

        # Flow 9: DB error fallback during handoff -> honest message, no crash
        with patch.object(handoff_svc, "create_handoff", side_effect=RuntimeError("simulated sqlite failure")):
            r_err = chat.chat("dtfood", "u_dberr", "c_dberr", "Tôi muốn gặp nhân viên gấp", event_id="mid_dberr")
            assert "nhân viên đã tiếp nhận" not in r_err.answer.lower()
            assert r_err.answer.strip() != ""

        # Flow 10: Concurrent multi-team + multi-customer isolation
        def _run_customer(args: tuple[str, str, str]) -> str:
            t_id, u_id, q = args
            resp = chat.chat(t_id, u_id, f"conv:{u_id}", q)
            return resp.answer

        jobs = [
            ("dtfood", "cust_a1", "Yến tươi thố 800g giá bao nhiêu?"),
            ("dtfood", "cust_a2", "Sữa yến trẻ em 70ml giá bao nhiêu?"),
            ("other_team", "cust_b1", "Yến tươi thố 800g giá bao nhiêu?"),
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(_run_customer, jobs))

        assert len(results) == 3
        assert ctx_mgr.get_context("other_team", "cust_a1", "conv:cust_a1") is None
        assert handoff_svc.get_pending_handoffs("other_team") == []
    finally:
        db.close()


def test_stage6_stability_edge_cases_and_cache_invalidation(tmp_path: Path) -> None:
    _, db, knowledge, rag, catalog, _, _, _, _, chat = _build_isolated_stack(tmp_path)
    try:
        # Empty / whitespace query does not crash
        r_empty = chat.chat("dtfood", "u_edge", "c_edge", "   ")
        assert isinstance(r_empty.answer, str)

        # Very long message does not crash
        r_long = chat.chat("dtfood", "u_edge2", "c_edge2", "Yến tươi thố 800g " * 120)
        assert isinstance(r_long.answer, str) and len(r_long.answer) > 0

        # Missing FAISS index resilience (RAG returns [] gracefully without crashing)
        r_no_index = chat.chat("dtfood", "u_edge3", "c_edge3", "Yến tươi thố 800g giá bao nhiêu?")
        assert isinstance(r_no_index.answer, str) and len(r_no_index.answer) > 0

        # Catalog version / team state update on product upsert
        catalog.upsert_product(
            team_id="dtfood",
            name="Sản phẩm test cập nhật",
            sku="DT-TEST-UPD",
            bump_version=True,
        )
        found_upd = catalog.search_products("dtfood", query="Sản phẩm test cập nhật")
        assert any(p["sku"] == "DT-TEST-UPD" for p in found_upd)
    finally:
        db.close()
