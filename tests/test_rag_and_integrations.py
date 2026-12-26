from __future__ import annotations

import hashlib
import hmac
import json
import sys
import types
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from openpyxl import Workbook

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.services.chat_service import ChatService
from app.services.integrations.google_sheet import build_order_tool
from app.services.knowledge_service import (
    DEFAULT_DT_FOOD_SYSTEM_PROMPT,
    KnowledgeService,
    extract_docx_text,
    load_excel_records,
)
from app.services.rag_service import VECTOR_INDEX_FILENAME, RAGService
from tests.conftest import FakeDeterministicEmbeddings, FakeToolCallingChatModel


TEAM_B_BEARER = {"Authorization": "Bearer key-team-b"}


def test_unified_system_prompt_has_no_hardcoded_contradictions(
    make_settings, fake_embeddings, fake_llm
) -> None:
    settings = make_settings()
    db = Database(settings.db_path)
    try:
        rag = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model=settings.embedding_model,
            embeddings=fake_embeddings,
        )
        ks = KnowledgeService(
            db=db,
            rag_service=rag,
            data_dir=settings.data_dir,
            default_team_id=settings.default_team_id,
        )
        ks.seed_default_data()
        service = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=settings,
            llm=fake_llm,
        )
        built = service._build_system_prompt("dtfood")
        assert built == DEFAULT_DT_FOOD_SYSTEM_PROMPT
        assert "# THU THẬP VÀ XÁC NHẬN THÔNG TIN ĐƠN HÀNG" not in built
        assert "[6] Phương thức thanh toán" in built
    finally:
        db.close()


def test_google_sheet_order_tool_validates_address_and_records_payment_method(
    tmp_path: Path, make_settings, monkeypatch
) -> None:
    creds = tmp_path / "creds.json"
    creds.write_text("{}", encoding="utf-8")

    appended_rows: list[list[object]] = []
    append_options: list[str | None] = []

    class FakeWorksheet:
        title = "DonHang"

        def append_row(self, row, value_input_option=None):
            appended_rows.append(list(row))
            append_options.append(value_input_option)

    class FakeSpreadsheet:
        def worksheet(self, name: str):
            assert name == "DonHang"
            return FakeWorksheet()

    class FakeGspreadModule(types.ModuleType):
        class exceptions:
            class WorksheetNotFound(Exception):
                pass

        @staticmethod
        def service_account(filename: str):
            assert filename == str(creds)
            return types.SimpleNamespace(open_by_key=lambda key: FakeSpreadsheet())

    monkeypatch.setitem(sys.modules, "gspread", FakeGspreadModule("gspread"))

    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-123",
        google_credentials_path=str(creds),
    )
    tool = build_order_tool(settings)
    assert tool is not None

    # Province-only address should be rejected
    err_province = tool.invoke(
        {
            "customer_name": "Lê Hải",
            "phone_number": "0399650178",
            "address": "Phú Yên",
            "product_name": "KhaNest 70ml",
            "quantity": 2,
            "total_amount": "74000",
            "payment_method": "COD",
        }
    )
    assert err_province.startswith("LỖI:")
    assert appended_rows == []

    # Country-only address should be rejected
    err_country = tool.invoke(
        {
            "customer_name": "Lê Hải",
            "phone_number": "0399650178",
            "address": "Việt Nam",
            "product_name": "KhaNest 70ml",
            "quantity": 2,
            "total_amount": "74000",
            "payment_method": "COD",
        }
    )
    assert err_country.startswith("LỖI:")
    assert appended_rows == []

    # Full address + payment_method should succeed and record payment_method before status
    ok = tool.invoke(
        {
            "customer_name": "Lê Hải",
            "phone_number": "0399650178",
            "address": "12 Lê Lợi, Phường 1, Tuy Hòa, Phú Yên",
            "product_name": "KhaNest 70ml",
            "quantity": 2,
            "total_amount": "74000",
            "payment_method": "Chuyển khoản",
        }
    )
    assert ok.startswith("THÀNH CÔNG:")
    assert len(appended_rows) == 1
    assert appended_rows[0][-2:] == ["Chuyển khoản", "Mới"]


def test_rag_bm25_rrf_unaccented_and_phonetic_typo(make_settings, fake_embeddings) -> None:
    settings = make_settings(seed_on_startup=False)
    db = Database(settings.db_path)
    try:
        rag = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model=settings.embedding_model,
            embeddings=fake_embeddings,
        )
        # Create several items sharing "sản phẩm" plus a targeted product doc
        for idx in range(5):
            db.create_knowledge_item(
                team_id="team_rag",
                title=f"Giới thiệu chung {idx}",
                content=f"Thông tin sản phẩm mẫu số {idx} dành cho đối tác.",
                item_type="document",
            )
        target = db.create_knowledge_item(
            team_id="team_rag",
            title="Hạt điều rang muối",
            content="Hạt điều rang muối Bình Phước 500g giá 185000đ. Sữa yến trẻ em dịu nhẹ.",
            item_type="document",
        )
        chunks_count = rag.rebuild_team_index("team_rag")
        assert chunks_count == 6

        # Unaccented Vietnamese query should match accented item WITHOUT false typo warning
        unaccented_docs = rag.search("team_rag", "hat dieu rang muoi", k=2)
        assert any(d.metadata["id"] == target["id"] for d in unaccented_docs)
        assert all("query_corrections" not in d.metadata for d in unaccented_docs)

        # 3-char phonetic typo ("xữa" -> "sữa") should correct and match
        typo_docs = rag.search("team_rag", "xữa yến", k=2)
        assert any(d.metadata["id"] == target["id"] for d in typo_docs)
        assert any(("xữa", "sữa") in d.metadata.get("query_corrections", []) for d in typo_docs)
    finally:
        db.close()


def test_rag_rrf_does_not_starve_vector_results(make_settings) -> None:
    from langchain_core.embeddings import Embeddings

    class SemanticBridgeEmbeddings(Embeddings):
        """Maps 'semanticmagic' closely to 'targetvectoronly' while lexical docs overlap 'chung'."""

        def _vec(self, text: str) -> list[float]:
            t = text.lower()
            if "semanticmagic" in t or "targetvectoronly" in t:
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._vec(text)

    settings = make_settings(seed_on_startup=False)
    db = Database(settings.db_path)
    try:
        rag = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model=settings.embedding_model,
            embeddings=SemanticBridgeEmbeddings(),
        )
        for i in range(4):
            db.create_knowledge_item(
                team_id="team_rrf",
                title=f"Tài liệu chung {i}",
                content="Từ khóa chung để lexical match đủ top-k.",
                item_type="document",
            )
        semantic_item = db.create_knowledge_item(
            team_id="team_rrf",
            title="Tài liệu ngữ nghĩa",
            content="Nội dung targetvectoronly hoàn toàn khác từ khóa.",
            item_type="document",
        )
        rag.rebuild_team_index("team_rrf")

        results = rag.search("team_rrf", "chung semanticmagic", k=3)
        assert any(d.metadata["id"] == semantic_item["id"] for d in results)
    finally:
        db.close()


def test_docx_table_extraction_and_excel_per_row_ingestion(
    tmp_path: Path, client: TestClient
) -> None:
    # Build minimal valid DOCX with a repeated header paragraph + 2x2 table
    docx_path = tmp_path / "sample.docx"
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>TIÊU ĐỀ LẶP</w:t></w:r></w:p>
    <w:p><w:r><w:t>TIÊU ĐỀ LẶP</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Tên sản phẩm</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Giá bán lẻ</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Yến chưng 70ml</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>37,000đ</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", document_xml)

    extracted_docx = extract_docx_text(docx_path)
    assert extracted_docx.count("TIÊU ĐỀ LẶP") == 1
    assert "Tên sản phẩm: Yến chưng 70ml | Giá bán lẻ: 37,000đ" in extracted_docx

    # Build minimal Excel workbook with 2 FAQ rows
    xlsx_path = tmp_path / "faq_test.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "FAQ"
    ws.append(["STT", "Câu hỏi khách hàng", "Chủ đề", "Câu trả lời"])
    ws.append([1, "Có freeship không?", "Giao hàng", "Miễn phí đơn từ 500k."])
    ws.append([2, "Trẻ 2 tuổi uống được không?", "Sản phẩm", "Có dòng dành cho trẻ từ 1 tuổi."])
    wb.save(xlsx_path)

    records = load_excel_records(xlsx_path)
    assert len(records) == 2
    assert records[0]["category"] == "Giao hàng"
    assert "Miễn phí đơn từ 500k." in records[0]["content"]

    # Test ?sync_index=false + POST /v1/knowledge/reindex
    for rec in records:
        res = client.post(
            "/v1/knowledge?sync_index=false",
            headers=TEAM_B_BEARER,
            json={
                "title": rec["title"],
                "content": rec["content"],
                "item_type": "faq",
                "category": rec["category"],
            },
        )
        assert res.status_code == 201

    # Before reindex, team_b vector index is not built yet
    team_b_dir = client.app.state.rag_service._team_index_dir("team_b")
    team_b_current = team_b_dir / "current.json"
    team_b_index = team_b_dir / VECTOR_INDEX_FILENAME
    assert not team_b_current.exists()
    assert not team_b_index.exists()

    reindex_res = client.post("/v1/knowledge/reindex", headers=TEAM_B_BEARER)
    assert reindex_res.status_code == 200
    assert reindex_res.json()["chunks"] == 2
    assert team_b_current.exists()
    assert team_b_index.exists()
    assert (team_b_dir / "index_v1" / VECTOR_INDEX_FILENAME).exists()
    assert len(client.app.state.rag_service.search("team_b", "freeship", k=3)) >= 1


def test_messenger_hmac_signature_and_cors_origins(
    make_settings, fake_embeddings, fake_llm
) -> None:
    assert Settings(cors_origins="https://a.example, https://b.example").parse_cors_origins() == [
        "https://a.example",
        "https://b.example",
    ]
    assert Settings(cors_origins="").parse_cors_origins() == ["*"]

    secret = "super-app-secret"
    app = create_app(
        settings=make_settings(
            enable_messenger=True,
            verify_token="verify-ok",
            messenger_app_secret=secret,
        ),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    payload_bytes = json.dumps({"object": "page", "entry": []}).encode("utf-8")
    valid_sig = "sha256=" + hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()

    with TestClient(app) as c:
        assert c.post("/webhook", content=payload_bytes).status_code == 403
        assert (
            c.post(
                "/webhook",
                content=payload_bytes,
                headers={"X-Hub-Signature-256": "sha256=deadbeef"},
            ).status_code
            == 403
        )
        ok = c.post(
            "/webhook",
            content=payload_bytes,
            headers={"X-Hub-Signature-256": valid_sig},
        )
        assert ok.status_code == 200
        assert ok.text == "EVENT_RECEIVED"


def test_chat_service_caches_model_rewrites_followup_and_dedups_tool_call(
    make_settings, fake_embeddings, fake_llm, monkeypatch
) -> None:
    settings = make_settings(llm_use_tool_calling=True)
    db = Database(settings.db_path)
    try:
        rag = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model=settings.embedding_model,
            embeddings=fake_embeddings,
        )
        ks = KnowledgeService(
            db=db,
            rag_service=rag,
            data_dir=settings.data_dir,
            default_team_id=settings.default_team_id,
        )
        ks.seed_default_data()

        # 1. Verify _resolve_model caches ChatGroq instances
        created_instances: list[object] = []

        class FakeChatGroq:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                created_instances.append(self)

        monkeypatch.setattr("app.services.chat_service.ChatGroq", FakeChatGroq)
        uncached_service = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=settings,
            llm=None,
        )
        m1 = uncached_service._resolve_model()
        m2 = uncached_service._resolve_model()
        assert m1 is m2
        assert len(created_instances) == 1

        # 2. Verify follow-up query rewriting and tool deduplication
        search_calls: list[tuple[str, str | None]] = []
        orig_search = rag.search

        def spy_search(team_id: str, query: str, k: int = 8, *, typo_query: str | None = None):
            search_calls.append((query, typo_query))
            return orig_search(team_id, query, k=k, typo_query=typo_query)

        monkeypatch.setattr(rag, "search", spy_search)

        chat_service = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=settings,
            llm=fake_llm,
        )
        chat_service.chat("dtfood", "u_opt", "c_opt", "Hạt điều rang muối")
        # FakeToolCallingChatModel invokes search_team_knowledge(last_human) -> deduped, so only 1 search!
        assert len(search_calls) == 1

        chat_service.chat("dtfood", "u_opt", "c_opt", "Giá bao nhiêu?")
        assert len(search_calls) == 2
        followup_query, followup_typo = search_calls[1]
        assert "Ngữ cảnh trước:" in followup_query
        assert "Hạt điều rang muối" in followup_query
        assert followup_typo == "Giá bao nhiêu?"

        # 3. Verify empty-docs direct RAG still includes no-info notice
        direct_settings = make_settings(llm_use_tool_calling=False)
        empty_prompt = ChatService._prompt_with_knowledge("BASE", [], 2000)
        assert "Không tìm thấy thông tin phù hợp trong kho kiến thức." in empty_prompt
    finally:
        db.close()


def test_history_ttl_filters_expired_turns_from_llm_but_keeps_api_history(
    make_settings, fake_embeddings, fake_llm
) -> None:
    from datetime import datetime, timedelta, timezone

    settings = make_settings(chat_history_ttl_hours=6.0)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)

    with TestClient(app) as c:
        db: Database = c.app.state.db
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat()
        recent_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()

        db.append_message(
            team_id="dtfood",
            user_id="u_ttl",
            conversation_id="c_ttl",
            role="user",
            content="TIN_NHAN_CU_QUA_HAN",
            created_at=old_ts,
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_ttl",
            conversation_id="c_ttl",
            role="assistant",
            content="TRA_LOI_CU_QUA_HAN",
            created_at=old_ts,
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_ttl",
            conversation_id="c_ttl",
            role="user",
            content="TIN_NHAN_MOI_CON_HAN",
            created_at=recent_ts,
        )

        # DB TTL filter returns only the recent message
        ttl_msgs = db.get_recent_messages("dtfood", "u_ttl", "c_ttl", limit=10, max_age_hours=6.0)
        assert [m["content"] for m in ttl_msgs] == ["TIN_NHAN_MOI_CON_HAN"]

        # History endpoint without TTL still returns all 3 messages (authenticated team request)
        hist = c.get(
            "/v1/conversations/c_ttl?user_id=u_ttl",
            headers={"Authorization": "Bearer key-dtfood"},
        )
        assert hist.status_code == 200
        assert len(hist.json()["messages"]) == 3

        # Chat turn should only pass the non-expired message to LLM
        calls_before = len(fake_llm.calls)
        resp = c.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={"user_id": "u_ttl", "conversation_id": "c_ttl", "question": "Hạt điều giá bao nhiêu?"},
        )
        assert resp.status_code == 200
        first_call_contents = [str(m.content) for m in fake_llm.calls[calls_before]]
        assert "TIN_NHAN_MOI_CON_HAN" in first_call_contents
        assert "TIN_NHAN_CU_QUA_HAN" not in first_call_contents
        assert "TRA_LOI_CU_QUA_HAN" not in first_call_contents


def test_greeting_thanks_and_phone_only_bypass_rag_without_leakage(
    make_settings, fake_embeddings, fake_llm, monkeypatch
) -> None:
    settings = make_settings()
    db = Database(settings.db_path)
    try:
        rag = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model=settings.embedding_model,
            embeddings=fake_embeddings,
        )
        ks = KnowledgeService(
            db=db,
            rag_service=rag,
            data_dir=settings.data_dir,
            default_team_id=settings.default_team_id,
        )
        ks.seed_default_data()

        # Add a FAQ containing "shop" to confirm conversational stopwords return 0 BM25 hits
        db.create_knowledge_item(
            team_id="dtfood",
            title="FAQ: Địa chỉ shop",
            content="Shop ở Nha Trang, Khánh Hòa.",
            item_type="faq",
        )
        rag.rebuild_team_index("dtfood")
        assert rag._bm25_search("dtfood", "helo shop nhé", k=5) == []

        search_queries: list[str] = []
        orig_search = rag.search

        def spy_search(team_id: str, query: str, k: int = 8, *, typo_query: str | None = None):
            search_queries.append(query)
            return orig_search(team_id, query, k=k, typo_query=typo_query)

        monkeypatch.setattr(rag, "search", spy_search)

        chat_service = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=settings,
            llm=fake_llm,
        )

        # Turn 1: Real product inquiry
        r1 = chat_service.chat("dtfood", "u_greet", "c_greet", "Chào shop, hạt điều giá bao nhiêu?")
        assert len(r1.sources) >= 1
        assert len(search_queries) == 1

        # Turn 2: Pure greeting must NOT call RAG and must NOT pass stale product turn to LLM
        calls_before_greet = len(fake_llm.calls)
        r2 = chat_service.chat("dtfood", "u_greet", "c_greet", "helo shop nhé")
        assert r2.sources == []
        assert len(search_queries) == 1
        greet_msgs = fake_llm.calls[calls_before_greet]
        assert all("Hạt điều" not in str(m.content) for m in greet_msgs)

        # Turn 3: Pure thanks/farewell skips RAG while preserving history
        calls_before_thanks = len(fake_llm.calls)
        r3 = chat_service.chat("dtfood", "u_greet", "c_greet", "cảm ơn shop nhiều nhé")
        assert r3.sources == []
        assert len(search_queries) == 1
        thanks_msgs = fake_llm.calls[calls_before_thanks]
        assert any("helo shop nhé" in str(m.content) for m in thanks_msgs)

        # Turn 4: Pure phone number skips pre-retrieval RAG & query rewriting
        assert ChatService._build_retrieval_query("0987654321", thanks_msgs) == "0987654321"
        direct_chat = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=make_settings(llm_use_tool_calling=False),
            llm=fake_llm,
        )
        calls_before_phone = len(fake_llm.calls)
        r4 = direct_chat.chat("dtfood", "u_greet", "c_greet", "0987654321")
        assert len(search_queries) == 1
        assert r4.sources == []
        phone_sys = str(fake_llm.calls[calls_before_phone][0].content)
        assert "Không tìm thấy thông tin phù hợp" not in phone_sys
    finally:
        db.close()


def test_startup_warmup_preloads_indexes_and_bm25(
    make_settings, fake_embeddings, fake_llm
) -> None:
    settings = make_settings(warmup_on_startup=True)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)
    with TestClient(app) as c:
        rag: RAGService = c.app.state.rag_service
        assert "dtfood" in rag._indexes
        assert "dtfood" in rag._team_bm25
        assert "dtfood" in rag._team_vocabulary


def test_messenger_first_time_greeting_order_and_once_only(
    make_settings, fake_embeddings, fake_llm, monkeypatch
) -> None:
    sent_messages: list[tuple[str, str]] = []

    class FakeResponse:
        status_code = 200
        text = "ok"

    def fake_post(url, params=None, json=None, headers=None, timeout=15):
        sent_messages.append((json["recipient"]["id"], json["message"]["text"]))
        return FakeResponse()

    monkeypatch.setattr("app.services.integrations.messenger.requests.post", fake_post)

    greeting_only = "CHAO_LAN_DAU_ONLY"
    greeting_with_q = "CHAO_LAN_DAU_KEM_CAU_HOI"
    settings = make_settings(
        enable_messenger=True,
        page_access_token="page-token",
        verify_token="verify-token",
        messenger_app_secret="",
        chat_history_ttl_hours=6.0,
        first_time_greeting_text=greeting_only,
        first_time_greeting_with_question_text=greeting_with_q,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)

    def _webhook_payload(sender_id: str, mid: str, text: str) -> dict:
        return {
            "object": "page",
            "entry": [
                {
                    "id": "page-1",
                    "messaging": [
                        {
                            "sender": {"id": sender_id},
                            "message": {"mid": mid, "text": text},
                        }
                    ],
                }
            ],
        }

    with TestClient(app) as c:
        # 1. Brand-new user sends a product question -> greeting FIRST, then answer SECOND
        calls_before = len(fake_llm.calls)
        r1 = c.post("/webhook", json=_webhook_payload("fb_new_1", "mid_1", "Hạt điều giá bao nhiêu?"))
        assert r1.status_code == 200
        assert len(sent_messages) == 2
        assert sent_messages[0] == ("fb_new_1", greeting_with_q)
        assert sent_messages[1][0] == "fb_new_1"
        assert "Hạt điều" in sent_messages[1][1]
        assert "# ĐÃ GỬI LỜI CHÀO ĐẦU TIÊN" in str(fake_llm.calls[calls_before][0].content)

        # 2. Same user sends a follow-up (even if turn 1 is aged past TTL) -> NO second greeting
        db: Database = c.app.state.db
        with db._lock:
            conn = db._connect()
            try:
                conn.execute(
                    "UPDATE chat_messages SET created_at = '2020-01-01T00:00:00+00:00' WHERE user_id = ?",
                    ("fb_new_1",),
                )
                conn.commit()
            finally:
                db._close_conn(conn)

        sent_messages.clear()
        r2 = c.post("/webhook", json=_webhook_payload("fb_new_1", "mid_2", "Cho tôi đặt 2 hộp"))
        assert r2.status_code == 200
        assert len(sent_messages) == 1
        assert sent_messages[0][1] != greeting_with_q
        assert sent_messages[0][1] != greeting_only

        # 3. Brand-new user sends pure greeting -> sends greeting_only ONCE (no double greeting)
        sent_messages.clear()
        r3 = c.post("/webhook", json=_webhook_payload("fb_new_2", "mid_3", "helo shop nhé"))
        assert r3.status_code == 200
        assert sent_messages == [("fb_new_2", greeting_only)]

        # Next turn from fb_new_2 must NOT send greeting_only/greeting_with_q again
        sent_messages.clear()
        r4 = c.post("/webhook", json=_webhook_payload("fb_new_2", "mid_4", "Hạt điều giá bao nhiêu?"))
        assert r4.status_code == 200
        assert len(sent_messages) == 1
        assert sent_messages[0][1] != greeting_with_q


def test_rest_chat_welcome_message_only_on_first_turn(
    make_settings, fake_embeddings, fake_llm
) -> None:
    greeting_with_q = "CHAO_REST_LAN_DAU"
    app = create_app(
        settings=make_settings(first_time_greeting_with_question_text=greeting_with_q),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(app) as c:
        r1 = c.post(
            "/v1/chat",
            json={"user_id": "u_rest", "conversation_id": "c_rest", "question": "Hạt điều giá bao nhiêu?"},
        )
        assert r1.status_code == 200
        assert r1.json()["welcome_message"] == greeting_with_q

        r2 = c.post(
            "/v1/chat",
            headers={"X-Visitor-Token": r1.json()["session_token"]},
            json={"user_id": "u_rest", "conversation_id": "c_rest", "question": "Cho tôi đặt 1 hộp"},
        )
        assert r2.status_code == 200
        assert r2.json()["welcome_message"] is None


def test_degenerate_greeting_reply_retries_and_sanitizes_broken_history(
    make_settings, fake_embeddings
) -> None:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.outputs import ChatGeneration, ChatResult

    class DegenerateOnceThenAnswerLLM(FakeToolCallingChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs,
        ) -> ChatResult:
            self.calls.append(list(messages))
            sys_text = str(messages[0].content)
            # First call (agent) returns degenerate greeting-only reply; retry returns real answer with prefix
            if "# SỬA LỖI TRẢ LỜI" not in sys_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="Dạ em chào anh/chị! Em là Trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị."
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "Dạ em chào anh/chị! Em là Trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị.\n\n"
                                "Dạ hiện shop chưa có thông tin so sánh giá trị dinh dưỡng với trứng gà ạ."
                            )
                        )
                    )
                ]
            )

    llm = DegenerateOnceThenAnswerLLM()
    app = create_app(
        settings=make_settings(llm_use_tool_calling=True),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as c:
        db: Database = c.app.state.db
        # Seed a valid turn + a broken greeting-only turn into history
        db.append_message(
            team_id="dtfood",
            user_id="u_echo",
            conversation_id="c_echo",
            role="user",
            content="Hạt điều giá bao nhiêu?",
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_echo",
            conversation_id="c_echo",
            role="assistant",
            content="Dạ em chào anh/chị! Em là Trợ lý AI của Siêu Thị DT.\n\nHạt điều 500g giá 185000 VND ạ.",
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_echo",
            conversation_id="c_echo",
            role="user",
            content="Yến có bổ hơn trứng gà không?",
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_echo",
            conversation_id="c_echo",
            role="assistant",
            content="Dạ em chào anh/chị! Em là Trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị.",
        )

        resp = c.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={
                "user_id": "u_echo",
                "conversation_id": "c_echo",
                "question": "Vậy yến của shop có bổ hơn trứng gà ko?",
            },
        )
        assert resp.status_code == 200
        answer = resp.json()["answer"]
        assert "chưa có thông tin so sánh" in answer
        assert not answer.startswith("Dạ em chào anh/chị!")
        # Verify agent call received continuation rule, stripped prefix on valid turn, and dropped broken echo turn
        first_call = llm.calls[0]
        assert "# QUY TẮC TIẾP NỐI HỘI THOẠI" in str(first_call[0].content)
        call_texts = [str(m.content) for m in first_call]
        assert "Hạt điều 500g giá 185000 VND ạ." in call_texts
        assert "Yến có bổ hơn trứng gà không?" not in call_texts
        assert len(llm.calls) == 2

        # Identity question must NOT be stripped or blocked
        assert ChatService._is_identity_question("Bạn là ai vậy?") is True
        assert ChatService._is_identity_question("vậy yến của shop có bổ hơn trứng gà ko") is False


def test_order_confirmation_forces_google_sheet_write_and_filters_stale_errors(
    tmp_path: Path, make_settings, fake_embeddings, monkeypatch
) -> None:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.outputs import ChatGeneration, ChatResult

    creds = tmp_path / "creds.json"
    creds.write_text("{}", encoding="utf-8")
    appended_rows: list[list[object]] = []
    append_options: list[str | None] = []

    class FakeWorksheet:
        title = "DonHang"

        def append_row(self, row, value_input_option=None):
            appended_rows.append(list(row))
            append_options.append(value_input_option)

    class FakeSpreadsheet:
        def worksheet(self, name: str):
            return FakeWorksheet()

    class FakeGspreadModule(types.ModuleType):
        class exceptions:
            class WorksheetNotFound(Exception):
                pass

        @staticmethod
        def service_account(filename: str):
            return types.SimpleNamespace(open_by_key=lambda key: FakeSpreadsheet())

    monkeypatch.setitem(sys.modules, "gspread", FakeGspreadModule("gspread"))

    class ForcedOrderLLM(FakeToolCallingChatModel):
        phone_to_emit: str = "0399181878"
        bound_tool_choice: str | None = None

        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            self.bound_tool_names = [getattr(t, "name", str(t)) for t in tools]
            self.bound_tool_choice = tool_choice
            return self

        def _generate(
            self,
            messages,
            stop=None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs,
        ) -> ChatResult:
            self.calls.append(list(messages))
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_order_in_sheet",
                        "args": {
                            "customer_name": "Lê Hải",
                            "phone_number": self.phone_to_emit,
                            "address": "Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
                            "product_name": "Yến tươi thố 800g",
                            "quantity": 6,
                            "total_amount": "7.200.000đ",
                            "payment_method": "Tiền mặt trực tiếp",
                        },
                        "id": "call_order_1",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    llm = ForcedOrderLLM()
    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-123",
        google_credentials_path=str(creds),
        llm_use_tool_calling=True,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    summary_text = (
        "Dạ, đây là thông tin tóm tắt đơn hàng của anh/chị:\n\n"
        "1. Sản phẩm: Yến tươi thố 800g\n"
        "2. Số lượng: 6 thố\n"
        "3. Họ tên người nhận: Lê Hải\n"
        "4. Số điện thoại: 0399181878\n"
        "5. Địa chỉ giao hàng: Thôn Tân Sơn, xã Tân Định, Khánh Hòa\n"
        "6. Phương thức thanh toán: Tiền mặt trực tiếp\n\n"
        "Tổng tiền: 1.200.000đ x 6 = 7.200.000đ\n\n"
        "Anh/chị xác nhận đặt đơn này nhé?"
    )

    with TestClient(app) as c:
        db: Database = c.app.state.db
        # Seed summary + a stale pre-setup missing-tool turn
        db.append_message(
            team_id="dtfood",
            user_id="u_order",
            conversation_id="c_order",
            role="assistant",
            content=summary_text,
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_order",
            conversation_id="c_order",
            role="user",
            content="xác nhận",
        )
        db.append_message(
            team_id="dtfood",
            user_id="u_order",
            conversation_id="c_order",
            role="assistant",
            content="Dạ, em xin lỗi vì hiện tại hệ thống chưa có công cụ ghi đơn trực tiếp.",
        )

        # 1. Confirm order -> forces create_order_in_sheet with tool_choice="required" and writes to sheet
        resp = c.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={"user_id": "u_order", "conversation_id": "c_order", "question": "xác nhận"},
        )
        assert resp.status_code == 200
        assert llm.bound_tool_choice == "required"
        assert "create_order_in_sheet" in llm.bound_tool_names
        assert len(appended_rows) == 1
        assert append_options == ["RAW"]
        assert appended_rows[0][1:8] == [
            "Lê Hải",
            "0399181878",
            "Thôn Tân Sơn, xã Tân Định, Khánh Hòa",
            "Yến tươi thố 800g",
            6,
            "7.200.000đ",
            "Tiền mặt trực tiếp",
        ]
        assert appended_rows[0][8] == "Mới"
        assert "đã ghi nhận đơn hàng" in resp.json()["answer"].lower()
        assert "DT-" not in resp.json()["answer"]
        # Stale "chưa có công cụ ghi đơn" reply was filtered from LLM history
        call_texts = [str(m.content) for m in llm.calls[0]]
        assert all("chưa có công cụ ghi đơn" not in t for t in call_texts)

        # 2. If create_order_in_sheet returns a validation error ("LỖI: ..."), surface real error
        llm.phone_to_emit = "0123456789"
        db.append_message(
            team_id="dtfood",
            user_id="u_order",
            conversation_id="c_order_err",
            role="assistant",
            content=summary_text,
        )
        err_resp = c.post(
            "/v1/chat",
            headers={"Authorization": "Bearer key-dtfood"},
            json={"user_id": "u_order", "conversation_id": "c_order_err", "question": "ok"},
        )
        assert err_resp.status_code == 200
        assert len(appended_rows) == 1  # No row written on error
        assert "012" in err_resp.json()["answer"]
        assert "đã ghi nhận đơn hàng" not in err_resp.json()["answer"].lower()


class _FakeHttpxResponse:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx

            req = httpx.Request("POST", "https://mock.local")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("mock error", request=req, response=resp)

    def json(self) -> object:
        return self._payload


def _install_fake_httpx_client(monkeypatch, handler):
    """Monkeypatch app.services.embeddings.httpx.Client with a recording fake."""
    recorded: list[dict[str, object]] = []

    class FakeClient:
        def __init__(self, *, timeout: float = 20.0, **kwargs) -> None:
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url: str, *, headers=None, json=None, **kwargs):
            call = {
                "url": url,
                "headers": dict(headers or {}),
                "json": json,
                "timeout": self.timeout,
            }
            recorded.append(call)
            return handler(call)

    monkeypatch.setattr("app.services.embeddings.httpx.Client", FakeClient)
    return recorded


def test_gemini_embeddings_batching_headers_and_query(monkeypatch) -> None:
    from app.services.embeddings import GeminiEmbeddings

    def handler(call: dict[str, object]) -> _FakeHttpxResponse:
        url = str(call["url"])
        payload = call["json"]
        if url.endswith(":batchEmbedContents"):
            reqs = payload["requests"]
            return _FakeHttpxResponse(
                {
                    "embeddings": [
                        {"values": [float(i + 1), 0.5]}
                        for i in range(len(reqs))
                    ]
                }
            )
        if url.endswith(":embedContent"):
            return _FakeHttpxResponse({"embedding": {"values": [0.25, 0.75]}})
        raise AssertionError(f"Unexpected URL: {url}")

    calls = _install_fake_httpx_client(monkeypatch, handler)

    emb = GeminiEmbeddings(
        api_key="gem-secret-key",
        model="models/gemini-embedding-001",
        timeout=12.5,
    )
    assert emb.embed_documents([]) == []
    assert calls == []

    # 105 docs -> 2 batches (100 + 5)
    docs = [f"doc-{i}" for i in range(105)]
    vecs = emb.embed_documents(docs)
    assert len(vecs) == 105
    assert len(calls) == 2
    assert calls[0]["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"
    assert "gem-secret-key" not in str(calls[0]["url"])
    assert calls[0]["headers"]["x-goog-api-key"] == "gem-secret-key"
    assert calls[0]["timeout"] == 12.5
    assert len(calls[0]["json"]["requests"]) == 100
    assert len(calls[1]["json"]["requests"]) == 5
    first_req = calls[0]["json"]["requests"][0]
    assert first_req["model"] == "models/gemini-embedding-001"
    assert first_req["taskType"] == "RETRIEVAL_DOCUMENT"
    assert first_req["content"] == {"parts": [{"text": "doc-0"}]}
    assert vecs[0] == [1.0, 0.5]
    assert vecs[104] == [5.0, 0.5]

    q_vec = emb.embed_query("hạt điều")
    assert q_vec == [0.25, 0.75]
    assert len(calls) == 3
    assert calls[2]["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    assert calls[2]["headers"]["x-goog-api-key"] == "gem-secret-key"
    assert calls[2]["json"]["taskType"] == "RETRIEVAL_QUERY"
    assert calls[2]["json"]["content"] == {"parts": [{"text": "hạt điều"}]}


def test_openai_compatible_embeddings_normalization_batching_and_sorting(monkeypatch) -> None:
    from app.services.embeddings import OpenAICompatibleEmbeddings

    assert OpenAICompatibleEmbeddings._normalize_base_url("") == "https://api.openai.com/v1"
    assert (
        OpenAICompatibleEmbeddings._normalize_base_url("http://vps:8080/v1/embeddings/")
        == "http://vps:8080/v1"
    )
    assert (
        OpenAICompatibleEmbeddings._normalize_base_url("http://vps:8080/v1/EMBEDDINGS")
        == "http://vps:8080/v1"
    )

    def handler(call: dict[str, object]) -> _FakeHttpxResponse:
        batch = call["json"]["input"]
        # Return items intentionally out of order to test sorting by index
        data = [
            {"index": idx, "embedding": [float(idx), float(len(text))]}
            for idx, text in reversed(list(enumerate(batch)))
        ]
        return _FakeHttpxResponse({"data": data})

    calls = _install_fake_httpx_client(monkeypatch, handler)

    emb = OpenAICompatibleEmbeddings(
        api_key="oa-key-123",
        model="text-embedding-3-small",
        base_url="https://proxy.example.com/v1/embeddings/",
    )
    vecs = emb.embed_documents(["a", "bb", "ccc"])
    assert vecs == [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    assert len(calls) == 1
    assert calls[0]["url"] == "https://proxy.example.com/v1/embeddings"
    assert calls[0]["headers"]["Authorization"] == "Bearer oa-key-123"
    assert calls[0]["json"] == {"model": "text-embedding-3-small", "input": ["a", "bb", "ccc"]}

    q_vec = emb.embed_query("hello")
    assert q_vec == [0.0, 5.0]

    # Batching > 100 inputs splits into chunks <= 100
    calls.clear()
    many_vecs = emb.embed_documents([f"t{i}" for i in range(103)])
    assert len(many_vecs) == 103
    assert len(calls) == 2
    assert len(calls[0]["json"]["input"]) == 100
    assert len(calls[1]["json"]["input"]) == 3

    # Empty API key should omit Authorization header (for local OpenAI-compatible servers)
    calls.clear()
    local_emb = OpenAICompatibleEmbeddings(
        api_key="",
        model="bge-m3",
        base_url="http://localhost:8001/v1/",
    )
    local_emb.embed_documents(["hi"])
    assert "Authorization" not in calls[0]["headers"]
    assert calls[0]["url"] == "http://localhost:8001/v1/embeddings"


def test_huggingface_inference_embeddings_2d_3d_pooling_and_e5_prefix(monkeypatch) -> None:
    from app.services.embeddings import HuggingFaceInferenceEmbeddings, _E5PrefixEmbeddings

    mode = {"shape": "2d"}

    def handler(call: dict[str, object]) -> _FakeHttpxResponse:
        inputs = call["json"]["inputs"]
        if mode["shape"] == "2d":
            return _FakeHttpxResponse([[1.0, 2.0] for _ in inputs])
        if mode["shape"] == "3d":
            # 2 tokens per input -> mean pool: ([1, 3] + [3, 5]) / 2 = [2, 4]
            return _FakeHttpxResponse([[[1.0, 3.0], [3.0, 5.0]] for _ in inputs])
        return _FakeHttpxResponse([0.5, 1.5])

    calls = _install_fake_httpx_client(monkeypatch, handler)

    hf = HuggingFaceInferenceEmbeddings(
        api_key="hf_token_abc",
        model="intfloat/multilingual-e5-small",
    )
    assert (
        hf.endpoint_url
        == "https://router.huggingface.co/hf-inference/models/intfloat/multilingual-e5-small/pipeline/feature-extraction"
    )

    # 2D response
    vecs_2d = hf.embed_documents(["doc a", "doc b"])
    assert vecs_2d == [[1.0, 2.0], [1.0, 2.0]]
    assert calls[0]["headers"]["Authorization"] == "Bearer hf_token_abc"

    # 3D token-level response -> mean pooling
    mode["shape"] = "3d"
    vecs_3d = hf.embed_documents(["doc a", "doc b"])
    assert vecs_3d == [[2.0, 4.0], [2.0, 4.0]]

    # 1D single-vector response for embed_query
    mode["shape"] = "1d"
    assert hf.embed_query("query text") == [0.5, 1.5]

    # E5 prefix wrapper adds "passage: " and "query: " without double-prefixing
    calls.clear()
    mode["shape"] = "2d"
    e5 = _E5PrefixEmbeddings(hf)
    e5.embed_documents(["hello", "passage: already prefixed"])
    assert calls[0]["json"]["inputs"] == ["passage: hello", "passage: already prefixed"]

    e5.embed_query("tim kiem")
    assert calls[1]["json"]["inputs"] == ["query: tim kiem"]
    e5.embed_query("query: already prefixed")
    assert calls[2]["json"]["inputs"] == ["query: already prefixed"]


def test_build_embeddings_providers_aliases_and_missing_key_fallback(make_settings) -> None:
    from app.services.embeddings import (
        GeminiEmbeddings,
        HuggingFaceInferenceEmbeddings,
        OpenAICompatibleEmbeddings,
        _E5PrefixEmbeddings,
        build_embeddings,
    )

    # Gemini with gemini_api_key and with explicit embedding_api_key override
    gem = build_embeddings(
        make_settings(embedding_provider="gemini", gemini_api_key="gem-1")
    )
    assert isinstance(gem, GeminiEmbeddings)
    assert gem.api_key == "gem-1"
    assert gem.model == "gemini-embedding-001"

    gem_override = build_embeddings(
        make_settings(
            embedding_provider="GEMINI",
            gemini_api_key="gem-1",
            embedding_api_key="explicit-key",
            embedding_model="text-embedding-004",
        )
    )
    assert isinstance(gem_override, GeminiEmbeddings)
    assert gem_override.api_key == "explicit-key"
    assert gem_override.model == "text-embedding-004"

    # Gemini missing key -> None
    assert (
        build_embeddings(
            make_settings(embedding_provider="gemini", gemini_api_key="", embedding_api_key="")
        )
        is None
    )

    # OpenAI-compatible via alias "openai", with key or with custom base_url
    oa = build_embeddings(
        make_settings(embedding_provider="openai", embedding_api_key="oa-k")
    )
    assert isinstance(oa, OpenAICompatibleEmbeddings)
    assert oa.model == "text-embedding-3-small"

    oa_local = build_embeddings(
        make_settings(
            embedding_provider="openai_compatible",
            embedding_api_key="",
            embedding_base_url="http://localhost:8001/v1",
        )
    )
    assert isinstance(oa_local, OpenAICompatibleEmbeddings)
    assert oa_local.base_url == "http://localhost:8001/v1"

    # OpenAI-compatible missing both key and custom base_url -> None
    assert (
        build_embeddings(
            make_settings(
                embedding_provider="openai_compatible",
                embedding_api_key="",
                embedding_base_url="",
            )
        )
        is None
    )

    # HuggingFace via alias "hf", default non-e5 model vs e5 model wrapped
    hf = build_embeddings(make_settings(embedding_provider="hf", hf_token="hf-1"))
    assert isinstance(hf, HuggingFaceInferenceEmbeddings)
    assert "MiniLM" in hf.model

    hf_e5 = build_embeddings(
        make_settings(
            embedding_provider="huggingface",
            hf_token="hf-1",
            embedding_model="intfloat/multilingual-e5-small",
        )
    )
    assert isinstance(hf_e5, _E5PrefixEmbeddings)
    assert isinstance(hf_e5._inner, HuggingFaceInferenceEmbeddings)

    # HuggingFace missing key -> None
    assert (
        build_embeddings(
            make_settings(embedding_provider="huggingface", hf_token="", embedding_api_key="")
        )
        is None
    )

    # Disabled aliases -> None
    for alias in ("none", "disabled", "off", "bm25"):
        s = make_settings(embedding_provider=alias, gemini_api_key="should-not-matter")
        assert s.embedding_provider == "none"
        assert build_embeddings(s) is None

    # Unsupported provider -> None
    assert build_embeddings(make_settings(embedding_provider="unknown_vendor")) is None


def test_rag_bm25_only_mode_and_exception_fallback(make_settings) -> None:
    from langchain_core.embeddings import Embeddings

    settings = make_settings(seed_on_startup=False)
    db = Database(settings.db_path)
    try:
        # 1. Pure BM25-only mode (embeddings=None)
        rag_bm25 = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model="",
            embeddings=None,
        )
        item = db.create_knowledge_item(
            team_id="team_bm25",
            title="Yến chưng đường phèn",
            content="Yến chưng đường phèn hũ 70ml giá 45000đ dành cho người lớn.",
            item_type="document",
        )
        assert rag_bm25.rebuild_team_index("team_bm25") == 1
        assert not (rag_bm25._team_index_dir("team_bm25") / "index.json").exists()

        rag_bm25.warmup("team_bm25")
        assert "team_bm25" in rag_bm25._team_bm25
        assert "team_bm25" in rag_bm25._team_vocabulary
        assert "team_bm25" not in rag_bm25._indexes

        bm25_results = rag_bm25.search("team_bm25", "yen chung duong phen", k=3)
        assert len(bm25_results) == 1
        assert bm25_results[0].metadata["id"] == item["id"]

        # 2. Exception during rebuild_team_index falls back to BM25 cleanly
        class FailingEmbedDocuments(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                raise RuntimeError("HTTP 503 embedding service unavailable")

            def embed_query(self, text: str) -> list[float]:
                raise RuntimeError("HTTP 503 embedding service unavailable")

        rag_fail_build = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model="gemini-embedding-001",
            embeddings=FailingEmbedDocuments(),
        )
        # Controlled BM25 fallback: build failure MUST NOT swallow exception or overwrite active index
        import pytest

        with pytest.raises(RuntimeError, match="HTTP 503 embedding service unavailable"):
            rag_fail_build.rebuild_team_index("team_bm25")
        assert "team_bm25" not in rag_fail_build._indexes
        fallback_docs = rag_fail_build.search("team_bm25", "đường phèn", k=3)
        assert any(d.metadata["id"] == item["id"] for d in fallback_docs)

        # 3. Exception during embed_query in search falls back to BM25 cleanly
        class FailOnQueryEmbeddings(FakeDeterministicEmbeddings):
            def embed_query(self, text: str) -> list[float]:
                raise RuntimeError("HTTP 429 rate limit exceeded")

        rag_fail_query = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model="gemini-embedding-001",
            embeddings=FailOnQueryEmbeddings(),
        )
        assert rag_fail_query.rebuild_team_index("team_bm25") == 1
        assert (rag_fail_query._team_index_dir("team_bm25") / "current.json").exists()
        assert (rag_fail_query._team_index_dir("team_bm25") / VECTOR_INDEX_FILENAME).exists()
        query_fallback_docs = rag_fail_query.search("team_bm25", "yến chưng", k=3)
        assert any(d.metadata["id"] == item["id"] for d in query_fallback_docs)
    finally:
        db.close()


def test_pure_python_vector_store_persistence_reload_and_semantic_bridge(
    make_settings,
) -> None:
    from langchain_core.embeddings import Embeddings

    class CountingSemanticBridgeEmbeddings(Embeddings):
        def __init__(self) -> None:
            self.doc_calls = 0
            self.query_calls = 0

        def _vec(self, text: str) -> list[float]:
            t = text.lower()
            if "semanticmagic" in t or "targetvectoronly" in t:
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.doc_calls += 1
            return [self._vec(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            self.query_calls += 1
            return self._vec(text)

    settings = make_settings(seed_on_startup=False)
    db = Database(settings.db_path)
    try:
        emb1 = CountingSemanticBridgeEmbeddings()
        rag1 = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model="test-model",
            embeddings=emb1,
        )
        for i in range(3):
            db.create_knowledge_item(
                team_id="team_persist",
                title=f"Tài liệu chung {i}",
                content="Từ khóa chung để lexical match đủ top-k.",
                item_type="document",
            )
        semantic_item = db.create_knowledge_item(
            team_id="team_persist",
            title="Tài liệu ngữ nghĩa",
            content="Nội dung targetvectoronly hoàn toàn khác từ khóa.",
            item_type="document",
        )

        # Place stale unversioned index files to verify legacy preservation when current.json did not exist beforehand
        team_dir = rag1._team_index_dir("team_persist")
        team_dir.mkdir(parents=True, exist_ok=True)
        stale_index = team_dir / VECTOR_INDEX_FILENAME
        stale_index.write_bytes(b"stale")

        assert rag1.rebuild_team_index("team_persist") == 4
        assert emb1.doc_calls == 1
        assert (team_dir / "current.json").exists()
        assert (team_dir / "index_v1" / VECTOR_INDEX_FILENAME).exists()
        assert (team_dir / "index_v1" / "meta.json").exists()
        # Unversioned legacy files preserved when current.json did not exist beforehand, while versioned index is active
        assert stale_index.read_bytes() == b"stale"

        # Reload in a fresh RAGService instance: warmup & search must NOT re-embed documents
        emb2 = CountingSemanticBridgeEmbeddings()
        rag2 = RAGService(
            db=db,
            faiss_dir=settings.faiss_dir,
            embedding_model="test-model",
            embeddings=emb2,
        )
        rag2.warmup("team_persist")
        assert emb2.doc_calls == 0
        assert emb2.query_calls == 0
        assert "team_persist" in rag2._indexes

        results = rag2.search("team_persist", "chung semanticmagic", k=3)
        assert emb2.doc_calls == 0
        assert emb2.query_calls >= 1
        assert any(d.metadata["id"] == semantic_item["id"] for d in results)
    finally:
        db.close()


def test_google_sheet_credentials_json_raw_and_base64(make_settings, monkeypatch) -> None:
    import base64

    import pytest

    from app.services.integrations.google_sheet import (
        SUPPORT_SHEET_HEADERS,
        append_support_request_to_sheet,
        parse_google_credentials_json,
    )

    cred_dict = {
        "type": "service_account",
        "project_id": "dtfood-test",
        "client_email": "bot@dtfood-test.iam.gserviceaccount.com",
    }
    raw_json = json.dumps(cred_dict)
    b64_json = base64.b64encode(raw_json.encode("utf-8")).decode("ascii")
    wrapped_b64_json = "\n".join(
        b64_json[i : i + 20] for i in range(0, len(b64_json), 20)
    )
    raw_json_with_literal_newline = (
        '{"type": "service_account", "project_id": "dtfood-test", '
        '"private_key": "line1\nline2"}'
    )

    assert parse_google_credentials_json(raw_json) == cred_dict
    assert parse_google_credentials_json(b64_json) == cred_dict
    assert parse_google_credentials_json(wrapped_b64_json) == cred_dict
    assert parse_google_credentials_json(raw_json_with_literal_newline) == {
        "type": "service_account",
        "project_id": "dtfood-test",
        "private_key": "line1\nline2",
    }
    with pytest.raises(ValueError):
        parse_google_credentials_json("not-valid-json-or-base64!!!")

    dict_auth_calls: list[dict] = []
    order_rows: list[list[object]] = []
    support_rows: list[list[object]] = []

    class FakeWorksheet:
        def __init__(self, title: str, sink: list[list[object]]) -> None:
            self.title = title
            self._sink = sink

        def row_values(self, idx: int) -> list[str]:
            return list(self._sink[0]) if idx == 1 and self._sink else []

        def append_row(self, row, value_input_option=None) -> None:
            self._sink.append(list(row))

    class FakeSpreadsheet:
        def worksheet(self, name: str):
            if name == "DonHang":
                return FakeWorksheet("DonHang", order_rows)
            return FakeWorksheet(name, support_rows)

    class FakeGspreadModule(types.ModuleType):
        class exceptions:
            class WorksheetNotFound(Exception):
                pass

        @staticmethod
        def service_account_from_dict(info: dict):
            dict_auth_calls.append(dict(info))
            return types.SimpleNamespace(open_by_key=lambda key: FakeSpreadsheet())

        @staticmethod
        def service_account(filename: str):
            raise AssertionError("Should use service_account_from_dict when google_credentials_json is set")

    monkeypatch.setitem(sys.modules, "gspread", FakeGspreadModule("gspread"))

    for encoded_creds in (raw_json, b64_json):
        settings = make_settings(
            enable_google_sheet=True,
            google_sheet_id="sheet-json-123",
            google_credentials_path="nonexistent.json",
            google_credentials_json=encoded_creds,
        )
        tool = build_order_tool(settings)
        assert tool is not None
        out = tool.invoke(
            {
                "customer_name": "Nguyễn An",
                "phone_number": "0399650178",
                "address": "12 Lê Lợi, Phường 1, Tuy Hòa, Phú Yên",
                "product_name": "Hạt điều 500g",
                "quantity": 1,
                "total_amount": "185000",
                "payment_method": "COD",
            }
        )
        assert out.startswith("THÀNH CÔNG:")

        ok, err = append_support_request_to_sheet(
            settings,
            user_id="u_json",
            conversation_id="c_json",
            channel="API",
            reason_label="Khách yêu cầu gặp nhân viên",
            content_and_summary="Cần tư vấn đơn sỉ",
        )
        assert (ok, err) == (True, "")

    assert len(dict_auth_calls) == 4
    assert all(call == cred_dict for call in dict_auth_calls)
    assert len(order_rows) == 2
    # Header row + 2 data rows in support sheet
    assert support_rows[0] == SUPPORT_SHEET_HEADERS
    assert len(support_rows) == 3

    # Invalid GOOGLE_CREDENTIALS_JSON returns None / ("invalid_credentials_json") gracefully
    bad_settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-json-123",
        google_credentials_json="%%%invalid%%%",
    )
    assert build_order_tool(bad_settings) is None
    assert append_support_request_to_sheet(
        bad_settings,
        user_id="u1",
        conversation_id="c1",
        channel="API",
        reason_label="Lý do",
        content_and_summary="Tóm tắt",
    ) == (False, "invalid_credentials_json")


def test_knowledge_service_pdf_via_pypdf_and_legacy_xls_graceful(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import logging

    import pypdf

    from app.services.knowledge_service import _load_file_text

    # 1. PDF extraction via pypdf.PdfReader (no langchain_community)
    pdf_path = tmp_path / "catalog.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")

    opened_paths: list[str] = []

    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakePdfReader:
        def __init__(self, path: str) -> None:
            opened_paths.append(path)
            self.pages = [
                FakePage("  Trang 1: Hạt điều Bình Phước  "),
                FakePage("   "),
                FakePage("Trang 2: Yến sào Khánh Hòa"),
            ]

    monkeypatch.setattr(pypdf, "PdfReader", FakePdfReader)
    extracted_pdf = _load_file_text(pdf_path)
    assert opened_paths == [str(pdf_path)]
    assert extracted_pdf == "Trang 1: Hạt điều Bình Phước\n\nTrang 2: Yến sào Khánh Hòa"

    # 2. Legacy .xls returns "" and logs a warning without pandas
    xls_path = tmp_path / "legacy_prices.xls"
    xls_path.write_bytes(b"fake xls binary")
    with caplog.at_level(logging.WARNING, logger="app.services.knowledge_service"):
        extracted_xls = _load_file_text(xls_path)
    assert extracted_xls == ""
    assert any(".xls" in rec.message and ".xlsx" in rec.message for rec in caplog.records)





