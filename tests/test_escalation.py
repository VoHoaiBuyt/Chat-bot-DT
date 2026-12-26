from __future__ import annotations

import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.db import Database
from app.main import create_app
from app.services.escalation_service import (
    DIRECT_HUMAN_HANDOFF_REPLY,
    ESCALATION_SYSTEM_INSTRUCTION,
    REASON_COMPLAINT,
    REASON_HUMAN_REQUEST,
    REASON_LABELS,
    REASON_UNCERTAIN,
    EscalationService,
    build_escalation_summary,
    detect_channel,
    detect_direct_human_request,
    ensure_escalation_notice,
    parse_escalation_marker,
)
from app.services.integrations.google_sheet import (
    SUPPORT_SHEET_HEADERS,
    append_support_request_to_sheet,
)
from app.services.knowledge_service import DEFAULT_DT_FOOD_SYSTEM_PROMPT
from tests.conftest import FakeToolCallingChatModel


class FakeWorksheetNotFound(Exception):
    """Fake gspread WorksheetNotFound exception for offline tests."""


class FakeWorksheet:
    def __init__(self, title: str, initial_row1: list[str] | None = None) -> None:
        self.title = title
        self.rows: list[list[Any]] = []
        self.append_calls: list[dict[str, Any]] = []
        self._row1 = initial_row1 if initial_row1 is not None else []

    def row_values(self, row_index: int) -> list[str]:
        if row_index == 1:
            if self.rows:
                return [str(cell) for cell in self.rows[0]]
            return list(self._row1)
        return []

    def append_row(self, values: list[Any], value_input_option: str = "RAW") -> None:
        self.rows.append(list(values))
        self.append_calls.append(
            {"values": list(values), "value_input_option": value_input_option}
        )


class FakeSpreadsheet:
    def __init__(
        self,
        worksheets: dict[str, FakeWorksheet] | None = None,
        *,
        fail_on_add: Exception | None = None,
    ) -> None:
        self.worksheets_map: dict[str, FakeWorksheet] = worksheets or {}
        self.added_worksheets: list[dict[str, Any]] = []
        self.fail_on_add = fail_on_add

    def worksheet(self, title: str) -> FakeWorksheet:
        if title not in self.worksheets_map:
            raise FakeWorksheetNotFound(f"Worksheet '{title}' not found")
        return self.worksheets_map[title]

    def add_worksheet(self, title: str, rows: int, cols: int) -> FakeWorksheet:
        if self.fail_on_add is not None:
            raise self.fail_on_add
        ws = FakeWorksheet(title=title)
        self.worksheets_map[title] = ws
        self.added_worksheets.append({"title": title, "rows": rows, "cols": cols})
        return ws


class FakeGSpreadClient:
    def __init__(
        self,
        spreadsheet: FakeSpreadsheet | None = None,
        *,
        open_error: Exception | None = None,
    ) -> None:
        self.spreadsheet = spreadsheet or FakeSpreadsheet()
        self.open_error = open_error
        self.opened_keys: list[str] = []

    def open_by_key(self, sheet_id: str) -> FakeSpreadsheet:
        self.opened_keys.append(sheet_id)
        if self.open_error is not None:
            raise self.open_error
        return self.spreadsheet


def install_fake_gspread(
    monkeypatch: pytest.MonkeyPatch,
    *,
    spreadsheet: FakeSpreadsheet | None = None,
    auth_error: Exception | None = None,
    open_error: Exception | None = None,
) -> tuple[FakeGSpreadClient, list[str]]:
    client = FakeGSpreadClient(spreadsheet=spreadsheet, open_error=open_error)
    auth_filenames: list[str] = []

    def service_account(filename: str) -> FakeGSpreadClient:
        auth_filenames.append(filename)
        if auth_error is not None:
            raise auth_error
        return client

    fake_module = types.SimpleNamespace(
        service_account=service_account,
        exceptions=types.SimpleNamespace(WorksheetNotFound=FakeWorksheetNotFound),
    )
    monkeypatch.setitem(sys.modules, "gspread", fake_module)
    return client, auth_filenames


class ScriptedChatModel(FakeToolCallingChatModel):
    """Fake chat model returning scripted replies per question while supporting tool calls."""

    reply_fn: Callable[[str], str] = Field(
        default_factory=lambda: (lambda q: f"Trả lời bình thường cho: {q}")
    )
    use_tool_when_bound: bool = True

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))

        last_human = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_human = str(msg.content)
                break

        if (
            self.use_tool_when_bound
            and "search_team_knowledge" in self.bound_tool_names
            and not isinstance(messages[-1], ToolMessage)
        ):
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_team_knowledge",
                        "args": {"query": last_human},
                        "id": f"call_{len(self.calls)}",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        reply = self.reply_fn(last_human)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def _make_credentials_file(tmp_path: Path) -> str:
    cred_path = tmp_path / "credentials.json"
    cred_path.write_text('{"type": "service_account"}', encoding="utf-8")
    return str(cred_path)


def test_detect_direct_human_request_phrases_and_identity_exclusions() -> None:
    assert detect_direct_human_request("Cho em gặp nhân viên tư vấn ạ") is True
    assert detect_direct_human_request("cho gặp người thật đi shop") is True
    assert detect_direct_human_request("gap nhan vien ho tro") is True
    assert detect_direct_human_request("Toi muon noi chuyen voi nguoi that") is True
    assert detect_direct_human_request("Chuyển sang nhân viên giúp anh") is True

    # Must NOT trigger on identity questions or empty text
    assert detect_direct_human_request("Bạn là AI hay nhân viên?") is False
    assert detect_direct_human_request("Em là ai?") is False
    assert detect_direct_human_request("Shop là người thật hay bot vậy?") is False
    assert detect_direct_human_request("   ") is False


def test_parse_marker_ensure_notice_channel_and_summary_helpers() -> None:
    cleaned, reason = parse_escalation_marker(
        "Dạ em xin lỗi anh/chị nhiều ạ.\n[ESCALATE:complaint]"
    )
    assert cleaned == "Dạ em xin lỗi anh/chị nhiều ạ."
    assert reason == REASON_COMPLAINT

    # Case-insensitive and strips multiple occurrences
    cleaned2, reason2 = parse_escalation_marker(
        "Chưa có thông tin [escalate:uncertain] ạ [ESCALATE:UNCERTAIN]"
    )
    assert "[ESCALATE" not in cleaned2.upper()
    assert reason2 == REASON_UNCERTAIN

    # ensure_escalation_notice appends handoff phrase when missing
    noticed = ensure_escalation_notice("Dạ bên em chưa có thông tin sản phẩm này.", REASON_UNCERTAIN)
    assert "chuyển cho nhân viên" in noticed.lower()

    # Empty answer gets a complete fallback reply with handoff notice
    empty_complaint = ensure_escalation_notice("", REASON_COMPLAINT)
    assert "chuyển cho nhân viên" in empty_complaint.lower()

    # Channel detection
    assert detect_channel("fb:99887766") == "Messenger"
    assert detect_channel("conv-api-1") == "API"
    assert detect_channel("conv-api-1", explicit_channel="Zalo") == "Zalo"

    # Summary includes latest message and up to last 4 history rows, capped cleanly
    rows = [
        {"role": "user", "content": "msg 1"},
        {"role": "assistant", "content": "bot 1"},
        {"role": "user", "content": "msg 2"},
        {"role": "assistant", "content": "bot 2"},
        {"role": "user", "content": "msg 3"},
    ]
    summary = build_escalation_summary("Hàng giao bị vỡ", rows, max_chars=500)
    assert "Khách nhắn: Hàng giao bị vỡ" in summary
    assert "msg 1" not in summary  # only last 4 rows
    assert "bot 1" in summary
    assert "msg 3" in summary

    truncated = build_escalation_summary("A" * 200, [], max_chars=50)
    assert len(truncated) == 50
    assert truncated.endswith("...")


def test_default_prompt_rule3_aligned_with_uncertain_marker() -> None:
    assert "[ESCALATE:uncertain]" in DEFAULT_DT_FOOD_SYSTEM_PROMPT
    assert "chuyển cho nhân viên hỗ trợ" in DEFAULT_DT_FOOD_SYSTEM_PROMPT.lower()


@pytest.mark.parametrize(
    "question",
    [
        "Cho em gặp nhân viên",
        "cho gặp người thật",
        "gap nhan vien",
    ],
)
def test_layer1_direct_human_request_skips_llm_and_persists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
    question: str,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    llm = ScriptedChatModel()
    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-123",
        google_credentials_path=cred_path,
        google_support_sheet_name="Cần hỗ trợ",
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={
                "user_id": "u_layer1",
                "conversation_id": "conv_layer1",
                "question": question,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["escalated"] is True
        assert data["escalation_reason"] == REASON_HUMAN_REQUEST
        assert "em đã chuyển cho nhân viên" in data["answer"].lower()
        assert data["answer"].startswith(DIRECT_HUMAN_HANDOFF_REPLY)
        assert data["handoff_id"] is not None
        assert data["handoff_id"].startswith("HO-")
        assert "HO-" not in data["answer"]
        assert data["sources"] == []

        # LLM was NOT called
        assert len(llm.calls) == 0

        # DB support_escalations + handoff_requests + chat_messages verified
        db: Database = app.state.db
        handoff_row = app.state.chat_service.handoff_service.get_handoff("dtfood", data["handoff_id"])
        assert handoff_row is not None
        assert handoff_row["status"] == "pending_agent"
        escalations = db.list_support_escalations("dtfood")
        assert len(escalations) == 1
        assert escalations[0]["reason"] == REASON_HUMAN_REQUEST
        assert escalations[0]["channel"] == "API"
        assert escalations[0]["customer_message"] == question
        assert escalations[0]["sheet_synced"] is True
        assert escalations[0]["sheet_error"] == ""

        hist = client.get(
            "/v1/conversations/conv_layer1?user_id=u_layer1",
            headers={"X-Visitor-Token": data["session_token"]},
        )
        assert hist.status_code == 200
        assert [m["content"] for m in hist.json()["messages"]] == [
            question,
            data["answer"],
        ]

        # Sheet auto-created "Cần hỗ trợ" with header + 1 data row using RAW
        ws = spreadsheet.worksheets_map["Cần hỗ trợ"]
        assert len(ws.rows) == 2
        assert ws.rows[0] == SUPPORT_SHEET_HEADERS
        assert ws.rows[1][1:5] == [
            "u_layer1",
            "conv_layer1",
            "API",
            REASON_LABELS[REASON_HUMAN_REQUEST],
        ]
        assert ws.rows[1][6] == "Chờ xử lý"
        assert all(call["value_input_option"] == "RAW" for call in ws.append_calls)


@pytest.mark.parametrize("identity_question", ["Bạn là AI hay nhân viên?", "Em là ai?"])
def test_identity_questions_do_not_trigger_layer1_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
    identity_question: str,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    llm = ScriptedChatModel(
        reply_fn=lambda q: "Dạ, em là trợ lý AI của Siêu Thị DT ạ."
    )
    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-123",
        google_credentials_path=cred_path,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={
                "user_id": "u_ident",
                "conversation_id": "conv_ident",
                "question": identity_question,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["escalated"] is False
        assert data["escalation_reason"] is None
        assert len(llm.calls) >= 1
        assert app.state.db.list_support_escalations("dtfood") == []
        assert "Cần hỗ trợ" not in spreadsheet.worksheets_map


@pytest.mark.parametrize("use_tool_calling", [True, False])
@pytest.mark.parametrize(
    ("marker_reason", "raw_reply"),
    [
        (
            REASON_COMPLAINT,
            "Dạ em rất xin lỗi anh/chị vì đơn hàng bị giao chậm ạ.\n[ESCALATE:complaint]",
        ),
        (
            REASON_UNCERTAIN,
            "Dạ hiện tại em chưa có đủ thông tin về chương trình sỉ này ạ.\n[ESCALATE:uncertain]",
        ),
    ],
)
def test_layer2_escalation_markers_in_both_chat_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
    use_tool_calling: bool,
    marker_reason: str,
    raw_reply: str,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    llm = ScriptedChatModel(reply_fn=lambda _q: raw_reply)
    settings = make_settings(
        llm_use_tool_calling=use_tool_calling,
        enable_google_sheet=True,
        google_sheet_id="sheet-layer2",
        google_credentials_path=cred_path,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={
                "user_id": "u_l2",
                "conversation_id": "conv_l2",
                "question": "Kiểm tra giúp tôi vấn đề này",
            },
        )
        assert resp.status_code == 200
        data = resp.json()

        # Marker stripped, handoff notice guaranteed, escalation fields populated
        assert "[ESCALATE" not in data["answer"]
        assert "chuyển cho nhân viên" in data["answer"].lower()
        assert data["escalated"] is True
        assert data["escalation_reason"] == marker_reason

        # System prompt included ESCALATION_SYSTEM_INSTRUCTION
        assert len(llm.calls) >= 1
        assert isinstance(llm.calls[0][0], SystemMessage)
        assert ESCALATION_SYSTEM_INSTRUCTION in str(llm.calls[0][0].content)

        # chat_messages stores clean answer without marker
        hist = client.get(
            "/v1/conversations/conv_l2?user_id=u_l2",
            headers={"X-Visitor-Token": data["session_token"]},
        )
        assert hist.status_code == 200
        assistant_msg = hist.json()["messages"][1]["content"]
        assert "[ESCALATE" not in assistant_msg
        assert assistant_msg == data["answer"]

        # SQLite support_escalations and Google Sheet updated
        escalations = app.state.db.list_support_escalations("dtfood")
        assert len(escalations) == 1
        assert escalations[0]["reason"] == marker_reason
        assert escalations[0]["sheet_synced"] is True

        ws = spreadsheet.worksheets_map["Cần hỗ trợ"]
        assert len(ws.rows) == 2
        assert ws.rows[1][4] == REASON_LABELS[marker_reason]


@pytest.mark.parametrize(
    ("question", "reply"),
    [
        ("Hạt điều giá bao nhiêu?", "Dạ hạt điều 500g giá 185.000đ ạ."),
        (
            "Hôm nay thời tiết thế nào?",
            "Dạ em xin phép chỉ hỗ trợ thông tin về các sản phẩm của Siêu Thị DT ạ.",
        ),
        (
            "Sản phẩm này có chữa bệnh tiểu đường không?",
            "Dạ bên em không tư vấn điều trị bệnh, anh/chị vui lòng hỏi bác sĩ ạ.",
        ),
    ],
)
def test_non_escalated_answers_do_not_touch_sheet_or_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
    question: str,
    reply: str,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    llm = ScriptedChatModel(reply_fn=lambda _q: reply)
    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-normal",
        google_credentials_path=cred_path,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={"user_id": "u_norm", "conversation_id": "conv_norm", "question": question},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["escalated"] is False
        assert data["escalation_reason"] is None
        assert data["answer"] == reply
        assert app.state.db.list_support_escalations("dtfood") == []
        assert "Cần hỗ trợ" not in spreadsheet.worksheets_map


def test_bot_continues_answering_normally_after_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    llm = ScriptedChatModel(
        reply_fn=lambda q: (
            "Dạ em xin lỗi vì giao chậm ạ.\n[ESCALATE:complaint]"
            if "giao chậm" in q
            else "Dạ hạt điều 500g bên em giá 185.000đ ạ."
        )
    )
    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-continue",
        google_credentials_path=cred_path,
    )
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as client:
        # Turn 1: Layer 1 escalation
        r1 = client.post(
            "/v1/chat",
            json={
                "user_id": "u_flow",
                "conversation_id": "conv_flow",
                "question": "Cho tôi gặp nhân viên",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["escalated"] is True
        assert r1.json()["escalation_reason"] == REASON_HUMAN_REQUEST
        assert len(llm.calls) == 0
        vtok = r1.json()["session_token"]

        # Turn 2: Same conversation continues normally via LLM
        r2 = client.post(
            "/v1/chat",
            headers={"X-Visitor-Token": vtok},
            json={
                "user_id": "u_flow",
                "conversation_id": "conv_flow",
                "question": "Hạt điều giá bao nhiêu?",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["escalated"] is False
        assert r2.json()["escalation_reason"] is None
        assert "185.000đ" in r2.json()["answer"]
        assert len(llm.calls) >= 1

        # Turn 3: Layer 2 escalation in same conversation (different conversation? no, let's check cooldown=0 or new conv)
        # Here cooldown=30 so Sheet won't duplicate, let's check history has 4 messages cleanly
        hist = client.get(
            "/v1/conversations/conv_flow?user_id=u_flow",
            headers={"X-Visitor-Token": vtok},
        )
        assert hist.status_code == 200
        assert [m["role"] for m in hist.json()["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]


def test_escalation_cooldown_dedup_retry_and_new_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
) -> None:
    spreadsheet = FakeSpreadsheet()
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)
    cred_path = _make_credentials_file(tmp_path)

    settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-dedup",
        google_credentials_path=cred_path,
        escalation_cooldown_minutes=30,
    )
    db = Database(settings.db_path)
    try:
        service = EscalationService(db=db, settings=settings)

        # 1. Seed a failed sync record (sheet_synced=0) within cooldown -> retry MUST be allowed
        db.create_support_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_1",
            channel="API",
            reason=REASON_COMPLAINT,
            customer_message="Lần 1 lỗi mạng",
            sheet_synced=False,
            sheet_error="timeout",
        )
        res_retry = service.record_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_1",
            reason=REASON_COMPLAINT,
            customer_message="Nhắn lại khiếu nại",
            recent_rows=[],
        )
        assert res_retry["deduplicated"] is False
        assert res_retry["sheet_synced"] is True
        ws = spreadsheet.worksheets_map["Cần hỗ trợ"]
        assert len(ws.rows) == 2  # header + 1 data row

        # 2. Repeat within cooldown after sheet_synced=1 -> MUST deduplicate
        res_dup = service.record_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_1",
            reason=REASON_HUMAN_REQUEST,
            customer_message="Gặp nhân viên lần nữa",
            recent_rows=[],
        )
        assert res_dup["deduplicated"] is True
        assert res_dup["sheet_synced"] is False
        assert len(ws.rows) == 2  # no duplicate Sheet row
        assert len(db.list_support_escalations("dtfood")) == 2  # initial failed + successful retry

        # 3. Different conversation_id for same user within cooldown -> MUST be allowed
        res_other_conv = service.record_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_2",
            reason=REASON_UNCERTAIN,
            customer_message="Hỏi đơn mới",
            recent_rows=[],
        )
        assert res_other_conv["deduplicated"] is False
        assert res_other_conv["sheet_synced"] is True
        assert len(ws.rows) == 3

        # 4. Expired cooldown for another conversation -> MUST be allowed
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=31)).isoformat()
        db.create_support_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_old",
            channel="API",
            reason=REASON_COMPLAINT,
            customer_message="Cũ rồi",
            sheet_synced=True,
            created_at=old_ts,
        )
        res_after_cooldown = service.record_escalation(
            team_id="dtfood",
            user_id="u_dedup",
            conversation_id="conv_old",
            reason=REASON_COMPLAINT,
            customer_message="Mới sau 31 phút",
            recent_rows=[],
        )
        assert res_after_cooldown["deduplicated"] is False
        assert res_after_cooldown["sheet_synced"] is True
        assert len(ws.rows) == 4
    finally:
        db.close()


def test_google_sheet_creation_headers_messenger_channel_and_failure_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_settings,
    fake_embeddings,
) -> None:
    # A. Disabled / not configured / missing credentials
    disabled_settings = make_settings(enable_google_sheet=False)
    assert append_support_request_to_sheet(
        disabled_settings,
        user_id="u1",
        conversation_id="c1",
        channel="API",
        reason_label="Lý do",
        content_and_summary="Tóm tắt",
    ) == (False, "disabled")

    no_id_settings = make_settings(enable_google_sheet=True, google_sheet_id="")
    assert append_support_request_to_sheet(
        no_id_settings,
        user_id="u1",
        conversation_id="c1",
        channel="API",
        reason_label="Lý do",
        content_and_summary="Tóm tắt",
    ) == (False, "not_configured")

    missing_cred_settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-x",
        google_credentials_path=str(tmp_path / "missing.json"),
    )
    assert append_support_request_to_sheet(
        missing_cred_settings,
        user_id="u1",
        conversation_id="c1",
        channel="API",
        reason_label="Lý do",
        content_and_summary="Tóm tắt",
    ) == (False, "credentials_not_found")

    # B. Existing empty worksheet adds header once, Messenger channel detected from fb:*
    cred_path = _make_credentials_file(tmp_path)
    empty_ws = FakeWorksheet("Cần hỗ trợ", initial_row1=[])
    spreadsheet = FakeSpreadsheet({"Cần hỗ trợ": empty_ws})
    install_fake_gspread(monkeypatch, spreadsheet=spreadsheet)

    ok_settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-fb",
        google_credentials_path=cred_path,
    )
    db = Database(ok_settings.db_path)
    try:
        svc = EscalationService(db=db, settings=ok_settings)
        res = svc.record_escalation(
            team_id="dtfood",
            user_id="fb_user_1",
            conversation_id="fb:123456789",
            reason=REASON_COMPLAINT,
            customer_message="Hàng giao thiếu",
            recent_rows=[],
        )
        assert res["sheet_synced"] is True
        assert len(empty_ws.rows) == 2
        assert empty_ws.rows[0] == SUPPORT_SHEET_HEADERS
        assert empty_ws.rows[1][2] == "fb:123456789"
        assert empty_ws.rows[1][3] == "Messenger"
        assert all(c["value_input_option"] == "RAW" for c in empty_ws.append_calls)
    finally:
        db.close()

    # C. gspread exception must NOT crash chat and records sheet_synced=False + sheet_error
    install_fake_gspread(monkeypatch, open_error=RuntimeError("Google API 503"))
    llm = ScriptedChatModel(reply_fn=lambda _q: "Xin lỗi anh/chị.\n[ESCALATE:complaint]")
    fail_storage = tmp_path / "storage_fail"
    fail_settings = make_settings(
        enable_google_sheet=True,
        google_sheet_id="sheet-broken",
        google_credentials_path=cred_path,
        storage_dir=str(fail_storage),
        db_path=str(fail_storage / "chatbot.db"),
        faiss_dir=str(fail_storage / "faiss"),
    )
    app = create_app(settings=fail_settings, embeddings=fake_embeddings, llm=llm)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat",
            json={
                "user_id": "u_fail",
                "conversation_id": "conv_fail",
                "question": "Sản phẩm bị hỏng rồi",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["escalated"] is True
        assert data["escalation_reason"] == REASON_COMPLAINT
        assert "chuyển cho nhân viên" in data["answer"].lower()

        rows = app.state.db.list_support_escalations("dtfood")
        assert len(rows) == 1
        assert rows[0]["channel"] == "API"
        assert rows[0]["sheet_synced"] is False
        assert "Google API 503" in rows[0]["sheet_error"]
