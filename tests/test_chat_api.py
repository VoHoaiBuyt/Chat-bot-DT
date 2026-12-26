from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.services.chat_service import ChatService
from app.services.knowledge_service import KnowledgeService
from app.services.rag_service import RAGService


TEAM_A_BEARER = {"Authorization": "Bearer key-dtfood"}
TEAM_B_BEARER = {"Authorization": "Bearer key-team-b"}


def test_chat_basic_response_and_health(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["health"] == "/health"

    resp = client.post(
        "/v1/chat",
        json={"user_id": "u1", "conversation_id": "c1", "question": "Hạt điều giá bao nhiêu?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["user_id"] == "u1"
    assert data["conversation_id"] == "c1"
    assert data["team_id"] == "dtfood"
    assert isinstance(data["answer"], str) and len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) >= 1
    assert data["created_at"]


def test_chat_normalization_and_validation(client: TestClient) -> None:
    # Blank user_id -> "anonymous", blank conversation_id -> generated UUID
    resp = client.post(
        "/v1/chat",
        json={"user_id": "   ", "conversation_id": "", "question": "Xin chào"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["user_id"] == "anonymous"
    parsed_uuid = uuid.UUID(data["conversation_id"])
    assert str(parsed_uuid) == data["conversation_id"]

    # Empty / whitespace question -> 422
    assert client.post("/v1/chat", json={"question": ""}).status_code == 422
    assert client.post("/v1/chat", json={"question": "   \n\t  "}).status_code == 422


def test_chat_multi_turn_persistence_and_history_endpoint(
    client: TestClient, fake_llm
) -> None:
    conv_id = "conv-multi-1"
    r1 = client.post(
        "/v1/chat",
        json={"user_id": "u_hist", "conversation_id": conv_id, "question": "Hạt điều 500g?"},
    )
    assert r1.status_code == 200
    a1 = r1.json()["answer"]
    vtok = r1.json()["session_token"]

    calls_before_turn2 = len(fake_llm.calls)
    r2 = client.post(
        "/v1/chat",
        headers={"X-Visitor-Token": vtok},
        json={"user_id": "u_hist", "conversation_id": conv_id, "question": "Cho tôi đặt 2 hộp"},
    )
    assert r2.status_code == 200

    # Inspect the first LLM call of turn 2 to verify prior history was passed to agent
    turn2_first_call_msgs = fake_llm.calls[calls_before_turn2]
    human_and_ai = [
        (type(m).__name__, m.content)
        for m in turn2_first_call_msgs
        if isinstance(m, (HumanMessage, AIMessage))
    ]
    assert ("HumanMessage", "Hạt điều 500g?") in human_and_ai
    assert ("AIMessage", a1) in human_and_ai
    assert human_and_ai[-1] == ("HumanMessage", "Cho tôi đặt 2 hộp")

    hist_resp = client.get(
        f"/v1/conversations/{conv_id}?user_id=u_hist",
        headers={"X-Visitor-Token": vtok},
    )
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["team_id"] == "dtfood"
    assert hist["user_id"] == "u_hist"
    assert hist["conversation_id"] == conv_id
    assert [m["role"] for m in hist["messages"]] == ["user", "assistant", "user", "assistant"]
    assert hist["messages"][0]["content"] == "Hạt điều 500g?"
    assert hist["messages"][1]["content"] == a1
    assert hist["messages"][2]["content"] == "Cho tôi đặt 2 hộp"


def test_team_prompt_injection_updates_system_prompt(
    client: TestClient, fake_llm
) -> None:
    # Find seeded prompt for dtfood
    prompts_resp = client.get("/v1/knowledge?item_type=prompt", headers=TEAM_A_BEARER)
    assert prompts_resp.status_code == 200
    prompts = prompts_resp.json()["items"]
    assert len(prompts) >= 1
    prompt_id = prompts[0]["id"]

    new_prompt_text = "CUSTOM_PROMPT_MARKER_2026: Bạn là trợ lý chuyên biệt của DT Food."
    put_resp = client.put(
        f"/v1/knowledge/{prompt_id}",
        headers=TEAM_A_BEARER,
        json={"content": new_prompt_text},
    )
    assert put_resp.status_code == 200

    chat_resp = client.post(
        "/v1/chat",
        headers=TEAM_A_BEARER,
        json={"user_id": "u_prompt", "conversation_id": "c_prompt", "question": "Xin chào"},
    )
    assert chat_resp.status_code == 200

    last_call = fake_llm.calls[-1]
    assert isinstance(last_call[0], SystemMessage)
    assert "CUSTOM_PROMPT_MARKER_2026" in str(last_call[0].content)


def test_think_tag_stripping_and_chat_auth_mode(
    make_settings, fake_embeddings, fake_llm
) -> None:
    fake_llm.emit_think_tag = True
    settings = make_settings(require_auth_for_chat=True)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)

    with TestClient(app) as c:
        # Missing key when require_auth_for_chat=True -> 401
        assert c.post("/v1/chat", json={"question": "hi"}).status_code == 401
        # Invalid key -> 403
        assert (
            c.post(
                "/v1/chat",
                headers={"X-API-Key": "bad"},
                json={"question": "hi"},
            ).status_code
            == 403
        )
        # Valid key -> 200 and <think> tag stripped
        ok = c.post(
            "/v1/chat",
            headers=TEAM_B_BEARER,
            json={"user_id": "u_b", "conversation_id": "c_b", "question": "hi"},
        )
        assert ok.status_code == 200
        assert ok.json()["team_id"] == "team_b"
        assert "<think>" not in ok.json()["answer"]


def test_messenger_webhook_toggle(make_settings, fake_embeddings, fake_llm) -> None:
    # Disabled by default -> 404
    disabled_app = create_app(
        settings=make_settings(enable_messenger=False),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(disabled_app) as c_off:
        assert c_off.get("/webhook").status_code == 404
        assert c_off.post("/webhook", json={}).status_code == 404

    # Enabled -> GET /webhook verifies token
    enabled_app = create_app(
        settings=make_settings(enable_messenger=True, verify_token="my-secret-verify"),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(enabled_app) as c_on:
        ok = c_on.get(
            "/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "my-secret-verify",
                "hub.challenge": "987654",
            },
        )
        assert ok.status_code == 200
        assert ok.text == "987654"

        bad = c_on.get(
            "/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "wrong",
                "hub.challenge": "987654",
            },
        )
        assert bad.status_code == 403


def test_settings_normalized_llm_base_url() -> None:
    assert (
        Settings(llm_base_url="http://vps:8000/v1/chat/completions/").normalized_llm_base_url()
        == "http://vps:8000/v1"
    )
    assert (
        Settings(llm_base_url="http://vps:8000/v1/CHAT/COMPLETIONS").normalized_llm_base_url()
        == "http://vps:8000/v1"
    )
    assert (
        Settings(llm_base_url="  https://vps.example.com/v1/  ").normalized_llm_base_url()
        == "https://vps.example.com/v1"
    )
    assert Settings(llm_base_url="   ").normalized_llm_base_url() == ""


def test_chat_service_resolve_model_openai_compatible(
    make_settings, fake_embeddings
) -> None:
    from langchain_openai import ChatOpenAI

    settings = make_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://vps:8000/v1/chat/completions/",
        llm_api_key="",
        llm_model="Qwen3-VL-4B",
    )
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
        service = ChatService(
            db=db,
            knowledge_service=ks,
            rag_service=rag,
            settings=settings,
            llm=None,
        )
        model = service._resolve_model()
        assert isinstance(model, ChatOpenAI)
        base_url = getattr(model, "openai_api_base", None) or getattr(model, "base_url", None)
        assert str(base_url).rstrip("/") == "http://vps:8000/v1"
        model_name = getattr(model, "model_name", None) or getattr(model, "model", None)
        assert model_name == "Qwen3-VL-4B"
        api_key = getattr(model, "openai_api_key", None) or getattr(model, "api_key", None)
        raw_key = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else str(api_key or "")
        assert len(raw_key.strip()) > 0
    finally:
        db.close()


def test_chat_direct_rag_injection_without_tool_calling(
    make_settings, fake_embeddings, fake_llm
) -> None:
    settings = make_settings(llm_use_tool_calling=False)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)

    with TestClient(app) as c:
        r1 = c.post(
            "/v1/chat",
            json={
                "user_id": "u_direct",
                "conversation_id": "c_direct",
                "question": "Hạt điều giá bao nhiêu?",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        vtok = d1["session_token"]
        assert len(d1["sources"]) >= 1
        assert fake_llm.bound_tool_names == []
        assert len(fake_llm.calls) == 1

        sys_msg = fake_llm.calls[0][0]
        assert isinstance(sys_msg, SystemMessage)
        sys_text = str(sys_msg.content)
        assert "DT Food" in sys_text
        assert "Hạt điều rang muối Bình Phước" in sys_text

        r2 = c.post(
            "/v1/chat",
            headers={"X-Visitor-Token": vtok},
            json={
                "user_id": "u_direct",
                "conversation_id": "c_direct",
                "question": "Giao hàng miễn phí từ đơn bao nhiêu?",
            },
        )
        assert r2.status_code == 200
        assert len(fake_llm.calls) == 2

        turn2_msgs = fake_llm.calls[1]
        human_and_ai = [
            (type(m).__name__, m.content)
            for m in turn2_msgs
            if isinstance(m, (HumanMessage, AIMessage))
        ]
        assert human_and_ai == [
            ("HumanMessage", "Hạt điều giá bao nhiêu?"),
            ("AIMessage", d1["answer"]),
            ("HumanMessage", "Giao hàng miễn phí từ đơn bao nhiêu?"),
        ]

        hist = c.get(
            "/v1/conversations/c_direct?user_id=u_direct",
            headers={"X-Visitor-Token": vtok},
        )
        assert hist.status_code == 200
        assert [m["role"] for m in hist.json()["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]


@pytest.mark.parametrize(
    "error_message",
    [
        (
            "Error code: 400 - {'error': {'message': \"tool call validation failed: "
            "attempted to call tool 'searchTeamKnowledge' which was not in request.tools\", "
            "'code': 'tool_use_failed'}}"
        ),
        (
            "Error code: 413 - {'error': {'message': 'Request too large for model "
            "qwen/qwen3.8-27b on tokens per minute (TPM): Limit 7000, Requested 8100', "
            "'type': 'tokens', 'code': 'rate_limit_exceeded'}}"
        ),
    ],
)
def test_chat_agent_error_falls_back_to_direct_rag(
    make_settings, fake_embeddings, error_message: str
) -> None:
    from langchain_core.runnables import RunnableLambda
    from tests.conftest import FakeToolCallingChatModel

    class FailOnBoundToolsLLM(FakeToolCallingChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            def _raise_error(_input):
                raise RuntimeError(error_message)

            return RunnableLambda(_raise_error)

    llm = FailOnBoundToolsLLM()
    settings = make_settings(llm_use_tool_calling=True)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as c:
        resp = c.post(
            "/v1/chat",
            json={
                "user_id": "u_fallback",
                "conversation_id": "c_fallback",
                "question": "Hạt điều giá bao nhiêu?",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["sources"]) >= 1
        assert len(llm.calls) == 1
        assert isinstance(llm.calls[0][0], SystemMessage)
        assert "Hạt điều rang muối Bình Phước" in str(llm.calls[0][0].content)
        assert "Answer for 'Hạt điều giá bao nhiêu?'" in data["answer"]

        hist = c.get(
            "/v1/conversations/c_fallback?user_id=u_fallback",
            headers={"X-Visitor-Token": data["session_token"]},
        )
        assert hist.status_code == 200
        assert [m["role"] for m in hist.json()["messages"]] == ["user", "assistant"]


def test_tool_calling_mode_prefetches_rag_when_model_skips_tool_call(
    make_settings, fake_embeddings
) -> None:
    from langchain_core.outputs import ChatGeneration, ChatResult
    from tests.conftest import FakeToolCallingChatModel

    class NoToolCallChatModel(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            last_human = ""
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage):
                    last_human = str(msg.content)
                    break
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=f"Direct answer for '{last_human}'")
                    )
                ]
            )

    llm = NoToolCallChatModel()
    settings = make_settings(llm_use_tool_calling=True)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as c:
        resp = c.post(
            "/v1/chat",
            json={
                "user_id": "u_prefetch",
                "conversation_id": "c_prefetch",
                "question": "Hạt điều giá bao nhiêu?",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["sources"]) >= 1
        assert len(llm.calls) == 1
        assert isinstance(llm.calls[0][0], SystemMessage)
        assert "Hạt điều rang muối Bình Phước" in str(llm.calls[0][0].content)


@pytest.mark.parametrize("use_tool_calling", [False, True])
def test_chat_self_intro_only_on_first_turn_or_identity_question(
    make_settings, fake_embeddings, use_tool_calling: bool
) -> None:
    from langchain_core.outputs import ChatGeneration, ChatResult
    from tests.conftest import FakeToolCallingChatModel

    class AlwaysIntroChatModel(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            last_human = ""
            for msg in reversed(messages):
                if isinstance(msg, HumanMessage):
                    last_human = str(msg.content)
                    break
            reply = (
                "Dạ, em là trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị ạ. "
                f"Thông tin cho '{last_human}' đã sẵn sàng."
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    llm = AlwaysIntroChatModel()
    settings = make_settings(llm_use_tool_calling=use_tool_calling)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=llm)

    with TestClient(app) as c:
        # Turn 1 in conv-intro-1 -> keeps intro, system prompt says ĐẦU TIÊN
        r1 = c.post(
            "/v1/chat",
            json={
                "user_id": "u_intro",
                "conversation_id": "conv-intro-1",
                "question": "Xin chào, hạt điều giá bao nhiêu?",
            },
        )
        assert r1.status_code == 200
        a1 = r1.json()["answer"]
        vtok = r1.json()["session_token"]
        assert "Dạ, em là trợ lý AI của Siêu Thị DT" in a1
        assert "ĐẦU TIÊN" in str(llm.calls[0][0].content)

        # Turn 2 in same conversation -> strips repeated intro, system prompt forbids repeating
        calls_before_turn2 = len(llm.calls)
        r2 = c.post(
            "/v1/chat",
            headers={"X-Visitor-Token": vtok},
            json={
                "user_id": "u_intro",
                "conversation_id": "conv-intro-1",
                "question": "Sản phẩm có giao hàng không?",
            },
        )
        assert r2.status_code == 200
        a2 = r2.json()["answer"]
        assert "TUYỆT ĐỐI KHÔNG lặp lại" in str(llm.calls[calls_before_turn2][0].content)
        assert "em là trợ lý AI của Siêu Thị DT" not in a2
        assert a2 == "Thông tin cho 'Sản phẩm có giao hàng không?' đã sẵn sàng."

        # Turn 3 in same conversation asking identity -> keeps intro
        r3 = c.post(
            "/v1/chat",
            headers={"X-Visitor-Token": vtok},
            json={
                "user_id": "u_intro",
                "conversation_id": "conv-intro-1",
                "question": "Bạn là ai vậy?",
            },
        )
        assert r3.status_code == 200
        a3 = r3.json()["answer"]
        assert "Dạ, em là trợ lý AI của Siêu Thị DT" in a3

        # Turn 1 in a NEW conversation for same user -> keeps intro again
        calls_before_new_conv = len(llm.calls)
        r4 = c.post(
            "/v1/chat",
            json={
                "user_id": "u_intro",
                "conversation_id": "conv-intro-2",
                "question": "Chào shop",
            },
        )
        assert r4.status_code == 200
        a4 = r4.json()["answer"]
        assert "ĐẦU TIÊN" in str(llm.calls[calls_before_new_conv][0].content)
        assert "Dạ, em là trợ lý AI của Siêu Thị DT" in a4

        # Saved history in conv-intro-1 reflects stripped turn-2 answer
        hist = c.get(
            "/v1/conversations/conv-intro-1?user_id=u_intro",
            headers={"X-Visitor-Token": vtok},
        )
        assert hist.status_code == 200
        assistant_msgs = [m["content"] for m in hist.json()["messages"] if m["role"] == "assistant"]
        assert assistant_msgs == [a1, a2, a3]


def test_strip_repeated_ai_intro_edge_cases() -> None:
    from app.services.chat_service import _strip_repeated_ai_intro

    # Sentence form
    assert (
        _strip_repeated_ai_intro(
            "Dạ, em là trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị ạ. Sản phẩm giá 185.000đ ạ.",
            "Giá bao nhiêu?",
        )
        == "Sản phẩm giá 185.000đ ạ."
    )

    # Comma-clause form with multiple sentences (must preserve first clause!)
    assert (
        _strip_repeated_ai_intro(
            "Dạ, em là trợ lý AI của Siêu Thị DT, hiện tại bên em chưa có thông tin. Anh/chị để lại SĐT nhé.",
            "Có bán mật ong không?",
        )
        == "Hiện tại bên em chưa có thông tin. Anh/chị để lại SĐT nhé."
    )

    # Intro-only string must never be blanked out
    assert (
        _strip_repeated_ai_intro(
            "Dạ, em là trợ lý AI của Siêu Thị DT ạ.",
            "Xin chào",
        )
        == "Dạ, em là trợ lý AI của Siêu Thị DT ạ."
    )


