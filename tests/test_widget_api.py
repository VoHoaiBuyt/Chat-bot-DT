from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import WidgetCreate
from app.services.widget_service import DEFAULT_WIDGET_QUICK_REPLIES


TEAM_A_BEARER = {"Authorization": "Bearer key-dtfood"}
TEAM_B_BEARER = {"Authorization": "Bearer key-team-b"}


def _create_widget(
    client: TestClient,
    headers: dict[str, str] = TEAM_A_BEARER,
    **overrides,
) -> dict:
    payload = {
        "name": "Storefront Widget",
        "title": "DT Food Support",
        "subtitle": "Hỗ trợ trực tuyến",
        "primary_color": "#0F766E",
        "position": "bottom-right",
        "allowed_origins": ["*"],
        "quick_replies": ["Sản phẩm nổi bật", "Phí giao hàng"],
        "support_contacts": {
            "hotline": "0909123456",
            "zalo_url": "https://zalo.me/dtfood",
            "messenger_url": "https://m.me/dtfood",
            "email": "support@dtfood.vn",
        },
        "show_sources": True,
    }
    payload.update(overrides)
    resp = client.post("/v1/widgets", headers=headers, json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_widget_crud_cross_team_isolation_and_validation(client: TestClient) -> None:
    # Auth required on management endpoints
    assert client.get("/v1/widgets").status_code == 401
    assert client.post("/v1/widgets", json={"name": "NoAuth"}).status_code == 401
    assert client.get("/v1/widgets", headers={"X-API-Key": "invalid"}).status_code == 403

    # Create (201)
    created = _create_widget(client, headers=TEAM_A_BEARER)
    widget_id = created["id"]
    assert created["team_id"] == "dtfood"
    assert created["widget_key"].startswith("wgt_")
    assert created["is_active"] is True
    assert created["primary_color"] == "#0F766E"
    assert created["position"] == "bottom-right"
    assert created["show_sources"] is True

    # List
    listed_a = client.get("/v1/widgets", headers=TEAM_A_BEARER)
    assert listed_a.status_code == 200
    assert listed_a.json()["team_id"] == "dtfood"
    assert listed_a.json()["total"] == 1
    assert listed_a.json()["items"][0]["id"] == widget_id

    listed_b = client.get("/v1/widgets", headers=TEAM_B_BEARER)
    assert listed_b.status_code == 200
    assert listed_b.json()["total"] == 0

    # Get
    got = client.get(f"/v1/widgets/{widget_id}", headers=TEAM_A_BEARER)
    assert got.status_code == 200
    assert got.json()["widget_key"] == created["widget_key"]

    # Partial update preserves omitted fields
    updated = client.put(
        f"/v1/widgets/{widget_id}",
        headers=TEAM_A_BEARER,
        json={
            "title": "DT Food VIP",
            "primary_color": "#1D4ED8",
            "position": "bottom-left",
        },
    )
    assert updated.status_code == 200
    upd_data = updated.json()
    assert upd_data["title"] == "DT Food VIP"
    assert upd_data["primary_color"] == "#1D4ED8"
    assert upd_data["position"] == "bottom-left"
    assert upd_data["subtitle"] == "Hỗ trợ trực tuyến"
    assert upd_data["widget_key"] == created["widget_key"]

    # Cross-team access returns 404
    assert client.get(f"/v1/widgets/{widget_id}", headers=TEAM_B_BEARER).status_code == 404
    assert (
        client.put(
            f"/v1/widgets/{widget_id}",
            headers=TEAM_B_BEARER,
            json={"title": "Hijacked"},
        ).status_code
        == 404
    )
    assert (
        client.post(f"/v1/widgets/{widget_id}/rotate-key", headers=TEAM_B_BEARER).status_code
        == 404
    )
    assert client.delete(f"/v1/widgets/{widget_id}", headers=TEAM_B_BEARER).status_code == 404

    # Delete
    deleted = client.delete(f"/v1/widgets/{widget_id}", headers=TEAM_A_BEARER)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "id": widget_id}
    assert client.get(f"/v1/widgets/{widget_id}", headers=TEAM_A_BEARER).status_code == 404


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"primary_color": "teal"},
        {"primary_color": "#12345"},
        {"primary_color": "#GGGGGG"},
        {"position": "top-right"},
        {"allowed_origins": ["https://shop.vn/path"]},
        {"allowed_origins": ["ftp://shop.vn"]},
        {"allowed_origins": ["https://a.*.shop.vn"]},
        {"allowed_origins": ["https://shop.vn?foo=bar"]},
        {"allowed_origins": [""]},
        {"avatar_url": "javascript:alert(1)"},
        {"avatar_url": "data:text/html,<script>alert(1)</script>"},
        {"support_contacts": {"zalo_url": "javascript:alert(1)"}},
        {"support_contacts": {"messenger_url": "javascript:void(0)"}},
    ],
)
def test_widget_validation_rejects_invalid_inputs(
    client: TestClient, bad_payload: dict
) -> None:
    resp = client.post("/v1/widgets", headers=TEAM_A_BEARER, json=bad_payload)
    assert resp.status_code == 422, resp.text


def test_widget_key_rotation_invalidates_old_key_and_activates_new(
    client: TestClient,
) -> None:
    created = _create_widget(client, headers=TEAM_A_BEARER)
    widget_id = created["id"]
    old_key = created["widget_key"]

    assert (
        client.get("/v1/widget/config", headers={"X-Widget-Key": old_key}).status_code == 200
    )

    rotated = client.post(f"/v1/widgets/{widget_id}/rotate-key", headers=TEAM_A_BEARER)
    assert rotated.status_code == 200
    new_key = rotated.json()["widget_key"]
    assert new_key.startswith("wgt_")
    assert new_key != old_key

    # Old key is immediately invalidated across public widget endpoints
    assert (
        client.get("/v1/widget/config", headers={"X-Widget-Key": old_key}).status_code == 404
    )
    assert (
        client.post(
            "/v1/widget/chat",
            headers={"X-Widget-Key": old_key},
            json={"question": "Xin chào"},
        ).status_code
        == 404
    )

    # New key is active
    cfg_new = client.get("/v1/widget/config", headers={"X-Widget-Key": new_key})
    assert cfg_new.status_code == 200
    chat_new = client.post(
        "/v1/widget/chat",
        headers={"X-Widget-Key": new_key},
        json={"user_id": "v1", "conversation_id": "c1", "question": "Hạt điều giá bao nhiêu?"},
    )
    assert chat_new.status_code == 200


@pytest.mark.parametrize("header_mode", ["x-api-key", "bearer"])
@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/v1/knowledge", None),
        ("POST", "/v1/knowledge", {"item_type": "faq", "title": "t", "content": "c"}),
        ("GET", "/v1/orders", None),
        ("GET", "/v1/metrics", None),
        ("GET", "/v1/auth/keys", None),
        ("GET", "/v1/widgets", None),
        ("POST", "/v1/widgets", {"name": "Escalated"}),
    ],
)
def test_widget_key_privilege_isolation(
    client: TestClient,
    header_mode: str,
    method: str,
    path: str,
    body: dict | None,
) -> None:
    created = _create_widget(client, headers=TEAM_A_BEARER)
    widget_key = created["widget_key"]

    headers = (
        {"X-API-Key": widget_key}
        if header_mode == "x-api-key"
        else {"Authorization": f"Bearer {widget_key}"}
    )

    resp = client.request(method, path, headers=headers, json=body)
    assert resp.status_code == 403, f"{method} {path} with {header_mode} returned {resp.status_code}"


def test_widget_origin_allowlist_enforcement(client: TestClient) -> None:
    # 1. Empty allowlist -> fail-closed (403) regardless of Origin/Referer
    w_empty = _create_widget(client, headers=TEAM_A_BEARER, allowed_origins=[])
    k_empty = w_empty["widget_key"]
    assert client.get("/v1/widget/config", headers={"X-Widget-Key": k_empty}).status_code == 403
    assert (
        client.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": k_empty, "Origin": "https://any-site.example"},
        ).status_code
        == 403
    )

    # 2. Wildcard '*' -> allows any origin or missing Origin/Referer
    w_star = _create_widget(client, headers=TEAM_A_BEARER, allowed_origins=["*"])
    k_star = w_star["widget_key"]
    assert client.get("/v1/widget/config", headers={"X-Widget-Key": k_star}).status_code == 200
    assert (
        client.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": k_star, "Origin": "https://another.example"},
        ).status_code
        == 200
    )

    # 3. Exact origin match
    w_exact = _create_widget(
        client,
        headers=TEAM_A_BEARER,
        allowed_origins=["https://shop.vn"],
    )
    k_exact = w_exact["widget_key"]
    assert (
        client.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": k_exact, "Origin": "https://shop.vn"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": k_exact, "Origin": "http://shop.vn"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": k_exact, "Origin": "https://sub.shop.vn"},
        ).status_code
        == 403
    )
    assert client.get("/v1/widget/config", headers={"X-Widget-Key": k_exact}).status_code == 403

    # 4. Wildcard subdomain https://*.shop.vn
    w_wild = _create_widget(
        client,
        headers=TEAM_A_BEARER,
        allowed_origins=["https://*.shop.vn"],
    )
    k_wild = w_wild["widget_key"]

    for allowed_origin in ["https://sub.shop.vn", "https://a.b.shop.vn"]:
        assert (
            client.get(
                "/v1/widget/config",
                headers={"X-Widget-Key": k_wild, "Origin": allowed_origin},
            ).status_code
            == 200
        )

    for rejected_origin in [
        "https://evil-shop.vn",
        "https://shop.vn",
        "http://sub.shop.vn",
        "null",
    ]:
        assert (
            client.get(
                "/v1/widget/config",
                headers={"X-Widget-Key": k_wild, "Origin": rejected_origin},
            ).status_code
            == 403
        )

    # Missing Origin & Referer -> 403
    assert client.get("/v1/widget/config", headers={"X-Widget-Key": k_wild}).status_code == 403

    # 5. Referer fallback when Origin header is absent
    assert (
        client.get(
            "/v1/widget/config",
            headers={
                "X-Widget-Key": k_wild,
                "Referer": "https://sub.shop.vn/products/hat-dieu?ref=home",
            },
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/v1/widget/config",
            headers={
                "X-Widget-Key": k_wild,
                "Referer": "https://evil-shop.vn/phish",
            },
        ).status_code
        == 403
    )


def test_widget_default_fallback_mode_and_require_auth(
    make_settings, fake_embeddings, fake_llm
) -> None:
    # Default allow_default_widget_fallback=False -> omitted or "default" returns 401 even when require_auth_for_chat=False
    closed_default_app = create_app(
        settings=make_settings(require_auth_for_chat=False, default_team_id="dtfood"),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(closed_default_app) as c:
        for params in [{}, {"widget_key": "default"}]:
            assert c.get("/v1/widget/config", params=params).status_code == 401
            assert (
                c.post("/v1/widget/chat", params=params, json={"question": "Xin chào"}).status_code
                == 401
            )
            assert (
                c.get("/v1/widget/conversations/conv_def", params=params).status_code == 401
            )

    # Explicit non-production opt-in: allow_default_widget_fallback=True + require_auth_for_chat=False
    open_app = create_app(
        settings=make_settings(
            require_auth_for_chat=False,
            allow_default_widget_fallback=True,
            default_team_id="dtfood",
        ),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(open_app) as c:
        for idx, params in enumerate([{}, {"widget_key": "default"}]):
            cfg = c.get("/v1/widget/config", params=params)
            assert cfg.status_code == 200
            assert "welcome_message" in cfg.json()

            conv_id = f"conv_def_{idx}"
            chat = c.post(
                "/v1/widget/chat",
                params=params,
                json={"user_id": "vis_1", "conversation_id": conv_id, "question": "Xin chào"},
            )
            assert chat.status_code == 200
            assert chat.json()["team_id"] == "dtfood"
            visitor_token = chat.json()["session_token"]
            assert visitor_token

            hist = c.get(
                f"/v1/widget/conversations/{conv_id}",
                params={**params, "user_id": "vis_1"},
                headers={"X-Visitor-Token": visitor_token},
            )
            assert hist.status_code == 200
            assert hist.json()["team_id"] == "dtfood"

    # REQUIRE_AUTH_FOR_CHAT=true -> omitted or "default" returns 401 even if fallback flag set
    strict_app = create_app(
        settings=make_settings(
            require_auth_for_chat=True,
            allow_default_widget_fallback=True,
            default_team_id="dtfood",
        ),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(strict_app) as c:
        for params in [{}, {"widget_key": "default"}]:
            assert c.get("/v1/widget/config", params=params).status_code == 401
            assert (
                c.post("/v1/widget/chat", params=params, json={"question": "Xin chào"}).status_code
                == 401
            )
            assert (
                c.get("/v1/widget/conversations/conv_def", params=params).status_code == 401
            )


def test_disabled_widget_returns_403_across_public_endpoints(client: TestClient) -> None:
    created = _create_widget(client, headers=TEAM_A_BEARER, is_active=False)
    w_key = created["widget_key"]

    assert client.get("/v1/widget/config", headers={"X-Widget-Key": w_key}).status_code == 403
    assert (
        client.post(
            "/v1/widget/chat",
            headers={"X-Widget-Key": w_key},
            json={"user_id": "v1", "conversation_id": "c1", "question": "Xin chào"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/v1/widget/conversations/c1",
            params={"user_id": "v1"},
            headers={"X-Widget-Key": w_key},
        ).status_code
        == 403
    )


def test_public_widget_config_welcome_fallback_and_no_secret_leaks(
    make_settings, fake_embeddings, fake_llm
) -> None:
    custom_greeting = "Xin chào từ cấu hình mặc định của hệ thống!"
    app = create_app(
        settings=make_settings(first_time_greeting_text=custom_greeting),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(app) as c:
        # Empty welcome_message -> falls back to settings.first_time_greeting_text
        w_fallback = _create_widget(
            c,
            headers=TEAM_A_BEARER,
            welcome_message="",
            allowed_origins=["https://shop.vn"],
        )
        resp = c.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": w_fallback["widget_key"], "Origin": "https://shop.vn"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["welcome_message"] == custom_greeting

        # Never leak internal or sensitive fields
        for forbidden_field in ("team_id", "id", "widget_key", "allowed_origins", "is_active"):
            assert forbidden_field not in data

        # Explicit welcome_message overrides fallback
        w_custom = _create_widget(
            c,
            headers=TEAM_A_BEARER,
            welcome_message="Chào mừng bạn đến với DT Food!",
        )
        resp_custom = c.get(
            "/v1/widget/config",
            headers={"X-Widget-Key": w_custom["widget_key"]},
        )
        assert resp_custom.status_code == 200
        assert resp_custom.json()["welcome_message"] == "Chào mừng bạn đến với DT Food!"


def test_public_widget_chat_history_escalation_and_rate_limit(
    make_settings, fake_embeddings, fake_llm
) -> None:
    app = create_app(
        settings=make_settings(widget_visitor_rate_limit_per_minute=2),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(app) as c:
        widget = _create_widget(c, headers=TEAM_B_BEARER, name="Team B Widget")
        w_key = widget["widget_key"]

        # 1. Normal chat via widget_key routes to team_b
        r1 = c.post(
            "/v1/widget/chat",
            headers={"X-Widget-Key": w_key},
            json={
                "user_id": "visitor_1",
                "conversation_id": "w_conv_1",
                "question": "Bên mình có bán hạt điều không?",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["team_id"] == "team_b"
        assert d1["conversation_id"] == "w_conv_1"
        assert d1["escalated"] is False
        assert d1["escalation_reason"] is None
        assert d1["handoff_id"] is None
        visitor_token = d1["session_token"]
        assert visitor_token

        # 2. Direct human request triggers escalation fields
        r2 = c.post(
            "/v1/widget/chat",
            params={"widget_key": w_key},
            headers={"X-Visitor-Token": visitor_token},
            json={
                "user_id": "visitor_1",
                "conversation_id": "w_conv_1",
                "question": "Cho em gặp nhân viên hỗ trợ",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["team_id"] == "team_b"
        assert d2["escalated"] is True
        assert d2["escalation_reason"] == "human_request"
        assert isinstance(d2["handoff_id"], str) and d2["handoff_id"].startswith("HO-")

        # 3. 3rd message within minute exceeds visitor rate limit (2/min) -> 429
        r3 = c.post(
            "/v1/widget/chat",
            headers={"X-Widget-Key": w_key, "X-Visitor-Token": visitor_token},
            json={
                "user_id": "visitor_1",
                "conversation_id": "w_conv_1",
                "question": "Alo?",
            },
        )
        assert r3.status_code == 429

        # 4. History endpoint returns persisted messages for team_b visitor
        hist = c.get(
            "/v1/widget/conversations/w_conv_1",
            params={"user_id": "visitor_1", "widget_key": w_key},
            headers={"X-Visitor-Token": visitor_token},
        )
        assert hist.status_code == 200
        h_data = hist.json()
        assert h_data["team_id"] == "team_b"
        assert h_data["user_id"] == "visitor_1"
        assert [m["role"] for m in h_data["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]


def test_widget_embed_js_serving_and_caching_headers(client: TestClient) -> None:
    resp = client.get("/widget/embed.js")
    assert resp.status_code == 200
    assert "application/javascript" in resp.headers.get("content-type", "")
    assert resp.headers.get("cache-control") == "public, max-age=300"
    etag = resp.headers.get("etag")
    assert etag is not None and len(etag) > 0
    assert "attachShadow" in resp.text
    assert "DTChatWidget" in resp.text

    # Conditional GET with matching ETag returns 304 Not Modified
    cached = client.get("/widget/embed.js", headers={"If-None-Match": etag})
    assert cached.status_code == 304


def test_widget_quick_replies_strip_swagger_string_placeholder(client: TestClient) -> None:
    # Create strips case-insensitive "string" placeholders before length check
    created = _create_widget(
        client,
        headers=TEAM_A_BEARER,
        quick_replies=["string", "  STRING  ", "Hỏi giá", "Ship hàng"],
    )
    widget_id = created["id"]
    assert created["quick_replies"] == ["Hỏi giá", "Ship hàng"]

    # Mixed 8 real items + placeholder "string" succeeds because placeholder is stripped first
    eight_plus_placeholder = [f"Câu {i}" for i in range(8)] + ["string"]
    updated_8 = client.put(
        f"/v1/widgets/{widget_id}",
        headers=TEAM_A_BEARER,
        json={"quick_replies": eight_plus_placeholder},
    )
    assert updated_8.status_code == 200, updated_8.text
    assert len(updated_8.json()["quick_replies"]) == 8
    assert "string" not in [x.lower() for x in updated_8.json()["quick_replies"]]

    # Update with only "string" persists empty list (not literal "string")
    updated_only_placeholder = client.put(
        f"/v1/widgets/{widget_id}",
        headers=TEAM_A_BEARER,
        json={"quick_replies": ["string", "String"]},
    )
    assert updated_only_placeholder.status_code == 200
    assert updated_only_placeholder.json()["quick_replies"] == []

    # Intentional empty list remains [] on both management and public config
    pub_empty = client.get(
        "/v1/widget/config", headers={"X-Widget-Key": created["widget_key"]}
    )
    assert pub_empty.status_code == 200
    assert pub_empty.json()["quick_replies"] == []

    # Legacy DB row containing ["string"] falls back to DEFAULT_WIDGET_QUICK_REPLIES
    db = client.app.state.db
    with db._lock:
        conn = db._connect()
        try:
            conn.execute(
                "UPDATE widget_configs SET quick_replies_json = ? WHERE id = ?",
                ('["string"]', widget_id),
            )
            conn.commit()
        finally:
            db._close_conn(conn)

    pub_legacy = client.get(
        "/v1/widget/config", headers={"X-Widget-Key": created["widget_key"]}
    )
    assert pub_legacy.status_code == 200
    assert pub_legacy.json()["quick_replies"] == DEFAULT_WIDGET_QUICK_REPLIES

    mgmt_legacy = client.get(f"/v1/widgets/{widget_id}", headers=TEAM_A_BEARER)
    assert mgmt_legacy.status_code == 200
    assert mgmt_legacy.json()["quick_replies"] == DEFAULT_WIDGET_QUICK_REPLIES

    # Legacy mixed row strips "string" and preserves real items
    with db._lock:
        conn = db._connect()
        try:
            conn.execute(
                "UPDATE widget_configs SET quick_replies_json = ? WHERE id = ?",
                ('["STRING", "Tư vấn yến chưng"]', widget_id),
            )
            conn.commit()
        finally:
            db._close_conn(conn)

    pub_mixed = client.get(
        "/v1/widget/config", headers={"X-Widget-Key": created["widget_key"]}
    )
    assert pub_mixed.status_code == 200
    assert pub_mixed.json()["quick_replies"] == ["Tư vấn yến chưng"]


def test_widget_brand_defaults_use_dt_food_and_anh_chi(
    make_settings, fake_embeddings, fake_llm
) -> None:
    model = WidgetCreate()
    assert model.title == "DT Food"
    assert model.placeholder == "Nhập câu hỏi của anh/chị..."

    default_settings = Settings()
    assert "DT Food" in default_settings.first_time_greeting_text
    assert "Siêu Thị DT" not in default_settings.first_time_greeting_text
    assert "DT Food" in default_settings.first_time_greeting_with_question_text
    assert "Siêu Thị DT" not in default_settings.first_time_greeting_with_question_text

    app = create_app(
        settings=make_settings(
            require_auth_for_chat=False,
            allow_default_widget_fallback=True,
            default_team_id="dtfood",
        ),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(app) as c:
        cfg = c.get("/v1/widget/config")
        assert cfg.status_code == 200
        data = cfg.json()
        assert data["title"] == "DT Food"
        assert data["placeholder"] == "Nhập câu hỏi của anh/chị..."
        assert "DT Food" in data["welcome_message"]
        assert "Siêu Thị DT" not in data["welcome_message"]


def test_widget_js_audit_regressions() -> None:
    js = Path("app/static/widget.js").read_text(encoding="utf-8")

    # Brand & pronoun consistency
    assert 'title: "DT Food"' in js
    assert 'placeholder: "Nhập câu hỏi của anh/chị..."' in js
    assert "Trợ lý AI của DT Food" in js
    assert "Anh/chị gửi hơi nhanh, vui lòng đợi một chút rồi thử lại ạ." in js
    assert "Siêu Thị DT" not in js
    assert "hỗ trợ bạn" not in js
    assert "Nhập câu hỏi của bạn" not in js
    assert "Bạn gửi hơi nhanh" not in js

    # Honest handoff banner wording + clearing on handoff_status
    assert "Đã gửi yêu cầu hỗ trợ tới nhân viên" in js
    assert "Đã kết nối tới nhân viên hỗ trợ" not in js
    assert (
        "Yêu cầu đã được ghi nhận. Nhân viên DT Food sẽ sớm kiểm tra và liên hệ hỗ trợ anh/chị ạ."
        in js
    )
    assert 'handoffStatus === "closed"' in js
    assert 'handoffStatus === "cancelled"' in js
    assert 'handoffStatus === "resolved"' in js

    # "string" quick-reply placeholder sanitization
    assert 's.toLowerCase() === "string"' in js
    assert "DEFAULTS.quick_replies.slice()" in js

    # 401/403 stale session rotation & single retry guard
    assert "res.status === 401 || res.status === 403" in js
    assert "_retriedAuth" in js
    assert '"Widget is disabled"' in js
    assert '"Origin not allowed for this widget"' in js
    assert '"Widget key required"' in js
