from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field

from app.config import Settings
from app.main import create_app


class FakeDeterministicEmbeddings(Embeddings):
    """Offline deterministic word-hash embeddings for semantic search tests."""

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"\w+", (text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeToolCallingChatModel(BaseChatModel):
    """Fake LangChain BaseChatModel compatible with langchain.agents.create_agent."""

    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    emit_think_tag: bool = False

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        self.bound_tool_names = [getattr(t, "name", str(t)) for t in tools]
        return self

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
            "search_team_knowledge" in self.bound_tool_names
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

        tool_context = ""
        if isinstance(messages[-1], ToolMessage):
            tool_context = str(messages[-1].content)

        prefix = "<think>internal reasoning</think>\n" if self.emit_think_tag else ""
        answer = f"{prefix}Answer for '{last_human}': {tool_context}".strip()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


@pytest.fixture
def fake_embeddings() -> FakeDeterministicEmbeddings:
    return FakeDeterministicEmbeddings()


@pytest.fixture
def fake_llm() -> FakeToolCallingChatModel:
    return FakeToolCallingChatModel()


@pytest.fixture
def sample_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "seed_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "products.txt").write_text(
        "Sản phẩm DT Food: Hạt điều rang muối Bình Phước hộp 500g giá 185000 VND.\n"
        "Chính sách giao hàng toàn quốc miễn phí cho đơn từ 500000 VND.",
        encoding="utf-8",
    )
    return data_dir


@pytest.fixture
def make_settings(tmp_path: Path, sample_data_dir: Path):
    def _make(**overrides: Any) -> Settings:
        storage_dir = tmp_path / "storage"
        defaults: dict[str, Any] = {
            "app_env": "test",
            "app_api_keys": '{"dtfood": "key-dtfood", "team_b": "key-team-b"}',
            "default_team_id": "dtfood",
            "require_auth_for_chat": False,
            "groq_api_key": "fake-groq-key",
            "embedding_provider": "none",
            "embedding_api_key": "",
            "embedding_base_url": "",
            "gemini_api_key": "",
            "hf_token": "",
            "storage_dir": str(storage_dir),
            "db_path": str(storage_dir / "chatbot.db"),
            "faiss_dir": str(storage_dir / "faiss"),
            "data_dir": str(sample_data_dir),
            "seed_on_startup": True,
            "enable_messenger": False,
            "verify_token": "test-verify-token",
            "messenger_webhook_max_age_seconds": 0,
            "messenger_sync_drain_in_test": True,
            "enable_google_sheet": False,
            "order_sync_dispatch_in_test": True,
            "google_credentials_json": "",
        }
        defaults.update(overrides)
        return Settings(**defaults)

    return _make


@pytest.fixture
def client(make_settings, fake_embeddings, fake_llm):
    settings = make_settings()
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)
    with TestClient(app) as test_client:
        yield test_client


def _db_has_canonical_dtfood_data(db_path: Path) -> bool:
    """Return True only when db_path exists and contains populated catalog & knowledge rows."""
    if not db_path.exists():
        return False
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            prod_cnt = conn.execute(
                "SELECT COUNT(*) FROM product_catalog WHERE team_id = 'dtfood'"
            ).fetchone()[0]
            know_cnt = conn.execute(
                "SELECT COUNT(*) FROM knowledge_items WHERE team_id = 'dtfood' AND is_active = 1"
            ).fetchone()[0]
            return int(prod_cnt) > 0 and int(know_cnt) > 0
    except sqlite3.Error:
        return False


def seed_canonical_dtfood_db(db: Any, *, team_id: str = "dtfood") -> None:
    """Deterministically seed canonical DT Food catalog, prices, promos, conflicts & policies.

    Ensures tests remain 100% hermetic even when storage/chatbot.db is empty or absent.
    """
    from app.services.consultation.knowledge_catalog import KnowledgeCatalogService

    cat = KnowledgeCatalogService(db)

    # --- 1. Core DTNest / KhaNest / Chè Yến / Okinawa / Thạch / Baby Joy products ---
    p_yt800 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YT800",
        barcode="8936150492261",
        name="DTNest - Yến tươi thố 800g",
        category="Yến chưng sẵn",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="18 Thố/Thùng",
        description=(
            "Yến tươi thố 800g (20% sợi yến tươi nguyên chất). "
            "Bảo quản ngăn mát tủ lạnh 0-4°C, giao hàng kèm thùng xốp và đá gel giữ nhiệt 36-48 giờ."
        ),
        attributes={"package_form": "thố", "weight_g": "800g", "tier": "cao cấp", "gift_worthy": "true"},
        aliases=["Yến tươi thố 800g", "yến tươi thố", "thố 800g", "thố yến", "thố"],
        source_ref="seed:dtfood_catalog",
        verification_status="verified",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id,
        product_id=p_yt800,
        price_type="retail_vat",
        spec_unit="thố",
        amount_vnd=1_200_000,
        valid_from=None,
        valid_to=None,
        source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id,
        product_id=p_yt800,
        price_type="case_vat",
        spec_unit="18 Thố/Thùng",
        amount_vnd=21_600_000,
        valid_from=None,
        valid_to=None,
        source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YT800",
        description="Mua 3 tặng 1 cùng mã (không cộng dồn khác mã).",
        product_id=p_yt800,
        conditions="Mua 3 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ydp70 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YDP70",
        name="DTNest - Yến chưng đường phèn 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="60 Hũ/Thùng",
        description="Sợi yến tươi 6g chưng đường phèn hũ 70ml, giúp bồi bổ sức khỏe cho người mới ốm dậy và người lớn tuổi.",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "bồi bổ / mới ốm dậy, người lớn tuổi"},
        aliases=["DTNest Đường phèn 70ml", "yến chưng đường phèn 70ml"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=45_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70, price_type="case_vat", spec_unit="60 Hũ/Thùng",
        amount_vnd=2_700_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YDP70",
        description="Mua 7 tặng 1 cùng mã (không cộng dồn khác mã).",
        product_id=p_ydp70,
        conditions="Mua 7 tặng 1 cùng mã (không cộng dồn khác mã)",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ydp70l6 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YDP70L6",
        name="DTNest - Lốc Yến chưng đường phèn (6 hũ)",
        category="Yến chưng lốc",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="20 Log/Thùng",
        description="Lốc 6 hũ yến chưng đường phèn DTNest 70ml.",
        attributes={"package_form": "lốc", "volume_ml": "70ml", "pack_count": "6"},
        aliases=["Lốc Yến chưng đường phèn", "DTNest Lốc 6 hũ"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70l6, price_type="retail_vat", spec_unit="lốc 6 hũ",
        amount_vnd=270_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70l6, price_type="case_vat", spec_unit="20 Log/Thùng",
        amount_vnd=5_400_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YDP70L6",
        description="Mua 7 tặng 1 cùng mã.",
        product_id=p_ydp70l6,
        conditions="Mua 7 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ydt70 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YDT70",
        name="DTNest - Yến chưng Đông trùng hạ thảo 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="60 Hũ/Thùng",
        description="Yến chưng Đông trùng hạ thảo 70ml giúp bồi bổ sức khỏe cho người mới ốm dậy và người suy nhược.",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "bồi bổ / mới ốm dậy, người lớn tuổi"},
        aliases=["DTNest Đông trùng hạ thảo 70ml", "yến đông trùng hạ thảo 70ml"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydt70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=52_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydt70, price_type="case_vat", spec_unit="60 Hũ/Thùng",
        amount_vnd=3_120_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YDT70",
        description="Mua 7 tặng 1 cùng mã (không cộng dồn khác mã).",
        product_id=p_ydt70,
        conditions="Mua 7 tặng 1 cùng mã (không cộng dồn khác mã)",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ykd70 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YKD70",
        name="DTNest - Yến chưng không đường 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="60 Hũ/Thùng",
        description=(
            "Yến chưng không đường dùng đường ăn kiêng Isomalt (0,6g), "
            "phù hợp cho người tiểu đường, người ăn kiêng và giảm cân."
        ),
        attributes={
            "package_form": "hũ",
            "volume_ml": "70ml",
            "sugar_free": "true",
            "target_audience": "không đường / ăn kiêng",
        },
        aliases=["DTNest Không đường 70ml", "yến không đường 70ml", "yến không đường"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ykd70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=45_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ykd70, price_type="case_vat", spec_unit="60 Hũ/Thùng",
        amount_vnd=2_700_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YKD70",
        description="Mua 7 tặng 1 cùng mã.",
        product_id=p_ykd70,
        conditions="Mua 7 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ykd70hq = cat.upsert_product(
        team_id=team_id,
        sku="DT-YKD70HQ",
        name="DTNest - Hộp quà yến chưng không đường (6 hũ)",
        category="Hộp quà yến",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="12 Hộp/Thùng",
        description=(
            "Hộp quà 6 hũ yến chưng không đường 70ml dùng đường ăn kiêng Isomalt, "
            "sang trọng làm quà biếu Tết cho người tiểu đường, người lớn tuổi."
        ),
        attributes={
            "package_form": "hộp quà",
            "volume_ml": "70ml",
            "pack_count": "6",
            "sugar_free": "true",
            "gift_worthy": "true",
            "target_audience": "không đường / ăn kiêng, quà biếu",
        },
        aliases=["Hộp quà yến chưng không đường", "hộp quà không đường", "hộp quà tết không đường"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ykd70hq, price_type="retail_vat", spec_unit="hộp quà 6 hũ",
        amount_vnd=290_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ykd70hq, price_type="case_vat", spec_unit="12 Hộp/Thùng",
        amount_vnd=3_480_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YKD70HQ",
        description="Mua 5 tặng 1 cùng mã.",
        product_id=p_ykd70hq,
        conditions="Mua 5 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ydp70hq = cat.upsert_product(
        team_id=team_id,
        sku="DT-YDP70HQ",
        name="DTNest - Hộp quà yến chưng đường phèn (6 hũ)",
        category="Hộp quà yến",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="12 Hộp/Thùng",
        description="Hộp quà 6 hũ yến chưng đường phèn 70ml sang trọng thích hợp làm quà tặng Tết, quà biếu sếp, người thân.",
        attributes={
            "package_form": "hộp quà",
            "volume_ml": "70ml",
            "pack_count": "6",
            "gift_worthy": "true",
            "target_audience": "quà biếu",
        },
        aliases=["Hộp quà yến chưng đường phèn", "hộp quà tết", "hộp quà biếu"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70hq, price_type="retail_vat", spec_unit="hộp quà 6 hũ",
        amount_vnd=290_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ydp70hq, price_type="case_vat", spec_unit="12 Hộp/Thùng",
        amount_vnd=3_480_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - DT-YDP70HQ",
        description="Mua 5 tặng 1 cùng mã.",
        product_id=p_ydp70hq,
        conditions="Mua 5 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_ys70 = cat.upsert_product(
        team_id=team_id,
        sku="DT-YS70",
        name="DTNest Đường phèn Nhân sâm 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="60 Hũ/Thùng",
        description="Yến chưng đường phèn nhân sâm 70ml giúp bồi bổ sức khỏe cho người mới ốm dậy, người lớn tuổi.",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "bồi bổ / mới ốm dậy, người lớn tuổi"},
        aliases=["yến nhân sâm", "DTNest Nhân Sâm", "yến chưng đường phèn nhân sâm 70ml"],
        source_ref="seed:dtfood_catalog",
        verification_status="pending_verification",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ys70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=52_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_ys70, price_type="case_vat", spec_unit="60 Hũ/Thùng",
        amount_vnd=3_120_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_stk70 = cat.upsert_product(
        team_id=team_id,
        sku="DT-STK70",
        name="DTNest TPBS Sữa yến trẻ em 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="DTNest",
        spec_unit="60 Hũ/Thùng",
        description="Sợi yến tươi 6g và bột sữa 7% dành cho trẻ em từ 1 tuổi trở lên (không chứa rong nho 250mg).",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "trẻ em", "min_age_months": "12"},
        aliases=["sữa yến", "sữa yến trẻ em", "sữa yến cho bé", "DT-STK70"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_stk70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=45_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_stk70, price_type="case_vat", spec_unit="60 Hũ/Thùng",
        amount_vnd=2_700_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_kn_ydp70 = cat.upsert_product(
        team_id=team_id,
        sku="KN-YDP70",
        name="KhaNest - Yến chưng đường phèn 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="KhaNest",
        spec_unit="90 Hũ/Thùng",
        description="KhaNest Yến chưng đường phèn 70ml (3,6g sợi yến tươi), bồi bổ sức khỏe cho người mới ốm dậy và cả gia đình.",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "bồi bổ / mới ốm dậy, gia đình"},
        aliases=["KhaNest Đường phèn 70ml", "KhaNest đường phèn"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ydp70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=37_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ydp70, price_type="case_vat", spec_unit="90 Hũ/Thùng",
        amount_vnd=3_330_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - KN-YDP70",
        description="Mua 7 tặng 1 cùng mã.",
        product_id=p_kn_ydp70,
        conditions="Mua 7 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_kn_ydp70l6 = cat.upsert_product(
        team_id=team_id,
        sku="KN-YDP70L6",
        name="KhaNest - Lốc Yến chưng đường phèn (6 hũ)",
        category="Yến chưng lốc",
        product_kind="finished_product",
        product_line="KhaNest",
        spec_unit="16 Log/Thùng",
        description="KhaNest Lốc 6 hũ yến chưng đường phèn 70ml tiện lợi cho gia đình.",
        attributes={"package_form": "lốc", "volume_ml": "70ml", "pack_count": "6"},
        aliases=["Lốc KhaNest Đường phèn 6 hũ", "KhaNest Đường phèn 6 hũ", "KN-YDP70L6"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ydp70l6, price_type="retail_vat", spec_unit="lốc 6 hũ",
        amount_vnd=216_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ydp70l6, price_type="case_vat", spec_unit="16 Log/Thùng",
        amount_vnd=3_456_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - KN-YDP70L6",
        description="Mua 7 tặng 1 cùng mã.",
        product_id=p_kn_ydp70l6,
        conditions="Mua 7 tặng 1 cùng mã",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    p_kn_ykt70 = cat.upsert_product(
        team_id=team_id,
        sku="KN-YKT70",
        name="KhaNest - Yến chưng Trẻ em Taurine + Lysine 70ml",
        category="Yến chưng hũ",
        product_kind="finished_product",
        product_line="KhaNest",
        spec_unit="90 Hũ/Thùng",
        description="KhaNest Trẻ em Taurine (40mg/hũ) + Lysine 70ml dành cho trẻ em từ 1 tuổi trở lên.",
        attributes={"package_form": "hũ", "volume_ml": "70ml", "target_audience": "trẻ em", "min_age_months": "12"},
        aliases=["KhaNest Trẻ em Taurine + Lysine 70ml", "yến trẻ em taurine"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ykt70, price_type="retail_vat", spec_unit="hũ",
        amount_vnd=37_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_kn_ykt70, price_type="case_vat", spec_unit="90 Hũ/Thùng",
        amount_vnd=3_330_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_rt100 = cat.upsert_product(
        team_id=team_id,
        sku="DT-RT100",
        name="Okinawa - Rong nho tách nước 100g",
        category="Rong nho",
        product_kind="finished_product",
        product_line="Okinawa / Thạch",
        spec_unit="50 Túi/Thùng",
        description=(
            "Rong nho tách nước Okinawa 100g. Cách dùng: ngâm trong nước sạch 3 phút, "
            "rửa lại 2–3 lần cho hết mặn, ngâm nước đá lạnh 2–3 phút rồi ăn trực tiếp. "
            "KHÔNG xào nấu nóng. Bảo quản ngăn mát 0–4°C."
        ),
        attributes={"package_form": "túi/gói", "weight_g": "100g"},
        aliases=["rong nho", "rong nho tách nước", "rong nho okinawa"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_rt100, price_type="retail_vat", spec_unit="gói",
        amount_vnd=75_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_rh240 = cat.upsert_product(
        team_id=team_id,
        sku="DT-RH240",
        name="Okinawa - Rong nho tách nước hộp 240g",
        category="Rong nho",
        product_kind="finished_product",
        product_line="Okinawa / Thạch",
        spec_unit="24 Hộp/Thùng",
        description=(
            "Hộp rong nho tách nước Okinawa 240g (12 gói x 20g). "
            "Ngâm nước sạch 3 phút, rửa 2–3 lần, ngâm nước đá lạnh 2–3 phút. KHÔNG xào nấu nóng. Bảo quản 0–4°C."
        ),
        attributes={"package_form": "hộp", "weight_g": "240g", "pack_count": "12"},
        aliases=["hộp rong nho okinawa", "rong nho 240g"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_rh240, price_type="retail_vat", spec_unit="hộp",
        amount_vnd=165_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_tm4v = cat.upsert_product(
        team_id=team_id,
        sku="TM4V",
        name="Thạch mềm rong nho 4 vị (TM4V)",
        category="Thạch rong nho",
        product_kind="finished_product",
        product_line="Okinawa / Thạch",
        spec_unit="12 Hộp/Thùng",
        description="Thạch mềm rong nho 4 vị thơm ngon giàu dinh dưỡng.",
        attributes={"package_form": "hộp"},
        aliases=["thạch rong nho", "thạch mềm rong nho 4 vị", "TM4V"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_tm4v, price_type="retail_vat", spec_unit="hộp",
        amount_vnd=150_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_tm4v, price_type="case_vat", spec_unit="12 Hộp/Thùng",
        amount_vnd=1_800_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_promotion(
        team_id=team_id,
        title="CTKM T12/2026 - TM4V",
        description="Mua 1 hộp tặng 2 gói cùng loại.",
        product_id=p_tm4v,
        conditions="Mua 1 hộp tặng 2 gói",
        valid_from="2026-12-01",
        valid_to="2026-12-31",
        source_ref="seed:dtfood_ctkm",
    )

    # Duplicate barcode 8938548844690 (HCYTT vs CYH4)
    p_hcytt = cat.upsert_product(
        team_id=team_id,
        sku="HCYTT",
        barcode="8938548844690",
        name="Chè Yến Cao Cấp Hộp Quà Thịnh Vượng (HCYTT)",
        category="Chè yến cao cấp",
        product_kind="finished_product",
        product_line="Chè Yến",
        spec_unit="6 Hộp/Thùng",
        description="Chè yến cao cấp hộp quà sang trọng thích hợp làm quà tặng Tết, biếu sếp.",
        attributes={"package_form": "hộp quà", "tier": "cao cấp", "gift_worthy": "true"},
        aliases=["chè yến thịnh vượng", "HCYTT"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_hcytt, price_type="retail_vat", spec_unit="hộp quà",
        amount_vnd=600_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_hcytt, price_type="case_vat", spec_unit="6 Hộp/Thùng",
        amount_vnd=3_600_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    p_cyh4 = cat.upsert_product(
        team_id=team_id,
        sku="CYH4",
        barcode="8938548844690",
        name="Chè Yến Cao Cấp Hộp 4 Chén (CYH4)",
        category="Chè yến cao cấp",
        product_kind="finished_product",
        product_line="Chè Yến",
        spec_unit="6 Hộp/Thùng",
        description="Chè yến cao cấp hộp 4 chén 140ml sang trọng thích hợp làm quà biếu.",
        attributes={"package_form": "hộp", "volume_ml": "140ml", "pack_count": "4", "tier": "cao cấp", "gift_worthy": "true"},
        aliases=["chè yến hộp 4 chén", "CYH4"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_cyh4, price_type="retail_vat", spec_unit="hộp 4 chén",
        amount_vnd=480_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )
    cat.upsert_price_rule(
        team_id=team_id, product_id=p_cyh4, price_type="case_vat", spec_unit="6 Hộp/Thùng",
        amount_vnd=2_880_000, valid_from=None, valid_to=None, source_ref="seed:dtfood_price",
    )

    cat.upsert_product(
        team_id=team_id,
        sku="BJ-01",
        name="Baby Joy - Nước ép trái cây",
        category="Nước ép",
        product_kind="finished_product",
        product_line="Baby Joy",
        spec_unit="24 Lon/Thùng",
        description="Nước ép trái cây Baby Joy bổ sung chiết xuất rong nho tự nhiên cho bé.",
        attributes={"package_form": "lon", "target_audience": "trẻ em"},
        aliases=["nước ép baby joy"],
        source_ref="seed:dtfood_catalog",
        bump_version=False,
    )

    # --- 2. Three canonical pending_verification conflicts ---
    cat.record_conflict(
        team_id=team_id,
        entity_type="company",
        entity_ref="legal_entity_name",
        conflict_reason="Tên pháp nhân khác nhau giữa hai tài liệu",
        source_a="MUC_II",
        value_a="Công ty Cổ phần DT FOOD",
        source_b="MUC_III",
        value_b="Công ty TNHH DT Food",
    )
    cat.record_conflict(
        team_id=team_id,
        entity_type="product",
        entity_ref="DT-YT800",
        conflict_reason="Mã Barcode khác nhau giữa Mục II và Mục III",
        source_a="MUC_II",
        value_a="8936150492261",
        source_b="MUC_III",
        value_b="8938548844386",
    )
    cat.record_conflict(
        team_id=team_id,
        entity_type="promotion",
        entity_ref="DT-YS70",
        conflict_reason="Chưa có trong bảng CTKM T12/2026",
        source_a="MUC_II",
        value_a="DT-YS70",
        source_b="MUC_III",
        value_b="none",
    )

    # --- 3. Canonical RAG policy, B2B, privacy, leadership & usage knowledge items ---
    rag_items = [
        (
            "Chính sách giao hàng và vận chuyển DT Food",
            (
                "Chính sách giao hàng toàn quốc: Khách bán lẻ được miễn phí vận chuyển (Freeship) "
                "cho đơn hàng từ 500.000đ trở lên HOẶC mua từ 02 Lốc/Khay/Hộp quà trở lên. "
                "Khách sỉ/đại lý: mua 1 thùng hỗ trợ 50% cước vận chuyển, từ 2 thùng trở lên Freeship. "
                "Hỗ trợ đồng kiểm hàng khi nhận hàng. "
                "Yến tươi thố 800g (DT-YT800) được đóng thùng xốp cách nhiệt kèm đá gel giữ nhiệt 36–48 giờ; "
                "giao các tỉnh ngoài nội thành (3–5 ngày) cần liên hệ PKD 0833.41.6868 để tư vấn phương án vận chuyển lạnh."
            ),
            "policy",
        ),
        (
            "Chính sách đổi trả, bảo hành và hoàn tiền DT Food",
            (
                "Chính sách đổi trả và bảo hành: DT Food hỗ trợ đổi trả miễn phí trong vòng 48 giờ "
                "kể từ khi nhận hàng nếu sản phẩm bị bể vỡ, lỗi do nhà sản xuất hoặc quá trình vận chuyển "
                "và khách hàng cung cấp đủ Video Unboxing (quay liền mạch lúc khui hộp, rõ mã vận đơn và tem niêm phong). "
                "Không áp dụng đổi trả với lỗi do khách hàng tự làm rơi vỡ hoặc rạch rách tem niêm phong. "
                "Thời gian hoàn tiền: 3–5 ngày làm việc (theo quy định tài liệu A) hoặc 07 ngày làm việc (theo quy định tài liệu B). "
                "Thời gian xử lý đổi trả: xác nhận trong 2 ngày làm việc, chuyển trả hàng trong 14 ngày, giải quyết khiếu nại trong 3 ngày làm việc. "
                "Liên hệ CSKH: 0258.222.6999, PKD 0833.41.6868 hoặc email info@dtvietnam.com."
            ),
            "policy",
        ),
        (
            "Chính sách thanh toán, Đại lý B2B và quy định MAP",
            (
                "Chính sách thanh toán chuyển khoản: Tài liệu bảng giá ghi nhận 2 nguồn thông tin đang đồng bộ "
                "(VCB STK 56766666678 - Công ty Cổ phần DT Food và Vietinbank STK 114808088888 - Công ty TNHH DT Food); "
                "khách hàng cần chuyển khoản vui lòng liên hệ trực tiếp PKD 0833.41.6868 để xác nhận số tài khoản chính xác. "
                "Chính sách Đại lý cấp 1, bảng chiết khấu bậc thang và quy định giá bán tối thiểu (MAP) trên Shopee/sàn TMĐT "
                "hiện đang được chuẩn hóa; đối tác vui lòng liên hệ PKD 0833.41.6868 hoặc email dtvietnam.k@gmail.com."
            ),
            "policy",
        ),
        (
            "Chính sách bảo mật thông tin và quyền riêng tư",
            (
                "Dtvietnam.com cam kết bảo mật, không bán hoặc chia sẻ thông tin cá nhân khách hàng. "
                "Để hủy nhận tin nhắn khuyến mãi hoặc yêu cầu chỉnh sửa/xóa toàn bộ thông tin cá nhân, "
                "vui lòng gửi email về info@dtvietnam.com hoặc gọi hotline 0258.222.6999."
            ),
            "policy",
        ),
        (
            "Thông tin công ty, lãnh đạo và chứng nhận QUACERT",
            (
                "Người phê duyệt CTKM T12/2026 và Tổng Giám đốc DT Food là ông Nguyễn Xuân Du.\n"
                "Giấy chứng nhận QUACERT (ISO/HACCP) được cấp cho Công ty Cổ phần DT Food.\n"
                "Giá chưa VAT của KN-YDP70: 34.259đ/hũ (CTKM và tích lũy tính doanh số trên giá chưa VAT).\n"
                "Giá chưa VAT của DT-YKD70: 41.667đ/hũ."
            ),
            "document",
        ),
        (
            "Hướng dẫn sử dụng yến sào cho phụ nữ mang thai và trẻ em",
            (
                "Phụ nữ mang thai (bà bầu) từ tháng thứ 4 trở đi có thể sử dụng yến chưng sẵn để bổ sung dinh dưỡng; "
                "3 tháng đầu thai kỳ nên tham khảo ý kiến bác sĩ. "
                "Trẻ em dưới 12 tháng tuổi không nên sử dụng yến chưng; trẻ từ 1 tuổi trở lên có thể dùng dòng sữa yến trẻ em (DT-STK70) "
                "hoặc KhaNest Trẻ em Taurine + Lysine (KN-YKT70, 40mg Taurine/hũ, ngưỡng tham khảo 200mg/ngày). "
                "Yến tươi thố 800g bảo quản lạnh 0-4°C, nếu để ngoài tủ lạnh nhiều ngày tuyệt đối KHÔNG nên sử dụng."
            ),
            "faq",
        ),
    ]
    for title, content, itype in rag_items:
        db.create_knowledge_item(
            team_id=team_id,
            title=title,
            content=content,
            item_type=itype,
            source="seed:dtfood_policy",
        )


def copy_or_seed_dtfood_db(tmp_path: Path, filename: str = "chatbot.db") -> Path:
    """Return a temp SQLite DB guaranteed to contain canonical DT Food catalog & policies."""
    from app.db import Database

    db_copy = tmp_path / filename
    real_db = Path("storage/chatbot.db")
    if _db_has_canonical_dtfood_data(real_db):
        src = sqlite3.connect(str(real_db))
        dst = sqlite3.connect(str(db_copy))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return db_copy

    db = Database(str(db_copy))
    try:
        seed_canonical_dtfood_db(db, team_id="dtfood")
    finally:
        db.close()
    return db_copy
