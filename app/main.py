"""FastAPI application factory and lifespan orchestration."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.auth import _extract_token, _lookup_team_with_db
from app.config import Settings, get_settings
from app.core.logging import install_log_masking
from app.core.security import (
    TeamRateLimiter,
    VisitorSessionTokenService,
    resolve_visitor_session_secret,
)
from app.db import Database
from app.routers import (
    chat_router,
    docs_router,
    health_router,
    knowledge_router,
    ops_router,
    widget_router,
)
from app.services.backup_service import BackupService
from app.services.cache import SemanticAnswerCache
from app.services.chat_service import ChatService
from app.services.consultation import (
    ConversationContextManager,
    HandoffService,
    KnowledgeCatalogService,
    ProductUnderstandingService,
    ResponseDecisionEngine,
)
from app.services.embeddings import build_embeddings
from app.services.integrations.google_sheet import GoogleSheetOrderSink, WebhookOrderSink
from app.services.integrations.messenger import create_messenger_router
from app.services.keepalive_service import KeepAliveWorker
from app.services.knowledge_service import KnowledgeService
from app.services.metrics_service import MetricsService
from app.services.orders.order_draft import OrderDraftService
from app.services.orders.order_outbox import OrderOutboxWorker
from app.services.orders.order_service import OrderService
from app.services.queue import MessengerDispatcher, MessengerQueueStore, MessengerQueueWorker
from app.services.rag_service import RAGService
from app.services.widget_service import WidgetService, WidgetVisitorRateLimiter


OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Sức khỏe hệ thống",
        "description": "Kiểm tra trạng thái sống, mức độ sẵn sàng và cấu hình nhà cung cấp AI.",
    },
    {
        "name": "Chat & Hội thoại",
        "description": "Gửi tin nhắn tư vấn tới Chatbot AI và tra cứu lịch sử hội thoại.",
    },
    {
        "name": "Kiến thức RAG",
        "description": "Quản lý tài liệu, FAQ, chính sách, prompt và đồng bộ chỉ mục tìm kiếm RAG.",
    },
    {
        "name": "Đơn hàng",
        "description": "Xem danh sách đơn hàng từ chatbot và gửi lại sự kiện đồng bộ bị lỗi.",
    },
    {
        "name": "Handoff nhân viên",
        "description": "Quản lý yêu cầu chuyển tiếp nhân viên tư vấn, tiếp nhận, phản hồi và đóng phiên hỗ trợ.",
    },
    {
        "name": "Quản lý Widget",
        "description": "Cấu hình widget chat nhúng website, xoay widget key và API công khai cho trình duyệt.",
    },
    {
        "name": "API Keys & Vận hành",
        "description": "Quản lý API key theo team, xem chỉ số vận hành (metrics) và trạng thái hàng đợi.",
    },
    {
        "name": "Messenger Webhook",
        "description": "Xác minh và tiếp nhận tin nhắn webhook từ Facebook Messenger.",
    },
]


logger = logging.getLogger(__name__)


class _LazyChatService:
    """Delegates Messenger background chat calls to the lifespan-initialized ChatService."""

    def __init__(self, fastapi_app: FastAPI) -> None:
        self._app = fastapi_app

    def get_conversation_lock(self, team_id: str, user_id: str, conversation_id: str) -> Any:
        return self._app.state.chat_service.get_conversation_lock(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )

    def is_new_conversation(self, team_id: str, user_id: str, conversation_id: str) -> bool:
        return self._app.state.chat_service.is_new_conversation(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )

    def is_pure_greeting(self, question: str) -> bool:
        return self._app.state.chat_service.is_pure_greeting(question)

    def record_direct_reply(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        question: str,
        answer: str,
    ) -> Any:
        return self._app.state.chat_service.record_direct_reply(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
            question=question,
            answer=answer,
        )

    def chat(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        question: str,
        *,
        greeting_already_sent: bool = False,
        event_id: str | None = None,
        event_ids: list[str] | None = None,
    ) -> Any:
        return self._app.state.chat_service.chat(
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
            question=question,
            greeting_already_sent=greeting_already_sent,
            event_id=event_id,
            event_ids=event_ids,
        )


def create_app(
    settings: Settings | None = None,
    embeddings: Any = None,
    llm: Any = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    install_log_masking()
    rate_limiter = TeamRateLimiter(
        max_requests=resolved_settings.team_rate_limit_per_minute,
        window_seconds=60.0,
    )
    widget_visitor_rate_limiter = WidgetVisitorRateLimiter(
        max_requests=resolved_settings.widget_visitor_rate_limit_per_minute,
        window_seconds=60.0,
    )
    visitor_token_service = VisitorSessionTokenService(
        secret=resolve_visitor_session_secret(resolved_settings),
        ttl_seconds=resolved_settings.visitor_session_ttl_seconds,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        app_env = resolved_settings.app_env.strip().lower()
        if app_env != "test" and resolved_settings.enable_messenger:
            if not resolved_settings.messenger_app_secret.strip():
                raise RuntimeError(
                    "MESSENGER_APP_SECRET is required when ENABLE_MESSENGER=true outside APP_ENV='test'."
                )
            if not resolved_settings.verify_token.strip():
                raise RuntimeError(
                    "VERIFY_TOKEN is required when ENABLE_MESSENGER=true outside APP_ENV='test'."
                )

        db = Database(resolved_settings.db_path)
        resolved_model_name = resolved_settings.resolved_embedding_model()
        embedding_provider = None
        if embeddings is None and resolved_settings.embedding_provider == "huggingface_local":
            from app.services.providers.embedding import HuggingFaceEmbeddingProvider

            embedding_provider = HuggingFaceEmbeddingProvider(
                model_name=resolved_model_name,
            )
        embeddings_factory = (
            None
            if embeddings is not None or embedding_provider is not None
            else (lambda: build_embeddings(resolved_settings))
        )
        rag_service = RAGService(
            db=db,
            faiss_dir=resolved_settings.faiss_dir,
            embedding_model=resolved_model_name,
            embeddings=embeddings,
            embedding_provider=embedding_provider,
            embeddings_factory=embeddings_factory,
            rag_cache_enabled=resolved_settings.rag_cache_enabled,
            rag_cache_ttl=resolved_settings.rag_cache_ttl,
        )
        knowledge_service = KnowledgeService(
            db=db,
            rag_service=rag_service,
            data_dir=resolved_settings.data_dir,
            default_team_id=resolved_settings.default_team_id,
        )

        order_sinks: dict[str, Any] = {}
        if resolved_settings.enable_google_sheet and resolved_settings.google_sheet_id:
            order_sinks["google_sheet"] = GoogleSheetOrderSink(
                sheet_id=resolved_settings.google_sheet_id,
                credentials_path=resolved_settings.google_credentials_path,
                credentials_json=resolved_settings.google_credentials_json,
            )
        if resolved_settings.order_webhook_url.strip():
            order_sinks["webhook"] = WebhookOrderSink(
                webhook_url=resolved_settings.order_webhook_url,
                webhook_secret=resolved_settings.order_webhook_secret,
            )

        order_draft_service = OrderDraftService(
            db, default_ttl_hours=resolved_settings.chat_history_ttl_hours
        )
        order_service = OrderService(db, resolved_settings)
        outbox_worker = OrderOutboxWorker(db=db, sinks=order_sinks)
        metrics_service = MetricsService(
            db=db,
            enabled=resolved_settings.metrics_enabled,
            cost_tracking_enabled=resolved_settings.cost_tracking_enabled,
            pricing_json=resolved_settings.llm_pricing_json,
        )
        backup_service = BackupService(
            db=db,
            rag_service=rag_service,
            backups_dir=f"{resolved_settings.storage_dir}/backups",
        )
        def _semantic_cache_embed(query: str) -> list[float]:
            embedder = rag_service._get_embeddings()
            if embedder is None:
                raise RuntimeError("Embeddings are unavailable in BM25-only mode")
            return embedder.embed_query(query)

        semantic_cache = SemanticAnswerCache(
            embed_fn=_semantic_cache_embed,
            enabled=resolved_settings.semantic_cache_enabled,
            similarity_threshold=resolved_settings.semantic_cache_threshold,
            ttl_seconds=resolved_settings.semantic_cache_ttl,
        )
        knowledge_service.semantic_cache = semantic_cache
        knowledge_catalog = KnowledgeCatalogService(
            db=db,
            rag_service=rag_service,
            semantic_cache=semantic_cache,
        )
        product_understanding = ProductUnderstandingService(db=db, catalog=knowledge_catalog)
        context_manager = ConversationContextManager(
            db=db, default_ttl_hours=resolved_settings.chat_history_ttl_hours
        )
        decision_engine = ResponseDecisionEngine(catalog=knowledge_catalog)
        handoff_service = HandoffService(db=db)
        widget_service = WidgetService(db=db, settings=resolved_settings)

        chat_service = ChatService(
            db=db,
            knowledge_service=knowledge_service,
            rag_service=rag_service,
            settings=resolved_settings,
            llm=llm,
            order_service=order_service,
            outbox_worker=outbox_worker,
            order_draft_service=order_draft_service,
            metrics_service=metrics_service,
            semantic_cache=semantic_cache,
            knowledge_catalog=knowledge_catalog,
            product_understanding=product_understanding,
            context_manager=context_manager,
            decision_engine=decision_engine,
            handoff_service=handoff_service,
        )

        messenger_queue_store = MessengerQueueStore(
            db=db,
            debounce_seconds=resolved_settings.messenger_debounce_seconds,
            grace_period_seconds=resolved_settings.messenger_grace_period_seconds,
            max_wait_seconds=resolved_settings.messenger_max_wait_seconds,
        )
        messenger_dispatcher = MessengerDispatcher(
            settings=resolved_settings,
            chat_service=chat_service,
        )
        messenger_queue_worker = MessengerQueueWorker(
            queue_store=messenger_queue_store,
            dispatcher=messenger_dispatcher,
            max_concurrency=resolved_settings.messenger_max_concurrency,
        )
        keepalive_target_url = resolved_settings.resolved_keepalive_url()
        keepalive_worker = KeepAliveWorker(
            target_url=keepalive_target_url,
            interval_seconds=resolved_settings.keepalive_interval_seconds,
            timeout_seconds=resolved_settings.keepalive_timeout_seconds,
            retry_delay_seconds=resolved_settings.keepalive_retry_delay_seconds,
        )

        startup_warmup: dict[str, Any] = {"status": "pending", "error": None}
        startup_warmup_done = threading.Event()

        fastapi_app.state.settings = resolved_settings
        fastapi_app.state.db = db
        fastapi_app.state.rag_service = rag_service
        fastapi_app.state.knowledge_service = knowledge_service
        fastapi_app.state.knowledge_catalog = knowledge_catalog
        fastapi_app.state.product_understanding = product_understanding
        fastapi_app.state.context_manager = context_manager
        fastapi_app.state.decision_engine = decision_engine
        fastapi_app.state.handoff_service = handoff_service
        fastapi_app.state.order_draft_service = order_draft_service
        fastapi_app.state.order_service = order_service
        fastapi_app.state.outbox_worker = outbox_worker
        fastapi_app.state.metrics_service = metrics_service
        fastapi_app.state.backup_service = backup_service
        fastapi_app.state.semantic_cache = semantic_cache
        fastapi_app.state.rate_limiter = rate_limiter
        fastapi_app.state.widget_service = widget_service
        fastapi_app.state.widget_visitor_rate_limiter = widget_visitor_rate_limiter
        fastapi_app.state.visitor_token_service = visitor_token_service
        fastapi_app.state.chat_service = chat_service
        fastapi_app.state.messenger_queue_store = messenger_queue_store
        fastapi_app.state.messenger_queue_worker = messenger_queue_worker
        fastapi_app.state.keepalive_worker = keepalive_worker
        fastapi_app.state.startup_warmup = startup_warmup
        fastapi_app.state.startup_warmup_done = startup_warmup_done

        default_team_id = resolved_settings.default_team_id

        def _run_startup_tasks() -> None:
            startup_warmup["status"] = "running"
            try:
                if resolved_settings.seed_on_startup:
                    try:
                        knowledge_service.seed_default_data()
                    except Exception as exc:
                        logger.warning("Startup default data seeding failed: %s", exc)

                try:
                    if not knowledge_catalog.search_products(default_team_id, limit=1) and (
                        resolved_settings.seed_on_startup or app_env != "test"
                    ):
                        if db.get_active_indexable_items(default_team_id):
                            knowledge_catalog.import_from_knowledge_items(default_team_id)
                except Exception as exc:
                    logger.warning("Startup knowledge catalog import failed: %s", exc)

                if resolved_settings.warmup_on_startup:
                    try:
                        rag_service.warmup(team_id=default_team_id)
                    except Exception as exc:
                        logger.warning("Startup RAG warm-up failed: %s", exc)

                startup_warmup["status"] = "ready"
            except Exception as exc:
                logger.exception("Unexpected startup warmup failure: %s", exc)
                startup_warmup["status"] = "failed"
                startup_warmup["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                startup_warmup_done.set()

        if resolved_settings.order_sync_enabled and order_sinks and not resolved_settings.order_sync_dispatch_in_test:
            outbox_worker.start()
        if resolved_settings.enable_messenger and not resolved_settings.messenger_sync_drain_in_test:
            messenger_queue_worker.start()
        if resolved_settings.should_enable_keepalive():
            keepalive_worker.start()
            logger.info(
                "KeepAliveWorker started: url=%s interval_seconds=%s",
                keepalive_target_url,
                resolved_settings.keepalive_interval_seconds,
            )
        elif app_env != "test":
            logger.info(
                "KeepAliveWorker disabled: mode=%s target_configured=%s",
                resolved_settings.keepalive_enabled,
                bool(keepalive_target_url),
            )

        startup_thread: threading.Thread | None = None
        if app_env == "test":
            _run_startup_tasks()
        else:
            startup_thread = threading.Thread(
                target=_run_startup_tasks,
                name="startup-warmup",
                daemon=True,
            )
            startup_thread.start()

        try:
            yield
        finally:
            keepalive_worker.stop()
            messenger_queue_worker.stop()
            outbox_worker.stop()
            if startup_thread is not None and startup_thread.is_alive():
                startup_thread.join(timeout=2.0)
            db.close()

    fastapi_app = FastAPI(
        title=resolved_settings.app_name,
        version="0.2.0",
        description=(
            "Giao diện quản lý và kiểm thử API thân thiện cho hệ thống Chatbot AI đa nhóm "
            "(RAG, Đơn hàng, Handoff nhân viên và Widget nhúng)."
        ),
        openapi_tags=OPENAPI_TAGS,
        docs_url=None,
        lifespan=lifespan,
    )
    fastapi_app.state.settings = resolved_settings
    fastapi_app.state.visitor_token_service = visitor_token_service

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Visitor-Token"],
    )

    @fastapi_app.middleware("http")
    async def security_guard_middleware(request: Request, call_next):
        max_bytes = resolved_settings.max_request_bytes
        if max_bytes > 0:
            content_length = request.headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                return JSONResponse(status_code=413, content={"detail": "Request payload too large"})
            body = await request.body()
            if len(body) > max_bytes:
                return JSONResponse(status_code=413, content={"detail": "Request payload too large"})

        if request.url.path.startswith("/v1/"):
            if request.url.path.startswith("/v1/widget/"):
                widget_key = (
                    request.headers.get("X-Widget-Key")
                    or request.query_params.get("widget_key")
                    or ""
                ).strip()
                widget_service = getattr(request.app.state, "widget_service", None)
                resolved_team = (
                    widget_service.lookup_team_by_widget_key(widget_key)
                    if (widget_service is not None and widget_key and widget_key != "default")
                    else None
                )
                rate_team = resolved_team or resolved_settings.default_team_id
            else:
                token, header_present = _extract_token(request)
                rate_team = (
                    _lookup_team_with_db(request, token, resolved_settings)
                    if (header_present and token)
                    else resolved_settings.default_team_id
                )
            if rate_team and not rate_limiter.allow(rate_team):
                return JSONResponse(status_code=429, content={"detail": "Team rate limit exceeded"})

        return await call_next(request)

    fastapi_app.include_router(docs_router)
    fastapi_app.include_router(health_router)
    fastapi_app.include_router(knowledge_router)
    fastapi_app.include_router(chat_router)
    fastapi_app.include_router(ops_router)
    fastapi_app.include_router(widget_router)

    if resolved_settings.enable_messenger:
        fastapi_app.include_router(
            create_messenger_router(resolved_settings, _LazyChatService(fastapi_app))  # type: ignore[arg-type]
        )

    return fastapi_app


app = create_app()
