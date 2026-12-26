"""Application configuration and API key parsing."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_litestream_endpoint(raw: str, bucket: str = "") -> str:
    """Normalize an S3/R2 endpoint URL without query/fragment, trailing slash, or redundant bucket path."""
    value = raw.strip()
    if not value:
        return ""

    scheme_match = re.match(r"^(https?)://", value, flags=re.IGNORECASE)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        rest = value[scheme_match.end() :]
    else:
        scheme = "https"
        rest = value

    rest = re.sub(r"^(?:https?://|/)+", "", rest, flags=re.IGNORECASE)
    no_query = re.split(r"[?#]", rest, maxsplit=1)[0]
    if "/" in no_query:
        authority, path_tail = no_query.split("/", 1)
        path = f"/{path_tail}"
    else:
        authority = no_query
        path = ""

    if not authority:
        return ""

    path = path.rstrip("/")
    if authority.startswith("[") and "]" in authority:
        host = authority[: authority.index("]") + 1].lower()
    else:
        host = authority.split(":", 1)[0].lower()

    trimmed_bucket = bucket.strip()
    if host.endswith(".r2.cloudflarestorage.com"):
        path = ""
    elif trimmed_bucket and path == f"/{trimmed_bucket}":
        path = ""

    return f"{scheme}://{authority}{path}"


def _is_litestream_replicator_running(
    *,
    proc_root: Path = Path("/proc"),
    start_pid: int | None = None,
) -> bool:
    """Return True if a live ancestor process is running `litestream replicate`."""
    if not proc_root.is_dir():
        return False

    pid = os.getpid() if start_pid is None else start_pid
    visited: set[int] = set()

    while pid > 0 and pid not in visited and len(visited) < 64:
        visited.add(pid)
        proc_dir = proc_root / str(pid)
        try:
            stat_text = (proc_dir / "stat").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False

        rparen = stat_text.rfind(")")
        if rparen == -1:
            return False
        after = stat_text[rparen + 1 :].strip().split()
        if len(after) < 2:
            return False

        state = after[0]
        try:
            ppid = int(after[1])
        except ValueError:
            return False

        if state != "Z":
            try:
                cmdline_raw = (proc_dir / "cmdline").read_bytes()
            except OSError:
                cmdline_raw = b""
            args = [
                arg
                for arg in cmdline_raw.decode("utf-8", errors="ignore").split("\x00")
                if arg
            ]
            if (
                args
                and PurePosixPath(args[0]).name == "litestream"
                and "replicate" in args[1:]
            ):
                return True

        if pid == 1 or ppid <= 0 or ppid == pid:
            break
        pid = ppid

    return False


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DT Chatbot API"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8000

    app_api_keys: str = ""
    app_api_key: str = ""
    default_team_id: str = "dtfood"
    require_auth_for_chat: bool = True
    allow_default_widget_fallback: bool = False
    visitor_session_secret: str = ""
    visitor_session_ttl_seconds: int = 2_592_000

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_temperature: float = 0.3
    groq_max_tokens: int = 700

    llm_provider: str = "groq"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float | None = None
    llm_max_tokens: int | None = None
    llm_use_tool_calling: bool = True
    llm_fallback_enabled: bool = True
    llm_fallback_models: str = ""
    llm_fallback_providers: str = ""
    llm_timeout_seconds: float = 12.0
    llm_max_retries: int = 2
    llm_circuit_breaker_enabled: bool = True
    llm_single_pass_info_rag: bool = True
    use_llm_router: bool = False
    llm_router_model: str = "openai/gpt-oss-20b"
    llm_router_timeout_seconds: float = 4.5
    llm_router_max_tokens: int = 550

    embedding_provider: str = "none"
    embedding_model: str = ""
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_timeout_seconds: float = 20.0
    gemini_api_key: str = ""
    hf_token: str = ""

    address_validator_provider: str = "offline_vn"
    order_sink_provider: str = "google_sheet"
    order_sync_enabled: bool = True
    order_webhook_url: str = ""
    order_webhook_secret: str = ""

    app_mode: str = "local"
    storage_dir: str = "storage"
    db_path: str = "storage/chatbot.db"
    database_url: str = ""
    sqlite_wal: bool = True
    faiss_dir: str = "storage/faiss"
    data_dir: str = "data"
    seed_on_startup: bool = True
    warmup_on_startup: bool = True

    rag_top_k: int = 4
    rag_max_context_chars: int = 3200
    rag_cache_enabled: bool = True
    rag_cache_ttl: int = 600
    semantic_cache_enabled: bool = False
    semantic_cache_ttl: int = 600
    semantic_cache_threshold: float = 0.92
    chat_history_limit: int = 10
    chat_history_ttl_hours: float = 6.0

    first_time_greeting_text: str = (
        "Dạ em chào anh/chị ạ! Em là Trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị. "
        "Anh/chị đang cần tư vấn sản phẩm hay thông tin gì ạ?"
    )
    first_time_greeting_with_question_text: str = (
        "Dạ em chào anh/chị ạ! Em là Trợ lý AI của Siêu Thị DT, rất vui được hỗ trợ anh/chị. "
        "Em đã nhận được tin nhắn và đang kiểm tra thông tin trả lời anh/chị ngay ạ!"
    )

    enable_messenger: bool = False
    page_access_token: str = ""
    verify_token: str = ""
    messenger_app_secret: str = ""
    messenger_webhook_max_age_seconds: int = 300
    messenger_app_id: str = ""
    staff_messenger_psids: str = ""
    messenger_queue_backend: str = "sqlite"
    messenger_debounce_seconds: float = 3.0
    messenger_max_wait_seconds: float = 8.0
    messenger_grace_period_seconds: float = 1.5
    messenger_max_concurrency: int = 10
    messenger_sync_drain_in_test: bool = False

    cors_origins: str = "*"

    enable_google_sheet: bool = False
    google_sheet_id: str = ""
    google_credentials_path: str = "credentials.json"
    order_sync_dispatch_in_test: bool = False

    metrics_enabled: bool = True
    cost_tracking_enabled: bool = True
    llm_pricing_json: str = ""
    max_request_bytes: int = 1_048_576
    team_rate_limit_per_minute: int = 120
    widget_visitor_rate_limit_per_minute: int = 30

    openai_base_url: str = ""
    openai_api_key: str = ""
    google_maps_api_key: str = ""
    goong_api_key: str = ""

    google_credentials_json: str = ""
    google_support_sheet_name: str = "Cần hỗ trợ"
    escalation_cooldown_minutes: int = 30
    handoff_max_per_hour: int = 3
    handoff_duplicate_reply_cooldown_seconds: int = 120

    keepalive_enabled: str = "auto"
    keepalive_url: str = ""
    keepalive_path: str = "/health"
    keepalive_interval_seconds: int = 600
    keepalive_timeout_seconds: float = 10.0
    keepalive_retry_delay_seconds: float = 3.0
    render_external_url: str = ""

    litestream_enabled: str = "auto"
    litestream_bucket: str = ""
    litestream_endpoint: str = ""
    r2_account_id: str = ""
    litestream_region: str = "auto"
    litestream_path: str = "chatbot.db"
    litestream_access_key_id: str = ""
    litestream_secret_access_key: str = ""
    litestream_sync_interval: str = "1s"

    @field_validator("litestream_enabled", mode="before")
    @classmethod
    def normalize_litestream_enabled(cls, value: object) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        normalized = "" if value is None else str(value).strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return "true"
        if normalized in {"false", "0", "no", "off"}:
            return "false"
        if normalized in {"", "auto"}:
            return "auto"
        raise ValueError(
            f"Invalid LITESTREAM_ENABLED value {value!r}; expected auto, true, or false."
        )

    def resolved_litestream_endpoint(self) -> str:
        """Return the effective S3-compatible Litestream endpoint URL."""
        bucket = self.litestream_bucket.strip()
        explicit = self.litestream_endpoint.strip()
        if explicit:
            return _normalize_litestream_endpoint(explicit, bucket)
        account_id = self.r2_account_id.strip()
        if account_id:
            if "://" in account_id or "." in account_id or "/" in account_id:
                return _normalize_litestream_endpoint(account_id, bucket)
            return f"https://{account_id}.r2.cloudflarestorage.com"
        return ""

    def litestream_configured(self) -> bool:
        """Return True when all required Litestream R2/S3 settings are present."""
        return bool(
            self.litestream_bucket.strip()
            and self.resolved_litestream_endpoint()
            and self.litestream_access_key_id.strip()
            and self.litestream_secret_access_key.strip()
        )

    @property
    def litestream_active(self) -> bool:
        """Return True only when Litestream is enabled, configured, and actively replicating."""
        if self.litestream_enabled == "false" or not self.litestream_configured():
            return False
        return _is_litestream_replicator_running()

    def litestream_status(self) -> dict[str, Any]:
        """Return non-sensitive Litestream configuration and runtime status."""
        return {
            "enabled_mode": self.litestream_enabled,
            "configured": self.litestream_configured(),
            "active": self.litestream_active,
            "bucket_configured": bool(self.litestream_bucket.strip()),
            "endpoint_configured": bool(self.resolved_litestream_endpoint()),
            "region": self.litestream_region.strip() or "auto",
            "path": self.litestream_path.strip() or "chatbot.db",
            "sync_interval": self.litestream_sync_interval.strip() or "1s",
        }

    @field_validator("keepalive_enabled", mode="before")
    @classmethod
    def normalize_keepalive_enabled(cls, value: object) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        normalized = "" if value is None else str(value).strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return "true"
        if normalized in {"false", "0", "no", "off"}:
            return "false"
        if normalized in {"", "auto"}:
            return "auto"
        raise ValueError(
            f"Invalid KEEPALIVE_ENABLED value {value!r}; expected auto, true, or false."
        )

    @field_validator("visitor_session_ttl_seconds")
    @classmethod
    def validate_visitor_session_ttl_seconds(cls, value: int) -> int:
        if value < 60:
            raise ValueError("VISITOR_SESSION_TTL_SECONDS must be >= 60.")
        return value

    @field_validator("messenger_webhook_max_age_seconds")
    @classmethod
    def validate_messenger_webhook_max_age_seconds(cls, value: int) -> int:
        if value < 0:
            raise ValueError("MESSENGER_WEBHOOK_MAX_AGE_SECONDS must be >= 0.")
        return value

    @field_validator("keepalive_interval_seconds")
    @classmethod
    def validate_keepalive_interval_seconds(cls, value: int) -> int:
        if value < 30:
            raise ValueError("KEEPALIVE_INTERVAL_SECONDS must be >= 30.")
        return value

    @field_validator("keepalive_timeout_seconds")
    @classmethod
    def validate_keepalive_timeout_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("KEEPALIVE_TIMEOUT_SECONDS must be > 0.")
        return value

    @field_validator("keepalive_retry_delay_seconds")
    @classmethod
    def validate_keepalive_retry_delay_seconds(cls, value: float) -> float:
        if value < 0:
            raise ValueError("KEEPALIVE_RETRY_DELAY_SECONDS must be >= 0.")
        return value

    def resolved_keepalive_url(self) -> str:
        """Return the effective keep-alive target URL without double-appending the health path."""
        base = self.keepalive_url.strip() or self.render_external_url.strip()
        if not base:
            return ""
        parsed = urlsplit(base)
        if parsed.path in ("", "/"):
            path = (self.keepalive_path or "/health").strip() or "/health"
            if not path.startswith("/"):
                path = f"/{path}"
            if parsed.query or parsed.fragment:
                return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))
            return f"{base.rstrip('/')}{path}"
        return base

    def should_enable_keepalive(self) -> bool:
        """Return True when the in-app keep-alive worker should run."""
        if self.app_env.strip().lower() == "test":
            return False
        if self.keepalive_enabled == "false":
            return False
        url = self.resolved_keepalive_url()
        if not url:
            return False
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return False
        if self.keepalive_enabled == "auto" and parsed.hostname.lower() in {
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "::1",
        }:
            return False
        return True

    @field_validator("embedding_provider")
    @classmethod
    def normalize_embedding_provider(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        aliases = {
            "openai": "openai_compatible",
            "hf": "huggingface",
            "local": "huggingface_local",
            "local_hf": "huggingface_local",
            "sentence_transformers": "huggingface_local",
            "disabled": "none",
            "off": "none",
            "bm25": "none",
        }
        normalized = aliases.get(normalized, normalized)
        return normalized or "none"

    def resolved_embedding_api_key(self) -> str:
        """Return the effective API key for the configured embedding provider."""
        explicit = self.embedding_api_key.strip()
        if explicit:
            return explicit
        if self.embedding_provider == "gemini":
            return self.gemini_api_key.strip()
        if self.embedding_provider == "huggingface":
            return self.hf_token.strip()
        return ""

    def resolved_embedding_model(self) -> str:
        """Return the effective embedding model name for the configured provider."""
        provider_defaults = {
            "gemini": "gemini-embedding-001",
            "openai_compatible": "text-embedding-3-small",
            "huggingface": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "huggingface_local": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "none": "",
        }
        explicit = self.embedding_model.strip()
        if "embedding_model" in self.model_fields_set and explicit:
            return explicit
        return provider_defaults.get(self.embedding_provider, explicit)

    @staticmethod
    def _parse_sqlite_database_url(database_url: str) -> str:
        raw = database_url.strip()
        if not raw.lower().startswith("sqlite:///"):
            raise ValueError(
                "Unsupported DATABASE_URL scheme; only sqlite:/// is supported in local mode."
            )
        target = raw[len("sqlite:///") :]
        if not target:
            raise ValueError("DATABASE_URL sqlite:/// path cannot be empty.")
        return target

    @staticmethod
    def _normalize_db_target(path_str: str) -> str:
        cleaned = path_str.strip()
        if cleaned == ":memory:":
            return ":memory:"
        return str(Path(cleaned).resolve())

    @model_validator(mode="after")
    def validate_compatibility_and_safety(self) -> "Settings":
        if self.database_url.strip():
            url_db_path = self._parse_sqlite_database_url(self.database_url)
            if "db_path" in self.model_fields_set:
                if self._normalize_db_target(self.db_path) != self._normalize_db_target(url_db_path):
                    raise ValueError(
                        "Conflicting DB_PATH and DATABASE_URL settings: "
                        f"DB_PATH={self.db_path!r} vs DATABASE_URL={self.database_url!r}."
                    )
            else:
                self.db_path = url_db_path

        env_name = self.app_env.strip().lower()
        if env_name == "production" and self.allow_default_widget_fallback:
            raise ValueError(
                "ALLOW_DEFAULT_WIDGET_FALLBACK cannot be enabled when APP_ENV='production'."
            )
        if env_name != "test":
            if self.messenger_sync_drain_in_test:
                raise ValueError(
                    "MESSENGER_SYNC_DRAIN_IN_TEST can only be enabled when APP_ENV='test'."
                )
            if self.order_sync_dispatch_in_test:
                raise ValueError(
                    "ORDER_SYNC_DISPATCH_IN_TEST can only be enabled when APP_ENV='test'."
                )

        return self

    @field_validator("llm_provider")
    @classmethod
    def normalize_llm_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized == "openai":
            return "openai_compatible"
        return normalized or "groq"

    def normalized_llm_base_url(self) -> str:
        """Normalize an OpenAI-compatible base URL by stripping trailing slash and /chat/completions."""
        url = self.llm_base_url.strip().rstrip("/")
        suffix = "/chat/completions"
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
        return url

    def parse_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins, defaulting to wildcard if empty."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        if not origins or "*" in origins:
            return ["*"]
        return origins

    def parse_api_keys(self) -> dict[str, str]:
        """Parse configured team API keys into an ``{api_key: team_id}`` mapping."""
        mapping: dict[str, str] = {}
        raw = self.app_api_keys.strip()

        if raw:
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    for team_id, key_or_keys in parsed.items():
                        clean_team = str(team_id).strip()
                        if not clean_team:
                            continue
                        if isinstance(key_or_keys, list):
                            for item in key_or_keys:
                                clean_key = str(item).strip()
                                if clean_key:
                                    mapping[clean_key] = clean_team
                        else:
                            clean_key = str(key_or_keys).strip()
                            if clean_key:
                                mapping[clean_key] = clean_team
            else:
                for entry in raw.split(","):
                    entry = entry.strip()
                    if not entry or ":" not in entry:
                        continue
                    team_id, key = entry.split(":", 1)
                    clean_team = team_id.strip()
                    clean_key = key.strip()
                    if clean_team and clean_key:
                        mapping[clean_key] = clean_team

        single_key = self.app_api_key.strip()
        default_team = self.default_team_id.strip() or "dtfood"
        if single_key:
            mapping.setdefault(single_key, default_team)

        return mapping


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings instance (primarily for tests)."""
    get_settings.cache_clear()
