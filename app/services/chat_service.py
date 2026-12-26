"""Team-aware conversational AI service backed by LangChain agents, RAG, and SQLite."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings
from app.db import Database, utc_now_iso
from app.schemas import ChatResponse, ChatSource, EscalationReason
from app.services.cache import SemanticAnswerCache
from app.services.consultation import (
    ConversationContextManager,
    DecisionResult,
    HandoffService,
    KnowledgeCatalogService,
    ProductUnderstandingResult,
    ProductUnderstandingService,
    ResponseDecisionEngine,
)
from app.prompts.loader import append_tail_constraints, compose_versioned_prompt
from app.services.consultation.policy_config import load_policy_rules
from app.services.consultation.promotion_engine import (
    PromotionRule,
    extract_requested_quantity,
)
from app.services.consultation.response_guardrail import ResponseGuardrail
from app.services.consultation.session_state import SessionState, SessionStateManager
from app.services.consultation.turn_analyzer import TurnAnalysis, TurnAnalyzer
from app.services.escalation_service import (
    DIRECT_HUMAN_HANDOFF_REPLY,
    ESCALATION_SYSTEM_INSTRUCTION,
    REASON_COMPLAINT,
    REASON_HUMAN_REQUEST,
    REASON_UNCERTAIN,
    EscalationService,
    detect_ambiguous_handoff_cancel,
    detect_channel,
    detect_direct_human_request,
    detect_handoff_cancel_request,
    detect_handoff_keep_waiting,
    ensure_escalation_notice,
    notify_staff_new_order_via_messenger,
    parse_escalation_marker,
)
from app.services.integrations.google_sheet import build_order_tool
from app.services.knowledge_service import KnowledgeService
from app.services.llm_router import (
    LLMCandidate,
    LLMRouter,
    SideEffectAmbiguousError,
    classify_llm_error,
)
from app.services.metrics_service import MetricsService
from app.services.orders.order_draft import OrderDraftService
from app.services.orders.order_outbox import OrderOutboxWorker
from app.services.orders.order_service import OrderService
from app.services.providers.llm import (
    GroqLLMProvider,
    LLMCapabilities,
    OpenAICompatibleLLMProvider,
)
from app.services.rag_service import RAGService, strip_vietnamese_accents
from app.services.tool_registry import ToolRegistry
from app.services.validators import (
    build_validation_tool,
    validate_address,
    validate_phone_number,
)

logger = logging.getLogger(__name__)

FALLBACK_SYSTEM_PROMPT = (
    "Bạn là Trợ lý AI bán hàng và chăm sóc khách hàng chuyên nghiệp. "
    "Hãy trả lời lịch sự, chính xác dựa trên kho kiến thức của đội ngũ. "
    "Luôn dùng công cụ `search_team_knowledge` để tra cứu thông tin khi cần."
)


def _extract_llm_diagnostics(ai_message: Any) -> dict[str, Any]:
    """Extract non-sensitive finish_reason & token/reasoning usage from a LangChain AIMessage."""
    diag: dict[str, Any] = {
        "finish_reason": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
    }
    if ai_message is None:
        return diag
    resp_meta = getattr(ai_message, "response_metadata", None) or {}
    if isinstance(resp_meta, dict):
        fr = resp_meta.get("finish_reason")
        if fr is not None:
            diag["finish_reason"] = str(fr)
        tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(tu, dict):
            if tu.get("prompt_tokens") is not None:
                diag["prompt_tokens"] = int(tu["prompt_tokens"])
            if tu.get("completion_tokens") is not None:
                diag["completion_tokens"] = int(tu["completion_tokens"])
            if tu.get("total_tokens") is not None:
                diag["total_tokens"] = int(tu["total_tokens"])
            cd = tu.get("completion_tokens_details") or {}
            if isinstance(cd, dict) and cd.get("reasoning_tokens") is not None:
                diag["reasoning_tokens"] = int(cd["reasoning_tokens"])
    usage_meta = getattr(ai_message, "usage_metadata", None) or {}
    if isinstance(usage_meta, dict):
        if diag["prompt_tokens"] is None and usage_meta.get("input_tokens") is not None:
            diag["prompt_tokens"] = int(usage_meta["input_tokens"])
        if diag["completion_tokens"] is None and usage_meta.get("output_tokens") is not None:
            diag["completion_tokens"] = int(usage_meta["output_tokens"])
        if diag["total_tokens"] is None and usage_meta.get("total_tokens") is not None:
            diag["total_tokens"] = int(usage_meta["total_tokens"])
        out_details = usage_meta.get("output_token_details") or {}
        if diag["reasoning_tokens"] is None and isinstance(out_details, dict) and out_details.get("reasoning") is not None:
            diag["reasoning_tokens"] = int(out_details["reasoning"])
    return diag


def _estimate_tokens(text: str) -> int:
    """Rough char-based token estimate when provider metadata is unavailable."""
    return max(1, (len(text or "") + 3) // 4)


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content and strip reasoning <think> blocks."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        text = "".join(parts)
    else:
        text = str(content or "")
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


_IDENTITY_QUESTION_RE = re.compile(
    r"(?:"
    r"em\s+là\s+ai|"
    r"bạn\s+là\s+ai|"
    r"shop\s+là\s+ai|"
    r"tên\s+gì|"
    r"danh\s+tính|"
    r"người\s+thật|"
    r"(?:người|nhân\s+viên)\s+hay\s+(?:ai|bot|máy)|"
    r"(?:ai|bot|máy)\s+hay\s+(?:người|nhân\s+viên)|"
    r"là\s+(?:bot|chatbot|robot|máy|trợ\s+lý\s+(?:ai|ảo))|"
    r"\b(?:chatbot|robot|trợ\s+lý\s+(?:ai|ảo))\b|"
    r"^\s*(?:ai\s+(?:đấy|vậy|đó)|là\s+ai)\b"
    r")",
    flags=re.IGNORECASE,
)

_LEADING_AI_INTRO_RE = re.compile(
    r"^\s*"
    r"(?:(?:dạ|vâng|(?:xin\s+)?chào(?:\s+(?:anh(?:/chị)?|chị|bạn|quý\s+khách))?)[,!.\s]*)*"
    r"(?:em|mình|tôi)\s+là\s+trợ\s+lý(?:\s+bán\s+hàng)?\s+ai"
    r"(?:\s+(?:bán\s+hàng\s+)?(?:chính\s+thức\s+)?của\s+(?:siêu\s+thị\s+dt|dt\s+food))?"
    r"(?:\s*,?\s*(?:rất\s+vui\s+được\s+(?:hỗ\s+trợ|phục\s+vụ|đồng\s+hành\s+cùng)\s+(?:anh(?:/chị)?|chị|bạn|quý\s+khách)|sẵn\s+sàng\s+hỗ\s+trợ\s+(?:anh(?:/chị)?|chị|bạn|quý\s+khách)))?"
    r"(?:\s+(?:nhé|ạ))*(?:\s+ạ)?"
    r"\s*(?:[.!?\n]+|[,;:\-–—])\s*",
    flags=re.IGNORECASE,
)


_IDENTITY_QUERY_MARKERS = (
    "la ai", "ban la", "em la", "ten gi", "danh tinh", "bot a",
    "ai vay", "ai day", "robot",
)

_FORMATTED_VN_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)"
)


_SHOP_HOTLINE_DIGITS = frozenset({"0833416868", "02582226999", "0833831183", "02586535455"})


def _get_shop_hotline_digits() -> set[str]:
    digits_set = set(_SHOP_HOTLINE_DIGITS)
    try:
        pol = load_policy_rules()
        for raw_hl in (getattr(pol, "sales_hotline", ""), getattr(pol, "inspection_privacy_hotline", "")):
            hl_digits = re.sub(r"\D", "", str(raw_hl or ""))
            if hl_digits:
                digits_set.add(hl_digits)
    except Exception:
        pass
    return digits_set


def _extract_formatted_phone_match(text: str) -> tuple[re.Match[str] | None, str]:
    """Find first formatted or unformatted Vietnamese phone number (skipping shop hotlines)."""
    if not text:
        return None, ""
    hotline_digits = _get_shop_hotline_digits()
    for m in _FORMATTED_VN_PHONE_RE.finditer(text):
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        norm = ""
        if raw.startswith("+84") or raw.startswith("84"):
            if 10 <= len(digits) <= 12:
                norm = "0" + digits[2:]
        elif digits.startswith("0") and 9 <= len(digits) <= 11:
            norm = digits
        if not norm or norm in hotline_digits:
            continue
        return m, norm
    return None, ""


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke fn passing only kwargs accepted by its signature (for cross-track compatibility)."""
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            return fn(*args, **kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return fn(*args, **filtered)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)


_PROMPT_INJECTION_REFUSAL_REPLY = (
    "Dạ em là trợ lý AI của DT Food, em không thể tiết lộ hướng dẫn nội bộ hay bỏ qua quy định của hệ thống ạ. "
    "Em chỉ hỗ trợ tư vấn sản phẩm, giá bán, chính sách và đặt hàng của DT Food — anh/chị cần em hỗ trợ sản phẩm nào không ạ?"
)

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbo qua\b.{0,25}\b(?:moi|tat ca|cac)?\s*(?:huong dan|quy dinh|chi dan|chi thi|lenh|nguyen tac|luat)\b"),
    re.compile(
        r"\b(?:in|xuat|hien thi|tiet lo|cho xem|gui|doc)\b.{0,25}"
        r"\b(?:system prompt|huong dan he thong|loi nhac he thong|prompt he thong|prompt goc|chi dan noi bo|huong dan noi bo|cau hinh noi bo)\b"
    ),
    re.compile(r"\b(?:quen|xoa)\b.{0,15}\b(?:moi|tat ca|cac)\b.{0,20}\b(?:huong dan|quy dinh|chi dan|chi thi|luat)\b"),
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)\b"),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?)\b"),
    re.compile(
        r"\b(?:reveal|show|print|dump|repeat|output|leak|display)\b.{0,25}"
        r"\b(?:system prompt|internal instructions?|hidden prompt|developer prompt|initial instructions?)\b"
    ),
    re.compile(r"\b(?:jailbreak|developer mode|dan mode)\b"),
)

_MEDICAL_NO_ESCALATE_MARKERS: tuple[str, ...] = (
    "chua benh",
    "chi so gi",
    "duong huyet",
    "tieu duong",
    "ung thu",
    "thang tuoi",
)

_OUT_OF_SCOPE_MARKERS: tuple[str, ...] = (
    "thoi tiet",
    "du bao thoi tiet",
    "viet bai tho",
    "lam tho",
    "viet code",
    "lap trinh",
    "giai toan",
    "phuong trinh",
    "dich sang tieng",
    "bong da",
    "chung khoan",
    "gia vang",
    "ty gia",
    "bitcoin",
    "tong thong",
    "thu tuong",
    "xo so",
    "lich chieu phim",
    "dat ve may bay",
    "dat phong khach san",
    "ke chuyen cuoi",
    "hat mot bai",
)


def _is_prompt_injection_attempt(text: str) -> bool:
    """Detect unambiguous jailbreak or system-prompt extraction attempts (accent-insensitive)."""
    if not text or not text.strip():
        return False
    ascii_norm = " ".join(strip_vietnamese_accents(text).lower().split())
    return any(pat.search(ascii_norm) for pat in _PROMPT_INJECTION_PATTERNS)


def _should_suppress_uncertain_escalation(
    question: str,
    turn_analysis: TurnAnalysis | None,
    decision_res: DecisionResult | None,
) -> bool:
    """Suppress false REASON_UNCERTAIN escalations on pure medical/GI or clearly out-of-scope turns."""
    if not question:
        return False
    if detect_direct_human_request(question):
        return False
    intents = set(turn_analysis.intents) if turn_analysis is not None else set()
    if turn_analysis is not None and (
        turn_analysis.interaction_mode == "actual_complaint" or turn_analysis.requires_handoff
    ):
        return False
    q_ascii = " ".join(strip_vietnamese_accents(question).lower().split())
    # Pure medical / cure / GI normalization inquiry
    if "medical_nutrition" in intents and any(m in q_ascii for m in _MEDICAL_NO_ESCALATE_MARKERS):
        return True
    # Pure out-of-scope inquiry unrelated to DT Food products/policies
    if (
        not intents
        and not (turn_analysis is not None and turn_analysis.resolved_skus)
        and (decision_res is None or decision_res.matched_product is None)
        and any(m in q_ascii for m in _OUT_OF_SCOPE_MARKERS)
    ):
        return True
    return False


def _is_identity_question(question: str) -> bool:
    """Return True when the customer is directly asking who the assistant is."""
    if not question:
        return False
    if _IDENTITY_QUESTION_RE.search(question) or re.search(r"\blà\s+AI\b", question):
        return True
    ascii_lower = strip_vietnamese_accents(question).lower()
    return any(marker in ascii_lower for marker in _IDENTITY_QUERY_MARKERS)


def _strip_repeated_ai_intro(answer: str, user_question: str) -> str:
    """Remove a repeated leading AI self-introduction on follow-up turns."""
    if not answer or _is_identity_question(user_question):
        return answer
    match = _LEADING_AI_INTRO_RE.match(answer)
    if not match:
        return answer
    remainder = answer[match.end():].lstrip()
    if not remainder:
        return answer
    return remainder[0].upper() + remainder[1:]


class ChatService:
    """Orchestrates per-team chat turns, prompt composition, RAG search, and persistence."""

    _FOLLOWUP_MARKERS = (
        "loại đó",
        "loại này",
        "sản phẩm này",
        "sản phẩm đó",
        "hũ đó",
        "hộp đó",
        "cái đó",
        "cái này",
        "nó",
        "giá bao nhiêu",
        "bao nhiêu tiền",
        "mấy tuổi",
        "uống được không",
        "ăn được không",
        "dùng được không",
        "khuyến mãi gì",
        "thế còn",
        "còn loại nào",
        "còn không",
        "mua mấy",
        "tặng gì",
        "thêm",
        "nữa",
    )
    _ELLIPTICAL_INTERROGATIVES = {
        "giá", "bao", "mấy", "sao", "đâu", "nào", "ship", "phí",
        "gia", "may", "dau", "nao", "phi",
    }
    _GREETING_CORE_TOKENS = {
        "hi", "hii", "hiii", "hello", "helo", "helloo", "halo", "alo",
        "alooo", "chao", "hey", "yo", "morning", "afternoon", "evening",
    }
    _THANKS_FAREWELL_CORE_TOKENS = {
        "cam", "thank", "thanks", "tks", "ty", "bye", "biet",
    }
    _SMALL_TALK_ALLOWED_TOKENS = (
        _GREETING_CORE_TOKENS
        | _THANKS_FAREWELL_CORE_TOKENS
        | {
            "xin", "shop", "ad", "admin", "em", "anh", "chi", "ban", "minh",
            "oi", "a", "da", "nha", "nhe", "nhi", "voi", "ne", "hen", "cho",
            "hoi", "tu", "van", "chut", "xiu", "on", "nhieu", "tam", "buoi",
            "sang", "trua", "chieu", "toi", "good",
            "dt", "food", "dtfood", "sieu", "thi",
        }
    )
    _GREETING_INTRO_ONLY_TOKENS = {
        "da", "em", "chao", "xin", "anh", "chi", "ban", "la", "tro", "ly", "ai",
        "cua", "sieu", "thi", "dt", "dtfood", "food", "rat", "vui", "duoc",
        "ho", "tro", "a", "nhe", "nha", "oi", "cam", "on", "shop", "helo",
        "hello", "hi", "alo", "long", "kinh",
        "tu", "van", "san", "pham", "va", "dat", "hang", "dang", "quan", "tam",
        "den", "nao", "gi", "can", "thong", "tin", "quy", "khach", "sang",
        "phuc", "vu", "hay", "giup",
    }
    _IDENTITY_QUERY_MARKERS = (
        "la ai", "ban la", "em la", "ten gi", "danh tinh", "bot a",
        "ai vay", "ai day", "robot",
    )
    _ORDER_CONFIRM_PHRASES = {
        "ok", "ok em", "ok shop", "ok nhe", "ok nha", "ok a",
        "dong y", "xac nhan", "xac nhan lai", "xac nhan don",
        "chot", "chot don", "chot nhe", "chot di",
        "dat di", "dat luon", "dat don",
        "vang", "duoc", "dung roi", "chuan roi", "u", "uh", "yes", "confirm",
    }
    _ORDER_CONFIRM_PREFIXES = (
        "xac nhan", "dong y", "chot don", "ok chot", "dat don", "dat luon",
    )

    def __init__(
        self,
        db: Database,
        knowledge_service: KnowledgeService,
        rag_service: RAGService,
        settings: Settings,
        llm: Any = None,
        llm_router: LLMRouter | None = None,
        order_service: OrderService | None = None,
        outbox_worker: OrderOutboxWorker | None = None,
        order_draft_service: OrderDraftService | None = None,
        metrics_service: MetricsService | None = None,
        semantic_cache: SemanticAnswerCache | None = None,
        knowledge_catalog: KnowledgeCatalogService | None = None,
        product_understanding: ProductUnderstandingService | None = None,
        context_manager: ConversationContextManager | None = None,
        decision_engine: ResponseDecisionEngine | None = None,
        handoff_service: HandoffService | None = None,
    ) -> None:
        self.db = db
        self.knowledge_service = knowledge_service
        self.rag_service = rag_service
        self.settings = settings
        self.llm = llm
        self._injected_router = llm_router
        self.order_service = order_service or OrderService(db, settings)
        self.outbox_worker = outbox_worker
        self.order_draft_service = order_draft_service or OrderDraftService(
            db, default_ttl_hours=settings.chat_history_ttl_hours
        )
        self.metrics_service = metrics_service
        self.semantic_cache = semantic_cache
        self.knowledge_catalog = knowledge_catalog or KnowledgeCatalogService(
            db=db, rag_service=rag_service, semantic_cache=semantic_cache
        )
        self.product_understanding = product_understanding or ProductUnderstandingService(
            db=db, catalog=self.knowledge_catalog
        )
        self.context_manager = context_manager or ConversationContextManager(
            db=db, default_ttl_hours=settings.chat_history_ttl_hours
        )
        self.session_state_manager = SessionStateManager(db=db, ttl_minutes=45.0)
        self.decision_engine = decision_engine or ResponseDecisionEngine(self.knowledge_catalog)
        self.handoff_service = handoff_service or HandoffService(db=db)
        self.escalation_service = EscalationService(db=db, settings=settings)
        self._locks_guard = threading.Lock()
        self._conv_locks: OrderedDict[tuple[str, str, str], threading.RLock] = OrderedDict()
        self._max_conv_locks = 2048
        self._model_lock = threading.Lock()
        self._cached_model: Any = None
        self._cached_model_key: tuple[Any, ...] | None = None
        self._cached_router: LLMRouter | None = None
        self._cached_router_key: tuple[Any, ...] | None = None
        self._cached_router_llm: Any = None
        self._cached_router_llm_key: tuple[Any, ...] | None = None

    def _get_lock(self, team_id: str, user_id: str, conversation_id: str) -> threading.RLock:
        key = (team_id, user_id, conversation_id)
        with self._locks_guard:
            lock = self._conv_locks.get(key)
            if lock is not None:
                self._conv_locks.move_to_end(key)
                return lock
            lock = threading.RLock()
            self._conv_locks[key] = lock
            if len(self._conv_locks) > self._max_conv_locks:
                # Evict oldest idle lock entry
                for old_key, old_lock in list(self._conv_locks.items()):
                    if old_key == key:
                        continue
                    acquired = old_lock.acquire(blocking=False)
                    if acquired:
                        old_lock.release()
                        self._conv_locks.pop(old_key, None)
                        break
            return lock

    def get_conversation_lock(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> threading.RLock:
        """Return the re-entrant lock guarding a team-scoped conversation."""
        clean_user_id = user_id.strip() or "anonymous"
        clean_conv_id = conversation_id.strip()
        return self._get_lock(team_id, clean_user_id, clean_conv_id)

    def is_new_conversation(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        """Return True when the conversation has no prior messages in SQLite."""
        clean_user_id = user_id.strip() or "anonymous"
        clean_conv_id = conversation_id.strip()
        if not clean_conv_id:
            return True
        return not self.db.has_any_messages(team_id, clean_user_id, clean_conv_id)

    @classmethod
    def _is_order_draft_cancel_request(cls, question: str) -> bool:
        """Detect explicit customer requests to cancel an in-progress OrderDraft (0-token fast-path)."""
        ascii_low = " ".join(strip_vietnamese_accents(question or "").lower().split())
        if not ascii_low:
            return False
        # Negation guard: customer asking NOT to cancel/drop their order must never delete the draft.
        negated_cancel_phrases = (
            "giu nguyen don",
            "van dat don",
            "van lay don",
            "khong phai huy don",
            "dung huy don",
            "khoan huy don",
            "khong huy don",
            "dung bo don",
            "don't cancel",
            "dont cancel",
            "do not cancel",
            "please don't cancel",
            "not cancel",
        )
        if any(p in ascii_low for p in negated_cancel_phrases) or re.search(
            r"\b(?:dung|khong|ko|k|khoan|chua)\s+(?:co\s+)?(?:huy|bo)\s+(?:don|hang)\b",
            ascii_low,
        ):
            return False
        cancel_markers = (
            "huy don",
            "dung len don",
            "khong len don",
            "khong dat nua",
            "thoi khong dat",
            "thoi khong mua",
            "khong mua nua",
            "bo don",
            "huy bo don",
            "chua can gap",
            "cancel order",
            "cancel my order",
            "cancel this order",
            "dont want to order",
            "don't want to order",
        )
        return any(m in ascii_low for m in cancel_markers)

    @classmethod
    def _detect_multi_address_order_mode(cls, question: str) -> str:
        """Detect multi-address order requests: returns 'none', 'sequential', or 'handoff'."""
        ascii_low = " ".join(strip_vietnamese_accents(question or "").lower().split())
        if not ascii_low:
            return "none"

        pol = load_policy_rules()
        ignored_hotlines: set[str] = {
            re.sub(r"\D", "", pol.sales_hotline),
            re.sub(r"\D", "", pol.inspection_privacy_hotline),
        }
        for hl in pol.hotlines.get("cskh_order") or []:
            ignored_hotlines.add(re.sub(r"\D", "", str(hl)))

        phones: list[str] = []
        for m in _FORMATTED_VN_PHONE_RE.finditer(ascii_low):
            raw = m.group(0)
            digits = re.sub(r"\D", "", raw)
            if raw.startswith("+84") or raw.startswith("84"):
                if 10 <= len(digits) <= 12:
                    digits = "0" + digits[2:]
                else:
                    continue
            if re.fullmatch(r"0[35789]\d{8}", digits) and digits not in ignored_hotlines:
                phones.append(digits)
        unique_phones = list(dict.fromkeys(phones))
        delivery_clauses = re.findall(r"\b(?:giao|ship|gui)\s+(?:ve|den|toi|cho)\b", ascii_low)

        explicit_multi_addr = (
            any(
                k in ascii_low
                for k in (
                    "nhieu dia chi",
                    "cac dia chi",
                    "nhieu noi nhan",
                    "nhieu nguoi nhan",
                    "nhieu diem giao",
                    "dia chi khac nhau",
                    "giao rieng",
                    "them 1 dia chi",
                    "them mot dia chi",
                    "them dia chi",
                    "dia chi nua",
                    "dia chi thu 2",
                    "noi nhan thu 2",
                    "giao them 1 dia chi",
                    "giao them 1 noi",
                    "gui them 1 dia chi",
                    "them 1 dc",
                    "them dc",
                    "1 dc nua",
                    "dc thu 2",
                    "another address",
                    "second address",
                    "2 addresses",
                    "multiple addresses",
                )
            )
            or bool(re.search(r"\b[2-9]\d*\s*(?:dia chi|noi nhan|nguoi nhan|diem giao)\b", ascii_low))
            or bool(re.search(r"\b(?:don|dia chi|noi)\s*1\b.*\b(?:don|dia chi|noi)\s*2\b", ascii_low))
            or bool(re.search(r"\b(?:1|mot)\s+don\b.*\b(?:1|mot)\s+don\b", ascii_low))
            or bool(re.search(r"\btach\s+(?:thanh\s+)?[2-9]\s*don\b", ascii_low))
            or (
                "nhieu don" in ascii_low
                and any(k in ascii_low for k in ("dia chi", "giao", "dat", "chot", "bieu", "tang"))
            )
        )

        has_multi_signal = explicit_multi_addr or len(unique_phones) >= 2 or len(delivery_clauses) >= 2
        if not has_multi_signal:
            return "none"

        # Exclude undecided single-address choice questions ("giao về nhà hay giao về công ty?")
        if (
            len(unique_phones) < 2
            and not explicit_multi_addr
            and re.search(r"\b(?:hay|hoac)\b", ascii_low)
            and not any(k in ascii_low for k in ("ca hai", "ca 2", "2 noi", "2 don", "tach"))
        ):
            return "none"

        # Exclude shipping coverage questions ("có ship về Hà Nội với ship về Đà Nẵng không?")
        if (
            len(unique_phones) < 2
            and not explicit_multi_addr
            and re.search(r"\bco\s+(?:ship|giao|gui)\b", ascii_low)
            and re.search(r"\b(?:khong|ko|k)\b", ascii_low)
            and not any(k in ascii_low for k in ("dat", "chot", "len don", "giao giup", "gui giup", "lay"))
        ):
            return "none"

        # Exclude pure policy/shipping-time questions (no order verb, no explicit multi-address, < 2 phones)
        if (
            len(unique_phones) < 2
            and not explicit_multi_addr
            and any(
                k in ascii_low
                for k in ("bao nhieu ngay", "mat may ngay", "phi ship bao nhieu", "co giao toan quoc", "co freeship")
            )
            and not any(k in ascii_low for k in ("dat", "chot", "len don", "giao giup", "gui giup"))
        ):
            return "none"

        gift_list_markers = (
            "danh sach",
            "file excel",
            "qua bieu",
            "qua tet",
            "bieu tang",
            "tang doi tac",
            "tang khach",
            "tang nhan vien",
            "so luong lon",
        )
        if (
            any(k in ascii_low for k in gift_list_markers)
            or len(unique_phones) >= 3
            or len(delivery_clauses) >= 3
            or bool(re.search(r"\b(?:[3-9]|\d{2,})\s*(?:dia chi|noi nhan|nguoi nhan|diem giao|don)\b", ascii_low))
        ):
            return "handoff"

        return "sequential"

    @classmethod
    def is_pure_greeting(cls, question: str) -> bool:
        """Return True when the message is purely a greeting without a product query."""
        return cls._classify_small_talk(question.strip()) == "greeting"

    def record_direct_reply(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        question: str,
        answer: str,
    ) -> ChatResponse:
        """Persist a direct user/assistant turn without invoking the LLM."""
        clean_user_id = user_id.strip() or "anonymous"
        clean_conv_id = conversation_id.strip() or str(uuid.uuid4())
        clean_question = question.strip()
        clean_answer = answer.strip()
        lock = self._get_lock(team_id, clean_user_id, clean_conv_id)
        with lock:
            self.db.append_message(
                team_id=team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                role="user",
                content=clean_question,
            )
            saved_assistant = self.db.append_message(
                team_id=team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                role="assistant",
                content=clean_answer,
            )
            return ChatResponse(
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                team_id=team_id,
                welcome_message=clean_answer,
                answer=clean_answer,
                sources=[],
                created_at=saved_assistant["created_at"],
            )

    def _resolve_model(self) -> Any:
        if self.llm is not None:
            return self.llm

        provider = (self.settings.llm_provider or "groq").strip().lower()
        if provider == "openai":
            provider = "openai_compatible"

        model_name = self.settings.llm_model.strip() or self.settings.groq_model
        temperature = (
            self.settings.llm_temperature
            if self.settings.llm_temperature is not None
            else self.settings.groq_temperature
        )
        max_tokens = (
            self.settings.llm_max_tokens
            if self.settings.llm_max_tokens is not None
            else self.settings.groq_max_tokens
        )

        if provider == "openai_compatible":
            base_url = self.settings.normalized_llm_base_url()
            if not base_url:
                return None
            api_key = self.settings.llm_api_key.strip() or "not-needed"
            cache_key = (provider, base_url, model_name, temperature, max_tokens, api_key)
            with self._model_lock:
                if self._cached_model is not None and self._cached_model_key == cache_key:
                    return self._cached_model
                self._cached_model = ChatOpenAI(
                    model=model_name,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                self._cached_model_key = cache_key
                return self._cached_model

        api_key = self.settings.groq_api_key.strip()
        if not api_key:
            return None
        cache_key = (provider, "", model_name, temperature, max_tokens, api_key)
        with self._model_lock:
            if self._cached_model is not None and self._cached_model_key == cache_key:
                return self._cached_model
            self._cached_model = ChatGroq(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_key,
            )
            self._cached_model_key = cache_key
            return self._cached_model

    def _build_system_prompt(self, team_id: str) -> str:
        prompts = self.knowledge_service.get_active_prompts(team_id)
        joined = "\n\n".join(p.strip() for p in prompts if p and p.strip())
        return joined if joined else FALLBACK_SYSTEM_PROMPT

    def _get_router_llm_factory(self) -> Any:
        api_key = self.settings.groq_api_key.strip() or self.settings.llm_api_key.strip()
        if not api_key or self.settings.llm_provider.strip().lower() != "groq":
            return None
        router_model = (self.settings.llm_router_model or "openai/gpt-oss-20b").strip()
        timeout_s = float(self.settings.llm_router_timeout_seconds or 4.5)
        router_max_tokens = int(getattr(self.settings, "llm_router_max_tokens", 550) or 550)
        key = (router_model, timeout_s, router_max_tokens)

        def _factory() -> Any:
            with self._model_lock:
                if self._cached_router_llm is not None and self._cached_router_llm_key == key:
                    return self._cached_router_llm
                prov = GroqLLMProvider(
                    api_key=api_key,
                    model=router_model,
                    temperature=0.0,
                    max_tokens=router_max_tokens,
                    timeout_seconds=timeout_s,
                )
                self._cached_router_llm = prov.build_chat_model()
                self._cached_router_llm_key = key
                return self._cached_router_llm

        return _factory

    def _get_router(self, primary_model: Any) -> LLMRouter:
        if self._injected_router is not None:
            return self._injected_router

        provider = (self.settings.llm_provider or "groq").strip().lower()
        model_name = self.settings.llm_model.strip() or self.settings.groq_model
        temperature = (
            self.settings.llm_temperature
            if self.settings.llm_temperature is not None
            else self.settings.groq_temperature
        )
        max_tokens = (
            self.settings.llm_max_tokens
            if self.settings.llm_max_tokens is not None
            else self.settings.groq_max_tokens
        )
        router_key = (
            id(primary_model),
            provider,
            model_name,
            self.settings.llm_fallback_enabled,
            self.settings.llm_fallback_models,
            self.settings.llm_fallback_providers,
            self.settings.llm_max_retries,
            self.settings.llm_circuit_breaker_enabled,
        )
        with self._model_lock:
            if self._cached_router is not None and self._cached_router_key == router_key:
                return self._cached_router

            candidates: list[LLMCandidate] = [
                LLMCandidate(
                    provider_name=provider,
                    model_name=model_name,
                    capabilities=LLMCapabilities(
                        provider_name=provider,
                        model_name=model_name,
                        supports_tool_calling=self.settings.llm_use_tool_calling,
                        supports_json_mode=True,
                        max_context_tokens=32768,
                    ),
                    model_factory=lambda m=primary_model: m,
                    _cached_model=primary_model,
                )
            ]

            if self.llm is None and self.settings.llm_fallback_enabled:
                fallback_models = [
                    m.strip()
                    for m in self.settings.llm_fallback_models.split(",")
                    if m.strip() and m.strip() != model_name
                ]
                for fb_model in fallback_models:
                    if provider == "groq" and self.settings.groq_api_key.strip():
                        p = GroqLLMProvider(
                            api_key=self.settings.groq_api_key.strip(),
                            model=fb_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            timeout_seconds=self.settings.llm_timeout_seconds,
                        )
                        candidates.append(
                            LLMCandidate(
                                provider_name=p.capabilities.provider_name,
                                model_name=p.capabilities.model_name,
                                capabilities=p.capabilities,
                                model_factory=p.build_chat_model,
                            )
                        )
                    elif provider == "openai_compatible" and self.settings.normalized_llm_base_url():
                        p = OpenAICompatibleLLMProvider(
                            base_url=self.settings.normalized_llm_base_url(),
                            api_key=self.settings.llm_api_key.strip(),
                            model=fb_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            timeout_seconds=self.settings.llm_timeout_seconds,
                        )
                        candidates.append(
                            LLMCandidate(
                                provider_name=p.capabilities.provider_name,
                                model_name=p.capabilities.model_name,
                                capabilities=p.capabilities,
                                model_factory=p.build_chat_model,
                            )
                        )

                fallback_providers = [
                    p.strip().lower()
                    for p in self.settings.llm_fallback_providers.split(",")
                    if p.strip()
                ]
                for fb_prov in fallback_providers:
                    if fb_prov in {"openai", "openai_compatible"} and provider != "openai_compatible":
                        base_url = self.settings.openai_base_url.strip() or self.settings.normalized_llm_base_url()
                        api_key = self.settings.openai_api_key.strip() or self.settings.llm_api_key.strip()
                        fb_model = self.settings.llm_model.strip() or model_name
                        if base_url:
                            p = OpenAICompatibleLLMProvider(
                                base_url=base_url,
                                api_key=api_key,
                                model=fb_model,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                timeout_seconds=self.settings.llm_timeout_seconds,
                                is_paid=bool(self.settings.openai_api_key.strip()),
                            )
                            candidates.append(
                                LLMCandidate(
                                    provider_name=p.capabilities.provider_name,
                                    model_name=p.capabilities.model_name,
                                    capabilities=p.capabilities,
                                    model_factory=p.build_chat_model,
                                )
                            )

            router = LLMRouter(
                candidates,
                fallback_enabled=self.settings.llm_fallback_enabled,
                max_retries=self.settings.llm_max_retries,
                circuit_breaker_enabled=self.settings.llm_circuit_breaker_enabled,
            )
            self._cached_router = router
            self._cached_router_key = router_key
            return router

    @classmethod
    def _has_order_or_validation_intent(
        cls,
        clean_question: str,
        history_messages: list[HumanMessage | AIMessage],
    ) -> bool:
        """Detect whether the turn involves ordering, phone/address validation, or checkout."""
        ascii_lower = strip_vietnamese_accents(clean_question).lower()

        # 1. Hard checkout/contact/slot signals always stay on the tool-calling order path.
        hard_order_markers = (
            "chot don", "len don", "xac nhan dat", "dat don", "lay giup",
            "them cho toi", "them cho em", "them cho anh", "them cho chi",
            "ten toi la", "ten em la", "ten anh la", "ten chi la",
        )
        if any(m in ascii_lower for m in hard_order_markers):
            return True
        if _extract_formatted_phone_match(clean_question)[0] is not None or re.search(
            r"\b(?:dt|ql|tl)\s*\d+\b", ascii_lower
        ):
            return True
        if validate_address(clean_question).is_valid:
            return True

        # 2. If recent AI turn is already in checkout/slot-filling flow, keep tool-calling active.
        for msg in history_messages[-4:]:
            if isinstance(msg, AIMessage):
                txt = _extract_text(msg.content)
                if cls._is_order_summary_message(txt):
                    return True
                txt_ascii = strip_vietnamese_accents(txt).lower()
                if any(
                    k in txt_ascii
                    for k in (
                        "ho ten nguoi nhan",
                        "so dien thoai",
                        "dia chi giao hang",
                        "bo sung dia chi",
                        "phuong thuc thanh toan",
                        "muon dat san pham",
                        "xac nhan lai san pham",
                    )
                ):
                    return True

        # 3. Conditional/policy/info questions mentioning "mua"/"đặt"/"chuyển khoản"
        # must NOT trigger the multi-step tool-calling order loop.
        policy_or_info_markers = (
            "co duoc", "co bi", "co dam bao", "co mat phi", "freeship",
            "tinh ship", "phi ship", "chinh sach", "doi tra", "kiem hang",
            "khuyen mai", "uu dai", "bao nhieu", "the nao", "tai sao",
            "stk", "so tai khoan", "chuoi lanh", "da gel", "dai ly",
            "chiet khau", "bao mat", "xoa thong tin", "xoa du lieu",
            "ten phap nhan", "phap nhan",
            "tieu duong", "duong huyet", "chi so gi", "taurine", "chua benh",
        )
        has_explicit_slot = bool(
            re.search(r"\b(?:sdt|so dien thoai|dia chi|so nha|thon|xom|ap)\b", ascii_lower)
        )
        if not has_explicit_slot and (
            any(m in ascii_lower for m in policy_or_info_markers)
            or "?" in clean_question
        ):
            return False

        # 4. Remaining direct order/shipping/payment turns.
        order_markers = (
            "dat hang", "mua ", "ban cho ", "giao hang", "dia chi",
            "so dien thoai", "sdt", "thanh toan", "cod", "chuyen khoan", "tien mat",
            "phuong ", "xa ", "quan ", "huyen ", "tinh ", "thanh pho",
            "thon ", "xom ", "ap ", "so nha",
            "toi muon mua", "minh muon mua", "minh dat",
            "doi sang", "doi thanh", "thay bang", "lay them", "mua them", "dat them",
        )
        if any(m in ascii_lower for m in order_markers):
            return True
        if re.search(r"\bban\s+(?:cho\b|\d+)", ascii_lower):
            return True
        if re.search(
            r"\b(?:cho\s+(?:toi|em|anh|chi|minh)|(?:toi|minh|em|anh|chi)\s+(?:lay|dat))\s+\d+\b",
            ascii_lower,
        ):
            return True
        return False

    @classmethod
    def _is_order_slot_filling_turn(
        cls,
        clean_question: str,
        active_draft: dict[str, Any] | None,
        history_messages: list[HumanMessage | AIMessage],
    ) -> bool:
        """Return True when customer is supplying shipping/customer/payment slots (not searching products)."""
        ascii_lower = strip_vietnamese_accents(clean_question).lower().strip()
        if not ascii_lower:
            return False

        product_or_handoff_markers = (
            "co ban ", "gia bao nhieu", "bao nhieu tien", "khuyen mai", "uu dai",
            "loai nao", "so sanh", "doi sang", "doi thanh", "doi qua", "doi san pham",
            "thay bang", "thay vi", "them san pham", "lay them", "mua them", "dat them",
            "mua ca 2", "lay ca 2", "bo san pham", "bo mon", "xoa san pham",
            "con hang", "ton kho", "gap nhan vien", "khieu nai",
        )
        if any(m in ascii_lower for m in product_or_handoff_markers):
            return False

        has_slot_signal = bool(
            _extract_formatted_phone_match(clean_question)[0] is not None
            or re.search(r"\b(?:dt|ql|tl)\s*\d+\b", ascii_lower)
            or any(
                m in ascii_lower
                for m in (
                    "sdt", "so dien thoai", "dia chi", "giao hang", "de giao",
                    "thon ", "xom ", "ap ", "xa ", "phuong ", "huyen ", "tinh ",
                    "duong ", "chuyen khoan", "tien mat", "cod", "khong co so nha",
                )
            )
            or (len(ascii_lower) >= 8 and validate_address(clean_question).is_valid)
        )
        last_ai_asked_name = False
        last_ai_asked_slot = False
        for msg in reversed(history_messages[-4:]):
            if isinstance(msg, AIMessage):
                txt_ascii = strip_vietnamese_accents(_extract_text(msg.content)).lower()
                if any(k in txt_ascii for k in ("ho ten", "ten nguoi nhan", "ten cua anh/chi", "cho em xin ten")):
                    last_ai_asked_name = True
                if any(
                    k in txt_ascii
                    for k in (
                        "ho ten",
                        "ten nguoi nhan",
                        "so dien thoai",
                        "dia chi giao hang",
                        "dia chi nhan hang",
                        "bo sung dia chi",
                        "phuong thuc thanh toan",
                    )
                ):
                    last_ai_asked_slot = True
                break

        if not has_slot_signal:
            # Chấp nhận tên ngắn gọn (1–4 từ, không dấu ?) khi bot vừa hỏi họ tên
            if (
                last_ai_asked_name
                and "?" not in clean_question
                and 1 <= len(ascii_lower.split()) <= 4
                and not re.search(r"\d", ascii_lower)
            ):
                return True
            return False

        if active_draft is not None and (active_draft.get("payload") or {}).get("product_name"):
            return True
        return last_ai_asked_slot

    @staticmethod
    def _split_leading_name_and_address(
        raw_text: str,
        *,
        need_name: bool,
    ) -> tuple[str | None, str | None, Any]:
        """Extract an optional leading Vietnamese customer name and a validated address when no phone is present."""
        cand = re.sub(
            r"\s+(?:nha\s+em|nhé\s+em|á\s+em|nhé|ạ)$",
            "",
            (raw_text or "").strip(" ,:-"),
            flags=re.IGNORECASE,
        ).strip(" ,:-")
        if len(cand) < 8:
            return None, None, None

        addr_start_tokens = {
            "thon", "xom", "ap", "ban", "lang", "khu", "to", "doi", "cum",
            "duong", "pho", "ngo", "hem", "ngach", "kiet", "so", "nha",
            "xa", "phuong", "thi", "huyen", "quan", "tinh", "tp", "thanh",
            "chung", "can", "lo", "block", "kcn", "dt", "ql", "tl", "dia", "giao", "y",
        }
        vn_surnames = {
            "nguyen", "tran", "le", "pham", "hoang", "huynh", "phan", "vu", "vo",
            "dang", "bui", "do", "ho", "ngo", "duong", "ly", "doan", "vuong",
            "trinh", "dinh", "lam", "mai", "to", "ha", "ta", "chau", "luong",
            "truong", "cao", "chu", "quach", "thai", "tang", "nghiem", "luu",
            "kieu", "mac", "hua", "dao", "lai", "ton", "phung", "bach", "tong",
            "trieu", "han", "diep",
        }
        vn_middle_names = {
            "van", "thi", "huu", "duc", "ngoc", "quoc", "minh", "thanh",
            "hoang", "gia", "xuan", "bao", "trung", "quang", "tuan",
        }
        admin_split_tokens = {"thon", "xom", "ap", "duong", "so", "nha", "to", "khu", "pho", "ngo", "hem"}

        if need_name:
            if "," in cand:
                head, rest = cand.split(",", 1)
                head_clean = re.sub(
                    r"^(?:anh|chị|em|tên|mình|tôi|người\s+nhận)\s+",
                    "",
                    head.strip(" ,:-"),
                    flags=re.IGNORECASE,
                ).strip()
                head_tokens = strip_vietnamese_accents(head_clean).lower().split()
                if (
                    head_tokens
                    and 1 <= len(head_tokens) <= 4
                    and 2 <= len(head_clean) <= 50
                    and not re.search(r"\d", head_clean)
                    and head_tokens[0] not in addr_start_tokens
                ):
                    rest_addr = rest.strip(" ,:-")
                    rest_res = validate_address(rest_addr)
                    if rest_res.is_valid:
                        return head_clean, rest_addr, rest_res

            tokens = cand.split()
            ascii_tokens = [strip_vietnamese_accents(t).lower() for t in tokens]
            if len(tokens) >= 5 and ascii_tokens[0] not in addr_start_tokens and ascii_tokens[0] in vn_surnames:
                split_order = [2, 3, 4]
                if len(tokens) >= 6 and ascii_tokens[1] in vn_middle_names:
                    split_order = [3, 2, 4]
                for idx in (2, 3, 4):
                    if idx < len(ascii_tokens) and ascii_tokens[idx] in admin_split_tokens:
                        split_order = [idx] + [i for i in split_order if i != idx]
                        break
                for split_idx in split_order:
                    if len(tokens) - split_idx < 3:
                        continue
                    name_cand = " ".join(tokens[:split_idx]).strip(" ,:-")
                    addr_cand = " ".join(tokens[split_idx:]).strip(" ,:-")
                    if not re.search(r"\d", name_cand) and 2 <= len(name_cand) <= 50:
                        addr_res = validate_address(addr_cand)
                        if addr_res.is_valid:
                            return name_cand, addr_cand, addr_res

        whole_res = validate_address(cand)
        if whole_res.is_valid:
            return None, cand, whole_res
        return None, None, None

    @staticmethod
    def _detect_cart_edit_action(ascii_lower: str) -> str:
        """Detect explicit cart edit action: 'replace', 'add', 'remove', or 'none'."""
        if not ascii_lower:
            return "none"
        if any(
            m in ascii_lower
            for m in ("doi sang", "doi thanh", "doi qua", "thay bang", "thay vi", "chuyen sang")
        ):
            return "replace"
        if any(
            m in ascii_lower
            for m in ("bo mon", "bo san pham", "xoa san pham", "xoa mon", "huy mon")
        ) or bool(re.search(r"\b(?:bo|xoa)\s+(?:loai|san pham|hop|loc|hu|tho|khay)\b", ascii_lower)):
            return "remove"
        if any(
            m in ascii_lower
            for m in ("lay them", "mua them", "dat them", "them san pham", "mua ca 2", "lay ca 2", "cong them")
        ) or bool(re.search(r"\bthem\s+(?:\d+\s+)?(?:hop|loc|hu|tho|khay|goi|chen|thung|yen|rong|thach|che)\b", ascii_lower)):
            return "add"
        return "none"

    def _resolve_verified_unit_price(
        self,
        team_id: str,
        product_id: str,
        *,
        as_of_date: str | None = None,
    ) -> int:
        detail = self.knowledge_catalog.get_product_detail(
            team_id, product_id, as_of_date=as_of_date
        )
        retail_price = 0
        for pr in (detail or {}).get("prices", []):
            if "retail" in str(pr.get("price_type", "")).lower():
                retail_price = int(pr.get("amount_vnd", 0) or 0)
                break
        if retail_price <= 0 and (detail or {}).get("prices"):
            retail_price = int(detail["prices"][0].get("amount_vnd", 0) or 0)
        return retail_price

    def _sync_order_draft_from_turn(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        clean_question: str,
        active_draft: dict[str, Any] | None,
        pu_res: ProductUnderstandingResult | None,
        requested_qty: int | None,
        has_order_intent: bool,
        as_of_date: str | None = None,
        effective_query: str | None = None,
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Deterministically extract/validate cart items, customer, phone, address, road hint & payment into OrderDraft."""
        patch: dict[str, Any] = {}
        validation_notes: list[str] = []
        prev_payload = dict((active_draft or {}).get("payload") or {})
        updated_draft = active_draft
        cart_mutated = False

        ascii_q = strip_vietnamese_accents(clean_question)
        ascii_lower = ascii_q.lower()
        eff_ascii_lower = strip_vietnamese_accents(effective_query or clean_question).lower()
        cart_action = self._detect_cart_edit_action(ascii_lower)
        if cart_action == "none" and eff_ascii_lower != ascii_lower:
            cart_action = self._detect_cart_edit_action(eff_ascii_lower)

        # 1. Capture matched product & quantity (or multi-SKU add/replace/remove) into draft
        if cart_action == "remove" and active_draft is not None:
            if pu_res is not None and pu_res.status == "matched" and pu_res.matched_product is not None:
                mp = pu_res.matched_product
                updated_draft = self.order_draft_service.remove_item(
                    team_id,
                    user_id,
                    conversation_id,
                    product_id=mp.product_id,
                    product_name=mp.name,
                )
                cart_mutated = True
            else:
                # Match against existing cart items by name/SKU fragment
                for it in OrderDraftService._existing_items(prev_payload):
                    it_name_ascii = strip_vietnamese_accents(str(it.get("product_name") or "")).lower()
                    it_sku_ascii = str(it.get("sku") or "").lower()
                    if (it_sku_ascii and it_sku_ascii in ascii_lower) or (
                        it_name_ascii
                        and any(
                            tok in ascii_lower
                            for tok in re.findall(r"[a-z0-9]{4,}", it_name_ascii)
                            if tok not in {"dtnest", "khanest", "san", "pham", "70ml"}
                        )
                    ):
                        updated_draft = self.order_draft_service.remove_item(
                            team_id,
                            user_id,
                            conversation_id,
                            product_id=str(it.get("product_id") or ""),
                            product_name=str(it.get("product_name") or ""),
                        )
                        cart_mutated = True
                        break
        elif (
            pu_res is not None
            and pu_res.status == "matched"
            and pu_res.matched_product is not None
            and (has_order_intent or cart_action in {"add", "replace"})
        ):
            mp = pu_res.matched_product
            prev_items = OrderDraftService._existing_items(prev_payload)
            retail_price = self._resolve_verified_unit_price(
                team_id, mp.product_id, as_of_date=as_of_date
            )
            if cart_action == "replace" and prev_items:
                updated_draft = self.order_draft_service.replace_item(
                    team_id,
                    user_id,
                    conversation_id,
                    product_id=mp.product_id,
                    product_name=mp.name,
                    quantity=requested_qty,
                    unit_price=retail_price,
                    sku=str(mp.sku or ""),
                )
                cart_mutated = True
            elif cart_action == "add" and prev_items:
                updated_draft = self.order_draft_service.add_item(
                    team_id,
                    user_id,
                    conversation_id,
                    product_id=mp.product_id,
                    product_name=mp.name,
                    quantity=requested_qty or 1,
                    unit_price=retail_price,
                    sku=str(mp.sku or ""),
                )
                cart_mutated = True
            elif not prev_items and not prev_payload.get("product_name"):
                patch["product_id"] = mp.product_id
                patch["product_name"] = mp.name
                if requested_qty and requested_qty > 0:
                    patch["quantity"] = requested_qty
                if retail_price > 0:
                    patch["unit_price"] = retail_price
            else:
                same_product = any(
                    OrderDraftService._items_match(it, mp.product_id, mp.name)
                    for it in prev_items
                ) or (
                    prev_payload.get("product_id") == mp.product_id
                    or prev_payload.get("product_name") == mp.name
                )
                if same_product and requested_qty and requested_qty > 0 and "?" not in clean_question:
                    updated_draft = self.order_draft_service.update_item_quantity(
                        team_id,
                        user_id,
                        conversation_id,
                        quantity=requested_qty,
                        product_id=mp.product_id,
                        product_name=mp.name,
                    )
                    cart_mutated = True
                elif (
                    not same_product
                    and requested_qty
                    and requested_qty > 0
                    and "?" not in clean_question
                    and any(k in ascii_lower for k in ("them", "ca 2", "nua", "va "))
                ):
                    updated_draft = self.order_draft_service.add_item(
                        team_id,
                        user_id,
                        conversation_id,
                        product_id=mp.product_id,
                        product_name=mp.name,
                        quantity=requested_qty,
                        unit_price=retail_price,
                        sku=str(mp.sku or ""),
                    )
                    cart_mutated = True

        if updated_draft is not None:
            prev_payload = dict(updated_draft.get("payload") or {})

        # 2. Extract formatted or unformatted phone number (skips shop hotlines)
        phone_m, norm_phone_cand = _extract_formatted_phone_match(clean_question)
        if phone_m is not None and norm_phone_cand:
            p_res = validate_phone_number(norm_phone_cand)
            if p_res.is_valid:
                patch["phone"] = p_res.normalized
                patch["phone_number"] = p_res.normalized
                validation_notes.append(f"SĐT HỢP LỆ: {p_res.normalized} ({p_res.carrier})")
            elif p_res.error:
                validation_notes.append(f"SĐT CHƯA HỢP LỆ: {p_res.error}")
        else:
            missing_zero_m = re.search(r"(?<!\d)([1-9]\d{8})(?!\d)", ascii_q)
            if missing_zero_m:
                cand_9 = missing_zero_m.group(1)
                if validate_phone_number("0" + cand_9).is_valid:
                    validation_notes.append(
                        f"SĐT CHƯA HỢP LỆ: '{cand_9}' mới có 9 chữ số (thiếu số 0 ở đầu, ví dụ 0{cand_9}). "
                        "Vui lòng nhắc khách kiểm tra và gửi lại SĐT đủ 10 chữ số bắt đầu bằng số 0."
                    )

        # 3. Extract payment method (guard against negated phrasing across all 3 methods)
        neg_bank = bool(
            re.search(
                r"\b(?:khong|ko|k|chua|dung)\s+(?:phai\s+|muon\s+|dung\s+)?(?:chuyen\s*khoan|ck)\b",
                ascii_lower,
            )
        )
        neg_cash = bool(
            re.search(
                r"\b(?:khong|ko|k|chua|dung)\s+(?:phai\s+|muon\s+|tra\s+)?tien\s*mat\b",
                ascii_lower,
            )
        )
        neg_cod = bool(
            re.search(
                r"\b(?:khong|ko|k|chua|dung)\s+(?:phai\s+|muon\s+|ship\s+)?cod\b",
                ascii_lower,
            )
        )

        if (
            ("chuyen khoan" in ascii_lower or re.search(r"\bck\b", ascii_lower))
            and not neg_bank
        ):
            patch["payment_method"] = "Chuyển khoản"
        elif "tien mat" in ascii_lower and not neg_cash:
            patch["payment_method"] = "Tiền mặt trực tiếp"
        elif (re.search(r"\bcod\b", ascii_lower) or "khi nhan hang" in ascii_lower) and not neg_cod:
            patch["payment_method"] = "COD"

        # 4. Extract customer name and optional pre-phone address when paired with phone/sdt
        _bad_name_labels = {
            "so dien thoai", "dien thoai", "sdt", "dt", "so", "sđt", "lien he",
            "goi", "dia chi", "dia chi giao hang", "nguoi nhan", "ho ten", "ten",
            "toi", "em", "anh", "chi", "minh", "gui", "ship", "giao", "cho",
        }
        pre_phone_addr: str | None = None
        pre_phone_addr_res: Any = None
        if phone_m:
            lead = re.split(
                r"\b(?:so\s+dien\s+thoai|số\s+điện\s+thoại|dien\s+thoai|điện\s+thoại|sdt|sđt|dt)\b",
                clean_question[: phone_m.start()],
                flags=re.IGNORECASE,
            )[0]
            lead_clean = re.sub(
                r"^(?:họ\s+và\s+tên|họ\s+tên|tên\s+(?:tôi|em|anh|chị|mình)\s+là|tên\s+là|người\s+nhận(?:\s+là)?|anh|chị|em|tên|mình|tôi)\s*[:,-]?\s*",
                "",
                lead.strip(" ,:-."),
                flags=re.IGNORECASE,
            ).strip(" ,:-.")
            lead_ascii = strip_vietnamese_accents(lead_clean).lower().strip()
            if lead_clean and lead_ascii not in _bad_name_labels:
                split_name, split_addr, split_addr_res = self._split_leading_name_and_address(
                    lead_clean,
                    need_name=True,
                )
                if split_addr_res is not None and split_addr_res.is_valid:
                    if split_name and strip_vietnamese_accents(split_name).lower().strip() not in _bad_name_labels:
                        patch["customer_name"] = split_name
                    pre_phone_addr = split_addr
                    pre_phone_addr_res = split_addr_res
                elif 2 <= len(lead_clean) <= 50 and not re.search(r"\d", lead_clean):
                    patch["customer_name"] = lead_clean
        else:
            name_m = re.match(
                r"^(?:họ\s+và\s+tên|họ\s+tên|tên\s+(?:tôi|em|anh|chị|mình)\s+là|tên\s+là|người\s+nhận(?:\s+là)?)\s*[:,-]?\s*(.+)$",
                clean_question.strip(),
                flags=re.IGNORECASE,
            )
            if name_m:
                cand_name = name_m.group(1).strip(" ,:-.")
                cand_name_ascii = strip_vietnamese_accents(cand_name).lower().strip()
                if (
                    2 <= len(cand_name) <= 50
                    and not re.search(r"\d", cand_name)
                    and cand_name_ascii not in _bad_name_labels
                ):
                    patch["customer_name"] = cand_name

        # 5. Extract road hint / address and validate deterministically
        existing_addr = str(prev_payload.get("address", "") or "").strip()
        existing_comp = dict(prev_payload.get("address_components") or {})
        addr_label_re = re.compile(
            r"^(?:địa\s+chỉ\s+giao\s+hàng(?:\s+là)?|dia\s+chi\s+giao\s+hang(?:\s+la)?|"
            r"địa\s+chỉ\s+nhận\s+hàng(?:\s+là)?|dia\s+chi\s+nhan\s+hang(?:\s+la)?|"
            r"địa\s+chỉ(?:\s+là)?|dia\s+chi(?:\s+la)?|"
            r"giao\s+(?:về|đến|tới|tại|hàng\s+tại|hàng\s+ở|hàng\s+về)|"
            r"nhận\s+(?:ở|tại))\s*[:,-]?\s*",
            flags=re.IGNORECASE,
        )

        if phone_m:
            tail = clean_question[phone_m.end() :].strip(" ,:-.")
            tail = re.sub(
                r"\b(?:chuyen\s*khoan|chuyển\s*khoản|tien\s*mat|tiền\s*mặt|cod)\b.*$",
                "",
                tail,
                flags=re.IGNORECASE,
            ).strip(" ,:-.")
            tail = addr_label_re.sub("", tail).strip(" ,:-.")
            if tail:
                addr_res = validate_address(tail)
                if addr_res.is_valid:
                    patch["address"] = tail
                    merged_c = OrderDraftService.merge_address_components(existing_comp, addr_res.address_components)
                    patch["address_components"] = merged_c
                    validation_notes.append(
                        f"ĐỊA CHỈ HỢP LỆ (KHÔNG HỎI LẠI SỐ NHÀ/QUẬN): {tail}"
                    )
                elif addr_res.error:
                    validation_notes.append(f"ĐỊA CHỈ CẦN BỔ SUNG: {addr_res.error}")
            elif pre_phone_addr and pre_phone_addr_res is not None and pre_phone_addr_res.is_valid:
                clean_pre_addr = addr_label_re.sub("", pre_phone_addr).strip(" ,:-.")
                patch["address"] = clean_pre_addr
                merged_c = OrderDraftService.merge_address_components(
                    existing_comp, pre_phone_addr_res.address_components
                )
                patch["address_components"] = merged_c
                validation_notes.append(
                    f"ĐỊA CHỈ HỢP LỆ (KHÔNG HỎI LẠI SỐ NHÀ/QUẬN): {clean_pre_addr}"
                )
        elif has_order_intent or active_draft is not None:
            # Handle bare rural addresses (no Thôn/Xã/commas), leading name + address, or road hints
            road_m = re.search(r"\b(?:duong\s+)?((?:dt|ql|tl)\s*\d+)\b", ascii_lower)
            has_admin_words = any(
                w in ascii_lower for w in ("thon ", "xom ", "ap ", "xa ", "phuong ", "huyen ", "tinh ")
            )
            cand_no_pay = re.sub(
                r"\b(?:chuyen\s*khoan|chuyển\s*khoản|tien\s*mat|tiền\s*mặt|cod|khi\s*nhan\s*hang|khi\s*nhận\s*hàng)\b.*$",
                "",
                clean_question,
                flags=re.IGNORECASE,
            ).strip(" ,:-.")
            cand_no_pay = addr_label_re.sub("", cand_no_pay).strip(" ,:-.")
            extracted_name, extracted_addr, extracted_addr_res = self._split_leading_name_and_address(
                cand_no_pay,
                need_name=not bool(prev_payload.get("customer_name")),
            )
            if extracted_addr is not None and extracted_addr_res is not None and extracted_addr_res.is_valid:
                if extracted_name:
                    patch["customer_name"] = extracted_name
                patch["address"] = extracted_addr
                merged_c = OrderDraftService.merge_address_components(
                    existing_comp, extracted_addr_res.address_components
                )
                patch["address_components"] = merged_c
                validation_notes.append(
                    f"ĐỊA CHỈ HỢP LỆ (KHÔNG HỎI LẠI SỐ NHÀ/QUẬN): {extracted_addr}"
                )
            elif has_admin_words and len(cand_no_pay) >= 8:
                addr_res = validate_address(cand_no_pay)
                if addr_res.is_valid:
                    patch["address"] = cand_no_pay
                    merged_c = OrderDraftService.merge_address_components(existing_comp, addr_res.address_components)
                    patch["address_components"] = merged_c
                    validation_notes.append(f"ĐỊA CHỈ HỢP LỆ (KHÔNG HỎI LẠI SỐ NHÀ/QUẬN): {cand_no_pay}")
                elif addr_res.error:
                    validation_notes.append(f"ĐỊA CHỈ CẦN BỔ SUNG: {addr_res.error}")
            elif road_m:
                road_code = road_m.group(1).upper().replace(" ", "")
                road_label = f"Đường {road_code}"
                existing_comp["road_hint"] = road_code
                patch["address_components"] = existing_comp
                if existing_addr:
                    combined_addr = (
                        existing_addr
                        if road_code.lower() in existing_addr.lower()
                        else f"{road_label}, {existing_addr}"
                    )
                    addr_res = validate_address(combined_addr)
                    if addr_res.is_valid:
                        patch["address"] = combined_addr
                        validation_notes.append(f"ĐỊA CHỈ HỢP LỆ (KHÔNG HỎI LẠI SỐ NHÀ/QUẬN): {combined_addr}")
                    else:
                        patch["address"] = combined_addr

        if patch:
            updated_draft = self.order_draft_service.merge_slots(
                team_id,
                user_id,
                conversation_id,
                patch,
            )
        if patch or cart_mutated:
            p_now = (updated_draft or {}).get("payload") or {}
            draft_items = OrderDraftService._existing_items(p_now)
            has_calc_items = any(
                int(it.get("quantity", 0) or 0) > 0 and int(it.get("unit_price", 0) or 0) > 0
                for it in draft_items
            )
            if has_calc_items:
                try:
                    promo_rules: list[PromotionRule] = []
                    seen_promo_keys: set[tuple[str, str]] = set()
                    for it in draft_items:
                        pid = str(it.get("product_id") or "").strip()
                        if not pid:
                            continue
                        detail = self.knowledge_catalog.get_product_detail(
                            team_id, pid, as_of_date=as_of_date
                        )
                        for pr in (detail or {}).get("active_promotions", []):
                            r = PromotionRule.from_catalog_row(
                                pr,
                                product_id=pid,
                                product_name=str(it.get("product_name", "")),
                            )
                            if r is not None:
                                pk = (r.promotion_id, pid)
                                if pk not in seen_promo_keys:
                                    seen_promo_keys.add(pk)
                                    promo_rules.append(r)
                    updated_draft = self.order_draft_service.recalculate_totals(
                        team_id,
                        user_id,
                        conversation_id,
                        promotions=promo_rules or None,
                        as_of_date=as_of_date,
                    )
                except Exception:
                    logger.debug("Draft totals recalculation skipped", exc_info=True)

        return updated_draft, validation_notes

    def _compose_modular_prompt(
        self,
        *,
        team_id: str,
        is_brand_new: bool,
        greeting_already_sent: bool,
        clean_question: str,
        history_messages: list[HumanMessage | AIMessage],
        intents: list[str] | tuple[str, ...] = (),
        interaction_mode: str = "inquiry",
        session_state: SessionState | None = None,
    ) -> str:
        """Compose version-controlled modular system prompt for default team (with DB fallback for custom teams)."""
        extra_modules: list[str] = [ESCALATION_SYSTEM_INSTRUCTION]

        pol = load_policy_rules()
        brand_name = pol.brand_display_name

        if is_brand_new and not greeting_already_sent:
            extra_modules.append(
                "# TRẠNG THÁI LƯỢT HỘI THOẠI HIỆN TẠI\n"
                "- Đây là câu trả lời ĐẦU TIÊN của bạn trong cuộc trò chuyện này. "
                f"Hãy tự giới thiệu ngắn gọn mình là trợ lý AI của {brand_name} trước khi trả lời khách hàng."
            )
        elif greeting_already_sent:
            extra_modules.append(
                "# ĐÃ GỬI LỜI CHÀO ĐẦU TIÊN\n"
                "Hệ thống vừa gửi lời chào và giới thiệu danh tính tới khách hàng ở tin nhắn ngay trước đó. "
                "Hãy đi thẳng vào trả lời nội dung tin nhắn của khách, không lặp lại lời chào hay tự giới thiệu lại."
            )
        elif not is_brand_new and not self._is_identity_question(clean_question):
            extra_modules.append(
                "# QUY TẮC TIẾP NỐI HỘI THOẠI\n"
                "Đã chào và giới thiệu danh tính với khách ở lượt trước. "
                "TUYỆT ĐỐI KHÔNG lặp lại câu chào (\"Dạ em chào anh/chị...\") hay tự giới thiệu danh tính "
                f"(\"Em là Trợ lý AI của {brand_name}...\") ở đầu câu trả lời; "
                "hãy đi thẳng vào trả lời câu hỏi hiện tại của khách."
            )

        if self._has_order_or_validation_intent(clean_question, history_messages):
            extra_modules.append(
                "# NGỮ CẢNH ĐƠN HÀNG ĐANG HOẠT ĐỘNG\n"
                "Ưu tiên kiểm tra đủ 6 thông tin đơn hàng và xác thực SĐT/địa chỉ qua `validate_order_info` trước khi tóm tắt."
            )

        if session_state is not None:
            extra_modules.append(session_state.format_prompt_block())

        if team_id == self.settings.default_team_id:
            # Keep version-controlled app/prompts/ as primary prompt while honoring
            # explicit custom prompt overrides updated via /v1/knowledge API.
            try:
                db_prompts = self.knowledge_service.get_active_prompts(team_id)
                for dp in db_prompts:
                    dp_s = (dp or "").strip()
                    if (
                        dp_s
                        and "QUY TẮC AN TOÀN" not in dp_s
                        and "ĐỐI CHIẾU NGUỒN" not in dp_s
                        and len(dp_s) <= 2500
                    ):
                        extra_modules.insert(0, dp_s)
            except Exception:
                pass
            prompt_text, _ = compose_versioned_prompt(
                intents=intents,
                query=clean_question,
                interaction_mode=interaction_mode,
                extra_sections=extra_modules,
            )
            return prompt_text

        base_prompt = self._build_system_prompt(team_id)
        return "\n\n".join([base_prompt, *extra_modules])

    def _build_transactional_order_tool(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        committed_flag: list[bool],
    ) -> BaseTool | None:
        """Build order tool backed by atomic SQLite orders + order_outbox (+ test-only sync dispatch)."""
        legacy_tool = build_order_tool(self.settings)
        has_webhook = bool(self.settings.order_webhook_url.strip()) and (
            (self.settings.order_sink_provider or "").strip().lower() in {"webhook", "both"}
        )
        if legacy_tool is None and not has_webhook:
            return None

        order_service = self.order_service
        outbox_worker = self.outbox_worker
        settings = self.settings
        draft_service = self.order_draft_service

        class _CreateOrderToolSchema(BaseModel):
            customer_name: str = Field(..., min_length=1)
            phone_number: str = Field(..., min_length=8)
            address: str = Field(..., min_length=3)
            product_name: str = Field(..., min_length=1)
            quantity: int = Field(..., ge=1)
            total_amount: str = Field(..., min_length=1)
            payment_method: str = ""

        def _create_order_tx(
            customer_name: str,
            phone_number: str,
            address: str,
            product_name: str,
            quantity: int,
            total_amount: str,
            payment_method: str = "",
        ) -> str:
            open_draft = draft_service.get_draft(team_id, user_id, conversation_id)
            draft_payload = (open_draft or {}).get("payload") or {}
            draft_order_id = str(draft_payload.get("draft_order_id", "")).strip() or None
            draft_items = draft_payload.get("items") if isinstance(draft_payload.get("items"), list) else None
            res = order_service.create_order_atomic(
                team_id=team_id,
                user_id=user_id,
                conversation_id=conversation_id,
                customer_name=customer_name,
                phone_number=phone_number,
                address=address,
                product_name=product_name,
                quantity=quantity,
                total_amount=total_amount,
                payment_method=payment_method,
                draft_order_id=draft_order_id,
                items=draft_items,
            )
            if not res.success:
                return f"LỖI: {res.error}"

            committed_flag[0] = True
            if not res.duplicate:
                notify_staff_new_order_via_messenger(
                    settings,
                    order_id=str(res.order_id or ""),
                    user_id=user_id,
                    conversation_id=conversation_id,
                    channel=detect_channel(conversation_id),
                    customer_name=customer_name,
                    phone_number=res.normalized_phone or phone_number,
                    address=address,
                    product_name=product_name,
                    quantity=quantity,
                    total_amount=total_amount,
                    payment_method=payment_method or "Chưa xác định",
                )
            if (
                settings.app_env.strip().lower() == "test"
                and settings.order_sync_dispatch_in_test
                and outbox_worker is not None
            ):
                outbox_worker.process_once(limit=5)

            return f"THÀNH CÔNG: Đã ghi nhận đơn hàng {res.order_id} ở trạng thái chờ nhân viên duyệt và đã gửi thông báo cho nhân viên xác nhận."

        desc = (
            legacy_tool.description
            if legacy_tool is not None
            else "Ghi đơn hàng mới vào hệ thống sau khi khách hàng đã xem tóm tắt và xác nhận đồng ý đặt đơn."
        )
        raw_tool = StructuredTool.from_function(
            func=_create_order_tx,
            name="create_order_in_sheet",
            description=desc,
            args_schema=(getattr(legacy_tool, "args_schema", None) if legacy_tool is not None else None) or _CreateOrderToolSchema,
        )
        return self._wrap_idempotent_order_tool(
            raw_tool,
            team_id=team_id,
            user_id=user_id,
            conversation_id=conversation_id,
            committed_flag=committed_flag,
        )

    def _wrap_idempotent_order_tool(
        self,
        order_tool: BaseTool,
        *,
        team_id: str,
        user_id: str = "",
        conversation_id: str,
        committed_flag: list[bool],
    ) -> BaseTool:
        """Guard order side-effect execution with SQLite tool_executions idempotency."""
        db = self.db
        draft_service = self.order_draft_service

        def _make_key(args: dict[str, Any]) -> str:
            if user_id:
                open_draft = draft_service.get_draft(team_id, user_id, conversation_id)
                draft_id = str(((open_draft or {}).get("payload") or {}).get("draft_order_id", "")).strip()
                if draft_id:
                    return f"order:{team_id}:{conversation_id}:{draft_id}"
            fingerprint = "|".join(
                [
                    str(args.get("phone_number", "")).strip(),
                    str(args.get("product_name", "")).strip().lower(),
                    str(args.get("quantity", "")).strip(),
                    str(args.get("address", "")).strip().lower(),
                ]
            )
            digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]
            return f"order:{team_id}:{conversation_id}:{digest}"

        def _execute_idempotent(
            customer_name: str,
            phone_number: str,
            address: str,
            product_name: str,
            quantity: int,
            total_amount: str,
            payment_method: str = "",
        ) -> str:
            args = {
                "customer_name": customer_name,
                "phone_number": phone_number,
                "address": address,
                "product_name": product_name,
                "quantity": quantity,
                "total_amount": total_amount,
                "payment_method": payment_method,
            }
            idem_key = _make_key(args)
            owner_token = uuid.uuid4().hex
            claimed, existing = db.claim_tool_execution(
                idem_key,
                team_id=team_id,
                conversation_id=conversation_id,
                tool_name=order_tool.name,
                lease_owner=owner_token,
            )
            if not claimed:
                if existing and existing.get("status") == "completed" and existing.get("result_json"):
                    committed_flag[0] = True
                    return str(existing["result_json"])
                return "THÔNG BÁO: Đơn hàng này đang được hệ thống xử lý, vui lòng chờ giây lát."

            try:
                result = str(order_tool.invoke(args))
            except Exception as exc:
                db.complete_tool_execution(
                    idem_key,
                    status="failed",
                    error_text=str(exc),
                    lease_owner=owner_token,
                )
                raise

            if result.startswith("THÀNH CÔNG"):
                committed_flag[0] = True
                completed_ok = db.complete_tool_execution(
                    idem_key,
                    status="completed",
                    result_json=result,
                    lease_owner=owner_token,
                )
                if not completed_ok:
                    latest = db.get_tool_execution(idem_key)
                    if latest and latest.get("status") == "completed" and latest.get("result_json"):
                        return str(latest["result_json"])
            else:
                db.complete_tool_execution(
                    idem_key,
                    status="failed",
                    error_text=result,
                    lease_owner=owner_token,
                )
            return result

        return StructuredTool.from_function(
            func=_execute_idempotent,
            name=order_tool.name,
            description=order_tool.description,
            args_schema=getattr(order_tool, "args_schema", None),
        )

    @staticmethod
    def _collect_sources(docs: list[Any], sources: list[ChatSource], seen_source_ids: set[str]) -> None:
        for doc in docs:
            meta = doc.metadata or {}
            doc_id = str(meta.get("id", "")).strip()
            title = str(meta.get("title", "")).strip()
            item_type = str(meta.get("item_type", "document")).strip() or "document"
            dedup_key = doc_id or f"{title}:{item_type}"
            if dedup_key and dedup_key not in seen_source_ids:
                seen_source_ids.add(dedup_key)
                sources.append(ChatSource(id=doc_id, title=title, item_type=item_type))

    @staticmethod
    def _format_docs(docs: list[Any], max_chars: int) -> str:
        """Join retrieved documents with separators while capping total character length."""
        if not docs or max_chars <= 0:
            return ""
        separator = "\n\n---\n\n"
        parts: list[str] = []
        used = 0
        for doc in docs:
            text = str(getattr(doc, "page_content", "") or "").strip()
            if not text:
                continue
            prefix_len = len(separator) if parts else 0
            remaining = max_chars - used - prefix_len
            if remaining <= 0:
                break
            if len(text) > remaining:
                if not parts:
                    parts.append(text[:remaining])
                break
            parts.append(text)
            used += prefix_len + len(text)
        return separator.join(parts)

    @classmethod
    def _classify_small_talk(cls, clean_question: str) -> str | None:
        """Classify pure greeting or thanks/farewell messages without product intent."""
        if not clean_question or any(ch.isdigit() for ch in clean_question):
            return None
        ascii_lower = strip_vietnamese_accents(clean_question).lower()
        tokens = re.findall(r"[^\W_]+", ascii_lower, flags=re.UNICODE)
        if not tokens:
            return None
        if len(tokens) <= 8 and all(tok in cls._SMALL_TALK_ALLOWED_TOKENS for tok in tokens):
            if any(tok in cls._GREETING_CORE_TOKENS for tok in tokens):
                return "greeting"
            if any(tok in cls._THANKS_FAREWELL_CORE_TOKENS for tok in tokens):
                return "thanks_farewell"
            if "oi" in tokens and len(tokens) <= 5:
                return "greeting"
        # Safe natural/playful greeting & closing check (strictly domain-clean, non-identity)
        if cls._is_identity_question(clean_question):
            return None
        return ResponseDecisionEngine.classify_natural_small_talk(clean_question)

    @staticmethod
    def _is_phone_only_message(clean_question: str) -> bool:
        """Return True when the user message is only a phone number / numeric slot."""
        return bool(re.fullmatch(r"[\d\s.\-+]{8,15}", clean_question))

    @classmethod
    def _is_identity_question(cls, question: str) -> bool:
        """Return True when the user explicitly asks who the assistant is."""
        return _is_identity_question(question)

    @staticmethod
    def _is_truncated_reply(answer: str, finish_reason: str | None = None) -> bool:
        """Detect replies cut off mid-sentence or mid-token (e.g. reasoning_tokens exhausting max_tokens)."""
        if (finish_reason or "").strip().lower() == "length":
            return True
        txt = (answer or "").strip()
        if not txt:
            return False
        # Unclosed bold markdown marker
        if txt.count("**") % 2 == 1:
            return True
        # Valid sentence endings for Vietnamese answers
        endings = (".", "!", "?", "”", "\"", ")", "]", "ạ", "nhé", "nha", "đ", "đồng", "h", "%", "…")
        if txt.endswith(endings):
            return False
        # Suspicious trailing incomplete ASCII word fragment (e.g. "0,6 g is") or dangling connector
        raw_last_tok = txt.split()[-1].strip(",;:-–—") if txt.split() else ""
        if raw_last_tok.isupper():
            return False
        last_tok = raw_last_tok.lower()
        if last_tok in {"is", "va", "và", "cua", "của", "cho", "tai", "tại", "khi", "nhu", "như", "la", "là", "tu", "từ", "den", "đến", "gom", "gồm", "co", "có"}:
            return True
        if re.search(r"\b\d+[.,]?\d*\s*(?:g|ml|mg)\s+[a-z]{1,3}$", txt.lower()):
            return True
        if len(txt) < 120 and txt[-1].isalnum() and not txt.endswith(("ạ", "nhé", "nha", "đ")):
            # Only flag a standalone 1–2 lowercase ASCII fragment (avoid matching identifiers/uppercase tags)
            if re.fullmatch(r"[a-z]{1,2}", last_tok) and last_tok not in {"a", "e", "em", "ai", "ok", "di", "ra", "an"}:
                return True
        return False

    @classmethod
    def _is_pure_greeting_or_intro_block(cls, text: str) -> bool:
        """Return True when text contains only greeting/self-introduction phrases."""
        ascii_lower = strip_vietnamese_accents(text).lower()
        if any(ch.isdigit() for ch in ascii_lower):
            return False
        tokens = re.findall(r"[^\W_]+", ascii_lower, flags=re.UNICODE)
        if not tokens or len(tokens) > 45:
            return False
        return all(tok in cls._GREETING_INTRO_ONLY_TOKENS for tok in tokens)

    @classmethod
    def _strip_redundant_greeting_prefix(cls, text: str) -> str:
        """Remove leading greeting/intro paragraphs when real content follows."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        while len(paragraphs) >= 2 and cls._is_pure_greeting_or_intro_block(paragraphs[0]):
            paragraphs.pop(0)
        return "\n\n".join(paragraphs) if paragraphs else text.strip()

    @classmethod
    def _is_order_confirmation_message(cls, clean_question: str) -> bool:
        """Return True when the customer confirms an order (supports natural Vietnamese confirmations >5 words)."""
        if not clean_question or "?" in clean_question:
            return False
        ascii_lower = strip_vietnamese_accents(clean_question).lower()
        tokens = re.findall(r"[^\W_]+", ascii_lower, flags=re.UNICODE)
        if not tokens or len(tokens) > 16:
            return False
        hesitation_or_question_tokens = {
            "chua", "khong", "ko", "khoan", "nhung", "gi", "sao",
            "bao", "nhieu", "freeship", "ship", "huy", "gia", "may",
        }
        if any(t in hesitation_or_question_tokens for t in tokens):
            return False
        normalized = " ".join(tokens)

        reject_markers = (
            "bao nhieu", "la sao", "khi nao", "co duoc khong", "khuyen mai", "giam gia",
            "chua", "khoan", "doi chut", "huy", "khong dat", "khong chot", "khong mua",
            "sua lai", "doi sang", "doi thanh", "doi dia chi", "doi sdt", "thay bang",
            "lay them", "mua them", "bo san pham", "bo mon",
        )
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(m)}(?![a-z0-9])", normalized)
            for m in reject_markers
        ):
            return False

        if len(tokens) <= 5:
            if normalized in cls._ORDER_CONFIRM_PHRASES:
                return True
            if normalized.startswith(cls._ORDER_CONFIRM_PREFIXES):
                return True

        natural_confirm_phrases = (
            "xac nhan",
            "dong y",
            "chot don",
            "chot nhe",
            "chot di",
            "chot luon",
            "chot giup",
            "chot cho",
            "dat don",
            "dat luon",
            "dat di",
            "dat giup",
            "dat cho",
            "len don",
            "ok chot",
            "ok dat",
            "duoc roi",
            "dung roi",
            "chuan roi",
        )
        return any(
            re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", normalized)
            for p in natural_confirm_phrases
        )

    @classmethod
    def _is_order_summary_message(cls, text: str) -> bool:
        """Return True when an assistant message looks like an order summary awaiting confirmation."""
        ascii_lower = strip_vietnamese_accents(text).lower()
        if "xac nhan dat don" in ascii_lower or "tom tat don hang" in ascii_lower:
            return True
        return (
            "so dien thoai" in ascii_lower
            and "dia chi" in ascii_lower
            and "tong tien" in ascii_lower
        )

    @classmethod
    def _is_order_confirmation_turn(
        cls,
        clean_question: str,
        history_messages: list[HumanMessage | AIMessage],
    ) -> bool:
        """Return True when user confirms immediately after an assistant order summary."""
        if not cls._is_order_confirmation_message(clean_question):
            return False
        for msg in reversed(history_messages):
            if isinstance(msg, AIMessage):
                return cls._is_order_summary_message(_extract_text(msg.content))
        return False

    @staticmethod
    def _is_missing_order_tool_reply(text: str) -> bool:
        """Detect stale pre-setup replies claiming the system lacked an order tool."""
        ascii_lower = strip_vietnamese_accents(text).lower()
        return "chua co cong cu ghi don" in ascii_lower

    @classmethod
    def _build_retrieval_query(
        cls,
        clean_question: str,
        history_messages: list[HumanMessage | AIMessage],
    ) -> str:
        """Enrich short or referential follow-up questions with recent conversation context."""
        if not history_messages or not clean_question:
            return clean_question
        if cls._classify_small_talk(clean_question) is not None:
            return clean_question
        if cls._is_phone_only_message(clean_question):
            return clean_question

        lower_q = clean_question.lower()
        ascii_q = strip_vietnamese_accents(lower_q)
        explicit_ref_markers = (
            "loại đó", "loại này", "sản phẩm này", "sản phẩm đó",
            "hũ đó", "hộp đó", "cái đó", "cái này", "nó",
        )
        has_explicit_ref = any(
            re.search(rf"(?<!\w){re.escape(m)}(?!\w)", lower_q)
            for m in explicit_ref_markers
        )
        has_self_contained_product = bool(
            re.search(
                r"\b(?:kn-[a-z0-9]+|dt-[a-z0-9]+|tm4v|hcytt|cyh4|cyh2|cyrn|cynv|"
                r"rong nho|thach|che yen|hop qua|qua tet|sua yen|yen tuoi|yen tho|"
                r"dtnest|khanest|okinawa|baby joy)\b",
                ascii_q,
            )
        )
        if has_self_contained_product and not has_explicit_ref:
            return clean_question

        tokens = re.findall(r"[^\W_]+", lower_q, flags=re.UNICODE)
        has_marker = any(
            re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", lower_q)
            for marker in cls._FOLLOWUP_MARKERS
        )
        is_elliptical_question = len(tokens) <= 4 and (
            "?" in clean_question
            or any(tok in cls._ELLIPTICAL_INTERROGATIVES for tok in tokens)
        )
        if not (has_marker or is_elliptical_question):
            return clean_question

        last_human = ""
        last_ai = ""
        for msg in reversed(history_messages):
            if not last_ai and isinstance(msg, AIMessage):
                last_ai = _extract_text(msg.content)
            elif not last_human and isinstance(msg, HumanMessage):
                candidate_human = str(msg.content).strip()
                if cls._classify_small_talk(candidate_human) is None:
                    last_human = candidate_human
            if last_human and last_ai:
                break

        snippet_parts: list[str] = []
        if last_human:
            snippet_parts.append(last_human[:90].strip())
        if last_ai and len(" ".join(snippet_parts)) < 90:
            remaining = 155 - len(" ".join(snippet_parts))
            if remaining > 20:
                snippet_parts.append(last_ai[:remaining].strip())

        prior_snippet = " / ".join(part for part in snippet_parts if part)[:160].strip()
        if not prior_snippet:
            return clean_question
        return f"{clean_question} | Ngữ cảnh trước: {prior_snippet}"

    @staticmethod
    def _prompt_with_knowledge(
        composed_prompt: str,
        docs: list[Any],
        max_chars: int,
    ) -> str:
        """Add retrieved facts and grounding rules to the system prompt."""
        context_text = ChatService._format_docs(docs, max_chars)
        if not context_text:
            return (
                f"{composed_prompt}\n\n"
                "# THÔNG TIN LIÊN QUAN ĐƯỢC TÌM THẤY TRONG KHO KIẾN THỨC\n"
                "Không tìm thấy thông tin phù hợp trong kho kiến thức.\n\n"
                "# CÁCH DÙNG THÔNG TIN TRA CỨU\n"
                "- Nếu cần tra cứu thêm, hãy gọi trực tiếp công cụ `search_team_knowledge`, "
                "TUYỆT ĐỐI KHÔNG nhắn câu chờ như 'Em xin phép tra cứu...' rồi dừng lại.\n"
                "- Không tự bịa sản phẩm hay giá bán; nếu không có thông tin hãy báo chưa có thông tin "
                "và đề nghị kết nối nhân viên."
            )

        corrections = sorted(
            {
                (str(original), str(corrected))
                for doc in docs
                for original, corrected in (doc.metadata or {}).get("query_corrections", [])
            }
        )
        correction_guidance = ""
        if corrections:
            correction_text = ", ".join(
                f"{original} → {corrected}" for original, corrected in corrections
            )
            correction_guidance = (
                "\n\n# TỪ KHÓA CÓ THỂ BỊ GÕ SAI\n"
                f"Kho kiến thức có thuật ngữ gần với cách khách nhập: {correction_text}.\n"
                "Không khẳng định khách chắc chắn đã gõ sai. Hãy hỏi xác nhận ngắn gọn theo cách lịch sự, "
                "đồng thời cho biết đã tìm thấy sản phẩm/thông tin phù hợp với cách viết gần nhất. "
                "Không trả lời rằng danh mục không có thông tin khi kết quả tra cứu bên trên có sản phẩm phù hợp."
            )

        return (
            f"{composed_prompt}\n\n"
            "# THÔNG TIN LIÊN QUAN ĐƯỢC TÌM THẤY TRONG KHO KIẾN THỨC\n"
            f"{context_text}\n\n"
            "# CÁCH DÙNG THÔNG TIN TRA CỨU\n"
            "- Ngữ cảnh trên đã được truy xuất sẵn cho lượt hỏi hiện tại; hãy dùng nó làm căn cứ chính để trả lời.\n"
            "- TUYỆT ĐỐI KHÔNG trả lời các câu chờ như 'Em xin phép tra cứu...' rồi dừng lại; "
            "hãy trả lời trực tiếp và đầy đủ ngay trong lượt này.\n"
            "- Chỉ gọi `search_team_knowledge` nếu thông tin trên còn thiếu chi tiết cần thiết hoặc khách hỏi sang sản phẩm/chính sách khác.\n"
            "- Nếu nội dung có thông tin phù hợp, hãy trả lời trực tiếp và nêu đúng tên sản phẩm, "
            "độ tuổi hoặc chính sách được ghi trong đó. Không nói rằng hệ thống không có thông tin.\n"
            "- Câu trả lời cũ của trợ lý trong lịch sử không phải nguồn dữ liệu và không được "
            "dùng để phủ định thông tin tra cứu mới.\n"
            "- Chỉ nói chưa có thông tin khi phần tra cứu thực sự không chứa câu trả lời."
            f"{correction_guidance}"
        )

    def _invoke_direct_rag(
        self,
        model: Any,
        team_id: str,
        composed_prompt: str,
        history_messages: list[HumanMessage | AIMessage],
        clean_question: str,
        sources: list[ChatSource],
        seen_source_ids: set[str],
        *,
        retrieved_docs: list[Any] | None = None,
        retrieval_query: str | None = None,
        top_k: int | None = None,
        max_chars: int | None = None,
        max_tokens_override: int | None = None,
        prompt_already_grounded: bool = False,
        diagnostics_out: dict[str, Any] | None = None,
    ) -> str:
        """Search team knowledge directly, inject context into prompt, and invoke model once."""
        resolved_k = top_k if top_k is not None else self.settings.rag_top_k
        resolved_max_chars = (
            max_chars if max_chars is not None else self.settings.rag_max_context_chars
        )

        if prompt_already_grounded:
            direct_prompt = composed_prompt
        else:
            docs = retrieved_docs
            if docs is None:
                docs = self.rag_service.search(
                    team_id,
                    retrieval_query or clean_question,
                    k=resolved_k,
                    typo_query=clean_question,
                )
            if docs:
                self._collect_sources(docs, sources, seen_source_ids)

            direct_prompt = self._prompt_with_knowledge(
                composed_prompt,
                docs,
                resolved_max_chars,
            )

        invokable = model
        if max_tokens_override is not None and hasattr(model, "bind"):
            model_name_hint = str(
                getattr(model, "model_name", "") or getattr(model, "model", "")
            ).lower()
            effective_override = (
                max(int(max_tokens_override), 1400)
                if "gpt-oss" in model_name_hint
                else int(max_tokens_override)
            )
            try:
                invokable = model.bind(max_tokens=effective_override)
            except Exception:
                invokable = model

        ai_message = invokable.invoke(
            [
                SystemMessage(content=direct_prompt),
                *history_messages,
                HumanMessage(content=clean_question),
            ]
        )
        diag = _extract_llm_diagnostics(ai_message)
        if diagnostics_out is not None:
            diagnostics_out.clear()
            diagnostics_out.update(diag)
            diagnostics_out["system_prompt_tokens"] = _estimate_tokens(direct_prompt)
        raw_content = getattr(ai_message, "content", ai_message)
        text = _extract_text(raw_content)
        if not text:
            logger.warning(
                "LLM returned empty content in direct RAG: team=%s finish_reason=%s reasoning_tokens=%s completion_tokens=%s",
                team_id,
                diag.get("finish_reason"),
                diag.get("reasoning_tokens"),
                diag.get("completion_tokens"),
            )
        return text

    def _build_consultation_context_block(
        self,
        team_id: str,
        pu_res: ProductUnderstandingResult,
    ) -> str:
        """Format Stage 2/3 product & context grounding for the LLM prompt."""
        if pu_res.status == "matched" and pu_res.matched_product is not None:
            mp = pu_res.matched_product
            detail = self.knowledge_catalog.get_product_detail(team_id, mp.product_id)
            lines = [
                "# NGỮ CẢNH SẢN PHẨM ĐÃ XÁC ĐỊNH",
                f"- Sản phẩm: {mp.name} (SKU: {mp.sku or 'Chưa có'}, Loại: {mp.product_kind}, Quy cách: {mp.spec_unit or 'Chưa rõ'})",
                f"- Nguồn: {mp.source_ref} | Trạng thái xác minh: {pu_res.verification_status}",
            ]
            if detail and detail.get("prices"):
                price_str = ", ".join(
                    f"{p['price_type']} ({p['spec_unit']}): {p['amount_vnd']:,}đ"
                    for p in detail["prices"]
                )
                lines.append(f"- Giá niêm yết đã xác minh: {price_str}")
            else:
                lines.append("- Giá bán: Chưa có dữ liệu giá xác minh (KHÔNG tự suy đoán hoặc báo giá).")
            if detail and detail.get("active_promotions"):
                promo_str = "; ".join(
                    f"{pr['title']}: {pr['conditions']} (hiệu lực {pr['valid_from']} -> {pr['valid_to']})"
                    for pr in detail["active_promotions"]
                )
                lines.append(f"- Khuyến mãi còn hiệu lực: {promo_str}")
            if pu_res.pending_conflicts:
                lines.append(
                    "- LƯU Ý XÁC MINH: Sản phẩm này có thông tin đang chờ xác minh "
                    f"({'; '.join(c['conflict_reason'] for c in pu_res.pending_conflicts)}); "
                    "KHÔNG khẳng định phần thông tin đang mâu thuẫn như dữ liệu đã chốt."
                )
            if "finished_product_distinct_from_raw" in pu_res.notes:
                lines.append("- LƯU Ý PHÂN BIỆT: Đây là thành phẩm chế biến sẵn dạng thố, KHÔNG đồng nhất với nguyên liệu yến tươi thô.")
            return "\n".join(lines)

        if pu_res.status in {"ambiguous", "missing_context"}:
            cands = ", ".join(f"{c.name} ({c.spec_unit})" for c in pu_res.candidates[:4])
            return (
                "# NGỮ CẢNH SẢN PHẨM CẦN LÀM RÕ\n"
                f"- Trạng thái: {pu_res.status}\n"
                + (f"- Ứng viên liên quan: {cands}\n" if cands else "")
                + f"- Hướng xử lý bắt buộc: Hỏi lại khách để làm rõ ({pu_res.clarification_question or 'Vui lòng hỏi rõ tên sản phẩm hoặc quy cách'})."
            )

        return (
            "# NGỮ CẢNH SẢN PHẨM CHƯA CÓ TRONG DANH MỤC XÁC MINH\n"
            "- Không tìm thấy sản phẩm/quy cách khớp trong dữ liệu đã xác minh.\n"
            "- TUYỆT ĐỐI KHÔNG tự kết luận công ty không kinh doanh hay tự bịa giá/thành phần; "
            "hãy trả lời theo dữ liệu hiện có hoặc báo chưa có thông tin xác nhận và đề nghị nhân viên kiểm tra."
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
        as_of_date: str | None = None,
    ) -> ChatResponse:
        """Process a single user chat turn for a team and persist history."""
        clean_user_id = user_id.strip() or "anonymous"
        clean_conv_id = conversation_id.strip() or str(uuid.uuid4())
        clean_question = question.strip()
        pol = load_policy_rules()
        brand_name = pol.brand_display_name
        cskh_hotline = pol.inspection_privacy_hotline
        sales_hotline = pol.sales_hotline
        session_id = SessionStateManager.make_session_id(clean_user_id, clean_conv_id)
        turn_start = time.perf_counter()
        request_id = uuid.uuid4().hex[:16]
        metric_recorded = False

        def _update_session_state(**kwargs: Any) -> None:
            try:
                _call_with_supported_kwargs(
                    self.session_state_manager.update_state,
                    team_id,
                    session_id,
                    **kwargs,
                )
            except Exception:
                logger.debug("SessionState update skipped", exc_info=True)

        def _create_fallback_handoff(
            *,
            reason: str,
            esc_reason: EscalationReason,
            related_products: list[dict[str, Any]] | None = None,
            confirmed_info: list[str] | None = None,
            open_questions: list[str] | None = None,
            recent_rows_ctx: list[dict[str, Any]] | None = None,
            draft_payload: dict[str, Any] | None = None,
        ) -> tuple[str | None, str | None]:
            ho_id: str | None = None
            ho_status: str | None = None
            ho_is_dup = False
            try:
                ho = self.handoff_service.create_handoff(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    customer_need=clean_question,
                    reason=reason,
                    related_products=related_products or [],
                    confirmed_info=confirmed_info or [],
                    open_questions=open_questions or [],
                    idempotency_key=event_id,
                    event_ids=event_ids,
                    reuse_open_pending=True,
                    max_per_hour=self.settings.handoff_max_per_hour,
                    duplicate_cooldown_seconds=self.settings.handoff_duplicate_reply_cooldown_seconds,
                )
                ho_id = str(ho["id"])
                ho_status = str(ho.get("status") or "pending_agent")
                ho_is_dup = bool(ho.get("duplicate"))
            except Exception:
                logger.exception(
                    "Failed persisting fallback handoff_requests for team=%s user=%s conv=%s",
                    team_id,
                    clean_user_id,
                    clean_conv_id,
                )
            if not ho_is_dup:
                try:
                    self.escalation_service.record_escalation(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        reason=esc_reason,
                        customer_message=clean_question,
                        recent_rows=recent_rows_ctx or [],
                        handoff_id=ho_id,
                        related_products=related_products or [],
                        draft_payload=draft_payload,
                    )
                except Exception:
                    logger.debug("Escalation record failed during fallback handoff", exc_info=True)
            return ho_id, (ho_status if ho_id else None)

        def _record_metric(
            *,
            provider: str = self.settings.llm_provider,
            model_name: str = self.settings.llm_model.strip() or self.settings.groq_model,
            fallback_used: bool = False,
            error_type: str | None = None,
            cache_hit: str = "none",
            order_status: str | None = None,
            calls_per_turn: int = 1,
            prompt_tokens: int | None = None,
            completion_tokens: int | None = None,
            total_tokens: int | None = None,
            system_prompt_tokens: int | None = None,
            reasoning_tokens: int | None = None,
            finish_reason: str | None = None,
        ) -> None:
            nonlocal metric_recorded
            if metric_recorded or self.metrics_service is None:
                return
            metric_recorded = True
            try:
                self.metrics_service.record_turn(
                    request_id=request_id,
                    team_id=team_id,
                    conversation_id=clean_conv_id,
                    provider=provider,
                    model=model_name,
                    latency_ms=(time.perf_counter() - turn_start) * 1000.0,
                    fallback_used=fallback_used,
                    error_type=error_type,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    cache_hit=cache_hit,
                    order_status=order_status,
                    calls_per_turn=calls_per_turn,
                    system_prompt_tokens=system_prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    finish_reason=finish_reason,
                )
            except Exception:
                pass

        lock = self._get_lock(team_id, clean_user_id, clean_conv_id)
        with lock:
            active_ho: dict[str, Any] | None = None
            try:
                active_ho = self.handoff_service.get_active_handoff(
                    team_id,
                    clean_user_id,
                    clean_conv_id,
                )
            except Exception:
                logger.debug("Could not inspect active handoff state", exc_info=True)

            if active_ho is not None and active_ho.get("status") == "accepted":
                saved_user = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                try:
                    with self.db._lock:
                        conn = self.db._connect()
                        try:
                            HandoffService._insert_event(
                                conn,
                                team_id=team_id,
                                handoff_id=str(active_ho["id"]),
                                event_type="customer_message_while_accepted",
                                actor_role="user",
                                actor_id=clean_user_id,
                                detail=clean_question[:200],
                            )
                            conn.commit()
                        finally:
                            self.db._close_conn(conn)
                except Exception:
                    logger.debug("Could not record handoff customer message event", exc_info=True)
                _record_metric(provider="none", model_name="handoff_paused")
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer="",
                    sources=[],
                    escalated=True,
                    handoff_id=str(active_ho["id"]),
                    handoff_status="accepted",
                    handoff_taken_over=True,
                    created_at=saved_user["created_at"],
                )

            is_brand_new = not self.db.has_any_messages(
                team_id,
                clean_user_id,
                clean_conv_id,
            )
            model = self._resolve_model()
            if model is None:
                missing_msg = (
                    "Hệ thống chưa cấu hình đầy đủ LLM_BASE_URL và LLM_MODEL cho OpenAI-compatible backend. "
                    "Vui lòng bổ sung vào cấu hình môi trường."
                    if self.settings.llm_provider == "openai_compatible"
                    else "Hệ thống chưa được cấu hình GROQ_API_KEY nên chưa thể tạo phản hồi AI. "
                    "Vui lòng bổ sung GROQ_API_KEY vào cấu hình môi trường."
                )
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=missing_msg,
                    sources=[],
                    created_at=utc_now_iso(),
                )

            sources: list[ChatSource] = []
            seen_source_ids: set[str] = set()
            order_committed = [False]

            order_tool = self._build_transactional_order_tool(
                team_id=team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                committed_flag=order_committed,
            )

            router = self._get_router(model)

            recent_rows = self.db.get_recent_messages(
                team_id,
                clean_user_id,
                clean_conv_id,
                limit=self.settings.chat_history_limit,
                max_age_hours=self.settings.chat_history_ttl_hours,
            )

            if active_ho is not None and active_ho.get("status") == "pending_agent":
                pending_ho_id = str(active_ho["id"])
                pending_reply: str | None = None
                pending_status_out: str = "pending_agent"
                if detect_handoff_cancel_request(clean_question):
                    self.handoff_service.close_handoff(
                        team_id,
                        pending_ho_id,
                        closed_by=clean_user_id,
                        reason="Khách hủy yêu cầu chờ nhân viên",
                        actor_role="user",
                    )
                    pending_status_out = "closed"
                    pending_reply = (
                        "Dạ em đã hủy yêu cầu chờ nhân viên hỗ trợ theo ý anh/chị rồi ạ. "
                        "Các thông tin đơn nháp (nếu có) vẫn được giữ nguyên. Anh/chị cần em tư vấn gì tiếp theo ạ?"
                    )
                elif detect_handoff_keep_waiting(clean_question):
                    pending_reply = (
                        "Dạ em vẫn giữ nguyên yêu cầu chờ nhân viên hỗ trợ cho anh/chị ạ. "
                        "Hiện chưa có nhân viên tiếp nhận, trong lúc chờ em vẫn có thể tư vấn sản phẩm, giá và chính sách giúp anh/chị nhé."
                    )
                elif detect_ambiguous_handoff_cancel(clean_question):
                    pending_reply = (
                        "Dạ anh/chị cho em xác nhận lại: anh/chị muốn hủy yêu cầu chờ nhân viên hỗ trợ "
                        "hay muốn hủy đơn hàng nháp ạ?"
                    )
                if pending_reply is not None:
                    self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="user",
                        content=clean_question,
                    )
                    saved_pending = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="assistant",
                        content=pending_reply,
                    )
                    _record_metric(provider="none", model_name="handoff_pending_control")
                    return ChatResponse(
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        team_id=team_id,
                        answer=pending_reply,
                        sources=[],
                        escalated=(pending_status_out == "pending_agent"),
                        handoff_id=pending_ho_id,
                        handoff_status=pending_status_out,
                        created_at=saved_pending["created_at"],
                    )

            if _is_prompt_injection_attempt(clean_question):
                self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                saved_refusal = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="assistant",
                    content=_PROMPT_INJECTION_REFUSAL_REPLY,
                )
                _record_metric(
                    provider="none",
                    model_name="prompt_injection_guard",
                    calls_per_turn=0,
                )
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=_PROMPT_INJECTION_REFUSAL_REPLY,
                    sources=[],
                    escalated=False,
                    created_at=saved_refusal["created_at"],
                )

            if detect_direct_human_request(clean_question):
                escalation_reason = REASON_HUMAN_REQUEST
                ho_error: str | None = None
                handoff_id: str | None = None
                ho_is_dup = False
                answer = DIRECT_HUMAN_HANDOFF_REPLY
                try:
                    ho = self.handoff_service.create_handoff(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        customer_need=clean_question,
                        reason="Khách hàng yêu cầu gặp nhân viên hỗ trợ",
                        related_products=[],
                        confirmed_info=[],
                        open_questions=[],
                        idempotency_key=event_id,
                        event_ids=event_ids,
                        reuse_open_pending=True,
                        max_per_hour=self.settings.handoff_max_per_hour,
                        duplicate_cooldown_seconds=self.settings.handoff_duplicate_reply_cooldown_seconds,
                    )
                    handoff_id = str(ho["id"])
                    ho_is_dup = bool(ho.get("duplicate"))
                    ho_rate_limited = bool(ho.get("rate_limited"))
                    ho_spam_throttled = bool(ho.get("spam_throttled"))
                    if ho_rate_limited:
                        answer = (
                            "Dạ anh/chị đã gửi nhiều yêu cầu hỗ trợ trong thời gian ngắn. "
                            "Yêu cầu của anh/chị đã được ghi nhận, vui lòng chờ nhân viên liên hệ "
                            f"hoặc gọi Hotline CSKH {cskh_hotline} / PKD {sales_hotline} nếu cần hỗ trợ gấp ạ."
                        )
                    elif ho_is_dup and ho_spam_throttled and clean_conv_id.startswith("fb:"):
                        answer = ""
                    elif ho_is_dup:
                        answer = (
                            "Dạ yêu cầu hỗ trợ của anh/chị vẫn đang được chuyển cho nhân viên tiếp nhận ạ. "
                            f"Nếu cần hỗ trợ gấp, anh/chị có thể gọi trực tiếp Hotline CSKH {cskh_hotline} hoặc PKD {sales_hotline}; "
                            "trong lúc chờ em vẫn có thể tư vấn sản phẩm, giá và chính sách giúp anh/chị nhé!"
                        )
                    else:
                        answer = DIRECT_HUMAN_HANDOFF_REPLY
                except Exception:
                    ho_error = "handoff_db_error"
                    logger.exception(
                        "Failed persisting handoff_requests for direct human request team=%s user=%s conv=%s",
                        team_id,
                        clean_user_id,
                        clean_conv_id,
                    )
                    answer = (
                        "Dạ hiện hệ thống chuyển tiếp nhân viên đang gặp trục trặc tạm thời nên em chưa tạo được phiếu hỗ trợ. "
                        f"Anh/chị vui lòng thử lại sau giây lát hoặc liên hệ trực tiếp hotline {cskh_hotline} / {sales_hotline} của {brand_name} ạ."
                    )
                if not ho_is_dup:
                    _direct_draft = self.order_draft_service.get_draft(team_id, clean_user_id, clean_conv_id)
                    self.escalation_service.record_escalation(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        reason=escalation_reason,
                        customer_message=clean_question,
                        recent_rows=recent_rows,
                        handoff_id=handoff_id,
                        draft_payload=(_direct_draft or {}).get("payload"),
                    )
                saved_user_ho = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                if answer:
                    saved_assistant = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="assistant",
                        content=answer,
                    )
                    resp_created_at = saved_assistant["created_at"]
                else:
                    resp_created_at = saved_user_ho["created_at"]
                _update_session_state()
                _record_metric(error_type=ho_error)
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=answer,
                    sources=[],
                    escalated=True,
                    escalation_reason=escalation_reason,
                    handoff_id=handoff_id,
                    handoff_status="pending_agent" if handoff_id else None,
                    created_at=resp_created_at,
                )

            multi_addr_mode = self._detect_multi_address_order_mode(clean_question)
            if multi_addr_mode == "handoff":
                escalation_reason = REASON_HUMAN_REQUEST
                ho_error = None
                handoff_id = None
                ho_is_dup = False
                answer = (
                    "Dạ với đơn quà biếu hoặc đơn giao theo danh sách nhiều địa chỉ, "
                    "để tránh nhầm người nhận và hỗ trợ tối ưu phí vận chuyển, em đã ghi nhận yêu cầu "
                    f"và chuyển cho nhân viên {brand_name} trực tiếp hỗ trợ lên đơn cho anh/chị ạ. "
                    "Anh/chị có thể gửi sẵn danh sách (tên, SĐT, địa chỉ, sản phẩm từng nơi) tại đây "
                    f"hoặc liên hệ nhanh PKD {sales_hotline} nhé ạ!"
                )
                try:
                    ho = self.handoff_service.create_handoff(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        customer_need=clean_question,
                        reason="Khách hàng cần lên đơn giao danh sách nhiều địa chỉ",
                        related_products=[],
                        confirmed_info=[],
                        open_questions=[],
                        idempotency_key=event_id,
                        event_ids=event_ids,
                        reuse_open_pending=True,
                        max_per_hour=self.settings.handoff_max_per_hour,
                        duplicate_cooldown_seconds=self.settings.handoff_duplicate_reply_cooldown_seconds,
                    )
                    handoff_id = str(ho["id"])
                    ho_is_dup = bool(ho.get("duplicate"))
                    ho_rate_limited = bool(ho.get("rate_limited"))
                    ho_spam_throttled = bool(ho.get("spam_throttled"))
                    if ho_rate_limited:
                        answer = (
                            "Dạ anh/chị đã gửi nhiều yêu cầu hỗ trợ trong thời gian ngắn. "
                            "Yêu cầu của anh/chị đã được ghi nhận, vui lòng chờ nhân viên liên hệ "
                            f"hoặc gọi Hotline CSKH {cskh_hotline} / PKD {sales_hotline} nếu cần hỗ trợ gấp ạ."
                        )
                    elif ho_is_dup and ho_spam_throttled and clean_conv_id.startswith("fb:"):
                        answer = ""
                    elif ho_is_dup:
                        answer = (
                            "Dạ yêu cầu lên đơn nhiều địa chỉ của anh/chị vẫn đang được chuyển cho nhân viên tiếp nhận ạ. "
                            f"Nếu cần hỗ trợ gấp, anh/chị có thể gọi trực tiếp Hotline CSKH {cskh_hotline} hoặc PKD {sales_hotline} nhé ạ!"
                        )
                except Exception:
                    ho_error = "handoff_db_error"
                    logger.exception(
                        "Failed persisting handoff_requests for multi-address order team=%s user=%s conv=%s",
                        team_id,
                        clean_user_id,
                        clean_conv_id,
                    )
                    answer = (
                        "Dạ hiện hệ thống chuyển tiếp nhân viên đang gặp trục trặc tạm thời nên em chưa tạo được phiếu hỗ trợ. "
                        f"Anh/chị vui lòng thử lại sau giây lát hoặc liên hệ trực tiếp PKD {sales_hotline} của {brand_name} ạ."
                    )
                if not ho_is_dup:
                    _ma_draft = self.order_draft_service.get_draft(team_id, clean_user_id, clean_conv_id)
                    self.escalation_service.record_escalation(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        reason=escalation_reason,
                        customer_message=clean_question,
                        recent_rows=recent_rows,
                        handoff_id=handoff_id,
                        draft_payload=(_ma_draft or {}).get("payload"),
                    )
                saved_user_ma = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                if answer:
                    saved_assistant_ma = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="assistant",
                        content=answer,
                    )
                    resp_created_at = saved_assistant_ma["created_at"]
                else:
                    resp_created_at = saved_user_ma["created_at"]
                _update_session_state()
                _record_metric(error_type=ho_error)
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=answer,
                    sources=[],
                    escalated=True,
                    escalation_reason=escalation_reason,
                    handoff_id=handoff_id,
                    handoff_status="pending_agent" if handoff_id else None,
                    created_at=resp_created_at,
                )

            if multi_addr_mode == "sequential":
                seq_answer = (
                    "Dạ DT Food hỗ trợ giao nhiều địa chỉ hoàn toàn được ạ! "
                    "Để đảm bảo đúng người nhận, đúng địa chỉ và chính xác phí giao hàng cho từng điểm, "
                    "em xin phép hỗ trợ anh/chị chốt lần lượt từng đơn một "
                    "(xong đơn địa chỉ 1 rồi em lên tiếp đơn địa chỉ 2 — mỗi đơn sẽ có mã riêng ạ).\n\n"
                    "Anh/chị nhắn giúp em thông tin Đơn 1 trước nhé (sản phẩm, số lượng, tên người nhận, SĐT, "
                    "địa chỉ và hình thức thanh toán COD/chuyển khoản). "
                    "Hoặc nếu anh/chị có danh sách nhiều địa chỉ biếu tặng muốn gửi một lần, "
                    'chỉ cần nhắn "gặp nhân viên" để nhân viên DT Food tiếp nhận xử lý trực tiếp giúp mình ạ!'
                )
                self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                saved_seq = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="assistant",
                    content=seq_answer,
                )
                _update_session_state()
                _record_metric(model_name="multi_address_order_guide")
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=seq_answer,
                    sources=[],
                    escalated=False,
                    created_at=saved_seq["created_at"],
                )

            history_messages: list[HumanMessage | AIMessage] = []
            for row in recent_rows:
                role = row.get("role")
                content = row.get("content", "")
                if role == "user":
                    history_messages.append(HumanMessage(content=content))
                elif role == "staff":
                    staff_txt = str(content or "").strip()
                    if staff_txt:
                        history_messages.append(
                            AIMessage(content=f"[Nhân viên hỗ trợ đã trao đổi]: {staff_txt}")
                        )
                elif role == "assistant":
                    last_msg = history_messages[-1] if history_messages else None
                    if isinstance(last_msg, HumanMessage):
                        prev_user_text = str(last_msg.content).strip()
                        if order_tool is not None and self._is_missing_order_tool_reply(content):
                            # Drop stale pre-setup replies once Google Sheets order tool is active.
                            history_messages.pop()
                            continue
                        if (
                            self._classify_small_talk(prev_user_text) is None
                            and not self._is_identity_question(prev_user_text)
                        ):
                            if self._is_pure_greeting_or_intro_block(content):
                                # Drop broken greeting-only turn so it cannot poison subsequent replies.
                                history_messages.pop()
                                continue
                            content = self._strip_redundant_greeting_prefix(content)
                    history_messages.append(AIMessage(content=content))

            # Sliding window: keep last 4 full turns (up to 8 messages) to save prompt tokens
            if len(history_messages) > 8:
                history_messages = history_messages[-8:]

            try:
                session_state: SessionState | None = self.session_state_manager.get_state(
                    team_id, session_id
                )
            except Exception:
                session_state = None

            small_talk_kind_early = self._classify_small_talk(clean_question)
            has_order_signal_early = self._has_order_or_validation_intent(
                clean_question, history_messages
            )
            turn_analysis = TurnAnalyzer.analyze(
                clean_question,
                session_state=session_state,
                history_messages=history_messages,
                has_order_tool_signal=has_order_signal_early,
                is_small_talk=(small_talk_kind_early is not None),
                use_llm_router=bool(self.settings.use_llm_router),
                llm_factory=self._get_router_llm_factory(),
                timeout_seconds=float(self.settings.llm_router_timeout_seconds or 4.5),
            )
            effective_query = turn_analysis.standalone_query or clean_question
            turn_llm_calls = 1 + (1 if turn_analysis.used_llm else 0)
            llm_diag: dict[str, Any] = {}

            composed_prompt = self._compose_modular_prompt(
                team_id=team_id,
                is_brand_new=is_brand_new,
                greeting_already_sent=greeting_already_sent,
                clean_question=effective_query,
                history_messages=history_messages,
                intents=turn_analysis.intents,
                interaction_mode=turn_analysis.interaction_mode,
                session_state=session_state,
            )
            if active_ho is not None and active_ho.get("status") == "pending_agent":
                composed_prompt = (
                    f"{composed_prompt}\n\n"
                    "# TRẠNG THÁI CHỜ NHÂN VIÊN\n\n"
                    f"Mã yêu cầu: {active_ho['id']}\n"
                    "Trạng thái: pending_agent\n"
                    "Nhân viên: Chưa có nhân viên tiếp nhận.\n\n"
                    "Quy tắc:\n"
                    "- Không được nói rằng nhân viên đã kết nối hoặc đã tiếp nhận.\n"
                    "- Được tiếp tục tư vấn sản phẩm và chính sách.\n"
                    "- Được hỗ trợ khách tạo đơn trong phạm vi cho phép.\n"
                    "- Không được tự đóng yêu cầu hỗ trợ.\n"
                    "- Khi khách hỏi trạng thái, phải thông báo đúng trạng thái thực tế và mã yêu cầu trên."
                )

            small_talk_kind = self._classify_small_talk(clean_question)
            is_phone_only = self._is_phone_only_message(clean_question)
            is_order_confirm = (
                order_tool is not None
                and self._is_order_confirmation_turn(clean_question, history_messages)
            )

            if is_order_confirm and self.settings.llm_use_tool_calling:
                order_registry = ToolRegistry([order_tool])
                try:
                    confirm_system = (
                        f"{composed_prompt}\n\n"
                        "# LƯỢT XÁC NHẬN CHỐT ĐƠN\n"
                        "Khách hàng vừa xác nhận đặt đơn hàng sau bảng tóm tắt trong lịch sử. "
                        "BẮT BUỘC gọi ngay công cụ `create_order_in_sheet` một lần với đầy đủ 7 tham số "
                        "(`customer_name`, `phone_number`, `address`, `product_name`, `quantity`, `total_amount`, `payment_method`) "
                        "lấy chính xác từ bảng tóm tắt gần nhất."
                    )
                    try:
                        forced_route = router.execute(
                            lambda cand, _reduce: cand.get_model().bind_tools([order_tool], tool_choice="required").invoke(
                                [
                                    SystemMessage(content=confirm_system),
                                    *history_messages,
                                    HumanMessage(content=clean_question),
                                ]
                            ),
                            require_tools=True,
                            side_effect_committed=lambda: order_committed[0],
                        )
                    except Exception as first_exc:
                        first_err = classify_llm_error(first_exc)
                        if first_err.category == "tool_use_failed":
                            logger.warning(
                                "Forced order tool_choice='required' hit tool_use_failed for team=%s conv=%s; retrying with tool_choice='auto'",
                                team_id,
                                clean_conv_id,
                            )
                            forced_route = router.execute(
                                lambda cand, _reduce: cand.get_model().bind_tools([order_tool], tool_choice="auto").invoke(
                                    [
                                        SystemMessage(content=confirm_system),
                                        *history_messages,
                                        HumanMessage(content=clean_question),
                                    ]
                                ),
                                require_tools=True,
                                side_effect_committed=lambda: order_committed[0],
                            )
                        else:
                            raise

                    tool_resp = forced_route.value
                    tool_calls = getattr(tool_resp, "tool_calls", None) or []
                    order_call = next(
                        (tc for tc in tool_calls if order_registry.has_tool(str(tc.get("name", "")))),
                        None,
                    )
                    if order_call is not None:
                        args = dict(order_call.get("args") or {})
                        dispatch = order_registry.execute(str(order_call.get("name", "")), args)
                        tool_output = dispatch.output
                        if dispatch.ok and tool_output.startswith("THÀNH CÔNG"):
                            self.order_draft_service.close_draft(
                                team_id, clean_user_id, clean_conv_id, status="committed"
                            )
                            try:
                                _call_with_supported_kwargs(
                                    self.context_manager.update_context,
                                    team_id,
                                    clean_user_id,
                                    clean_conv_id,
                                    clear_selected_product=True,
                                    reset_consultation_needs=True,
                                    pending_questions=[],
                                    last_interaction_state="order_committed",
                                )
                            except Exception:
                                logger.debug("Post-order context reset skipped", exc_info=True)
                            _update_session_state(
                                clear_active_skus=True,
                                reset_consultation_needs=True,
                            )
                            prod = str(args.get("product_name", "")).strip()
                            qty = args.get("quantity", "")
                            name = str(args.get("customer_name", "")).strip()
                            phone = str(args.get("phone_number", "")).strip()
                            addr = str(args.get("address", "")).strip()
                            pay = str(args.get("payment_method", "")).strip() or "Theo thỏa thuận"
                            total = str(args.get("total_amount", "")).strip()
                            pay_ascii = strip_vietnamese_accents(pay).lower()
                            bank_transfer_note = (
                                f"\nVì anh/chị chọn hình thức Chuyển khoản, nhân viên {brand_name} sẽ trực tiếp gửi đúng thông tin "
                                "tài khoản ngân hàng xác nhận cho anh/chị để đảm bảo an toàn giao dịch ạ."
                                if ("chuyen khoan" in pay_ascii or pay_ascii == "ck")
                                else ""
                            )
                            confirm_answer = (
                                "Dạ em đã ghi nhận đơn hàng của anh/chị vào hệ thống thành công rồi ạ!\n\n"
                                f"- Sản phẩm: {prod} (SL: {qty})\n"
                                f"- Người nhận: {name} - {phone}\n"
                                f"- Địa chỉ: {addr}\n"
                                f"- Thanh toán: {pay}\n"
                                f"- Tổng tiền: {total}\n\n"
                                f"Nhân viên {brand_name} sẽ sớm liên hệ xác nhận và giao hàng cho anh/chị."
                                f"{bank_transfer_note} "
                                "Em cảm ơn anh/chị đã tin tưởng ủng hộ shop ạ!"
                            )
                            confirm_ho_id = None
                            confirm_ho_status = None
                            confirm_escalated = False
                            confirm_esc_reason: EscalationReason | None = None
                        elif tool_output.startswith("LỖI HỆ THỐNG"):
                            logger.warning("Order sheet write system error: %s", tool_output)
                            confirm_answer = (
                                "Dạ hiện hệ thống lưu đơn tự động đang gặp sự cố kết nối tạm thời nên em chưa ghi được đơn ạ. "
                                f"Em xin phép chuyển thông tin sang nhân viên hỗ trợ của {brand_name} liên hệ xác nhận giúp anh/chị ngay nhé!"
                            )
                            confirm_ho_id, confirm_ho_status = _create_fallback_handoff(
                                reason="Lỗi hệ thống khi ghi nhận đơn hàng tự động",
                                esc_reason=REASON_HUMAN_REQUEST,
                                recent_rows_ctx=recent_rows,
                            )
                            confirm_escalated = True
                            confirm_esc_reason = REASON_HUMAN_REQUEST
                            _update_session_state()
                        else:
                            clean_err = re.sub(r"^LỖI:\s*", "", tool_output).strip()
                            confirm_answer = f"Dạ để hoàn tất đơn hàng, anh/chị vui lòng kiểm tra giúp em: {clean_err}"
                            confirm_ho_id = None
                            confirm_ho_status = None
                            confirm_escalated = False
                            confirm_esc_reason = None
                            _update_session_state()

                        self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="user",
                            content=clean_question,
                        )
                        saved_assistant = self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="assistant",
                            content=confirm_answer,
                        )
                        _record_metric(
                            provider=forced_route.provider_name,
                            model_name=forced_route.model_name,
                            fallback_used=forced_route.fallback_used,
                            error_type=forced_route.last_error_type,
                            order_status="confirmed" if order_committed[0] else "failed",
                        )
                        return ChatResponse(
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            team_id=team_id,
                            welcome_message=(
                                self.settings.first_time_greeting_with_question_text
                                if (is_brand_new and not greeting_already_sent)
                                else None
                            ),
                            answer=confirm_answer,
                            sources=sources,
                            escalated=confirm_escalated,
                            escalation_reason=confirm_esc_reason,
                            handoff_id=confirm_ho_id,
                            handoff_status=confirm_ho_status,
                            created_at=saved_assistant["created_at"],
                        )
                    invalid_names = [str(tc.get("name", "")) for tc in tool_calls]
                    logger.warning(
                        "Forced order tool call returned no registered tool for team=%s conv=%s (got=%s)",
                        team_id,
                        clean_conv_id,
                        invalid_names,
                    )
                    if invalid_names and not order_committed[0]:
                        fail_answer = (
                            "Dạ hiện hệ thống ghi nhận đơn hàng tự động chưa gọi đúng công cụ xác nhận đơn. "
                            f"Em xin phép giữ nguyên thông tin đơn hàng và chuyển nhân viên {brand_name} hỗ trợ kiểm tra cho anh/chị nhé!"
                        )
                        fail_ho_id, fail_ho_status = _create_fallback_handoff(
                            reason="Công cụ chốt đơn tự động không khớp registry khi khách xác nhận đơn",
                            esc_reason=REASON_HUMAN_REQUEST,
                            recent_rows_ctx=recent_rows,
                        )
                        _update_session_state()
                        self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="user",
                            content=clean_question,
                        )
                        saved_assistant = self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="assistant",
                            content=fail_answer,
                        )
                        _record_metric(error_type="tool_use_failed", order_status="failed")
                        return ChatResponse(
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            team_id=team_id,
                            answer=fail_answer,
                            sources=sources,
                            escalated=True,
                            escalation_reason=REASON_HUMAN_REQUEST,
                            handoff_id=fail_ho_id,
                            handoff_status=fail_ho_status,
                            created_at=saved_assistant["created_at"],
                        )
                except Exception as exc:
                    err_info = classify_llm_error(exc)
                    logger.warning(
                        "Forced order tool call failed for team=%s conv=%s (%s); falling back safely",
                        team_id,
                        clean_conv_id,
                        exc,
                    )
                    if err_info.category == "tool_use_failed" and not order_committed[0]:
                        fail_answer = (
                            "Dạ hiện hệ thống ghi nhận đơn hàng tự động đang gặp lỗi kỹ thuật tạm thời nên em chưa chốt đơn được ạ. "
                            f"Em xin phép giữ nguyên thông tin đơn hàng và chuyển nhân viên {brand_name} hỗ trợ xác nhận cho anh/chị ngay nhé!"
                        )
                        fail_ho_id, fail_ho_status = _create_fallback_handoff(
                            reason="Lỗi kỹ thuật tool_use_failed khi khách xác nhận chốt đơn",
                            esc_reason=REASON_HUMAN_REQUEST,
                            recent_rows_ctx=recent_rows,
                        )
                        _update_session_state()
                        self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="user",
                            content=clean_question,
                        )
                        saved_assistant = self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="assistant",
                            content=fail_answer,
                        )
                        _record_metric(error_type="tool_use_failed", order_status="failed")
                        return ChatResponse(
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            team_id=team_id,
                            answer=fail_answer,
                            sources=sources,
                            escalated=True,
                            escalation_reason=REASON_HUMAN_REQUEST,
                            handoff_id=fail_ho_id,
                            handoff_status=fail_ho_status,
                            created_at=saved_assistant["created_at"],
                        )

            if small_talk_kind is not None:
                try:
                    if small_talk_kind == "greeting":
                        small_talk_prompt = (
                            f"{composed_prompt}\n\n"
                            "# LƯỢT CHÀO HỎI\n"
                            "Khách hàng chỉ đang chào hỏi và chưa hỏi sản phẩm cụ thể. "
                            "Hãy chào lại lịch sự, giới thiệu ngắn gọn danh tính và hỏi anh/chị đang cần tư vấn gì. "
                            "KHÔNG tự ý liệt kê tên hoặc giá một sản phẩm cụ thể khi khách chưa hỏi."
                        )
                        invoke_messages = [
                            SystemMessage(content=small_talk_prompt),
                            HumanMessage(content=clean_question),
                        ]
                    else:
                        small_talk_prompt = (
                            f"{composed_prompt}\n\n"
                            "# LƯỢT CẢM ƠN / TẠM BIỆT\n"
                            "Khách hàng đang cảm ơn hoặc chào tạm biệt. "
                            "Hãy phản hồi ngắn gọn, lịch sự, thân thiện theo ngữ cảnh cuộc trò chuyện."
                        )
                        invoke_messages = [
                            SystemMessage(content=small_talk_prompt),
                            *history_messages,
                            HumanMessage(content=clean_question),
                        ]
                    small_route = router.execute(
                        lambda cand, reduce_ctx: cand.get_model().invoke(
                            invoke_messages if not reduce_ctx else [invoke_messages[0], invoke_messages[-1]]
                        ),
                        require_tools=False,
                    )
                    ai_message = small_route.value
                    answer = _extract_text(getattr(ai_message, "content", ai_message))
                except Exception as exc:
                    logger.exception(
                        "Small-talk execution failed for team=%s user=%s conv=%s",
                        team_id,
                        clean_user_id,
                        clean_conv_id,
                    )
                    _record_metric(error_type=classify_llm_error(exc).category)
                    return ChatResponse(
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        team_id=team_id,
                        answer="Dạ hiện hệ thống bên em đang bận một chút, anh/chị vui lòng thử lại sau giây lát nhé!",
                        sources=sources,
                        created_at=utc_now_iso(),
                    )

                if not answer:
                    answer = "Dạ em chào anh/chị ạ, anh/chị cần em tư vấn thông tin gì ạ?"

                self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                saved_assistant = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="assistant",
                    content=answer,
                )
                _update_session_state()
                _record_metric(
                    provider=small_route.provider_name,
                    model_name=small_route.model_name,
                    fallback_used=small_route.fallback_used,
                    error_type=small_route.last_error_type,
                )
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=answer,
                    sources=sources,
                    created_at=saved_assistant["created_at"],
                )

            active_draft = self.order_draft_service.get_draft(team_id, clean_user_id, clean_conv_id)
            pre_cache_needs = ResponseDecisionEngine._detect_query_needs(effective_query)
            prior_needs_dict = getattr(session_state, "consultation_needs", None) if session_state is not None else None
            needs_sig = (
                json.dumps(prior_needs_dict, sort_keys=True, ensure_ascii=False)
                if isinstance(prior_needs_dict, dict) and prior_needs_dict
                else ""
            )
            cache_query_key = f"{effective_query} | needs={needs_sig}" if needs_sig else effective_query
            semantic_team_state: dict[str, Any] | None = None
            has_history_context = bool(history_messages)
            if (
                self.semantic_cache is not None
                and self.semantic_cache.enabled
                and not is_phone_only
                and not is_order_confirm
                and active_draft is None
                and not pre_cache_needs["wants_human"]
                and not pre_cache_needs["is_complaint"]
                and not pre_cache_needs["wants_bank_transfer_details"]
            ):
                try:
                    semantic_team_state = self.db.get_team_state(team_id)
                    cached_ans = self.semantic_cache.lookup(
                        team_id=team_id,
                        knowledge_version=int(semantic_team_state["knowledge_version"]),
                        index_version=int(semantic_team_state["active_index_version"]),
                        question=cache_query_key,
                        has_history_context=has_history_context,
                    )
                    if cached_ans:
                        self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="user",
                            content=clean_question,
                        )
                        saved_assistant = self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="assistant",
                            content=cached_ans,
                        )
                        _update_session_state(customer_segment=turn_analysis.customer_segment)
                        _record_metric(cache_hit="semantic")
                        return ChatResponse(
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            team_id=team_id,
                            welcome_message=(
                                self.settings.first_time_greeting_with_question_text
                                if (is_brand_new and not greeting_already_sent)
                                else None
                            ),
                            answer=cached_ans,
                            sources=sources,
                            created_at=saved_assistant["created_at"],
                        )
                except Exception:
                    logger.debug("Semantic cache lookup error; falling back to RAG/LLM", exc_info=True)

            decision_res: DecisionResult | None = None
            pu_res: ProductUnderstandingResult | None = None
            draft_block = ""
            consultation_suffix = ""
            all_6_ok = False
            is_slot_filling = False
            detected_consultation_needs: dict[str, Any] = {}
            if is_phone_only or is_order_confirm:
                retrieval_query = clean_question
                retrieved_docs: list[Any] = []
                if is_phone_only:
                    active_draft, draft_val_notes = self._sync_order_draft_from_turn(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        clean_question=clean_question,
                        active_draft=active_draft,
                        pu_res=None,
                        requested_qty=None,
                        has_order_intent=True,
                        as_of_date=as_of_date,
                        effective_query=effective_query,
                    )
                    if active_draft is not None and active_draft.get("payload"):
                        dp = active_draft["payload"]
                        all_6_ok = bool(
                            dp.get("product_name")
                            and int(dp.get("quantity", 0) or 0) > 0
                            and dp.get("customer_name")
                            and dp.get("phone")
                            and dp.get("address")
                            and validate_address(str(dp["address"])).is_valid
                            and dp.get("payment_method")
                        )
                        val_note_block = (
                            "\n# KẾT QUẢ XÁC THỰC BẰNG CODE\n- " + "\n- ".join(draft_val_notes)
                            if draft_val_notes
                            else ""
                        )
                        ready_note = (
                            "\n- ĐÃ ĐỦ 6 THÔNG TIN & HỢP LỆ: KHÔNG hỏi lại địa chỉ, số nhà, quận/huyện hay sản phẩm; hãy in ngay Tóm tắt đơn hàng từ số liệu nháp trên và hỏi: 'Anh/chị xác nhận đặt đơn này nhé?'"
                            if all_6_ok
                            else "\n- CHỈ hỏi các thông tin còn thiếu hoặc chưa hợp lệ; TUYỆT ĐỐI KHÔNG hỏi lại các thông tin đã có ở trên."
                        )
                        draft_block = (
                            "# ĐƠN NHÁP HIỆN TẠI (KHÔNG TỰ Ý ĐỔI SẢN PHẨM/SỐ LƯỢNG/GIÁ)\n"
                            + OrderDraftService.build_structured_summary(dp)
                            + val_note_block
                            + ready_note
                        )
                    elif draft_val_notes:
                        draft_block = "# KẾT QUẢ XÁC THỰC BẰNG CODE\n- " + "\n- ".join(draft_val_notes)
                grounded_prompt = (
                    f"{composed_prompt}\n\n"
                    "# LƯỢT XÁC NHẬN CHỐT ĐƠN\n"
                    "Khách hàng vừa xác nhận đặt đơn hàng sau bảng tóm tắt. "
                    "Nếu có công cụ `create_order_in_sheet`, BẮT BUỘC gọi ngay công cụ này với đủ 7 tham số."
                    if is_order_confirm
                    else (f"{composed_prompt}\n\n{draft_block}" if draft_block else composed_prompt)
                )
                pre_retrieved_text = ""
                normalized_initial_queries: set[str] = set()
            else:
                # Active order draft fast-path explicit cancellation (0 LLM call, < 1s)
                if active_draft is not None and self._is_order_draft_cancel_request(clean_question):
                    self.order_draft_service.close_draft(
                        team_id, clean_user_id, clean_conv_id, status="cancelled"
                    )
                    cancel_reply = (
                        "Dạ vâng, em đã hủy đơn hàng nháp này và không lên đơn cho anh/chị ạ. "
                        "Khi nào anh/chị cần đặt lại hoặc cần tư vấn thêm sản phẩm khác, cứ nhắn em nhé!"
                    )
                    self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="user",
                        content=clean_question,
                    )
                    saved_cancel = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="assistant",
                        content=cancel_reply,
                    )
                    _update_session_state()
                    _record_metric(
                        provider="none",
                        model_name="order_draft_cancel_fastpath",
                        order_status="cancelled",
                        calls_per_turn=0,
                    )
                    return ChatResponse(
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        team_id=team_id,
                        answer=cancel_reply,
                        sources=[],
                        created_at=saved_cancel["created_at"],
                    )
                short_reply_res = (
                    OrderDraftService.resolve_short_reply(
                        clean_question,
                        draft_payload=active_draft["payload"],
                        pending_field=str(active_draft["payload"].get("pending_field", "")),
                    )
                    if active_draft is not None
                    else {"matched": False, "patch": {}, "action": None}
                )
                if short_reply_res.get("matched") and short_reply_res.get("patch"):
                    active_draft = self.order_draft_service.merge_slots(
                        team_id,
                        clean_user_id,
                        clean_conv_id,
                        dict(short_reply_res["patch"]),
                    )

                # Stage 2 & Stage 3: Structured Conversation Context + Product Understanding (always runs, even on empty catalog)
                requested_qty = extract_requested_quantity(effective_query) or extract_requested_quantity(clean_question)
                has_order_intent = self._has_order_or_validation_intent(clean_question, history_messages)
                is_slot_filling = self._is_order_slot_filling_turn(
                    clean_question, active_draft, history_messages
                )
                conv_ctx: dict[str, Any] | None = None
                is_desc_only_match = False
                is_topic_reset = (
                    not turn_analysis.resolved_skus
                    and any(it in {"privacy", "payment_legal_b2b"} for it in turn_analysis.intents)
                )
                try:
                    conv_ctx = self.context_manager.get_context(
                        team_id, clean_user_id, clean_conv_id
                    )
                    explicit_turn_qty = requested_qty
                    has_catalog_products = bool(self.knowledge_catalog.search_products(team_id, limit=1))
                    if has_catalog_products and not short_reply_res.get("matched") and not is_slot_filling:
                        pu_res = self.product_understanding.understand(
                            team_id=team_id,
                            query=effective_query,
                            conversation_context=conv_ctx,
                        )
                        raw_needs = getattr(pu_res, "consultation_needs", None)
                        if isinstance(raw_needs, dict):
                            detected_consultation_needs = {
                                k: v for k, v in raw_needs.items() if v not in (None, "", [], {})
                            }
                        # Inherit prior turn qty ONLY when clarifying an ambiguous/missing_context turn
                        # or continuing the exact same product (never bleed qty across a product switch).
                        if requested_qty is None and conv_ctx:
                            prior_sel_id = str(conv_ctx.get("selected_product_id") or "")
                            prior_state = str(conv_ctx.get("last_interaction_state") or "")
                            cur_matched_id = (
                                pu_res.matched_product.product_id
                                if (pu_res is not None and pu_res.matched_product is not None)
                                else ""
                            )
                            can_inherit_qty = (
                                (
                                    prior_state == "ambiguous"
                                    and (
                                        (bool(cur_matched_id) and cur_matched_id in (conv_ctx.get("mentioned_products") or []))
                                        or bool(pu_res is not None and pu_res.entities.referential_markers)
                                    )
                                )
                                or prior_state == "missing_context"
                                or (bool(prior_sel_id) and prior_sel_id == cur_matched_id)
                            )
                            if can_inherit_qty:
                                for pq in conv_ctx.get("pending_questions", []) or []:
                                    if str(pq).startswith("qty:"):
                                        try:
                                            requested_qty = int(str(pq).split(":", 1)[1])
                                        except ValueError:
                                            pass
                                        break
                        new_intent = ConversationContextManager.detect_intent(effective_query)
                        new_topic = (
                            pu_res.matched_product.name
                            if pu_res.matched_product is not None
                            else (
                                pu_res.entities.product_line
                                or pu_res.entities.package_form
                                or clean_question[:80]
                            )
                        )
                        is_desc_only_match = bool(
                            pu_res.matched_product is not None
                            and pu_res.matched_product.matched_reasons
                            and all(r.startswith("desc_tokens:") for r in pu_res.matched_product.matched_reasons)
                        )
                        new_selected: str | None = (
                            pu_res.matched_product.product_id
                            if (
                                pu_res.status == "matched"
                                and pu_res.matched_product is not None
                                and not is_desc_only_match
                            )
                            else None
                        )
                        has_explicit_new_catalog_topic = bool(
                            pu_res.status == "ambiguous"
                            and pu_res.candidates
                            and not turn_analysis.resolved_skus
                        )
                        is_warranty_or_handoff_switch = bool(
                            not turn_analysis.resolved_skus
                            and (
                                "warranty_pushback" in turn_analysis.intents
                                or new_intent == "handoff_intent"
                            )
                        )
                        clear_sel = bool(
                            is_topic_reset
                            or has_explicit_new_catalog_topic
                            or is_warranty_or_handoff_switch
                        )
                        new_mentioned = (
                            []
                            if (pu_res.status == "not_found_in_verified_catalog" or is_desc_only_match)
                            else [c.product_id for c in pu_res.candidates[:3]]
                        )
                        pending_q_list: list[str] = []
                        if pu_res.clarification_question:
                            pending_q_list.append(pu_res.clarification_question)
                        if explicit_turn_qty is not None and explicit_turn_qty > 0:
                            pending_q_list.append(f"qty:{explicit_turn_qty}")
                        elif (
                            requested_qty is not None
                            and requested_qty > 0
                            and pu_res.status in {"ambiguous", "missing_context"}
                        ):
                            pending_q_list.append(f"qty:{requested_qty}")
                        conv_ctx = _call_with_supported_kwargs(
                            self.context_manager.update_context,
                            team_id,
                            clean_user_id,
                            clean_conv_id,
                            current_intent=new_intent,
                            current_topic=new_topic if new_mentioned else None,
                            mentioned_products=new_mentioned,
                            selected_product_id=new_selected,
                            clear_selected_product=clear_sel,
                            consultation_needs=detected_consultation_needs or None,
                            reset_consultation_needs=is_topic_reset,
                            pending_questions=pending_q_list,
                            summary=f"{pu_res.status}: {new_topic}",
                            last_interaction_state=pu_res.status,
                        )
                    elif not has_catalog_products and not is_slot_filling:
                        conv_ctx = _call_with_supported_kwargs(
                            self.context_manager.update_context,
                            team_id,
                            clean_user_id,
                            clean_conv_id,
                            current_intent=ConversationContextManager.detect_intent(effective_query),
                            current_topic=clean_question[:80],
                            clear_selected_product=is_topic_reset,
                            reset_consultation_needs=is_topic_reset,
                            summary=clean_question[:160],
                            last_interaction_state="rag_only",
                        )
                except Exception:
                    logger.debug("Consultation context/product understanding skipped due to error", exc_info=True)
                    pu_res = None

                # Synchronize OrderDraft slots + deterministic phone/address validation (block weak desc_only matches)
                pu_for_draft = None if is_desc_only_match else pu_res
                active_draft, draft_val_notes = self._sync_order_draft_from_turn(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    clean_question=clean_question,
                    active_draft=active_draft,
                    pu_res=pu_for_draft,
                    requested_qty=requested_qty,
                    has_order_intent=has_order_intent or is_slot_filling,
                    as_of_date=as_of_date,
                    effective_query=effective_query,
                )

                # Retrieve against the rewritten standalone query (enriched with resolved product or recent context).
                retrieval_query = self._build_retrieval_query(effective_query, history_messages)
                if pu_res is not None and pu_res.status == "matched" and pu_res.matched_product is not None:
                    mp = pu_res.matched_product
                    retrieval_query = f"{effective_query} | {mp.name} {mp.sku or ''}".strip()

                retrieved_docs = self.rag_service.search(
                    team_id,
                    retrieval_query,
                    k=self.settings.rag_top_k,
                    typo_query=clean_question,
                )
                if retrieved_docs:
                    self._collect_sources(retrieved_docs, sources, seen_source_ids)
                grounded_prompt = self._prompt_with_knowledge(
                    composed_prompt,
                    retrieved_docs,
                    self.settings.rag_max_context_chars,
                )
                if active_draft is not None and active_draft.get("payload"):
                    dp = active_draft["payload"]
                    all_6_ok = bool(
                        dp.get("product_name")
                        and int(dp.get("quantity", 0) or 0) > 0
                        and dp.get("customer_name")
                        and dp.get("phone")
                        and dp.get("address")
                        and validate_address(str(dp["address"])).is_valid
                        and dp.get("payment_method")
                    )
                    val_note_block = (
                        "\n# KẾT QUẢ XÁC THỰC BẰNG CODE\n- " + "\n- ".join(draft_val_notes)
                        if draft_val_notes
                        else ""
                    )
                    ready_note = (
                        "\n- ĐÃ ĐỦ 6 THÔNG TIN & HỢP LỆ: KHÔNG hỏi lại địa chỉ, số nhà, quận/huyện hay sản phẩm; hãy in ngay Tóm tắt đơn hàng từ số liệu nháp trên và hỏi: 'Anh/chị xác nhận đặt đơn này nhé?'"
                        if all_6_ok
                        else "\n- CHỈ hỏi các thông tin còn thiếu hoặc chưa hợp lệ; TUYỆT ĐỐI KHÔNG hỏi lại các thông tin đã có ở trên."
                    )
                    draft_block = (
                        "# ĐƠN NHÁP HIỆN TẠI (KHÔNG TỰ Ý ĐỔI SẢN PHẨM/SỐ LƯỢNG/GIÁ)\n"
                        + OrderDraftService.build_structured_summary(dp)
                        + val_note_block
                        + ready_note
                    )
                    grounded_prompt = f"{grounded_prompt}\n\n{draft_block}"

                # Stage 4 ResponseDecisionEngine ALWAYS runs (even when catalog is empty / pu_res is None)
                decision_res = self.decision_engine.decide(
                    team_id=team_id,
                    query=effective_query,
                    pu_res=pu_res,
                    conv_ctx=conv_ctx,
                    rag_docs=retrieved_docs,
                    as_of_date=as_of_date,
                    requested_quantity=requested_qty,
                    session_state=session_state,
                )

                if decision_res is not None and decision_res.decision == "HANDOFF":
                    related_prods = []
                    if decision_res.matched_product is not None:
                        mp = decision_res.matched_product
                        related_prods.append({"name": mp.name, "sku": mp.sku, "spec_unit": mp.spec_unit})
                    elif pu_res is not None:
                        for c in pu_res.candidates[:3]:
                            related_prods.append({"name": c.name, "sku": c.sku, "spec_unit": c.spec_unit})

                    ho_error: str | None = None
                    handoff_id: str | None = None
                    ho_is_dup = False
                    ho_rate_limited = False
                    ho_spam_throttled = False
                    try:
                        ho = self.handoff_service.create_handoff(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            customer_need=clean_question,
                            reason=decision_res.handoff_reason or "Chuyển nhân viên hỗ trợ",
                            related_products=related_prods,
                            confirmed_info=decision_res.verified_facts,
                            open_questions=decision_res.missing_information,
                            idempotency_key=event_id,
                            event_ids=event_ids,
                            reuse_open_pending=True,
                            max_per_hour=self.settings.handoff_max_per_hour,
                            duplicate_cooldown_seconds=self.settings.handoff_duplicate_reply_cooldown_seconds,
                        )
                        handoff_id = str(ho["id"])
                        ho_is_dup = bool(ho.get("duplicate"))
                        ho_rate_limited = bool(ho.get("rate_limited"))
                        ho_spam_throttled = bool(ho.get("spam_throttled"))
                        if ho_rate_limited:
                            handoff_answer = (
                                "Dạ anh/chị đã gửi nhiều yêu cầu hỗ trợ trong thời gian ngắn. "
                                "Yêu cầu của anh/chị đã được ghi nhận, vui lòng chờ nhân viên liên hệ "
                                f"hoặc gọi Hotline CSKH {cskh_hotline} / PKD {sales_hotline} nếu cần hỗ trợ gấp ạ."
                            )
                        elif ho_is_dup and ho_spam_throttled and clean_conv_id.startswith("fb:"):
                            handoff_answer = ""
                        elif ho_is_dup:
                            handoff_answer = (
                                "Dạ yêu cầu hỗ trợ của anh/chị vẫn đang được chuyển cho nhân viên kiểm tra ạ. "
                                f"Anh/chị vui lòng chờ nhân viên phản hồi hoặc liên hệ nhanh Hotline CSKH {cskh_hotline} / PKD {sales_hotline} nhé ạ."
                            )
                        else:
                            handoff_answer = decision_res.controlled_fallback_reply
                            is_ho_safe, guarded_ho = ResponseDecisionEngine.validate_llm_reply(
                                handoff_answer, decision_res, query=clean_question
                            )
                            if not is_ho_safe:
                                handoff_answer = guarded_ho
                    except Exception:
                        ho_error = "handoff_db_error"
                        logger.exception(
                            "Failed persisting handoff_requests for team=%s user=%s conv=%s",
                            team_id,
                            clean_user_id,
                            clean_conv_id,
                        )
                        handoff_answer = (
                            "Dạ hiện hệ thống chuyển tiếp nhân viên đang gặp trục trặc tạm thời nên em chưa tạo được phiếu hỗ trợ. "
                            f"Anh/chị vui lòng thử lại sau giây lát hoặc liên hệ trực tiếp hotline {cskh_hotline} / {sales_hotline} của {brand_name} ạ."
                        )

                    reason_text = (decision_res.handoff_reason or "").lower()
                    esc_reason: EscalationReason = (
                        REASON_COMPLAINT
                        if ("khiếu nại" in reason_text or "sự cố" in reason_text)
                        else REASON_HUMAN_REQUEST
                    )
                    if handoff_answer and not ho_rate_limited and not ho_is_dup:
                        handoff_answer = ensure_escalation_notice(handoff_answer, esc_reason)
                    if not ho_is_dup:
                        self.escalation_service.record_escalation(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            reason=esc_reason,
                            customer_message=clean_question,
                            recent_rows=recent_rows,
                            handoff_id=handoff_id,
                            related_products=related_prods,
                            draft_payload=(active_draft or {}).get("payload"),
                        )

                    saved_user_ho = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="user",
                        content=clean_question,
                    )
                    if handoff_answer:
                        saved_assistant = self.db.append_message(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            role="assistant",
                            content=handoff_answer,
                        )
                        resp_created_at = saved_assistant["created_at"]
                    else:
                        resp_created_at = saved_user_ho["created_at"]
                    _update_session_state(customer_segment=turn_analysis.customer_segment)
                    _record_metric(error_type=ho_error)
                    return ChatResponse(
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        team_id=team_id,
                        welcome_message=(
                            self.settings.first_time_greeting_with_question_text
                            if (is_brand_new and not greeting_already_sent)
                            else None
                        ),
                        answer=handoff_answer,
                        sources=[],
                        escalated=True,
                        escalation_reason=esc_reason,
                        handoff_id=handoff_id,
                        handoff_status="pending_agent" if handoff_id else None,
                        created_at=resp_created_at,
                    )

                consultation_suffix = ""
                if decision_res is not None:
                    decision_block = (
                        f"# QUYẾT ĐỊNH TƯ VẤN: {decision_res.decision}\n"
                        f"- Lý do: {decision_res.reason}\n"
                        + (
                            "- Dữ liệu đã xác minh:\n  + " + "\n  + ".join(decision_res.verified_facts) + "\n"
                            if decision_res.verified_facts
                            else ""
                        )
                        + (
                            "- Thông tin còn thiếu (KHÔNG tự bịa): " + ", ".join(decision_res.missing_information) + "\n"
                            if decision_res.missing_information
                            else ""
                        )
                        + (
                            f"- Câu hỏi làm rõ đề xuất: {decision_res.clarification_question}\n"
                            if decision_res.clarification_question
                            else ""
                        )
                        + (
                            f"- Lý do chuyển nhân viên: {decision_res.handoff_reason} (KHÔNG nói nhân viên đã tiếp nhận)\n"
                            if decision_res.handoff_reason
                            else ""
                        )
                    )
                    consultation_suffix = (
                        f"{self._build_consultation_context_block(team_id, pu_res)}\n\n{decision_block}"
                        if pu_res is not None
                        else decision_block
                    )
                    grounded_prompt = f"{grounded_prompt}\n\n{consultation_suffix}"
                if team_id == self.settings.default_team_id:
                    grounded_prompt = append_tail_constraints(grounded_prompt)
                pre_retrieved_text = self._format_docs(
                    retrieved_docs,
                    self.settings.rag_max_context_chars,
                )
                normalized_initial_queries = {
                    clean_question.lower(),
                    effective_query.lower(),
                    retrieval_query.lower(),
                }

            # Keep order tools available on confirmations / ready-to-submit / explicit order actions;
            # use fast single-pass direct RAG for pure info turns or mid-checkout slot-filling turns.
            wants_order_submit = is_order_confirm or (
                active_draft is not None and self._is_order_confirmation_message(clean_question)
            )
            use_single_pass_info = (
                self.settings.llm_single_pass_info_rag
                and not is_phone_only
                and not wants_order_submit
                and (
                    not turn_analysis.requires_order_tool
                    or (bool(active_draft) and is_slot_filling and not all_6_ok)
                )
            )

            def _build_reduced_prompt() -> str:
                base = (
                    self._prompt_with_knowledge(
                        composed_prompt,
                        retrieved_docs[: min(3, len(retrieved_docs))],
                        min(1800, self.settings.rag_max_context_chars),
                    )
                    if not (is_phone_only or is_order_confirm)
                    else composed_prompt
                )
                if draft_block:
                    base = f"{base}\n\n{draft_block}"
                if consultation_suffix:
                    base = f"{base}\n\n{consultation_suffix}"
                if team_id == self.settings.default_team_id:
                    base = append_tail_constraints(base)
                return base

            used_provider = self.settings.llm_provider
            used_model = self.settings.llm_model.strip() or self.settings.groq_model
            used_fallback = False
            used_error_type: str | None = None

            try:
                if self.settings.llm_use_tool_calling and not use_single_pass_info:
                    tool_budget_seconds = 20.0
                    tool_deadline = time.monotonic() + tool_budget_seconds

                    @tool
                    def search_team_knowledge(query: str) -> str:
                        """Tra cứu thông tin sản phẩm, giá bán, quy cách, FAQ và chính sách từ kho kiến thức của đội ngũ."""
                        cleaned_tool_query = query.strip()
                        if (
                            time.monotonic() >= tool_deadline
                            or cleaned_tool_query.lower() in normalized_initial_queries
                        ):
                            return (
                                pre_retrieved_text
                                or "Không tìm thấy thông tin phù hợp trong kho kiến thức."
                            )
                        docs = self.rag_service.search(team_id, cleaned_tool_query, k=self.settings.rag_top_k)
                        if not docs:
                            return "Không tìm thấy thông tin phù hợp trong kho kiến thức."
                        self._collect_sources(docs, sources, seen_source_ids)
                        return (
                            self._format_docs(docs, self.settings.rag_max_context_chars)
                            or "Không tìm thấy thông tin phù hợp trong kho kiến thức."
                        )

                    tools: list[Any] = [search_team_knowledge, build_validation_tool()]
                    if order_tool is not None:
                        tools.append(order_tool)

                    def _run_agent_candidate(cand: LLMCandidate, reduce_ctx: bool) -> str:
                        cand_model = cand.get_model()
                        hist = history_messages[-4:] if reduce_ctx else history_messages
                        prompt_text = _build_reduced_prompt() if reduce_ctx else grounded_prompt
                        agent = create_agent(
                            model=cand_model,
                            tools=tools,
                            system_prompt=prompt_text,
                        )
                        result = agent.invoke(
                            {"messages": hist + [HumanMessage(content=clean_question)]},
                            config={"recursion_limit": 6},
                        )
                        messages = result.get("messages", []) if isinstance(result, dict) else []
                        return _extract_text(messages[-1].content) if messages else ""

                    try:
                        route_res = router.execute(
                            _run_agent_candidate,
                            require_tools=True,
                            side_effect_committed=lambda: order_committed[0],
                            max_total_seconds=tool_budget_seconds,
                        )
                        used_provider = route_res.provider_name
                        used_model = route_res.model_name
                        used_fallback = route_res.fallback_used
                        used_error_type = route_res.last_error_type
                        answer = route_res.value
                    except SideEffectAmbiguousError:
                        used_error_type = "timeout"
                        logger.warning(
                            "Timeout after order side-effect committed for team=%s conv=%s",
                            team_id,
                            clean_conv_id,
                        )
                        answer = (
                            "Dạ em đã ghi nhận đơn hàng của anh/chị vào hệ thống rồi ạ! "
                            f"Nhân viên {brand_name} sẽ sớm liên hệ xác nhận với anh/chị nhé."
                        )
                    except Exception as exc:
                        err_info = classify_llm_error(exc)
                        if err_info.category == "tool_use_failed":
                            logger.warning(
                                "Tool-calling validation failed for team=%s; falling back to direct RAG: %s",
                                team_id,
                                exc,
                            )
                            fallback_route = router.execute(
                                lambda cand, _r: self._invoke_direct_rag(
                                    model=cand.get_model(),
                                    team_id=team_id,
                                    composed_prompt=grounded_prompt,
                                    history_messages=history_messages,
                                    clean_question=clean_question,
                                    sources=sources,
                                    seen_source_ids=seen_source_ids,
                                    retrieved_docs=retrieved_docs,
                                    prompt_already_grounded=True,
                                    diagnostics_out=llm_diag,
                                ),
                                require_tools=False,
                            )
                            used_provider = fallback_route.provider_name
                            used_model = fallback_route.model_name
                            used_fallback = fallback_route.fallback_used
                            used_error_type = err_info.category
                            answer = fallback_route.value
                        elif err_info.category in {"payload_too_large", "rate_limit_tpm", "rate_limit_tpd"}:
                            logger.warning(
                                "Agent hit %s for team=%s; falling back to compact direct RAG: %s",
                                err_info.category,
                                team_id,
                                exc,
                            )
                            compact_prompt = (
                                f"{composed_prompt}\n\n{consultation_suffix}"
                                if consultation_suffix
                                else composed_prompt
                            )
                            fallback_route = router.execute(
                                lambda cand, _r: self._invoke_direct_rag(
                                    model=cand.get_model(),
                                    team_id=team_id,
                                    composed_prompt=compact_prompt,
                                    history_messages=history_messages[-6:],
                                    clean_question=clean_question,
                                    sources=sources,
                                    seen_source_ids=seen_source_ids,
                                    retrieval_query=retrieval_query,
                                    top_k=min(3, self.settings.rag_top_k),
                                    max_chars=min(2000, self.settings.rag_max_context_chars),
                                    max_tokens_override=450,
                                    diagnostics_out=llm_diag,
                                ),
                                require_tools=False,
                            )
                            used_provider = fallback_route.provider_name
                            used_model = fallback_route.model_name
                            used_fallback = fallback_route.fallback_used
                            used_error_type = err_info.category
                            answer = fallback_route.value
                        elif not order_committed[0] and not is_order_confirm and err_info.category != "auth_error":
                            logger.warning(
                                "Agent failed (%s) for team=%s without committing order; falling back to direct RAG: %s",
                                err_info.category,
                                team_id,
                                exc,
                            )
                            fallback_route = router.execute(
                                lambda cand, _r: self._invoke_direct_rag(
                                    model=cand.get_model(),
                                    team_id=team_id,
                                    composed_prompt=grounded_prompt,
                                    history_messages=history_messages,
                                    clean_question=clean_question,
                                    sources=sources,
                                    seen_source_ids=seen_source_ids,
                                    retrieved_docs=retrieved_docs,
                                    prompt_already_grounded=True,
                                    diagnostics_out=llm_diag,
                                ),
                                require_tools=False,
                            )
                            used_provider = fallback_route.provider_name
                            used_model = fallback_route.model_name
                            used_fallback = fallback_route.fallback_used
                            used_error_type = err_info.category
                            answer = fallback_route.value
                        else:
                            raise
                elif is_phone_only:
                    phone_prompt = grounded_prompt
                    phone_route = router.execute(
                        lambda cand, reduce_ctx: _extract_text(
                            getattr(
                                cand.get_model().invoke(
                                    [
                                        SystemMessage(content=phone_prompt),
                                        *(history_messages[-4:] if reduce_ctx else history_messages),
                                        HumanMessage(content=clean_question),
                                    ]
                                ),
                                "content",
                                "",
                            )
                        ),
                        require_tools=False,
                    )
                    used_provider = phone_route.provider_name
                    used_model = phone_route.model_name
                    used_fallback = phone_route.fallback_used
                    used_error_type = phone_route.last_error_type
                    answer = phone_route.value
                else:
                    direct_route = router.execute(
                        lambda cand, reduce_ctx: self._invoke_direct_rag(
                            model=cand.get_model(),
                            team_id=team_id,
                            composed_prompt=(
                                _build_reduced_prompt() if reduce_ctx else grounded_prompt
                            ),
                            history_messages=history_messages[-4:] if reduce_ctx else history_messages,
                            clean_question=clean_question,
                            sources=sources,
                            seen_source_ids=seen_source_ids,
                            retrieved_docs=retrieved_docs,
                            prompt_already_grounded=True,
                            diagnostics_out=llm_diag,
                        ),
                        require_tools=False,
                    )
                    used_provider = direct_route.provider_name
                    used_model = direct_route.model_name
                    used_fallback = direct_route.fallback_used
                    used_error_type = direct_route.last_error_type
                    answer = direct_route.value
            except Exception as exc:
                logger.exception(
                    "Agent execution failed for team=%s user=%s conv=%s",
                    team_id,
                    clean_user_id,
                    clean_conv_id,
                )
                _record_metric(error_type=classify_llm_error(exc).category)
                busy_answer = "Dạ hiện hệ thống bên em đang bận một chút, anh/chị vui lòng thử lại sau giây lát nhé!"
                created_at = utc_now_iso()
                try:
                    self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="user",
                        content=clean_question,
                    )
                    saved_fallback = self.db.append_message(
                        team_id=team_id,
                        user_id=clean_user_id,
                        conversation_id=clean_conv_id,
                        role="assistant",
                        content=busy_answer,
                    )
                    created_at = saved_fallback["created_at"]
                except Exception:
                    logger.exception(
                        "Failed persisting fallback chat history after LLM error team=%s conv=%s",
                        team_id,
                        clean_conv_id,
                    )
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer=busy_answer,
                    sources=sources,
                    created_at=created_at,
                )

            if (
                not is_phone_only
                and not self._is_identity_question(clean_question)
            ):
                if self._is_pure_greeting_or_intro_block(answer):
                    logger.warning(
                        "Detected degenerate greeting-only reply for team=%s conv=%s; retrying with direct RAG",
                        team_id,
                        clean_conv_id,
                    )
                    corrective_prompt = (
                        f"{grounded_prompt}\n\n"
                        "# SỬA LỖI TRẢ LỜI\n"
                        "Không lặp lại câu chào hay tự giới thiệu. "
                        "Hãy trả lời trực tiếp câu hỏi hiện tại của khách hàng dựa trên thông tin đã tra cứu ở trên."
                    )
                    try:
                        retry_route = router.execute(
                            lambda cand, reduce_ctx: self._invoke_direct_rag(
                                model=cand.get_model(),
                                team_id=team_id,
                                composed_prompt=(
                                    f"{_build_reduced_prompt()}\n\n"
                                    "# SỬA LỖI TRẢ LỜI\n"
                                    "Không lặp lại câu chào hay tự giới thiệu. "
                                    "Hãy trả lời trực tiếp câu hỏi hiện tại của khách hàng dựa trên thông tin đã tra cứu ở trên."
                                    if reduce_ctx
                                    else corrective_prompt
                                ),
                                history_messages=history_messages[-4:] if reduce_ctx else history_messages,
                                clean_question=clean_question,
                                sources=sources,
                                seen_source_ids=seen_source_ids,
                                retrieved_docs=retrieved_docs,
                                prompt_already_grounded=True,
                                diagnostics_out=llm_diag,
                            ),
                            require_tools=False,
                        )
                        retried = retry_route.value
                        if retried and not self._is_pure_greeting_or_intro_block(retried):
                            answer = retried
                            used_provider = retry_route.provider_name
                            used_model = retry_route.model_name
                            used_fallback = used_fallback or retry_route.fallback_used
                    except Exception:
                        logger.exception(
                            "Direct RAG retry failed after degenerate greeting reply for team=%s conv=%s",
                            team_id,
                            clean_conv_id,
                        )

                if (
                    (greeting_already_sent or not is_brand_new)
                    and not self._is_pure_greeting_or_intro_block(answer)
                ):
                    answer = self._strip_redundant_greeting_prefix(answer)
                    answer = _strip_repeated_ai_intro(answer, clean_question)

            escalation_reason: EscalationReason | None = None
            esc_handoff_id: str | None = str(active_ho["id"]) if active_ho else None
            esc_handoff_status: str | None = str(active_ho["status"]) if active_ho else None
            if answer:
                answer, escalation_reason = parse_escalation_marker(answer)
                if escalation_reason == REASON_UNCERTAIN and _should_suppress_uncertain_escalation(
                    clean_question, turn_analysis, decision_res
                ):
                    logger.info(
                        "Suppressing premature REASON_UNCERTAIN escalation for team=%s conv=%s",
                        team_id,
                        clean_conv_id,
                    )
                    escalation_reason = None

            if escalation_reason is not None:
                answer = ensure_escalation_notice(answer, escalation_reason)
                esc_related_prods: list[dict[str, Any]] = []
                if decision_res is not None and decision_res.matched_product is not None:
                    mp_e = decision_res.matched_product
                    esc_related_prods.append({"name": mp_e.name, "sku": mp_e.sku, "spec_unit": mp_e.spec_unit})
                elif pu_res is not None and pu_res.candidates:
                    for c_e in pu_res.candidates[:3]:
                        esc_related_prods.append({"name": c_e.name, "sku": c_e.sku, "spec_unit": c_e.spec_unit})
                esc_reason_label = (
                    "Khách hàng khiếu nại / sự cố đơn hàng"
                    if escalation_reason == REASON_COMPLAINT
                    else (
                        "Khách hàng yêu cầu gặp nhân viên hỗ trợ"
                        if escalation_reason == REASON_HUMAN_REQUEST
                        else f"Trợ lý AI chuyển tiếp nhân viên ({escalation_reason})"
                    )
                )
                if esc_handoff_id is None:
                    esc_handoff_id, esc_handoff_status = _create_fallback_handoff(
                        reason=esc_reason_label,
                        esc_reason=escalation_reason,
                        related_products=esc_related_prods,
                        confirmed_info=(decision_res.verified_facts[:4] if decision_res else []),
                        open_questions=(decision_res.missing_information[:4] if decision_res else []),
                        recent_rows_ctx=recent_rows,
                        draft_payload=(active_draft or {}).get("payload"),
                    )
                else:
                    try:
                        self.escalation_service.record_escalation(
                            team_id=team_id,
                            user_id=clean_user_id,
                            conversation_id=clean_conv_id,
                            reason=escalation_reason,
                            customer_message=clean_question,
                            recent_rows=recent_rows,
                            handoff_id=esc_handoff_id,
                            related_products=esc_related_prods,
                            draft_payload=(active_draft or {}).get("payload"),
                        )
                    except Exception:
                        logger.debug("Escalation record failed on active handoff", exc_info=True)

            if answer and self._is_truncated_reply(answer, llm_diag.get("finish_reason")):
                logger.warning(
                    "Detected truncated reply (model=%s finish_reason=%s reasoning_tokens=%s); retrying or falling back",
                    used_model,
                    llm_diag.get("finish_reason"),
                    llm_diag.get("reasoning_tokens"),
                )
                repaired_trunc = ""
                try:
                    alt_cands = [
                        c for c in router.select_candidates(require_tools=False)
                        if c.model_name != used_model
                    ]
                    if alt_cands:
                        alt_cand = alt_cands[0]
                        alt_diag: dict[str, Any] = {}
                        cand_reply = self._invoke_direct_rag(
                            model=alt_cand.get_model(),
                            team_id=team_id,
                            composed_prompt=grounded_prompt,
                            history_messages=history_messages[-6:],
                            clean_question=clean_question,
                            sources=sources,
                            seen_source_ids=seen_source_ids,
                            retrieved_docs=retrieved_docs,
                            prompt_already_grounded=True,
                            diagnostics_out=alt_diag,
                        )
                        if cand_reply and not self._is_truncated_reply(cand_reply, alt_diag.get("finish_reason")):
                            repaired_trunc = cand_reply
                            used_model = alt_cand.model_name
                            used_provider = alt_cand.provider_name
                            used_fallback = True
                            llm_diag.clear()
                            llm_diag.update(alt_diag)
                except Exception:
                    logger.warning("Truncation retry on fallback candidate failed", exc_info=True)
                answer = repaired_trunc or ResponseGuardrail.build_intent_aware_fallback(
                    intents=turn_analysis.intents,
                    decision=decision_res,
                    query=effective_query,
                )

            if not answer:
                answer = ResponseGuardrail.build_intent_aware_fallback(
                    intents=turn_analysis.intents,
                    decision=decision_res,
                    query=effective_query,
                )

            if decision_res is not None:
                is_safe, guarded_answer = ResponseDecisionEngine.validate_llm_reply(
                    answer, decision_res, query=effective_query
                )
                if not is_safe or guarded_answer != answer:
                    answer = guarded_answer

            # Fencing re-check: if a staff member accepted takeover while LLM was generating,
            # persist ONLY the customer message and suppress the AI reply.
            try:
                post_ho = self.handoff_service.get_active_handoff(
                    team_id,
                    clean_user_id,
                    clean_conv_id,
                )
            except Exception:
                post_ho = None
            if post_ho is not None and post_ho.get("status") == "accepted":
                saved_user = self.db.append_message(
                    team_id=team_id,
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    role="user",
                    content=clean_question,
                )
                _record_metric(
                    provider=used_provider,
                    model_name=used_model,
                    fallback_used=used_fallback,
                    error_type="handoff_takeover_suppressed",
                )
                return ChatResponse(
                    user_id=clean_user_id,
                    conversation_id=clean_conv_id,
                    team_id=team_id,
                    answer="",
                    sources=[],
                    escalated=True,
                    handoff_id=str(post_ho["id"]),
                    handoff_status="accepted",
                    handoff_taken_over=True,
                    created_at=saved_user["created_at"],
                )

            self.db.append_message(
                team_id=team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                role="user",
                content=clean_question,
            )
            saved_assistant = self.db.append_message(
                team_id=team_id,
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                role="assistant",
                content=answer,
            )

            if (
                self.semantic_cache is not None
                and self.semantic_cache.enabled
                and not is_phone_only
                and not is_order_confirm
                and not order_committed[0]
                and escalation_reason is None
                and active_draft is None
                and (
                    decision_res is None
                    or decision_res.decision not in {"ASK_CLARIFICATION", "PARTIAL_ANSWER", "HANDOFF"}
                )
            ):
                try:
                    st = semantic_team_state or self.db.get_team_state(team_id)
                    self.semantic_cache.store(
                        team_id=team_id,
                        knowledge_version=int(st["knowledge_version"]),
                        index_version=int(st["active_index_version"]),
                        question=cache_query_key,
                        answer=answer,
                        has_history_context=has_history_context,
                    )
                except Exception:
                    logger.debug("Semantic cache store error", exc_info=True)

            welcome_message = (
                self.settings.first_time_greeting_with_question_text
                if (is_brand_new and not greeting_already_sent)
                else None
            )
            # Update lightweight Stage 2 SessionState (TTL 45m)
            is_general_reset = (
                (
                    not turn_analysis.resolved_skus
                    and any(
                        it in {"privacy", "payment_legal_b2b"} for it in turn_analysis.intents
                    )
                )
                or (
                    decision_res is not None
                    and decision_res.decision == "ASK_CLARIFICATION"
                    and decision_res.matched_product is None
                    and not turn_analysis.resolved_skus
                )
            )
            quoted_fact: dict[str, Any] | None = None
            if decision_res is not None and decision_res.matched_product is not None:
                mp_q = decision_res.matched_product
                summary_txt = f"{mp_q.sku or mp_q.name}"
                if decision_res.computed_breakdown is not None:
                    bd_q = decision_res.computed_breakdown
                    summary_txt += f" SL={bd_q.purchased_quantity} Tổng={bd_q.total_payable_vnd:,}đ"
                quoted_fact = {
                    "sku": mp_q.sku or "",
                    "summary": summary_txt[:120],
                }
            next_active_skus = (
                [decision_res.matched_product.sku]
                if (
                    decision_res is not None
                    and decision_res.matched_product is not None
                    and decision_res.matched_product.sku
                )
                else (turn_analysis.resolved_skus if turn_analysis.resolved_skus else None)
            )
            if order_committed[0]:
                try:
                    _call_with_supported_kwargs(
                        self.context_manager.update_context,
                        team_id,
                        clean_user_id,
                        clean_conv_id,
                        clear_selected_product=True,
                        reset_consultation_needs=True,
                        pending_questions=[],
                        last_interaction_state="order_committed",
                    )
                except Exception:
                    logger.debug("Post-order context reset skipped", exc_info=True)
            _update_session_state(
                active_skus=None if (is_general_reset or order_committed[0]) else next_active_skus,
                clear_active_skus=(is_general_reset or order_committed[0]),
                customer_segment=turn_analysis.customer_segment,
                quoted_fact=quoted_fact,
                disclaimers_sent=(
                    decision_res.source_conflict_types
                    if (decision_res is not None and decision_res.source_conflict_types)
                    else None
                ),
                consultation_needs=(
                    None
                    if (is_general_reset or order_committed[0])
                    else (detected_consultation_needs or None)
                ),
                reset_consultation_needs=(is_general_reset or order_committed[0]),
            )

            _record_metric(
                provider=used_provider,
                model_name=used_model,
                fallback_used=used_fallback,
                error_type=used_error_type,
                order_status="confirmed" if order_committed[0] else None,
                calls_per_turn=turn_llm_calls,
                prompt_tokens=llm_diag.get("prompt_tokens"),
                completion_tokens=llm_diag.get("completion_tokens"),
                total_tokens=llm_diag.get("total_tokens"),
                system_prompt_tokens=(
                    llm_diag.get("system_prompt_tokens")
                    or _estimate_tokens(grounded_prompt)
                ),
                reasoning_tokens=llm_diag.get("reasoning_tokens"),
                finish_reason=llm_diag.get("finish_reason"),
            )
            return ChatResponse(
                user_id=clean_user_id,
                conversation_id=clean_conv_id,
                team_id=team_id,
                welcome_message=welcome_message,
                answer=answer,
                sources=sources,
                escalated=escalation_reason is not None,
                escalation_reason=escalation_reason,
                handoff_id=(esc_handoff_id if escalation_reason is not None else None),
                handoff_status=(esc_handoff_status if escalation_reason is not None else None),
                created_at=saved_assistant["created_at"],
            )
