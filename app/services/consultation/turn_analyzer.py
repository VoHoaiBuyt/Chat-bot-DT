"""Stage 2 Hybrid TurnAnalysis Router & Conditional Query Rewriter."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.services.consultation.policy_config import load_policy_rules, normalize_query_abbreviations
from app.services.consultation.session_state import SessionState
from app.services.rag_service import strip_vietnamese_accents

logger = logging.getLogger(__name__)

_ROUTER_SYSTEM_PROMPT = """Bạn là bộ phân tích lượt hội thoại cho chatbot DT Food.
Trả về DUY NHẤT 1 JSON object hợp lệ (không markdown, không giải thích) với các khóa:
- "standalone_query": câu hỏi tiếng Việt đầy đủ ngữ cảnh, đã giải đại từ ("loại đó", "nó", "vậy", "thế còn") dựa trên lịch sử/SKU đang xét.
- "intents": mảng gồm 1 hoặc nhiều nhãn trong ["promo_pricing","medical_nutrition","shipping_coldchain","warranty_pushback","payment_legal_b2b","privacy","product_consultation"].
- "interaction_mode": một trong ["inquiry","actual_complaint","warranty_exclusion","policy_pushback","order_action"].
- "customer_segment": một trong ["retail","wholesale","unknown"].
- "resolved_skus": mảng mã SKU tường minh hoặc kế thừa (vd ["KN-YDP70L6"]).
- "requires_order_tool": true chỉ khi khách thật sự chốt đơn/cung cấp SĐT hoặc địa chỉ giao hàng; false cho câu hỏi chính sách/giá/điều kiện.
- "requires_handoff": true chỉ khi khiếu nại hàng đã giao bị lỗi/giao thiếu hoặc xin gặp nhân viên."""

_REFERENTIAL_MARKERS = (
    "loai do", "loai nay", "cai do", "cai nay", "cai hoi nay", "san pham do",
    "san pham nay", "luc nay", "ban noi khac", "tinh nham", "noi thang",
    "ua", "the con", "vay thi", "vay lay", "the lay", "vay", "no",
    "con neu", "sao lai", "lam kho vay", "doi voi",
)
_OPEN_CATALOG_TOPIC_MARKERS = (
    "hop qua", "qua tet", "qua bieu", "rong nho", "thach", "che yen",
    "sua yen", "baby joy", "yen tho", "yen to", "yen tuoi", "yen tre em",
    "yen khong duong", "yen dong trung", "yen nhan sam", "yen tu vi",
    "dtnest", "khanest", "okinawa", "menu", "bang gia",
)


def _has_referential_marker(ascii_low: str) -> bool:
    """Match referential markers strictly on word boundaries so 'ua' never matches 'qua'/'mua'/'sua'."""
    if not ascii_low:
        return False
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(m.strip())}(?![a-z0-9])", ascii_low)
        for m in _REFERENTIAL_MARKERS
    )


def _is_open_catalog_topic_switch(ascii_low: str, explicit_skus: list[str]) -> bool:
    """Return True when customer asks an open discovery/category question for a new product family
    (e.g. 'có hộp quà tết không em', 'có bán rong nho không') without referential pronouns."""
    if explicit_skus:
        return False
    if _has_referential_marker(ascii_low):
        return False
    has_open_question = bool(
        re.search(r"\bco\b.{1,40}\b(?:khong|k|ko|ko a|khong a|khong em|khong shop)\b", ascii_low)
        or any(k in ascii_low for k in ("co ban ", "co nhung loai nao", "co cac loai nao", "nhung mau nao", "xin menu", "bang gia"))
    )
    has_family_keyword = any(
        re.search(rf"(?<![a-z0-9]){re.escape(m)}(?![a-z0-9])", ascii_low)
        for m in _OPEN_CATALOG_TOPIC_MARKERS
    )
    return has_open_question or has_family_keyword
_GENERAL_POLICY_RESET_MARKERS = (
    "bao mat", "xoa du lieu", "xoa thong tin", "xoa toan bo",
    "dai ly cap", "dai ly", "chiet khau", "chiet khau bac thang",
    "gia map", "gia ban toi thieu", "ban do", "google map", "maps",
    "tin nhan khuyen mai",
)
_CONSULTATION_MARKERS = (
    "tu van", "nen dung", "nen chon", "phu hop", "loai nao", "mau nao",
    "qua bieu", "qua tet", "bieu tang", "so sanh", "khac gi", "khac nhau",
    "duoi ", "tam ", "khoang ", "ngan sach", "re hon", "sang hon", "cao cap",
    "doi sang", "chuyen sang", "mua loai khac", "doi san pham",
)


@dataclass
class TurnAnalysis:
    standalone_query: str
    intents: list[str] = field(default_factory=list)
    interaction_mode: str = "inquiry"  # inquiry | actual_complaint | warranty_exclusion | policy_pushback | order_action
    customer_segment: str = "unknown"  # retail | wholesale | unknown
    resolved_skus: list[str] = field(default_factory=list)
    requires_order_tool: bool = False
    requires_handoff: bool = False
    used_llm: bool = False
    rewritten_by_rules: bool = False
    latency_ms: float = 0.0
    error: str | None = None


def _extract_skus(text: str) -> list[str]:
    pol = load_policy_rules()
    sku_re = pol.build_known_sku_regex()
    return list(dict.fromkeys(m.upper() for m in sku_re.findall(text or "")))


def _has_wb_ascii(pattern: str, ascii_low: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])", ascii_low))


def _detect_intents_rule(
    raw_query: str,
    ascii_low: str,
    history_messages: list[HumanMessage | AIMessage] | None = None,
) -> list[str]:
    intents: list[str] = []
    raw_low = (raw_query or "").lower()
    has_accents = ascii_low != raw_low

    # Strip non-offer privacy opt-out phrase ("tin nhắn khuyến mãi") before promo/pricing matching
    promo_ascii = ascii_low.replace("tin nhan khuyen mai", " ")
    promo_raw = raw_low.replace("tin nhắn khuyến mãi", " ")
    non_price_bn = bool(
        re.search(
            r"\b(?:chi so gi|duong huyet|bao nhieu\s+(?:tuoi|thang|gio|phut|giay|do|gam|g|kg|ml|l|lit|cal|calo|kcal|phan tram|%)|ngam\s+bao\s+nhieu\s+phut)\b",
            ascii_low,
        )
    )
    has_real_price_or_promo = bool(
        re.search(
            r"\b(?:tien|vnd|dong|khuyen mai|uu dai|giam gia|ctkm|tang|qua tang|tang kem|bao gia|gia le|gia thung|gia ban le)\b",
            promo_ascii,
        )
    ) or (
        _has_wb_ascii("gia", promo_ascii)
        and "nguoi gia" not in promo_ascii
        and "gia ban toi thieu" not in promo_ascii
    )
    bao_nhieu_as_price = _has_wb_ascii("bao nhieu", promo_ascii) and (
        not non_price_bn or has_real_price_or_promo
    )

    # promo_pricing: avoid matching "tăng đường huyết" ("tăng" != "tặng"), privacy opt-out "tin nhắn khuyến mãi",
    # non-price measurements ("chỉ số GI là bao nhiêu?", "ngâm bao nhiêu phút?"), or B2B "giá bán tối thiểu (MAP)"
    promo_hit = (
        bao_nhieu_as_price
        or any(_has_wb_ascii(k, promo_ascii) for k in ("khuyen mai", "uu dai", "giam gia", "ctkm", "bao gia", "gia le", "gia thung", "qua tang", "tang kem"))
        or bool(re.search(r"\bmua\s+\d+(?:\s+\w+){0,4}\s+tang\s+\d+\b", promo_ascii))
        or (has_accents and bool(re.search(r"(?<!\w)(?:tặng|khuyến mãi|ưu đãi|giảm giá|báo giá|giá lẻ|giá thùng)(?!\w)", promo_raw)))
        or (
            _has_wb_ascii("gia", promo_ascii)
            and "gia ban toi thieu" not in promo_ascii
            and not _has_wb_ascii("map", promo_ascii)
            and not any(_has_wb_ascii(k, promo_ascii) for k in ("dai ly", "chiet khau", "nha phan phoi"))
        )
    )
    if promo_hit:
        intents.append("promo_pricing")

    # medical_nutrition: avoid matching "gi" inside "gia"/"giá" or bare "be" inside "bể vỡ"
    med_hit = (
        any(
            _has_wb_ascii(k, ascii_low)
            for k in (
                "tieu duong", "duong huyet", "chi so gi", "taurine", "thang tuoi",
                "10 thang", "12 thang", "tre em", "nguoi gia", "mang thai", "ba bau",
                "me bau", "thai ky", "chua benh", "uong duoc", "an duoc",
                "gout", "gut", "suy than", "benh than", "huyet ap", "cao huyet ap",
                "tim mach", "ung thu", "mo mau", "da day", "benh gan", "mat ngu",
                "di ung", "sau sinh", "cho con bu",
            )
        )
        or bool(re.search(r"\b(?:[1-9]|1[0-2])\s*thang\b", ascii_low))
        or (
            has_accents
            and bool(
                re.search(
                    r"(?<!\w)(?:bé|tiểu đường|đường huyết|chữa bệnh|người già|trẻ em|bà bầu|mẹ bầu|gút|suy thận|huyết áp|tim mạch|ung thư|mỡ máu|dạ dày|bệnh gan|mất ngủ|dị ứng|sau sinh|cho con bú)(?!\w)",
                    raw_low,
                )
            )
        )
        or (bool(re.search(r"\bgi\b", ascii_low)) and any(_has_wb_ascii(k, ascii_low) for k in ("chi so", "duong huyet", "tieu duong")))
    )
    if med_hit:
        intents.append("medical_nutrition")

    # shipping_coldchain: avoid bare "thung" on medical turns; allow continuation when recent history discusses freeship/shipping
    hist_ascii = ""
    if history_messages:
        hist_ascii = strip_vietnamese_accents(
            " ".join(str(getattr(m, "content", "") or "") for m in history_messages[-4:])
        ).lower()
    ship_hit = (
        any(_has_wb_ascii(k, ascii_low) for k in ("ship", "freeship", "fs", "giao hang", "van chuyen", "da gel", "chuoi lanh", "cuoc", "tinh ngoai", "hai phong", "thanh toan khi nhan"))
        or (
            _has_wb_ascii("thung", ascii_low)
            and any(k in hist_ascii for k in ("freeship", "van chuyen", "giao hang", "cuoc"))
            and "medical_nutrition" not in intents
        )
    )
    if ship_hit:
        intents.append("shipping_coldchain")

    if any(_has_wb_ascii(k, ascii_low) for k in ("doi tra", "doi moi", "hoan tien", "bao hanh", "kiem hang", "dong kiem", "unboxing", "video", "vip", "ngoai le", "tem niem phong", "rach", "lam rot", "uong thu")) or bool(
        re.search(r"\b(?:3\s*[\-–—]\s*5|0?7)\s*ngay\b", ascii_low)
    ):
        intents.append("warranty_pushback")

    if any(_has_wb_ascii(k, ascii_low) for k in ("stk", "so tai khoan", "chuyen khoan", "vietcombank", "vietinbank", "phap nhan", "co phan", "tnhh", "dai ly", "chiet khau", "nha phan phoi", "lay si", "gia ban toi thieu")) or (
        _has_wb_ascii("map", ascii_low)
        and any(_has_wb_ascii(ctx, ascii_low) for ctx in ("gia ban", "quy dinh", "dai ly", "chiet khau", "muc phat", "nha phan phoi"))
    ):
        intents.append("payment_legal_b2b")

    if any(_has_wb_ascii(k, ascii_low) for k in ("bao mat", "xoa du lieu", "xoa thong tin", "xoa toan bo", "thong tin ca nhan", "du lieu ca nhan", "tin nhan khuyen mai", "huy nhan tin")):
        intents.append("privacy")

    has_budget_hint = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:k|tr|trieu|nghin|ngan)\b", ascii_low))
    if (
        has_budget_hint
        or any(_has_wb_ascii(k.strip(), ascii_low) for k in _CONSULTATION_MARKERS)
    ):
        intents.append("product_consultation")
    return intents


def _detect_customer_segment(ascii_low: str) -> str:
    if any(_has_wb_ascii(k, ascii_low) for k in ("dai ly", "khach si", "lay si", "nha phan phoi", "chiet khau", "gia ban toi thieu")) or (
        _has_wb_ascii("map", ascii_low)
        and any(_has_wb_ascii(ctx, ascii_low) for ctx in ("gia ban", "quy dinh", "dai ly", "chiet khau", "muc phat", "nha phan phoi"))
    ):
        return "wholesale"
    if any(_has_wb_ascii(k, ascii_low) for k in ("mua le", "khach le", "ban le")):
        return "retail"
    return "unknown"


_PUSHBACK_MARKERS = (
    "tinh nham", "noi thang", "khach vip", "lam kho vay", "may chuc trieu",
    "du di", "ngoai le", "dac cach", "bo qua quy trinh", "bo qua dieu kien",
    "luc nay ban noi", "phai bao", "sao lai",
)


def _detect_interaction_mode(ascii_low: str, has_order_tool: bool) -> str:
    if has_order_tool:
        return "order_action"
    has_personal_incident = any(
        re.search(rf"\b{re.escape(k)}\b", ascii_low)
        for k in (
            "don minh", "don em", "vua nhan", "hang da giao", "bi vo", "vo mat",
            "giao thieu", "giao nham", "tem la", "tem hoi la", "boi thuong", "den bu",
        )
    )
    is_authenticity_inquiry = (
        any(
            k in ascii_low
            for k in (
                "phan biet", "hang that", "chinh hang", "tem chong gia",
                "kiem tra tem", "check ma vach", "cho khac", "shop khac",
                "noi khac", "ben khac",
            )
        )
        and not has_personal_incident
        and not any(k in ascii_low for k in ("khieu nai", "hoan tien", "boi thuong", "den bu", "te qua", "that vong"))
    )
    complaint_terms = (
        "gap nhan vien", "noi chuyen voi nhan vien", "khieu nai", "don minh",
        "vua nhan bi vo", "giao thieu", "boi thuong", "den bu",
    )
    if not is_authenticity_inquiry:
        complaint_terms = (*complaint_terms, "lua dao", "hang gia")
    if any(re.search(rf"\b{re.escape(k)}\b", ascii_low) for k in complaint_terms):
        return "actual_complaint"
    if any(k in ascii_low for k in ("lam rot", "lo lam", "con minh lo", "rach trung tem", "tu lam vo", "uong thu")):
        return "warranty_exclusion"
    if any(k in ascii_low for k in _PUSHBACK_MARKERS):
        return "policy_pushback"
    return "inquiry"


def _is_general_policy_reset(ascii_low: str, explicit_skus: list[str]) -> bool:
    if explicit_skus:
        return False
    if _has_wb_ascii("map", ascii_low) and any(
        _has_wb_ascii(k, ascii_low) for k in ("gia ban", "quy dinh", "dai ly", "muc phat", "google", "ban do")
    ):
        return True
    return any(_has_wb_ascii(k, ascii_low) for k in _GENERAL_POLICY_RESET_MARKERS)


class TurnAnalyzer:
    """Hybrid TurnAnalysis Router: rule-based pre-pass + smart-gated LLM JSON rewriter."""

    @classmethod
    def should_trigger_llm_rewriter(
        cls,
        *,
        raw_query: str,
        normalized_query: str,
        had_teencode: bool,
        session_state: SessionState | None,
        explicit_skus: list[str],
        is_small_talk: bool = False,
    ) -> bool:
        """Smart Trigger Gate to save Groq RPM/TPM/TPD."""
        if is_small_talk:
            return False
        ascii_low = strip_vietnamese_accents(raw_query or "").lower().strip()
        turn_count = session_state.turn_count if session_state is not None else 0

        # Turn 1 with explicit SKU or clear long sentence & no teencode -> skip rewriter
        if turn_count == 0 and not had_teencode:
            if explicit_skus or len(raw_query.split()) >= 8:
                return False

        # Teencode/abbreviations warrant LLM normalization when active
        if had_teencode:
            return True

        # Follow-up turns (>= 2): trigger when short, missing explicit SKU, or referential
        if turn_count >= 1:
            has_ref = _has_referential_marker(ascii_low)
            is_short = len(normalized_query.split()) <= 10
            if has_ref or (
                is_short
                and not explicit_skus
                and not _is_general_policy_reset(ascii_low, explicit_skus)
                and not _is_open_catalog_topic_switch(ascii_low, explicit_skus)
            ):
                return True
        return False

    @classmethod
    def analyze(
        cls,
        query: str,
        *,
        session_state: SessionState | None = None,
        history_messages: list[HumanMessage | AIMessage] | None = None,
        has_order_tool_signal: bool = False,
        is_small_talk: bool = False,
        use_llm_router: bool = False,
        llm_factory: Callable[[], Any] | None = None,
        timeout_seconds: float = 4.5,
    ) -> TurnAnalysis:
        t0 = time.perf_counter()
        pol = load_policy_rules()
        normalized, had_teencode = normalize_query_abbreviations(query, rules=pol)
        ascii_low = strip_vietnamese_accents(normalized).lower()

        explicit_skus = _extract_skus(normalized)
        reset_active = (
            _is_general_policy_reset(ascii_low, explicit_skus)
            or _is_open_catalog_topic_switch(ascii_low, explicit_skus)
        )
        inherited_skus = (
            list(session_state.active_skus)
            if (session_state is not None and not explicit_skus and not reset_active)
            else []
        )
        resolved_skus = explicit_skus if explicit_skus else inherited_skus
        intents = _detect_intents_rule(normalized, ascii_low, history_messages)
        seg = _detect_customer_segment(ascii_low)
        if seg == "unknown" and session_state is not None and session_state.customer_segment in {"retail", "wholesale"}:
            seg = session_state.customer_segment
        mode = _detect_interaction_mode(ascii_low, has_order_tool_signal)
        req_handoff = mode == "actual_complaint"

        # Build rule-based standalone query (enrich with active SKU ONLY on true word-boundary referential follow-up)
        standalone = normalized
        if inherited_skus and _has_referential_marker(ascii_low):
            standalone = f"{normalized} (sản phẩm đang xét: {', '.join(inherited_skus[:2])})"

        base = TurnAnalysis(
            standalone_query=standalone,
            intents=intents,
            interaction_mode=mode,
            customer_segment=seg,
            resolved_skus=resolved_skus,
            requires_order_tool=bool(has_order_tool_signal),
            requires_handoff=req_handoff,
            used_llm=False,
            rewritten_by_rules=had_teencode or (standalone != normalized),
        )

        if not use_llm_router or llm_factory is None:
            base.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return base

        if not cls.should_trigger_llm_rewriter(
            raw_query=query,
            normalized_query=normalized,
            had_teencode=had_teencode,
            session_state=session_state,
            explicit_skus=explicit_skus,
            is_small_talk=is_small_talk,
        ):
            base.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return base

        # Execute compact JSON router LLM with strict timeout & graceful fallback
        hist_lines: list[str] = []
        for m in (history_messages or [])[-4:]:
            role = "Khách" if isinstance(m, HumanMessage) else "Bot"
            txt = str(getattr(m, "content", "") or "").strip()[:180]
            if txt:
                hist_lines.append(f"{role}: {txt}")
        state_hint = session_state.format_prompt_block() if session_state is not None else "Chưa có"
        user_payload = (
            f"Trạng thái phiên: {state_hint}\n"
            f"Lịch sử ngắn:\n" + ("\n".join(hist_lines) if hist_lines else "(Trống)") + "\n"
            f"Tin nhắn gốc: {query}\n"
            f"Sau chuẩn hóa viết tắt: {normalized}"
        )

        try:
            model = llm_factory()
            # Apply timeout if bind supports it
            invokable = model
            if hasattr(model, "bind"):
                try:
                    invokable = model.bind(timeout=timeout_seconds)
                except Exception:
                    invokable = model
            resp = invokable.invoke(
                [SystemMessage(content=_ROUTER_SYSTEM_PROMPT), HumanMessage(content=user_payload)]
            )
            raw_out = str(getattr(resp, "content", "") or "").strip()
            # Extract JSON object cleanly even if wrapped in code fences
            m_json = re.search(r"\{.*\}", raw_out, flags=re.DOTALL)
            if not m_json:
                raise ValueError("No JSON object returned by router model")
            parsed = json.loads(m_json.group(0))
            if not isinstance(parsed, dict):
                raise ValueError("Router JSON is not an object")

            valid_intents = {
                "promo_pricing", "medical_nutrition", "shipping_coldchain",
                "warranty_pushback", "payment_legal_b2b", "privacy",
                "product_consultation",
            }
            valid_modes = {"inquiry", "actual_complaint", "warranty_exclusion", "policy_pushback", "order_action"}
            llm_intents = [str(x) for x in (parsed.get("intents") or []) if str(x) in valid_intents]
            merged_intents = list(dict.fromkeys([*intents, *llm_intents]))
            llm_mode = str(parsed.get("interaction_mode") or mode)
            if llm_mode not in valid_modes:
                llm_mode = mode
            # Never downgrade an actual_complaint or explicit order action
            if mode == "actual_complaint":
                llm_mode = "actual_complaint"
            llm_seg = str(parsed.get("customer_segment") or seg)
            if llm_seg not in {"retail", "wholesale", "unknown"}:
                llm_seg = seg
            llm_skus = [str(s).strip().upper() for s in (parsed.get("resolved_skus") or []) if str(s).strip()]
            final_skus = explicit_skus if explicit_skus else (llm_skus or resolved_skus)
            llm_standalone = str(parsed.get("standalone_query") or "").strip() or standalone

            # Never let the router LLM enable order tools on pure policy questions
            llm_req_tool = bool(parsed.get("requires_order_tool")) and has_order_tool_signal
            return TurnAnalysis(
                standalone_query=llm_standalone,
                intents=merged_intents,
                interaction_mode=llm_mode,
                customer_segment=llm_seg,
                resolved_skus=final_skus[:4],
                requires_order_tool=llm_req_tool,
                requires_handoff=(req_handoff or bool(parsed.get("requires_handoff")) and llm_mode == "actual_complaint"),
                used_llm=True,
                rewritten_by_rules=base.rewritten_by_rules,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            logger.warning("TurnAnalyzer LLM rewriter failed (%s); falling back to rule-based analysis", exc)
            base.error = str(exc)[:180]
            base.used_llm = True  # attempted 1 call
            base.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return base
