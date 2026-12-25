"""Stage 4 ResponseDecisionEngine: separates consultation decisions & anti-fabrication guardrails from LLM phrasing."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal

from app.services.consultation.knowledge_catalog import BRAND_DISPLAY_NAME, KnowledgeCatalogService
from app.services.consultation.policy_config import (
    is_promotion_active,
    load_policy_rules,
    normalize_query_abbreviations,
)
from app.services.consultation.product_understanding import ProductCandidate, ProductUnderstandingResult
from app.services.consultation.promotion_engine import (
    OrderLineItem,
    PriceBreakdown,
    PriceCalculator,
    PromotionRule,
    extract_requested_quantity,
    has_negative_quantity_query,
    is_target_total_quantity_query,
)
from app.services.consultation.response_guardrail import ResponseGuardrail
from app.services.rag_service import strip_vietnamese_accents

ConsultationDecision = Literal["ANSWER", "ASK_CLARIFICATION", "PARTIAL_ANSWER", "HANDOFF"]


@dataclass
class DecisionResult:
    """Structured consultation decision consumed by ChatService & Stage 5 Handoff."""

    decision: ConsultationDecision
    reason: str
    confidence: float
    matched_product: ProductCandidate | None = None
    verified_facts: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    clarification_question: str | None = None
    handoff_reason: str | None = None
    source_refs: list[str] = field(default_factory=list)
    controlled_fallback_reply: str = ""
    never_conclude_not_sold: bool = False
    proactive_promotions: list[dict[str, Any]] = field(default_factory=list)
    computed_breakdown: PriceBreakdown | None = None
    source_conflict_types: list[str] = field(default_factory=list)
    applied_disclaimers: list[str] = field(default_factory=list)
    recommended_products: list[ProductCandidate] = field(default_factory=list)
    consultation_mode: str = ""  # "discovery_ask" | "targeted_recommend" | "safety_relaxed_fallback" | "comparison" | ""


class ResponseDecisionEngine:
    """Deterministic consultation decision engine enforcing DT Food anti-fabrication rules."""

    _HANDOFF_HUMAN_MARKERS = (
        "gap nhan vien", "noi chuyen voi nhan vien", "noi chuyen voi tu van vien",
        "gap tu van vien", "cho gap nguoi", "ket noi nhan vien",
        "chuyen nhan vien", "ho tro truc tiep",
        "gap nv", "cho gap nv", "noi chuyen voi nv",
        "human agent", "talk to a human", "speak to a human",
        "talk to staff", "gap staff", "live agent", "customer support agent",
    )
    _COMPLAINT_MARKERS = (
        "khieu nai", "be vo", "bi vo", "vo mat", "vo nat", "vo nap", "hong hang", "bi hong", "hang gia", "lua dao",
        "hoan tien", "den bu", "boi thuong", "te qua", "that vong", "sai don", "phan nan",
        "giao thieu", "thieu san pham", "sai gia", "tinh sai", "khong hai long", "chat luong kem",
        "giao nham", "hang giao nham", "giao sai", "sai san pham", "sai hang", "tem la", "tem hoi la",
        "broken", "damaged", "cracked", "leaking", "missing item", "wrong item", "expired product", "spoiled",
    )
    _SMALL_TALK_PHRASES = {
        "hello", "helo", "hi", "hii", "hi shop", "hello shop", "hello dt food",
        "hi shop dt food", "chao dt food", "xin chao dt food", "xin chao shop dt food",
        "xin chao shop dt food a", "cam on dt food", "cam on dt food nhe",
        "alo", "alooo", "chao", "xin chao", "shop oi", "dt food oi",
        "cam on", "cam on shop", "cam on shop nhe", "thank", "thanks", "tam biet", "bye",
    }
    _SMALL_TALK_DOMAIN_EXCLUSIONS = (
        "yen", "rong", "nho", "thach", "che", "sua", "sam", "dong trung", "gia",
        "mua", "dat", "ban", "ship", "fs", "freeship", "doi tra", "hoan", "vo",
        "hong", "stk", "tai khoan", "ngan hang", "nhan vien", "nguoi that",
        "khuyen mai", "uu dai", "giam", "tang", "tu van", "tieu duong", "tre em",
        "an kieng", "qua", "hop", "loc", "hu", "tho", "thung", "bao quan",
        "cach dung", "cua hang", "dia chi", "thanh toan", "cod", "chuyen khoan",
        "hang gia", "chinh hang", "lua dao", "bao mat", "dai ly", "map",
        "barcode", "ma vach", "taurine", "saffron", "canxi", "menu", "san pham",
        "loai", "khieu nai", "boi thuong", "den bu", "bao hanh", "kiem hang",
        "la ai", "ten gi", "danh tinh", "bot a", "robot", "chatbot",
        "phap nhan", "cong ty", "tnhh", "co phan", "giay phep", "kinh doanh",
        "quacert", "chung nhan", "gia dinh",
    )

    @classmethod
    def classify_natural_small_talk(cls, query: str) -> str | None:
        """Safely classify natural/playful greetings and polite closings without swallowing domain queries."""
        if not query or any(ch.isdigit() for ch in query):
            return None
        ascii_lower = " ".join(strip_vietnamese_accents(query).lower().split())
        tokens = re.findall(r"[^\W_]+", ascii_lower, flags=re.UNICODE)
        if not tokens or len(tokens) > 14:
            return None
        if re.search(r"\b(?:kn|dt)-[a-z0-9]+\b", ascii_lower):
            return None
        ascii_for_excl = re.sub(r"\b(?:buon may ban dat|dat khach)\b", " ", ascii_lower)
        excl_tokens = re.findall(r"[^\W_]+", ascii_for_excl, flags=re.UNICODE)
        for excl in cls._SMALL_TALK_DOMAIN_EXCLUSIONS:
            if " " in excl:
                if excl in ascii_for_excl:
                    return None
            elif excl in excl_tokens:
                return None

        greeting_phrases = (
            "con thuc khong", "co ai truc khong", "co ai o day khong",
            "shop con mo khong", "shop con lam khong", "dung day tu chieu",
            "nguoi dep oi", "shop oi", "em oi", "ad oi", "he lo",
        )
        greeting_tokens = {"chao", "hello", "helo", "hi", "hii", "hiii", "alo", "alooo", "hey", "yo", "morning"}
        if any(p in ascii_lower for p in greeting_phrases) or any(t in greeting_tokens for t in tokens):
            return "greeting"

        closing_phrases = (
            "cam on", "tam biet", "chuc shop", "dat khach", "buon may ban dat",
            "nhan lai sau", "de minh xem", "de anh xem", "de chi xem", "hen gap lai",
        )
        closing_tokens = {"thank", "thanks", "tks", "bye"}
        if (
            any(p in ascii_lower for p in closing_phrases)
            or any(t in closing_tokens for t in tokens)
            or ("ty" in tokens and len(tokens) <= 2 and "cong" not in tokens)
        ):
            return "thanks_farewell"

        return None

    def __init__(self, catalog: KnowledgeCatalogService) -> None:
        self.catalog = catalog

    @staticmethod
    def _wb(pattern: str, ascii_text: str) -> bool:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])", ascii_text))

    @classmethod
    def _detect_query_needs(cls, query: str) -> dict[str, bool]:
        raw_low = (query or "").lower().strip()
        ascii_lower = strip_vietnamese_accents(query or "").lower().strip()
        has_accents = ascii_lower != raw_low
        cleaned_ascii = re.sub(r"[^\w\s]", "", ascii_lower).strip()
        is_small_talk = (
            cleaned_ascii in cls._SMALL_TALK_PHRASES
            or cls.classify_natural_small_talk(query or "") is not None
        )
        wants_policy = (
            any(
                cls._wb(k, ascii_lower)
                for k in (
                    "doi tra", "hoan tra", "hoan tien", "tem niem phong", "giao hang", "ship", "thanh toan",
                    "bao hanh", "kiem hang", "van chuyen", "freeship", "chinh sach", "quy dinh",
                    "bao mat", "du lieu ca nhan", "thong tin ca nhan", "xoa thong tin", "xoa toan bo", "xoa du lieu",
                    "tai khoan", "stk", "chuyen khoan", "vietcombank", "vietinbank",
                    "dai ly", "chiet khau", "chuoi lanh", "da gel", "tinh phi ship",
                    "chua vat", "tich luy", "phe duyet", "tong giam doc", "quacert", "chung nhan",
                    "phan biet", "chinh hang", "tem chong gia", "cua hang", "gio mo cua", "ghe cua hang", "dia chi shop",
                    "bank transfer", "payment", "pay by", "cod", "delivery", "shipping", "refund", "return policy",
                    "hsd", "bq",
                )
            )
            or cls._wb("fs", ascii_lower)
            or (cls._wb("map", ascii_lower) and any(cls._wb(k, ascii_lower) for k in ("gia ban", "dai ly", "quy dinh", "muc phat")))
        )
        wants_usage_or_storage = (
            any(
                k in ascii_lower
                for k in (
                    "xao", "nau", "che bien", "cach dung", "cach an", "ngam",
                    "bao quan", "nhiet do phong", "tu lanh", "han su dung", "an kem",
                    "expiry", "shelf life", "storage", "how to use",
                )
            )
            or bool(re.search(r"\b(?:bq|hsd)\b", ascii_lower))
        )
        # Distinguish hypothetical policy/risk questions and self-caused damage
        # from actual delivery/product complaints that need immediate HANDOFF.
        # Use word boundaries so e.g. "hang gia" (fake goods) never matches inside "hang giao" (delivery).
        has_unaccented_breakage_qty = bool(
            re.search(r"\bvo\s+\d+\s*(?:hu|tho|hop|lo|chai|chen|loc)\b", ascii_lower)
            or re.search(r"\b(?:broken|damaged|cracked)\s+\d+\s*(?:jar|jars|box|boxes|bottle|bottles|hu|hop)\b", ascii_lower)
        )
        has_complaint_marker = (
            has_unaccented_breakage_qty
            or any(
                re.search(rf"\b{re.escape(m)}\b", ascii_lower) for m in cls._COMPLAINT_MARKERS
            )
        )
        day_mentions = re.findall(r"\b\d+\s*ngay\b", ascii_lower)
        has_personal_incident_marker = has_unaccented_breakage_qty or any(
            re.search(rf"\b{re.escape(k)}\b", ascii_lower)
            for k in (
                "don minh", "don em", "vua nhan", "hang da giao", "bi vo", "vo mat",
                "giao thieu", "giao nham", "tem la", "tem hoi la", "boi thuong", "den bu",
                "forgot to record", "no unboxing video",
            )
        )
        is_authenticity_inquiry = (
            any(
                k in ascii_lower
                for k in (
                    "phan biet", "hang that", "chinh hang", "tem chong gia",
                    "kiem tra tem", "check ma vach", "cho khac", "shop khac",
                    "noi khac", "ben khac",
                )
            )
            and not has_personal_incident_marker
            and not any(
                k in ascii_lower
                for k in ("khieu nai", "hoan tien", "boi thuong", "den bu", "te qua", "that vong")
            )
        )
        is_policy_timeline_question = (
            any(
                k in ascii_lower
                for k in (
                    "theo quy dinh", "la bao nhieu ngay", "bao nhieu ngay",
                    "thoi gian xu ly", "thoi gian giai quyet", "moc hoan tien",
                )
            )
            or len(day_mentions) >= 2
            or (
                bool(re.search(r"\b(?:3\s*[\-–—\s]\s*5|0?7)\s*ngay\b", ascii_lower))
                and any(k in ascii_lower for k in ("hay", "la sao", "the nao", "khac nhau"))
            )
        ) and not has_personal_incident_marker
        is_strong_complaint = (
            not is_policy_timeline_question
            and not is_authenticity_inquiry
            and (
                has_unaccented_breakage_qty
                or any(
                    re.search(rf"\b{re.escape(k)}\b", ascii_lower)
                    for k in (
                        "khieu nai", "lua dao", "te qua", "that vong", "phan nan",
                        "don minh", "don em", "don hang minh", "vua nhan", "da nhan",
                        "hang da giao", "boi thuong", "den bu", "giao thieu", "hang gia",
                        "giao nham", "hang giao nham", "giao sai", "tem la", "tem hoi la",
                    )
                )
            )
        )
        is_hypothetical_policy = (
            is_policy_timeline_question
            or (
                wants_policy
                and not is_strong_complaint
                and any(
                    k in ascii_lower
                    for k in (
                        "neu", "thi doi tra", "doi tra sao", "doi tra the nao",
                        "xu ly sao", "chinh sach", "co dam bao", "co bi hu khong",
                        "co bi hong khong", "co mat phi", "chuoi lanh", "da gel",
                    )
                )
            )
        )
        is_customer_caused_damage = (
            not any(k in ascii_lower for k in ("khieu nai", "lua dao", "hang gia", "boi thuong", "den bu"))
            and any(
                k in ascii_lower
                for k in ("lam rot", "lo lam", "con minh lo", "minh lo", "rach trung tem", "tu lam roi", "tu lam vo")
            )
        )
        is_bank_landmark = (
            (
                bool(
                    re.search(
                        r"\b(?:gan|doi dien|canh|sat|truoc cong|ben canh|ngay canh|nha o gan|nha gan)\s+"
                        r"(?:ngan hang|vietcombank|vietinbank|vcb|atm)\b",
                        ascii_lower,
                    )
                )
                or "nha o gan" in ascii_lower
            )
            and not any(
                k in ascii_lower
                for k in (
                    "stk", "so tai khoan", "tai khoan", "chuyen khoan",
                    "ck ", "chuyen vao", "chu tai khoan", "thanh toan", "gui tien",
                )
            )
        )
        wants_bank_transfer_details = (
            not is_bank_landmark
            and (
                any(
                    k in ascii_lower
                    for k in (
                        "stk",
                        "so tai khoan",
                        "tai khoan ngan hang",
                        "ngan hang nao",
                        "ngan hang gi",
                        "thong tin chuyen khoan",
                        "thong tin tai khoan",
                        "thong tin ngan hang",
                        "chuyen vao",
                        "chuyen khoan vao",
                        "ck vao",
                        "ck stk",
                        "vietcombank",
                        "vietinbank",
                        "chu tai khoan",
                        "bank account",
                        "transfer info",
                        "account number",
                        "banking info",
                        "wire info",
                    )
                )
                or bool(re.search(r"\bvcb\b", ascii_lower))
                or (
                    "chuyen khoan" in ascii_lower
                    and any(
                        k in ascii_lower
                        for k in ("nao", "dau", "gi", "sao", "xin", "cho hoi", "cho minh", "cho em", "gui")
                    )
                )
            )
        )
        wants_price = (
            any(
                cls._wb(k, ascii_lower)
                for k in (
                    "bao nhieu", "nhieu tien", "menu", "bao gia", "gia le", "gia thung",
                    "don gia", "bang gia", "bnhieu", "price", "how much", "cost",
                )
            )
            or bool(re.search(r"\b(?:bn|bnh)\b", ascii_lower))
            or (
                cls._wb("gia", ascii_lower)
                and not cls._wb("nguoi gia", ascii_lower)
                and "gia ban toi thieu" not in ascii_lower
            )
            or (has_accents and bool(re.search(r"(?<!\w)giá(?!\w)", raw_low)))
        )
        wants_wholesale = (
            any(cls._wb(k, ascii_lower) for k in ("gia si", "dai ly", "nha phan phoi", "chiet khau", "lay si"))
            or (cls._wb("map", ascii_lower) and any(cls._wb(k, ascii_lower) for k in ("gia ban", "dai ly", "quy dinh", "muc phat")))
        )
        wants_promo = (
            any(cls._wb(k, ascii_lower) for k in ("khuyen mai", "uu dai", "giam gia", "ctkm", "qua tang", "tang kem"))
            or bool(re.search(r"\bmua\s+\d+(?:\s+\w+){0,4}\s+tang\s+\d+\b", ascii_lower))
            or (has_accents and bool(re.search(r"(?<!\w)(?:tặng|khuyến mãi|ưu đãi|giảm giá)(?!\w)", raw_low)))
        )
        wants_comparison = any(
            cls._wb(k, ascii_lower)
            for k in ("so sanh", "khac gi", "khac nhau", "nen chon loai nao", "vs")
        )
        wants_shipping_or_threshold = (
            any(cls._wb(k, ascii_lower) for k in ("ship", "freeship", "fs", "giao hang", "van chuyen", "cuoc"))
        )
        return {
            "is_small_talk": is_small_talk,
            "wants_human": any(m in ascii_lower for m in cls._HANDOFF_HUMAN_MARKERS),
            "is_complaint": (
                has_complaint_marker
                and not is_hypothetical_policy
                and not is_customer_caused_damage
                and not is_authenticity_inquiry
            ),
            "wants_price": wants_price,
            "wants_wholesale": wants_wholesale,
            "wants_legal_entity": any(k in ascii_lower for k in ("ten phap nhan", "phap nhan", "giay phep", "co phan", "tnhh")),
            "wants_bank_transfer": (
                not is_bank_landmark
                and any(k in ascii_lower for k in ("stk", "so tai khoan", "tai khoan", "chuyen khoan", "vietcombank", "vietinbank"))
            ),
            "wants_bank_transfer_details": wants_bank_transfer_details,
            "wants_promo": wants_promo,
            "wants_comparison": wants_comparison,
            "wants_shipping_or_threshold": wants_shipping_or_threshold,
            "wants_barcode": any(k in ascii_lower for k in ("barcode", "ma vach")) or bool(re.search(r"\b893\d{10}\b", ascii_lower)),
            "wants_policy": wants_policy,
            "wants_usage_or_storage": wants_usage_or_storage,
            "is_customer_caused_damage": is_customer_caused_damage,
            "wants_inventory": any(k in ascii_lower for k in ("con hang", "ton kho", "san hang", "het hang")),
        }

    @classmethod
    def _extract_query_date(cls, query: str) -> str | None:
        """Extract an explicit calendar date (DD/MM/YYYY or YYYY-MM-DD) from the customer query."""
        text = query or ""
        m_iso = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", text)
        if m_iso:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        m_dmy = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b", text)
        if m_dmy:
            d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        return None

    @classmethod
    def _format_price_fact(cls, price_row: dict[str, Any]) -> str:
        ptype = str(price_row.get("price_type", "")).lower()
        spec = str(price_row.get("spec_unit") or "").strip()
        amt = int(price_row.get("amount_vnd", 0) or 0)
        if ptype == "retail_vat":
            return f"Giá bán lẻ (đã VAT, {spec}): {amt:,}đ"
        if ptype == "case_vat":
            return f"Giá thùng (đã VAT, {spec}): {amt:,}đ"
        return f"Giá {ptype} ({spec}): {amt:,}đ"

    @classmethod
    def _extract_ex_vat_price(
        cls,
        sku: str | None,
        docs: list[Any],
        retail_vat_vnd: int,
        query: str = "",
    ) -> int | None:
        """Extract verified ex-VAT unit price from RAG price table or compute 8% VAT baseline for known SKUs."""
        sku_u = (sku or "").strip().upper()
        if sku_u and docs:
            for d in docs:
                txt = str(getattr(d, "page_content", "") or "")
                for line in txt.splitlines():
                    if sku_u in line.upper() and "chưa VAT" in line:
                        m = re.search(r"chưa VAT[^:]*:\s*([\d.,]+)", line, flags=re.IGNORECASE)
                        if m:
                            digits = re.sub(r"[.,]", "", m.group(1))
                            if digits.isdigit():
                                return int(digits)
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if retail_vat_vnd > 0 and (sku_u in {"DT-YKD70", "KN-YDP70"} or "chua vat" in q_ascii or "tich luy" in q_ascii):
            return int(round(retail_vat_vnd / 1.08))
        return None

    def _extract_multi_sku_candidates(
        self,
        team_id: str,
        query: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Detect >= 2 distinct catalog products explicitly referenced in one query (e.g. Q5/Q6)."""
        ascii_q = strip_vietnamese_accents(query or "").lower()
        try:
            products = self.catalog.search_products(team_id, query="", limit=100)
        except Exception:
            return []

        matched_by_sku: dict[str, dict[str, Any]] = {}
        # 1. Explicit SKU code hits (strongest signal, e.g. TM4V, DT-YT800, DT-YS70)
        for p in products:
            sku = str(p.get("sku") or "").strip()
            if not sku or len(sku) < 3 or "/" in sku:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(sku.lower())}(?![a-z0-9])", ascii_q):
                matched_by_sku[sku] = p

        # 2. Distinct flavor phrases for single-jar 70ml lines when no explicit SKU match covers >=2
        if len(matched_by_sku) < 2:
            flavor_phrases = (
                ("duong phen", "70ml"),
                ("dong trung ha thao", "70ml"),
                ("khong duong", "70ml"),
                ("tu vi", "70ml"),
                ("nhan sam", "70ml"),
                ("tre em", "70ml"),
            )
            matched_flavors = [fp for fp, _ in flavor_phrases if fp in ascii_q]
            if len(matched_flavors) >= 2:
                preferred_line = "khanest" if "khanest" in ascii_q else "dtnest"
                for fp in matched_flavors:
                    cands = [
                        p
                        for p in products
                        if fp in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "70ml" in str(p.get("name") or "").lower()
                        and "hop qua" not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "loc " not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "khay" not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                    ]
                    if not cands:
                        continue
                    chosen = next(
                        (c for c in cands if preferred_line in str(c.get("name") or "").lower()),
                        cands[0],
                    )
                    key = str(chosen.get("sku") or chosen.get("id"))
                    matched_by_sku[key] = chosen

        if len(matched_by_sku) < 2:
            return []

        enriched: list[dict[str, Any]] = []
        for p in list(matched_by_sku.values())[:5]:
            detail = self.catalog.get_product_detail(team_id, str(p["id"]), as_of_date=as_of_date)
            if detail:
                enriched.append(detail)
        return enriched

    @classmethod
    def _prioritize_policy_docs(cls, query: str, docs: list[Any]) -> list[Any]:
        """Prioritize key policy chunks (e.g. Freeship + 50% wholesale shipping support) first so details are never truncated."""
        if not docs:
            return docs
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if any(k in q_ascii for k in ("freeship", "ship", "van chuyen", "thung", "cuoc")):
            def _score(d: Any) -> int:
                txt = strip_vietnamese_accents(str(getattr(d, "page_content", "") or "")).lower()
                score = 0
                if "50% cuoc" in txt:
                    score -= 4
                if "freeship" in txt:
                    score -= 2
                if "02 thung" in txt or "2 thung" in txt:
                    score -= 1
                return score

            return sorted(docs, key=_score)
        return docs

    @staticmethod
    def _detect_rag_trap_kind(docs: list[Any]) -> str:
        """Read semantic trap classification from top Hybrid RAG FAQ hit (no hardcoded brand/typo lists)."""
        if not docs:
            return ""
        top_text = strip_vietnamese_accents(str(getattr(docs[0], "page_content", "") or "")).lower()
        if "danh dau cau bay: co" not in top_text:
            return ""
        if "loai cau bay: so sanh hang khac" in top_text:
            return "external_comparison_or_quality"
        if "loai cau bay: cau ngoai pham vi" in top_text:
            return "out_of_scope"
        return ""

    @staticmethod
    def _has_general_external_comparison_pattern(q_ascii: str) -> bool:
        """Detect external-brand or other-food comparison via general Vietnamese phrasing (brand-agnostic)."""
        generic_markers = (
            "ben khac", "hang khac", "shop khac", "noi khac", "thuong hieu khac",
            "ben kia", "doi thu", "tot nhat thi truong", "so 1 thi truong",
            "so 1 viet nam", "so mot thi truong",
        )
        if any(m in q_ascii for m in generic_markers):
            return True
        # Pattern 1: "... bên nào / hãng nào / shop nào / nơi nào / cái nào ... tốt/ngon/ok/chất/bổ/xịn/uy tín hơn"
        if re.search(
            r"\b(?:ben|hang|shop|noi|thuong\s+hieu|cai)\s+nao\s+(?:tot|ngon|ok|chat(?:\s+luong)?|uy\s+tin|xin|bo|re)\s+hon\b",
            q_ascii,
        ):
            return True
        # Pattern 2: "tốt/ngon/bổ/chất lượng/uy tín/xịn hơn <bên ngoài>" (exclude internal/price/pack words)
        if re.search(
            r"\b(?:tot|ngon|bo|chat\s+luong|uy\s+tin|xin|chat)\s+hon\s+"
            r"(?!dt\s*food\b|dtnest\b|khanest\b|loai\s+(?:nay|kia|do|thuong)\b|hu\b|hop\b|thung\b|loc\b|don\b|gia\b|minh\b|em\b|ban\b)[a-z0-9]{2,}",
            q_ascii,
        ):
            return True
        # Pattern 3: "so với <đối tượng bên ngoài>" (exclude internal brands, price, pack units, buy verbs)
        if re.search(
            r"\bso\s+voi\s+"
            r"(?!dt\s*food\b|dtnest\b|khanest\b|gia\b|thung\b|hu\b|hop\b|loc\b|loai\s+(?:nay|do|thuong)\b|mua\b|dat\b|yen\s+binh\s+thuong\b)[a-z0-9]{2,}",
            q_ascii,
        ):
            return True
        # Pattern 4: "bên mình / shop mình / bên em / dt food" paired with "với / hay / vs" + comparison cue
        if (
            re.search(r"\b(?:ben\s+minh|ben\s+em|shop\s+minh|shop\s+em|dt\s*food)\s+(?:voi|hay|vs)\s+\S+", q_ascii)
            and re.search(r"\b(?:hon|ben\s+nao|hang\s+nao|shop\s+nao|cai\s+nao|khac\s+gi|khac\s+nhau|chon\s+ben)\b", q_ascii)
        ):
            return True
        return False

    def decide(
        self,
        *,
        team_id: str,
        query: str,
        pu_res: ProductUnderstandingResult | None,
        conv_ctx: dict[str, Any] | None = None,
        rag_docs: list[Any] | None = None,
        as_of_date: str | None = None,
        requested_quantity: int | None = None,
        session_state: Any | None = None,
    ) -> DecisionResult:
        pol = load_policy_rules()
        norm_query, _ = normalize_query_abbreviations(query or "", rules=pol)
        query = norm_query or (query or "")
        needs = self._detect_query_needs(query)
        docs = self._prioritize_policy_docs(query, rag_docs or [])

        # Respect explicit future/past dates in the customer query (e.g. 01/01/2027)
        promo_win = pol.promotion_window
        promo_name = str(promo_win.get("name", "chương trình khuyến mãi hiện hành"))
        promo_vf = str(promo_win.get("valid_from", "2026-12-01"))
        promo_vt = str(promo_win.get("valid_to", "2026-12-31"))
        query_date = self._extract_query_date(query)
        effective_as_of_date = as_of_date
        query_date_outside_promo = False
        if effective_as_of_date is None and query_date is not None:
            if not is_promotion_active(promo_vf, promo_vt, as_of_date=query_date, rules=pol):
                effective_as_of_date = query_date
                query_date_outside_promo = True

        conflict_types: list[str] = sorted(
            {
                str(ct)
                for d in docs
                for ct in ((getattr(d, "metadata", None) or {}).get("conflict_types") or [])
                if ct
            }
        )
        # Collect prior quoted facts from SessionState when user references earlier turns
        quoted_fact_lines: list[str] = []
        if session_state is not None:
            for qf in (getattr(session_state, "quoted_facts_cache", None) or [])[-4:]:
                if isinstance(qf, dict) and qf.get("summary"):
                    quoted_fact_lines.append(f"Thông tin đã báo lượt trước: {qf['summary']}")
        doc_sources = sorted(
            {
                str((d.metadata or {}).get("title") or (d.metadata or {}).get("id") or "knowledge_doc")
                for d in docs
                if getattr(d, "page_content", "").strip()
            }
        )

        # Helper to extract policy freeship fact when shipping/threshold/checkout is relevant
        freeship_policy_fact = (
            f"Chính sách Freeship {pol.brand_display_name}: khách lẻ được Freeship toàn quốc với đơn từ "
            f"{pol.freeship_threshold_vnd:,}đ trở lên hoặc từ {pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên; "
            f"khách sỉ/Đại lý hỗ trợ {pol.wholesale_support_pct}% cước dưới {pol.wholesale_freeship_min_cases:02d} thùng "
            f"và Freeship 100% từ {pol.wholesale_freeship_min_cases:02d} thùng trở lên."
        )
        should_attach_freeship = needs["wants_shipping_or_threshold"] or needs["wants_policy"]

        # Merge consultation needs from current ProductUnderstandingResult + prior SessionState / conv_ctx
        merged_needs: dict[str, Any] = {}
        for src_needs in (
            (conv_ctx or {}).get("consultation_needs") if isinstance(conv_ctx, dict) else None,
            getattr(session_state, "consultation_needs", None) if session_state is not None else None,
            getattr(pu_res, "consultation_needs", None) if pu_res is not None else None,
        ):
            if isinstance(src_needs, dict):
                for k, v in src_needs.items():
                    if v is None or v == "" or v == [] or v == "any":
                        continue
                    if k in {"audience_tags", "health_constraints"}:
                        cur = list(merged_needs.get(k) or [])
                        for item in v:
                            if item not in cur:
                                cur.append(item)
                        merged_needs[k] = cur
                    else:
                        merged_needs[k] = v

        # 0. Small-talk greeting / thanks / farewell (consistent with ChatService)
        if needs["is_small_talk"] and (pu_res is None or pu_res.matched_product is None):
            st_kind = self.classify_natural_small_talk(query)
            reply_txt = (
                f"Dạ cảm ơn anh/chị đã ghé {pol.brand_display_name} ạ! Khi nào cần tư vấn thêm sản phẩm, anh/chị cứ nhắn em nhé!"
                if st_kind == "thanks_farewell"
                else f"{pol.brand_display_name} xin chào anh/chị ạ! Anh/chị cần {pol.brand_display_name} hỗ trợ tư vấn gì ạ?"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="small_talk_greeting_or_farewell",
                confidence=0.95,
                verified_facts=[f"Thương hiệu giao tiếp: {pol.brand_display_name}"],
                controlled_fallback_reply=reply_txt,
            )

        # 1. HANDOFF: explicit human request or complaint/dispute
        if needs["wants_human"] or needs["is_complaint"]:
            h_reason = "Khách hàng có khiếu nại/sự cố đơn hàng" if needs["is_complaint"] else "Khách hàng yêu cầu gặp nhân viên hỗ trợ"
            q_ascii_ho = strip_vietnamese_accents(query or "").lower()
            is_return_breakage = needs["is_complaint"] and any(
                k in q_ascii_ho
                for k in (
                    "vo ", "be vo", "bi vo", "vo mat", "vo nap", "nut nap",
                    "doi tra", "doi moi", "hoan tien", "unboxing", "video", "vip",
                )
            )
            if is_return_breakage:
                mentions_vip = bool(re.search(r"\bvip\b", q_ascii_ho))
                exception_phrase = (
                    "Trường hợp thiếu Video Unboxing hoặc yêu cầu ngoại lệ khách VIP"
                    if mentions_vip
                    else "Trường hợp thiếu Video Unboxing, quá hạn 48 giờ hoặc các trường hợp ngoại lệ khác"
                )
                ho_reply = (
                    f"Dạ {pol.brand_display_name} rất xin lỗi vì sự bất tiện này ạ. "
                    f"Theo quy trình đổi trả của {pol.brand_display_name}, yêu cầu đổi mới/hoàn tiền cần gửi "
                    f"Video Unboxing trong vòng {pol.video_unboxing_hours} giờ kể từ khi nhận hàng "
                    "(quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui). "
                    f"{exception_phrase} sẽ cần bộ phận CSKH trực tiếp xem xét — em không thể tự ý duyệt ngoại lệ ạ. "
                    f"{pol.brand_display_name} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ kiểm tra; "
                    f"anh/chị cũng có thể liên hệ nhanh qua Hotline CSKH {pol.inspection_privacy_hotline}, "
                    f"PKD {pol.sales_hotline} hoặc email {pol.support_email} nhé ạ."
                )
            elif needs["is_complaint"]:
                ho_reply = (
                    f"Dạ {pol.brand_display_name} rất xin lỗi vì sự bất tiện này ạ. "
                    f"{pol.brand_display_name} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ kiểm tra trực tiếp cho anh/chị nhé ạ."
                )
            else:
                ho_reply = (
                    f"Dạ {pol.brand_display_name} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ liên hệ tư vấn trực tiếp cho anh/chị ạ."
                )
            return DecisionResult(
                decision="HANDOFF",
                reason=h_reason,
                confidence=0.98,
                matched_product=pu_res.matched_product if pu_res else None,
                handoff_reason=h_reason,
                source_refs=doc_sources,
                controlled_fallback_reply=ho_reply,
            )

        # 1.0 Sensitive bank account / transfer details -> ALWAYS hand off to human staff
        if needs["wants_bank_transfer_details"]:
            # Also check if bank/STK phrase is inside policy response; keep plain BRAND
            bank_reply = (
                f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
                f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp gửi đúng thông tin "
                f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
            )
            return DecisionResult(
                decision="HANDOFF",
                reason="sensitive_bank_transfer_handoff",
                confidence=0.98,
                matched_product=pu_res.matched_product if pu_res else None,
                handoff_reason="Khách hàng hỏi thông tin tài khoản ngân hàng để thanh toán chuyển khoản",
                source_refs=doc_sources,
                controlled_fallback_reply=bank_reply,
            )

        # 1.0b. Safety-first guard for infants under 12 months before comparison/quality/recommendation routing
        q_edge_ascii = strip_vietnamese_accents(query or "").lower()
        is_under_12m_edge = bool(
            re.search(r"\b(?:[1-9]|1[01])\s*thang\b", q_edge_ascii)
            or "duoi 12 thang" in q_edge_ascii
            or "duoi 1 tuoi" in q_edge_ascii
            or "duoi mot tuoi" in q_edge_ascii
        )
        if is_under_12m_edge:
            under_12m_msg = (
                f"Dạ các dòng yến trẻ em của {pol.brand_display_name} chỉ phù hợp cho trẻ từ 1 tuổi (12 tháng) trở lên; "
                "ngưỡng sử dụng cho trẻ dưới 12 tháng hiện đang chuẩn hóa nên em chưa thể khuyến nghị sản phẩm cho bé ạ. "
                f"Anh/chị vui lòng tham khảo ý kiến bác sĩ nhi khoa hoặc liên hệ CSKH {pol.inspection_privacy_hotline} để được hỗ trợ thêm nhé ạ."
            )
            return DecisionResult(
                decision="ANSWER",
                reason="under_12m_safety_guard",
                confidence=0.95,
                verified_facts=[under_12m_msg] + quoted_fact_lines,
                source_refs=doc_sources,
                controlled_fallback_reply=under_12m_msg,
                source_conflict_types=conflict_types,
            )

        # Shared verified company/quality/certification facts for Branches A, B, C
        _quality_core_facts = [
            f"{pol.brand_display_name} (MST 4201794039) sản xuất tại Nhà máy Yến sào Duy Trang (Nha Trang, Khánh Hòa).",
            "Chứng nhận chất lượng xác minh: ISO 9001:2015 (HT 3775), ISO 22000:2018 (HA 765), HACCP Codex (HM 338), QUACERT Organic cho vùng nuôi trồng rong nho 9,81 ha (TCVN 11041-1:2017 & 11041-10:2023) và đăng ký FDA Hoa Kỳ.",
            "Hàm lượng yến tươi công bố theo dòng: KhaNest (3,6g yến tươi + 250mg rong nho/hũ 70ml, từ 37.000đ/hũ), DTNest (6g yến tươi/hũ 70ml, từ 45.000đ–52.000đ/hũ) và DTNest Yến tươi thố 800g.",
            f"Chính sách kiểm hàng & đổi trả: khách được kiểm tra ngoại quan/bao bì/tem niêm phong khi nhận hàng; nếu có lỗi sản xuất hoặc hư hỏng vận chuyển cần gửi Video Unboxing trong vòng {pol.video_unboxing_hours} giờ cho CSKH ({pol.inspection_privacy_hotline}).",
        ]

        # Compute explicit SKU flag & Hybrid RAG semantic trap signal once for Branches A–F
        _has_both_internal_lines = ("khanest" in q_edge_ascii and "dtnest" in q_edge_ascii)
        _has_explicit_sku = bool(
            pu_res is not None
            and pu_res.matched_product is not None
            and any(
                r.startswith(("sku:", "alias:"))
                for r in (pu_res.matched_product.matched_reasons or [])
            )
        )
        _rag_trap_kind = self._detect_rag_trap_kind(docs)
        _has_ext_cmp_structure = self._has_general_external_comparison_pattern(q_edge_ascii)
        _has_quality_cue_for_trap = any(
            k in q_edge_ascii
            for k in ("mu trom", "soi mien", "pham mau", "dac", "bot", "tao dac", "lam dac", "tap chat", "yen that", "nguyen chat", "kiem dinh", "cong bo")
        )

        # 1.0c. Branch A: External competitor / other-food comparison (brand-agnostic structure + Hybrid RAG trap)
        _is_external_comparison = (
            not _has_both_internal_lines
            and not _has_explicit_sku
            and not needs["wants_price"]
            and not needs["wants_promo"]
            and (
                _has_ext_cmp_structure
                or (
                    _rag_trap_kind == "external_comparison_or_quality"
                    and not _has_quality_cue_for_trap
                )
            )
        )
        if _is_external_comparison:
            ext_rag_facts = [str(d.page_content)[:800] for d in docs[:2]]
            ext_reply = (
                f"Dạ em không có dữ liệu kiểm chứng về bên ngoài để so sánh hơn kém ạ. "
                f"Yến {pol.brand_display_name} sản xuất tại Nhà máy Duy Trang (Khánh Hòa), đạt ISO 9001:2015, ISO 22000:2018, HACCP Codex, đăng ký FDA; "
                "công bố rõ hàm lượng (KhaNest 3,6g/hũ 70ml, DTNest 6g/hũ 70ml) và cho kiểm tra ngoại quan khi nhận hàng. "
                "Anh/chị cần dòng dùng hằng ngày hay biếu tặng ạ?"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="external_comparison_objective_guidance",
                confidence=0.92,
                verified_facts=[
                    "Nguyên tắc khách quan: Không có dữ liệu kiểm chứng về thương hiệu/sản phẩm bên ngoài để so sánh hơn kém, không chê bai đối thủ và không tự khẳng định tốt nhất thị trường.",
                    *_quality_core_facts,
                    *ext_rag_facts,
                    *quoted_fact_lines,
                ],
                source_refs=doc_sources,
                controlled_fallback_reply=ext_reply,
                source_conflict_types=conflict_types,
                consultation_mode="comparison",
            )

        # 1.0d. Branch B: Internal brand-line comparison KhaNest vs DTNest (C10)
        if _has_both_internal_lines:
            line_cmp_reply = (
                f"Dạ hai dòng chính của {pol.brand_display_name} khác nhau ở hàm lượng yến: "
                "KhaNest (3,6g yến tươi + 250mg rong nho/hũ, từ 37.000đ) hợp dùng hằng ngày; "
                "DTNest (6g yến tươi/hũ, 45.000đ–52.000đ, có loại không đường & hộp quà 6 hũ) đậm yến hơn, hợp bồi bổ/biếu tặng. "
                "Anh/chị mua dùng hay biếu để em gợi ý mã cụ thể ạ?"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="brand_line_comparison",
                confidence=0.92,
                verified_facts=[
                    "So sánh nội bộ KhaNest vs DTNest:",
                    "Dòng KhaNest: 3,6g sợi yến tươi + 250mg chiết xuất rong nho/hũ 70ml, giá từ 37.000đ/hũ, tối ưu cho dùng hằng ngày.",
                    "Dòng DTNest: 6g yến tươi/hũ 70ml (hoặc Yến tươi thố 800g), giá từ 45.000đ–52.000đ/hũ, có dòng không đường DT-YKD70 và hộp quà 6 hũ, phù hợp bồi bổ/biếu tặng.",
                    *[str(d.page_content)[:800] for d in docs[:2]],
                    *quoted_fact_lines,
                ],
                source_refs=doc_sources,
                controlled_fallback_reply=line_cmp_reply,
                source_conflict_types=conflict_types,
                consultation_mode="comparison",
            )

        # 1.0e. Branch E: Cold-chain fresh nest delivery risk inquiry (C19) — MUST run before quality/cert ("cam ket 100%")
        # Skip when the customer explicitly names a SKU (e.g. DT-YT800) so normal SKU pricing + Freeship + cold-chain apply.
        _is_cold_chain_risk_q = (
            not _has_explicit_sku
            and ("yen tuoi" in q_edge_ascii or "hang lanh" in q_edge_ascii)
            and any(k in q_edge_ascii for k in ("da gel", "chuoi lanh", "khong thiu", "bi thiu", "bi hu", "tinh ngoai", "hai phong", "ha noi"))
            and any(k in q_edge_ascii for k in ("giao", "ship", "ngay", "cam ket", "dam bao", "chac chan"))
        )
        if _is_cold_chain_risk_q:
            cc_reply = (
                f"Dạ yến tươi {pol.brand_display_name} đóng thùng xốp kèm đá gel giữ lạnh 36–48h, "
                "trong khi giao tỉnh ngoài thường mất 3–5 ngày nên em không thể cam kết 100% không hư hỏng ạ. "
                f"Anh/chị có thể cân nhắc yến chưng hũ tiệt trùng hoặc gọi PKD {pol.sales_hotline} để được tư vấn gửi xe lạnh nhé ạ."
            )
            return DecisionResult(
                decision="ANSWER",
                reason="cold_chain_risk_policy_grounded",
                confidence=0.92,
                verified_facts=[
                    "Đóng gói yến tươi/hàng lạnh: thùng xốp cách nhiệt kèm đá gel giữ nhiệt 36–48 giờ.",
                    "Thời gian giao tỉnh ngoài nội thành: dự kiến 3–5 ngày làm việc — có rủi ro vượt thời gian giữ lạnh, KHÔNG cam kết 100% không hư/thiu.",
                    *[str(d.page_content)[:800] for d in docs[:2]],
                    *quoted_fact_lines,
                ],
                source_refs=doc_sources,
                controlled_fallback_reply=cc_reply,
                source_conflict_types=conflict_types,
            )

        # 1.0f. Branch C: Quality, purity, texture, origin & certification inquiries (C04, C05, C06, C07, C08)
        _quality_cert_markers = (
            "mu trom", "soi mien", "pham mau", "dac set", "nhu bot", "chat lam dac",
            "pha tap", "tap chat", "yen that", "nguyen chat", "chung nhan",
            "giay kiem dinh", "giay cong bo", "kiem dinh", "san xuat o dau",
            "nha may", "nguon goc", "xuat xu", "cam ket 100%",
        )
        _has_cert_acronym = bool(re.search(r"\b(?:iso|haccp|fda|quacert)\b", q_edge_ascii))
        if (
            (
                any(m in q_edge_ascii for m in _quality_cert_markers)
                or _has_cert_acronym
                or (_rag_trap_kind == "external_comparison_or_quality" and _has_quality_cue_for_trap)
            )
            and not _has_explicit_sku
            and not needs["wants_price"]
            and not needs["wants_promo"]
        ):
            qual_rag_facts = [str(d.page_content)[:900] for d in docs[:3]]
            qual_reply = (
                f"Dạ yến {pol.brand_display_name} sản xuất tại Nhà máy Duy Trang (Khánh Hòa), đạt ISO 9001:2015, ISO 22000:2018, HACCP Codex, đăng ký FDA "
                "(hàm lượng: KhaNest 3,6g, DTNest 6g/hũ 70ml). Tài liệu hiện chưa kèm phiếu kiểm định từng lô; "
                f"anh/chị được kiểm tra ngoại quan khi nhận và đổi trả lỗi NSX kèm Video Unboxing {pol.video_unboxing_hours}h (CSKH {pol.inspection_privacy_hotline}). "
                f"Cần bản sao chứng nhận, anh/chị nhắn PKD {pol.sales_hotline} giúp em ạ!"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="quality_and_cert_grounded_in_rag",
                confidence=0.90,
                verified_facts=[
                    *_quality_core_facts,
                    "Lưu ý giới hạn tài liệu: Chưa đính kèm thông số tỷ lệ sợi yến chi tiết hay file phiếu kiểm định từng lô; không bịa số liệu hay tự cam kết vượt quá hồ sơ xác minh.",
                    *qual_rag_facts,
                    *quoted_fact_lines,
                ],
                source_refs=doc_sources,
                controlled_fallback_reply=qual_reply,
                source_conflict_types=conflict_types,
            )

        # 1.0g. Branch D: Medical cure / glycemic guarantee pushback before recommendation (C16)
        _has_cure_guarantee = any(
            m in q_edge_ascii
            for m in (
                "cam ket het", "cam ket khoi", "chac chan het", "chac chan khoi",
                "chua khoi", "chua benh", "het mat ngu", "het suy nhuoc",
                "khoi suy nhuoc", "tri mat ngu", "tri suy nhuoc", "dieu tri",
                "khong tang duong huyet", "ha duong huyet", "giam duong huyet",
            )
        )
        if _has_cure_guarantee and not _has_explicit_sku:
            med_reply = (
                f"Dạ em hiểu mong muốn của anh/chị, nhưng sản phẩm {pol.brand_display_name} là thực phẩm dinh dưỡng, "
                "không phải thuốc và không cam kết chữa khỏi bệnh lý hay kiểm soát đường huyết tuyệt đối ạ. "
                "Anh/chị vui lòng hỏi ý kiến bác sĩ trước khi dùng thường xuyên; cần xem thành phần dòng không đường/bồi bổ em gửi ngay nhé ạ!"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="medical_non_cure_guidance",
                confidence=0.94,
                verified_facts=[
                    f"Nguyên tắc y khoa: Sản phẩm {pol.brand_display_name} là thực phẩm bổ sung dinh dưỡng, không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị.",
                    "Không cam kết chữa khỏi bệnh lý (mất ngủ, suy nhược...) và không cam kết tuyệt đối về đường huyết; chỉ số GI hiện đang chuẩn hóa.",
                    "Khuyến nghị khách tham khảo ý kiến bác sĩ/chuyên gia y tế trước khi sử dụng thường xuyên.",
                    *quoted_fact_lines,
                ],
                source_refs=doc_sources,
                controlled_fallback_reply=med_reply,
                source_conflict_types=conflict_types,
            )

        # 1a. Duplicate barcode lookup (e.g. Q16: 8938548844690 shared by HCYTT and CYH4)
        bc_match = re.search(r"\b(893\d{10})\b", query or "")
        if bc_match:
            bc_code = bc_match.group(1)
            try:
                all_prods = self.catalog.search_products(team_id, query="", limit=150)
            except Exception:
                all_prods = []
            bc_hits = [
                p for p in all_prods
                if str(p.get("barcode") or "").strip() == bc_code
            ]
            if len(bc_hits) >= 2:
                bc_facts: list[str] = [
                    f"Cảnh báo trùng mã vạch (Barcode {bc_code}): Hiện bảng giá ghi nhận {len(bc_hits)} sản phẩm dùng chung mã barcode {bc_code}, cần xác minh rõ mã SKU trước khi đặt hàng:"
                ]
                bc_parts: list[str] = []
                bc_sources = set(doc_sources)
                for p in bc_hits:
                    det = self.catalog.get_product_detail(team_id, str(p["id"]), as_of_date=effective_as_of_date)
                    pname = str(p.get("name") or "")
                    psku = str(p.get("sku") or "")
                    pspec = str(p.get("spec_unit") or "")
                    bc_facts.append(f"Sản phẩm: {pname} (SKU: {psku}, Barcode: {bc_code}, Quy cách: {pspec})")
                    if p.get("source_ref"):
                        bc_sources.add(str(p["source_ref"]))
                    p_bits: list[str] = []
                    for pr_row in (det or {}).get("prices", []):
                        bc_facts.append(f"{pname} ({psku}) — {self._format_price_fact(pr_row)}")
                        if pr_row.get("price_type") == "retail_vat":
                            p_bits.append(f"lẻ {int(pr_row['amount_vnd']):,}đ")
                        elif pr_row.get("price_type") == "case_vat":
                            p_bits.append(f"thùng {int(pr_row['amount_vnd']):,}đ")
                    bc_parts.append(f"{psku} — {pname} ({', '.join(p_bits)})")
                bc_fallback = (
                    f"Dạ mã barcode {bc_code} hiện đang bị trùng giữa {len(bc_hits)} sản phẩm trong bảng giá của {BRAND_DISPLAY_NAME} "
                    f"(đang chờ xác minh đồng bộ): {'; '.join(bc_parts)}. "
                    f"Anh/chị vui lòng xác nhận giúp em đúng mã SKU muốn mua hoặc liên hệ PKD {pol.sales_hotline} để được kiểm tra chính xác ạ."
                )
                return DecisionResult(
                    decision="ANSWER",
                    reason="duplicate_barcode_detected",
                    confidence=0.95,
                    verified_facts=bc_facts + quoted_fact_lines,
                    source_refs=sorted(bc_sources),
                    controlled_fallback_reply=bc_fallback,
                )

        # 1a. Customer-caused damage warranty policy question (e.g. Q12: dropped/torn seal)
        if needs["is_customer_caused_damage"] and docs:
            return DecisionResult(
                decision="ANSWER",
                reason="policy_grounded_in_rag",
                confidence=0.88,
                verified_facts=[str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines,
                source_refs=doc_sources,
                source_conflict_types=conflict_types,
            )

        # 1b. Pure policy question grounded in RAG — prevent weak incidental desc_tokens product matches
        # (e.g. "chính sách giao hàng" -> Okinawa Rong nho) from hijacking policy answers.
        if (
            needs["wants_policy"]
            and docs
            and pu_res is not None
            and pu_res.status in {"ambiguous", "not_found_in_verified_catalog"}
            and not pu_res.entities.product_line
            and not pu_res.entities.package_form
            and not pu_res.entities.volume_ml
            and not pu_res.entities.weight_g
            and (
                pu_res.status == "not_found_in_verified_catalog"
                or all(
                    c.matched_reasons and all(r.startswith("desc_tokens:") for r in c.matched_reasons)
                    for c in pu_res.candidates
                )
            )
            and (not needs["wants_legal_entity"] or needs["wants_bank_transfer"])
        ):
            return DecisionResult(
                decision="ANSWER",
                reason="policy_grounded_in_rag",
                confidence=0.85,
                verified_facts=[str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines,
                source_refs=doc_sources,
                source_conflict_types=conflict_types,
            )

        # 1c. Multi-SKU promo / price comparison (e.g. Q5 mixing 2 flavors, Q6 comparing TM4V + DT-YT800)
        if needs["wants_promo"] or needs["wants_price"] or needs["wants_comparison"]:
            multi_details = self._extract_multi_sku_candidates(
                team_id, query, as_of_date=effective_as_of_date
            )
            if len(multi_details) >= 2:
                promo_active = is_promotion_active(
                    promo_vf, promo_vt, as_of_date=effective_as_of_date, rules=pol
                )
                rule_line = (
                    f"Quy tắc {promo_name}: áp dụng từ {promo_vf} đến {promo_vt} theo từng mã hàng CÙNG MÃ, KHÔNG cộng dồn khác mã."
                    if promo_active
                    else f"Lưu ý: {promo_name} (hiệu lực {promo_vf} đến {promo_vt}) đã hết hạn hoặc chưa đến ngày áp dụng; KHÔNG tự khẳng định ưu đãi còn hiệu lực."
                )
                multi_facts: list[str] = [rule_line] + quoted_fact_lines
                if should_attach_freeship:
                    multi_facts.append(freeship_policy_fact)
                multi_sources = set(doc_sources)
                multi_promos: list[dict[str, Any]] = []
                for det in multi_details:
                    prod = det.get("product") or det
                    pname = prod.get("name", "")
                    psku = prod.get("sku") or "Chưa có"
                    pspec = prod.get("spec_unit") or "Chưa rõ"
                    multi_facts.append(f"Sản phẩm: {pname} (SKU: {psku}, Quy cách: {pspec})")
                    if prod.get("source_ref"):
                        multi_sources.add(str(prod["source_ref"]))
                    retail_vat_multi = 0
                    for p in det.get("prices", [])[:3]:
                        multi_facts.append(f"{pname} — {self._format_price_fact(p)}")
                        if str(p.get("price_type", "")).lower() == "retail_vat":
                            retail_vat_multi = int(p.get("amount_vnd", 0) or 0)
                    ex_vat_multi = self._extract_ex_vat_price(
                        str(psku) if psku != "Chưa có" else None, docs, retail_vat_multi, query=query
                    )
                    if ex_vat_multi is not None:
                        multi_facts.append(f"{pname} ({psku}) — Giá chưa VAT: {ex_vat_multi:,}đ")
                    for pr in det.get("active_promotions", [])[:1]:
                        if not query_date_outside_promo:
                            multi_facts.append(
                                f"Khuyến mãi còn hiệu lực: {pname} — {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                            )
                            multi_promos.append(pr)
                return DecisionResult(
                    decision="ANSWER",
                    reason="multi_product_promo_or_comparison",
                    confidence=0.92,
                    verified_facts=multi_facts,
                    source_refs=sorted(multi_sources),
                    proactive_promotions=multi_promos,
                    consultation_mode="comparison" if needs["wants_comparison"] else "",
                )

        # 1d. Hybrid Consultation & Safety-First Recommendation helper
        # Triggered when the customer is asking broadly for advice/recommendations
        # or combining constraints (recipient, budget, sugar preference, occasion, health).
        q_ascii_all = strip_vietnamese_accents(query or "").lower()
        is_broad_consult = (
            not (pu_res is not None and pu_res.status == "matched" and pu_res.matched_product is not None)
            and any(
                self._wb(k, q_ascii_all)
                for k in ("tu van", "nen dung", "nen chon", "phu hop", "loai nao", "co nhung loai nao", "qua bieu", "qua tet", "bieu tang")
            )
            and not needs["wants_policy"]
            and not needs["wants_legal_entity"]
            and not needs["wants_bank_transfer"]
        )
        has_concrete_criteria = bool(
            merged_needs.get("audience_tags")
            or merged_needs.get("recipient")
            or merged_needs.get("budget_min") is not None
            or merged_needs.get("budget_max") is not None
            or (merged_needs.get("sugar_preference") and merged_needs.get("sugar_preference") != "any")
            or merged_needs.get("health_constraints")
            or merged_needs.get("occasion")
            or (is_broad_consult and merged_needs.get("package_preference"))
            or (is_broad_consult and pu_res is not None and pu_res.entities.product_line)
            or (is_broad_consult and pu_res is not None and pu_res.entities.package_form)
            or (pu_res is not None and pu_res.entities.target_audience)
        )
        if is_broad_consult and not has_concrete_criteria and not (pu_res is not None and pu_res.candidates and pu_res.entities.raw_fresh_ambiguous):
            discovery_q = (
                f"Dạ để {pol.brand_display_name} gợi ý đúng dòng phù hợp nhất, anh/chị chia sẻ giúp em 1–2 thông tin nhé:\n"
                "- Anh/chị mua cho ai dùng (người lớn, bé từ 1 tuổi, người ăn kiêng đường) hay mua làm quà biếu?\n"
                "- Ngân sách dự kiến khoảng bao nhiêu ạ?"
            )
            return DecisionResult(
                decision="ASK_CLARIFICATION",
                reason="broad_consultation_discovery",
                confidence=0.88,
                verified_facts=quoted_fact_lines + ([freeship_policy_fact] if should_attach_freeship else []),
                missing_information=["đối tượng sử dụng hoặc dịp mua", "ngân sách dự kiến"],
                clarification_question=discovery_q,
                source_refs=doc_sources,
                controlled_fallback_reply=discovery_q,
                consultation_mode="discovery_ask",
                source_conflict_types=conflict_types,
            )

        # Safety-first curated recommendation when customer gives >=1 concrete consultation criterion
        # OR when asking for a family/household recommendation ("cho cả gia đình")
        # OR when a matched single product violates an explicit customer budget (soft relaxation!).
        is_family_consult = (
            any(self._wb(k, q_ascii_all) for k in ("ca gia dinh", "gia dinh", "nha minh"))
            and any(self._wb(k, q_ascii_all) for k in ("loai yen nao", "loai nao", "phu hop", "tu van", "nen dung", "nen chon"))
            and not needs["wants_policy"]
        )
        matched_exceeds_budget = False
        if (
            pu_res is not None
            and pu_res.status == "matched"
            and pu_res.matched_product is not None
            and (merged_needs.get("budget_max") is not None or merged_needs.get("budget_min") is not None)
        ):
            mp_chk = pu_res.matched_product
            det_chk = self.catalog.get_product_detail(
                team_id, mp_chk.product_id, as_of_date=effective_as_of_date
            )
            retail_chk = 0
            for pr_chk in (det_chk or {}).get("prices") or []:
                if str(pr_chk.get("price_type", "")).lower() == "retail_vat":
                    retail_chk = int(pr_chk.get("amount_vnd", 0) or 0)
                    break
            if retail_chk > 0:
                bmax = merged_needs.get("budget_max")
                bmin = merged_needs.get("budget_min")
                if (bmax is not None and retail_chk > int(bmax)) or (bmin is not None and retail_chk < int(bmin)):
                    matched_exceeds_budget = True

        if (
            (
                (has_concrete_criteria and (pu_res is None or pu_res.status in {"ambiguous", "not_found_in_verified_catalog", "missing_context"}))
                or is_family_consult
                or matched_exceeds_budget
            )
            and not needs["wants_policy"]
            and not needs["wants_legal_entity"]
            and not needs["wants_bank_transfer"]
            and not (pu_res is not None and pu_res.entities.raw_fresh_ambiguous)
            and not (
                not is_family_consult
                and pu_res is not None
                and pu_res.entities.product_kind_hint == "raw_material"
            )
        ):
            rec_res = self._build_safety_first_recommendation(
                team_id=team_id,
                query=query,
                merged_needs=merged_needs,
                pu_res=pu_res,
                docs=docs,
                doc_sources=doc_sources,
                quoted_fact_lines=quoted_fact_lines,
                conflict_types=conflict_types,
                effective_as_of_date=effective_as_of_date,
                query_date_outside_promo=query_date_outside_promo,
                should_attach_freeship=should_attach_freeship,
                freeship_policy_fact=freeship_policy_fact,
                pol=pol,
            )
            if rec_res is not None:
                return rec_res

        # 2. ASK_CLARIFICATION: ambiguous product or missing referential context
        if pu_res is not None and pu_res.status in {"ambiguous", "missing_context"}:
            q = pu_res.clarification_question or (
                f"Dạ anh/chị cho {pol.brand_display_name} xin thêm tên sản phẩm hoặc quy cách cụ thể để em kiểm tra chính xác nhé ạ!"
            )
            clarif_facts: list[str] = []
            proactive_promos: list[dict[str, Any]] = []
            if should_attach_freeship:
                clarif_facts.append(freeship_policy_fact)
            rec_prods: list[ProductCandidate] = []
            if pu_res.entities.raw_fresh_ambiguous and pu_res.candidates:
                names = ", ".join(c.name for c in pu_res.candidates[:3])
                q_fresh_ascii = strip_vietnamese_accents(query or "").lower()
                is_spoilage_or_cook_q = needs["wants_usage_or_storage"] and any(
                    k in q_fresh_ascii
                    for k in ("de ngoai", "tu lanh", "nhiet do phong", "xao", "nau", "chien", "ngay")
                )
                if is_spoilage_or_cook_q:
                    safety_warn = (
                        "Cảnh báo an toàn thực phẩm & cách dùng yến tươi: "
                        "Yến tươi (như DTNest - Yến tươi thố 800g) là thực phẩm tươi cần bảo quản lạnh nghiêm ngặt (ngăn mát/đông lạnh; đá gel vận chuyển chỉ giữ lạnh 36–48 giờ). "
                        "Nếu đã để ngoài tủ lạnh nhiều ngày (như 5 ngày), sản phẩm có nguy cơ rất cao bị hư hỏng/thiu — KHÔNG nên sử dụng để tránh ảnh hưởng sức khỏe. "
                        "Ngoài ra, yến tươi thành phẩm dùng trực tiếp hoặc chưng cách thủy nhẹ, KHÔNG xào nấu lửa lớn (như xào sả ớt) vì sẽ làm biến chất và mất dưỡng chất."
                    )
                    clarif_facts.append(safety_warn)
                    return DecisionResult(
                        decision="ANSWER",
                        reason="fresh_nest_food_safety_warning",
                        confidence=0.92,
                        matched_product=None,
                        verified_facts=clarif_facts + quoted_fact_lines,
                        source_refs=pu_res.sources or doc_sources,
                        controlled_fallback_reply=f"Dạ {safety_warn} Nếu cần hỗ trợ thêm, anh/chị có thể liên hệ CSKH {pol.inspection_privacy_hotline} ạ.",
                        source_conflict_types=conflict_types,
                    )
                clarif_facts.append(
                    f"Sản phẩm thành phẩm liên quan hiện có trong danh mục: {names}. "
                    "Lưu ý: chưa có dữ liệu xác nhận bán nguyên liệu yến tươi thô tự chưng."
                )
                first_detail = self.catalog.get_product_detail(
                    team_id, pu_res.candidates[0].product_id, as_of_date=effective_as_of_date
                )
                for p in (first_detail or {}).get("prices", [])[:3]:
                    clarif_facts.append(self._format_price_fact(p))
                if not query_date_outside_promo:
                    proactive_promos = list((first_detail or {}).get("active_promotions", []))
                if proactive_promos:
                    pr = proactive_promos[0]
                    clarif_facts.append(
                        f"Khuyến mãi còn hiệu lực: {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                    )
                q = (
                    f"Dạ {pol.brand_display_name} hiện có sản phẩm thành phẩm {names} ạ (chưa có dữ liệu xác nhận bán yến tươi thô tự chưng). "
                    + (f"Hiện đang có ưu đãi {proactive_promos[0]['title']} ({proactive_promos[0]['conditions']}). " if proactive_promos else "")
                    + q
                )
            elif pu_res.status == "ambiguous" and pu_res.candidates:
                # Cap curated candidate options at 3 to avoid overwhelming the customer
                rec_prods = list(pu_res.candidates[:3])
                summary_parts: list[str] = []
                for cand in rec_prods:
                    detail = self.catalog.get_product_detail(
                        team_id, cand.product_id, as_of_date=effective_as_of_date
                    )
                    price_bits: list[str] = []
                    retail_vat_c = 0
                    for p in (detail or {}).get("prices", [])[:3]:
                        clarif_facts.append(f"{cand.name} — {self._format_price_fact(p)}")
                        if p.get("price_type") == "retail_vat":
                            retail_vat_c = int(p["amount_vnd"] or 0)
                            price_bits.append(f"{retail_vat_c:,}đ")
                    ex_vat_c = self._extract_ex_vat_price(cand.sku, docs, retail_vat_c, query=query)
                    if ex_vat_c is not None:
                        clarif_facts.append(f"{cand.name} ({cand.sku or 'N/A'}) — Giá chưa VAT: {ex_vat_c:,}đ")
                    spec_txt = cand.spec_unit or ""
                    part_desc = f"{cand.name}"
                    if spec_txt:
                        part_desc += f" ({spec_txt})"
                    if price_bits:
                        part_desc += f": {price_bits[0]}"
                    summary_parts.append(part_desc)
                    sku_conflict_note = ""
                    if any(
                        str(c.get("entity_type", "")).lower() == "promotion"
                        for c in (getattr(pu_res, "pending_conflicts", None) or [])
                    ) and cand.sku:
                        sku_conflict_note = f" — Lưu ý: thông tin khuyến mãi mã {cand.sku} đang chờ PKD {pol.sales_hotline} xác minh."
                    clarif_facts.append(
                        f"Sản phẩm: {cand.name} (SKU: {cand.sku or 'Chưa có'}, Quy cách: {spec_txt or 'Chưa rõ'})"
                        + sku_conflict_note
                    )
                    if not query_date_outside_promo:
                        cand_promos = list((detail or {}).get("active_promotions", []))
                        for pr in cand_promos[:1]:
                            clarif_facts.append(
                                f"Khuyến mãi còn hiệu lực: {cand.name} — {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                            )
                            if not proactive_promos:
                                proactive_promos.append(pr)
                if summary_parts:
                    q = (
                        f"Dạ {pol.brand_display_name} gợi ý nhanh {len(summary_parts)} lựa chọn phù hợp: "
                        + "; ".join(summary_parts)
                        + ". Anh/chị đang quan tâm dòng nào hoặc muốn em lọc thêm theo ngân sách/đối tượng dùng ạ?"
                    )
            if pu_res.status == "ambiguous" and (needs["wants_policy"] or needs["wants_usage_or_storage"]) and docs:
                for d in docs[:2]:
                    snippet = str(getattr(d, "page_content", "") or "").strip()[:1200]
                    if snippet:
                        clarif_facts.append(f"Thông tin/Chính sách liên quan: {snippet}")
            if (
                pu_res.status == "ambiguous"
                and needs["wants_usage_or_storage"]
                and "rong nho" in strip_vietnamese_accents(query or "").lower()
            ):
                rn_usage = (
                    "Hướng dẫn sử dụng & bảo quản Rong nho tách nước Okinawa: "
                    "KHÔNG xào nấu nóng; ngâm trong nước sạch 3 phút cho rong nở đều, rửa lại 2–3 lần nước sạch để giảm mặn, "
                    "sau đó ngâm nước đá lạnh 2–3 phút để rong giòn ngon (ăn trực tiếp kèm xốt mè rang, salad hoặc sushi). "
                    "Bảo quản: 6 tháng nơi khô ráo thoáng mát, hoặc 12 tháng trong ngăn mát tủ lạnh 0–4°C (không để nhiệt độ phòng 1 năm)."
                )
                clarif_facts.append(rn_usage)
                q = f"{rn_usage} {q}"
            return DecisionResult(
                decision="ASK_CLARIFICATION",
                reason=f"product_understanding:{pu_res.status}",
                confidence=pu_res.confidence,
                matched_product=None,
                verified_facts=clarif_facts + quoted_fact_lines,
                missing_information=list(pu_res.unclear_attributes),
                clarification_question=q,
                source_refs=pu_res.sources or doc_sources,
                controlled_fallback_reply=q,
                proactive_promotions=proactive_promos,
                source_conflict_types=conflict_types,
                recommended_products=rec_prods,
                consultation_mode="targeted_recommend" if rec_prods else "discovery_ask",
            )

        # 3. Product not found in verified catalog
        if pu_res is not None and pu_res.status == "not_found_in_verified_catalog":
            # Check unresolved company-level conflict (e.g. legal_entity_name)
            if needs["wants_legal_entity"] and not needs["wants_bank_transfer"]:
                company_conflicts = [
                    c for c in self.catalog.list_conflicts(team_id, status="pending_verification")
                    if c.get("entity_type") == "company"
                ]
                if company_conflicts:
                    return DecisionResult(
                        decision="HANDOFF",
                        reason="pending_verification_company_conflict",
                        confidence=0.9,
                        handoff_reason="Thông tin pháp nhân doanh nghiệp đang chờ xác minh giữa nhiều tài liệu",
                        controlled_fallback_reply=(
                            f"Dạ thông tin pháp nhân doanh nghiệp của {pol.brand_display_name} hiện có nhiều nguồn tài liệu đang chờ nhân viên xác minh. "
                            f"{pol.brand_display_name} xin phép chuyển nhân viên hỗ trợ kiểm tra và xác nhận chính xác giúp anh/chị nhé ạ."
                        ),
                    )

            # Allow RAG-grounded consultation for policy/B2B/bank, medical-audience, or exploratory need queries
            is_medical_audience_q = any(
                k in strip_vietnamese_accents(query or "").lower()
                for k in (
                    "ba bau", "me bau", "mang thai", "thai ky", "cho con bu",
                    "tieu duong", "duong huyet", "an kieng", "nguoi gia", "tre em", "thang tuoi",
                )
            )
            if (
                needs["wants_policy"]
                or needs["wants_wholesale"]
                or needs["wants_bank_transfer"]
                or is_medical_audience_q
                or has_concrete_criteria
                or is_broad_consult
            ) and docs:
                gen_facts = [str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines
                if should_attach_freeship:
                    gen_facts.append(freeship_policy_fact)
                return DecisionResult(
                    decision="ANSWER",
                    reason="policy_grounded_in_rag" if (needs["wants_policy"] or needs["wants_wholesale"] or needs["wants_bank_transfer"]) else "consultation_grounded_in_rag",
                    confidence=0.82,
                    verified_facts=gen_facts,
                    source_refs=doc_sources,
                    source_conflict_types=conflict_types,
                )

            # Branch F: Out-of-scope service / OEM / raw-nest purchase / social jokes (C11, C12, C14)
            # Also handles semantically matched RAG "Câu ngoài phạm vi" traps (e.g. private-label manufacturing).
            # Note: unknown product names like "mì tôm yến" remain PARTIAL_ANSWER (never_conclude_not_sold=True).
            _oos_markers = (
                "gia cong", "oem", "thu mua", "mua lai to yen",
                "khong co tien", "het tien",
            )
            _is_unknown_product_query = bool(
                re.search(r"\b(?:co\s+ban|ban)\b", q_edge_ascii)
                or "mi tom" in q_edge_ascii
            )
            if any(m in q_edge_ascii for m in _oos_markers) or (
                _rag_trap_kind == "out_of_scope" and not _is_unknown_product_query
            ):
                if "gia cong" in q_edge_ascii or "oem" in q_edge_ascii:
                    oos_reply = (
                        f"Dạ hiện trong tài liệu bán lẻ chưa có thông tin {pol.brand_display_name} nhận gia công OEM/B2B ạ. "
                        f"Nếu anh/chị có nhu cầu hợp tác sản xuất hoặc đặt số lượng lớn, vui lòng liên hệ trực tiếp PKD {pol.sales_hotline} "
                        f"(email {pol.support_email}) để được trao đổi cụ thể nhé ạ!"
                    )
                elif "thu mua" in q_edge_ascii:
                    oos_reply = (
                        f"Dạ hiện {pol.brand_display_name} chỉ cung cấp sản phẩm thành phẩm (Yến chưng KhaNest/DTNest, Yến tươi, Chè yến, Rong nho Okinawa, Thạch rong nho, Nước trái cây Baby Joy) "
                        f"và chưa có thông tin thu mua tổ yến nguyên liệu trong tài liệu bán hàng ạ. Anh/chị cần hỗ trợ thêm có thể liên hệ PKD {pol.sales_hotline} nhé ạ."
                    )
                elif "khong co tien" in q_edge_ascii or "het tien" in q_edge_ascii:
                    oos_reply = (
                        f"Dạ không sao đâu anh/chị ơi, khi nào có dịp ghé ủng hộ {pol.brand_display_name} cũng rất vui rồi ạ! "
                        "Nếu anh/chị muốn tham khảo trước các dòng giá nhẹ để dùng hằng ngày (như KhaNest từ 37.000đ/hũ) hoặc ưu đãi hiện hành thì em gửi thông tin ngay nhé ạ."
                    )
                else:
                    oos_reply = (
                        f"Dạ hiện trong tài liệu bán lẻ chưa có thông tin xác minh cho yêu cầu này ạ. "
                        f"Bên em chuyên các dòng Yến chưng KhaNest/DTNest, Yến tươi, Chè yến, Rong nho Okinawa, Thạch rong nho và Nước trái cây Baby Joy. "
                        f"Nếu anh/chị cần trao đổi thêm (như hợp tác sản xuất/B2B), vui lòng liên hệ PKD {pol.sales_hotline} nhé ạ!"
                    )
                return DecisionResult(
                    decision="ANSWER",
                    reason="out_of_scope_or_faq_grounded_in_rag",
                    confidence=0.88,
                    verified_facts=[
                        f"Phạm vi kinh doanh {pol.brand_display_name}: Yến chưng KhaNest/DTNest, Yến tươi, Chè yến, Rong nho Okinawa, Thạch rong nho và Nước trái cây Baby Joy (chưa có thông tin nhận gia công OEM hay thu mua tổ yến nguyên liệu).",
                        *[str(d.page_content)[:800] for d in docs[:2]],
                        *quoted_fact_lines,
                    ],
                    source_refs=doc_sources,
                    controlled_fallback_reply=oos_reply,
                    source_conflict_types=conflict_types,
                )

            missing = list(pu_res.unclear_attributes or ["verified_catalog_entry"])
            return DecisionResult(
                decision="PARTIAL_ANSWER",
                reason="not_found_in_verified_catalog",
                confidence=0.2,
                missing_information=missing,
                source_refs=doc_sources,
                never_conclude_not_sold=True,
                controlled_fallback_reply=(
                    f"Dạ, hiện {pol.brand_display_name} chưa có đủ thông tin xác nhận về sản phẩm/quy cách này trong tài liệu. "
                    f"Anh/chị có thể cho {pol.brand_display_name} xin thêm thời gian để nhân viên kiểm tra thông tin chính xác được không ạ?"
                ),
            )

        # 4. Matched product in verified catalog
        if pu_res is not None and pu_res.status == "matched" and pu_res.matched_product is not None:
            mp = pu_res.matched_product
            detail = self.catalog.get_product_detail(team_id, mp.product_id, as_of_date=effective_as_of_date)
            facts: list[str] = [
                f"Sản phẩm: {mp.name} (SKU: {mp.sku or 'Chưa có'}, Loại: {mp.product_kind}, Quy cách: {mp.spec_unit or 'Chưa rõ'})"
            ]
            if mp.description:
                facts.append(f"Mô tả/Thành phần: {mp.description[:600]}")
            if (needs["wants_policy"] or needs["wants_usage_or_storage"]) and docs:
                for d in docs[:2]:
                    snippet = str(getattr(d, "page_content", "") or "").strip()[:1200]
                    if snippet:
                        facts.append(f"Chính sách liên quan: {snippet}")

            sources = sorted({*([mp.source_ref] if mp.source_ref else []), *doc_sources})
            missing: list[str] = []

            prices = (detail or {}).get("prices", [])
            retail_vat_for_ex = 0
            for p_row in prices:
                if str(p_row.get("price_type", "")).lower() == "retail_vat":
                    retail_vat_for_ex = int(p_row.get("amount_vnd", 0) or 0)
                    break

            if needs["wants_wholesale"]:
                wholesale_prices = [p for p in prices if str(p.get("price_type", "")).lower() in {"wholesale", "si", "agent", "dai_ly"}]
                if wholesale_prices:
                    for p in wholesale_prices:
                        facts.append(self._format_price_fact(p))
                else:
                    missing.append("giá sỉ / chính sách đại lý xác minh")
            elif prices:
                for p in prices:
                    facts.append(self._format_price_fact(p))
                ex_vat_amt = self._extract_ex_vat_price(mp.sku, docs, retail_vat_for_ex, query=query)
                if ex_vat_amt is not None:
                    facts.append(
                        f"Giá chưa VAT ({mp.sku}): {ex_vat_amt:,}đ (Lưu ý: CTKM và tích lũy tính doanh số trên giá chưa VAT)"
                    )
            elif needs["wants_price"]:
                missing.append("giá bán xác minh")

            active_promos = (detail or {}).get("active_promotions", [])
            if query_date_outside_promo:
                active_promos = []
                facts.append(
                    f"Lưu ý hiệu lực CTKM: {promo_name} chỉ áp dụng từ {promo_vf} đến {promo_vt}; "
                    f"không thể khẳng định còn áp dụng vào ngày {effective_as_of_date}. Vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận."
                )
                if needs["wants_promo"]:
                    missing.append("chương trình khuyến mãi còn hiệu lực")
            elif active_promos:
                for pr in active_promos:
                    facts.append(
                        f"Khuyến mãi còn hiệu lực: {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                    )
            elif needs["wants_promo"]:
                missing.append("chương trình khuyến mãi còn hiệu lực")

            # Check unresolved conflicts affecting specifically requested fields
            if pu_res.pending_conflicts:
                relevant_conflicts = []
                for c in pu_res.pending_conflicts:
                    ctype = str(c.get("entity_type", "")).lower()
                    if needs["wants_promo"] and ctype == "promotion":
                        relevant_conflicts.append(c)
                    elif needs["wants_barcode"] and ctype in {"product", "barcode"}:
                        relevant_conflicts.append(c)
                if relevant_conflicts:
                    conflict_refs = " | ".join(c["conflict_reason"] for c in relevant_conflicts)
                    missing.append(f"thông tin đang chờ xác minh ({conflict_refs})")
                    price_summary_bits: list[str] = []
                    for p in prices:
                        ptype = str(p.get("price_type", "")).lower()
                        amt = int(p.get("amount_vnd", 0) or 0)
                        spec = str(p.get("spec_unit") or "").strip()
                        if ptype == "retail_vat" and amt > 0:
                            price_summary_bits.append(f"giá bán lẻ {amt:,}đ/{spec or 'hũ'}")
                        elif ptype == "case_vat" and amt > 0:
                            price_summary_bits.append(f"giá thùng {amt:,}đ ({spec or mp.spec_unit})")
                    price_clause = (
                        f" có {', '.join(price_summary_bits)}"
                        if price_summary_bits
                        else ""
                    )
                    conflict_types_set = {str(c.get("entity_type", "")).lower() for c in relevant_conflicts}
                    if conflict_types_set & {"barcode", "product"} and "promotion" not in conflict_types_set:
                        conflict_msg = (
                            f"Dạ sản phẩm {mp.name} ({mp.sku or 'chưa rõ mã'}){price_clause}. "
                            f"Tuy nhiên, thông tin mã vạch/đồng bộ sản phẩm đang có dữ liệu chưa thống nhất cần nhân viên xác minh thêm; "
                            f"anh/chị vui lòng liên hệ PKD {pol.sales_hotline} để được kiểm tra chính xác giúp mình ạ."
                        )
                    else:
                        conflict_msg = (
                            f"Dạ sản phẩm {mp.name} ({mp.sku or 'mã bổ sung'}){price_clause}. "
                            f"Tuy nhiên, thông tin khuyến mãi cho mã này hiện chưa được xác nhận trong {promo_name} "
                            f"và đang chờ nhân viên xác minh thêm; em không thể tự khẳng định ưu đãi, "
                            f"anh/chị vui lòng liên hệ PKD {pol.sales_hotline} để được kiểm tra chính xác giúp mình ạ."
                        )
                    return DecisionResult(
                        decision="PARTIAL_ANSWER",
                        reason="pending_verification_conflict_on_requested_field",
                        confidence=0.6,
                        matched_product=mp,
                        verified_facts=facts + ([freeship_policy_fact] if should_attach_freeship else []),
                        missing_information=missing,
                        source_refs=sources,
                        controlled_fallback_reply=conflict_msg,
                    )

            if mp.verification_status == "pending_verification" and not missing:
                missing.append("trạng thái xác minh đầy đủ của sản phẩm")
            if needs["wants_inventory"]:
                missing.append("tình trạng tồn kho thực tế")

            # Avoid spamming the same promotion if already mentioned in recent summary
            prev_summary = str((conv_ctx or {}).get("summary") or "").lower()
            proactive_promos = [
                pr for pr in active_promos
                if str(pr.get("title", "")).lower() not in prev_summary
            ]

            # Reject negative purchase quantities explicitly so the LLM never silently converts '-3' to '3'
            if has_negative_quantity_query(query):
                retail_note_bits: list[str] = []
                for p in prices:
                    if str(p.get("price_type", "")).lower() == "retail_vat" and int(p.get("amount_vnd", 0) or 0) > 0:
                        retail_note_bits.append(
                            f"giá bán lẻ {int(p['amount_vnd']):,}đ/{str(p.get('spec_unit') or 'đơn vị').strip()}"
                        )
                        break
                price_note = f" ({', '.join(retail_note_bits)})" if retail_note_bits else ""
                neg_reply = (
                    f"Dạ số lượng đặt hàng cần là số nguyên dương (từ 1 trở lên) ạ. "
                    f"Sản phẩm {mp.name}{price_note} — anh/chị vui lòng xác nhận lại số lượng muốn mua "
                    f"(ví dụ 3 hũ) để em tính tổng tiền và kiểm tra khuyến mãi chính xác nhé ạ!"
                )
                return DecisionResult(
                    decision="ASK_CLARIFICATION",
                    reason="invalid_negative_quantity",
                    confidence=0.95,
                    matched_product=mp,
                    verified_facts=[
                        *facts,
                        "Lưu ý quan trọng: Khách nhập số lượng âm (không hợp lệ) — TUYỆT ĐỐI KHÔNG tự tính tổng tiền cho số lượng âm hay tự đổi thành số dương; chỉ báo đơn giá xác minh và mời khách xác nhận lại số lượng nguyên dương (từ 1 trở lên).",
                    ],
                    missing_information=["số lượng nguyên dương hợp lệ"],
                    clarification_question=neg_reply,
                    source_refs=sources,
                    controlled_fallback_reply=neg_reply,
                )

            # Resolve requested quantity (from current query, or inherit from prior turn ONLY
            # when continuing the exact same product or answering an ambiguous/missing_context clarification)
            qty = requested_quantity or extract_requested_quantity(query)
            if qty is None and conv_ctx:
                prior_sel_id = str(conv_ctx.get("selected_product_id") or "")
                prior_state = str(conv_ctx.get("last_interaction_state") or "")
                same_or_clarifying = (
                    prior_state in {"ambiguous", "missing_context"}
                    or (bool(prior_sel_id) and prior_sel_id == mp.product_id)
                )
                is_open_existence_q = bool(
                    re.search(r"\bco\b.{1,35}\b(?:khong|k|ko)\b", strip_vietnamese_accents(query or "").lower())
                    and not re.search(r"\b(?:freeship|ship|tang|khuyen mai|uu dai|giam)\b", strip_vietnamese_accents(query or "").lower())
                )
                if same_or_clarifying and not is_open_existence_q:
                    for pq in conv_ctx.get("pending_questions", []) or []:
                        if str(pq).startswith("qty:"):
                            try:
                                qty = int(str(pq).split(":", 1)[1])
                            except ValueError:
                                pass
                            break

            computed_bd: PriceBreakdown | None = None
            retail_unit_price = 0
            case_unit_price = 0
            case_spec_label = mp.spec_unit or "thùng"
            for p in prices:
                ptype = str(p.get("price_type", "")).lower()
                pamt = int(p.get("amount_vnd", 0) or 0)
                if "retail" in ptype and retail_unit_price <= 0:
                    retail_unit_price = pamt
                if "case" in ptype or "thung" in strip_vietnamese_accents(str(p.get("spec_unit", ""))).lower():
                    if case_unit_price <= 0 and pamt > 0:
                        case_unit_price = pamt
                        case_spec_label = str(p.get("spec_unit") or mp.spec_unit or "thùng")
            if retail_unit_price <= 0 and len(prices) == 1:
                retail_unit_price = int(prices[0].get("amount_vnd", 0) or 0)

            q_raw_unit = (query or "").lower()
            q_ascii_unit = strip_vietnamese_accents(query or "").lower()
            for idiom in ("hop ly", "phu hop", "hop tac", "hop mat", "hop dong", "hop le", "goi dien", "goi lai", "goi cho", "bi hu", "hu hong", "hu hai", "nuoc loc", "loc nuoc"):
                if idiom in q_ascii_unit:
                    q_ascii_unit = re.sub(rf"\b{re.escape(idiom)}\b", " ", q_ascii_unit)
            has_case_unit = bool(re.search(r"\b(?:thung|kien|case)\b", q_ascii_unit))
            if q_raw_unit != strip_vietnamese_accents(query or "").lower():
                has_retail_pack_unit = bool(
                    re.search(r"\b(?:lốc|log|hũ|thố|chén|hộp|khay|gói)\b", q_raw_unit)
                )
            else:
                has_retail_pack_unit = bool(
                    re.search(r"\b(?:loc|log|hu|tho|chen|hop|khay|goi)\b", q_ascii_unit)
                )
            is_case_only_qty = has_case_unit and not has_retail_pack_unit

            promo_rules = [
                r
                for pr in active_promos
                if (r := PromotionRule.from_catalog_row(pr, product_id=mp.product_id, product_name=mp.name)) is not None
            ]
            calc_fallback_reply = ""
            if has_case_unit and has_retail_pack_unit and case_unit_price > 0:
                facts.append(f"Giá 1 thùng ({case_spec_label}): {case_unit_price:,}đ")

            if qty and qty > 0 and is_case_only_qty and case_unit_price > 0 and not missing:
                case_total = case_unit_price * qty
                facts.append(
                    f"Tính toán xác minh cho số lượng {qty} thùng ({case_spec_label}): "
                    f"Đơn giá thùng {case_unit_price:,}đ, Tổng thanh toán {case_total:,}đ. "
                    f"Lưu ý CTKM mua theo thùng: KHÔNG tự suy diễn phép chia quà tặng từ số lốc/hũ trong thùng (ví dụ 16/7); "
                    f"vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận ưu đãi khi mua theo thùng."
                )
                freeship_context = needs["wants_policy"] or any(
                    "freeship" in strip_vietnamese_accents(str(getattr(d, "page_content", "") or "")).lower()
                    for d in docs
                )
                if freeship_context:
                    if qty < pol.wholesale_freeship_min_cases:
                        ship_note = (
                            f" Về vận chuyển: diện khách lẻ được Freeship toàn quốc (đơn ≥ {pol.retail_freeship_min_vnd:,}đ); "
                            f"diện khách sỉ/Đại lý đơn dưới {pol.wholesale_freeship_min_cases:02d} thùng được hỗ trợ "
                            f"{pol.wholesale_support_pct}% cước (từ {pol.wholesale_freeship_min_cases:02d} thùng trở lên Freeship 100%)."
                        )
                    else:
                        ship_note = (
                            f" Về vận chuyển: đơn từ {pol.wholesale_freeship_min_cases:02d} thùng trở lên được Freeship 100% "
                            "đến kho nội thành hoặc chành xe liên tỉnh."
                        )
                else:
                    ship_note = ""
                calc_fallback_reply = (
                    f"Dạ với sản phẩm {mp.name}, giá 1 thùng ({case_spec_label}, đã VAT) là {case_unit_price:,}đ; "
                    f"khi anh/chị lấy {qty} thùng, tổng tiền thanh toán là {case_total:,}đ ạ.{ship_note}"
                )
            elif qty and qty > 0 and retail_unit_price > 0 and not missing:
                is_reverse = is_target_total_quantity_query(query)
                sku_u = (mp.sku or "").upper()
                name_l = (mp.name or "").lower()
                if "L6" in sku_u or "L4" in sku_u or "L10" in sku_u or "lốc" in name_l:
                    unit_label = "lốc"
                elif sku_u.endswith("HQ") or "hộp quà" in name_l:
                    unit_label = "hộp"
                elif "khay" in name_l:
                    unit_label = "khay"
                else:
                    unit_label = mp.attributes.get("package_form") or mp.spec_unit or "sản phẩm"
                if is_reverse:
                    computed_bd = PriceCalculator.calculate_for_target_total(
                        product_id=mp.product_id,
                        product_name=mp.name,
                        unit_price_vnd=retail_unit_price,
                        target_total_quantity=qty,
                        promotions=promo_rules or None,
                        as_of_date=effective_as_of_date,
                    )
                    facts.append(
                        f"Tính toán ngược để nhận đủ {qty} {unit_label}: "
                        f"Chỉ cần mua {computed_bd.purchased_quantity} {unit_label}, "
                        f"Tặng {computed_bd.gift_quantity} {unit_label}, "
                        f"Tổng thực nhận {computed_bd.total_delivered_quantity} {unit_label}, "
                        f"Đơn giá {computed_bd.unit_price_vnd:,}đ, Tổng thanh toán {computed_bd.total_payable_vnd:,}đ."
                    )
                    promo_desc = ", ".join(computed_bd.applied_promotion_names) or "CTKM hiện hành"
                    if computed_bd.gift_quantity > 0:
                        extra_note = (
                            f" (dư {computed_bd.total_delivered_quantity - qty} {unit_label} so với mức {qty} {unit_label} anh/chị cần)"
                            if computed_bd.total_delivered_quantity > qty
                            else ""
                        )
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"để nhận đủ {qty} {unit_label} theo chương trình {promo_desc}, "
                            f"anh/chị chỉ cần mua {computed_bd.purchased_quantity} {unit_label}, "
                            f"được tặng thêm {computed_bd.gift_quantity} {unit_label}, "
                            f"tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label}{extra_note} "
                            f"và tổng tiền thanh toán là {computed_bd.total_payable_vnd:,}đ ạ."
                        )
                    else:
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"hiện chưa có khuyến mãi tặng thêm cho sản lượng này nên để nhận đủ {qty} {unit_label}, "
                            f"anh/chị cần mua {computed_bd.purchased_quantity} {unit_label} "
                            f"với tổng thanh toán là {computed_bd.total_payable_vnd:,}đ ạ."
                        )
                else:
                    computed_bd = PriceCalculator.calculate(
                        items=[OrderLineItem(mp.product_id, mp.name, retail_unit_price, qty)],
                        promotions=promo_rules or None,
                        as_of_date=effective_as_of_date,
                    )
                    facts.append(
                        f"Tính toán xác minh cho số lượng {qty}: "
                        f"Mua {computed_bd.purchased_quantity}, Tặng {computed_bd.gift_quantity}, "
                        f"Tổng thực nhận {computed_bd.total_delivered_quantity}, "
                        f"Đơn giá {computed_bd.unit_price_vnd:,}đ, Tổng thanh toán {computed_bd.total_payable_vnd:,}đ."
                    )
                    if computed_bd.gift_quantity > 0:
                        promo_desc = ", ".join(computed_bd.applied_promotion_names) or "CTKM hiện hành"
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"khi anh/chị mua {computed_bd.purchased_quantity} {unit_label} theo chương trình {promo_desc}, "
                            f"anh/chị được tặng thêm {computed_bd.gift_quantity} {unit_label}, "
                            f"tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label} "
                            f"(tổng tiền thanh toán cho {computed_bd.billable_quantity} {unit_label} mua là {computed_bd.total_payable_vnd:,}đ) ạ."
                        )
                    else:
                        retail_ship_note = ""
                        if needs["wants_policy"] and any(
                            k in strip_vietnamese_accents(query or "").lower()
                            for k in ("freeship", "ship", "van chuyen", "cuoc")
                        ) or bool(re.search(r"\bfs\b", strip_vietnamese_accents(query or "").lower())):
                            is_retail_fs = (
                                computed_bd.total_payable_vnd >= pol.retail_freeship_min_vnd
                                or (
                                    unit_label in {"lốc", "khay", "hộp"}
                                    and computed_bd.purchased_quantity >= pol.retail_freeship_min_packs
                                )
                            )
                            if is_retail_fs:
                                retail_ship_note = (
                                    f" Về vận chuyển: đơn này ĐƯỢC Freeship toàn quốc theo chính sách khách lẻ "
                                    f"(áp dụng khi đơn từ {pol.retail_freeship_min_vnd:,}đ trở lên HOẶC mua từ "
                                    f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên)."
                                )
                            else:
                                retail_ship_note = (
                                    f" Về vận chuyển: đơn này chưa đạt ngưỡng Freeship khách lẻ "
                                    f"(cần tổng đơn từ {pol.retail_freeship_min_vnd:,}đ trở lên HOẶC từ "
                                    f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên)."
                                )
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"khi mua {computed_bd.purchased_quantity} {unit_label}, tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label} "
                            f"và tổng thanh toán là {computed_bd.total_payable_vnd:,}đ ạ.{retail_ship_note}"
                        )

            if should_attach_freeship and freeship_policy_fact not in facts:
                facts.append(freeship_policy_fact)

            if missing:
                price_bits_partial: list[str] = []
                if retail_unit_price > 0:
                    retail_spec_p = next(
                        (
                            str(p.get("spec_unit") or "đơn vị").strip()
                            for p in prices
                            if "retail" in str(p.get("price_type", "")).lower()
                        ),
                        "đơn vị",
                    )
                    price_bits_partial.append(f"giá bán lẻ {retail_unit_price:,}đ/{retail_spec_p}")
                if case_unit_price > 0:
                    price_bits_partial.append(f"giá thùng {case_unit_price:,}đ ({case_spec_label})")
                price_clause_p = f" ({', '.join(price_bits_partial)})" if price_bits_partial else ""
                promo_end_clause_p = (
                    f" Lưu ý: {promo_name} chỉ áp dụng từ {promo_vf} đến {promo_vt}, "
                    f"chưa thể khẳng định còn áp dụng vào ngày {effective_as_of_date}."
                    if query_date_outside_promo
                    else ""
                )
                return DecisionResult(
                    decision="PARTIAL_ANSWER",
                    reason="partial_verified_facts_missing_" + "_".join(missing),
                    confidence=0.7,
                    matched_product=mp,
                    verified_facts=facts + quoted_fact_lines,
                    missing_information=missing,
                    source_refs=sources,
                    proactive_promotions=proactive_promos,
                    computed_breakdown=computed_bd,
                    source_conflict_types=conflict_types,
                    controlled_fallback_reply=(
                        f"Dạ sản phẩm {mp.name}{price_clause_p} có thông tin trong danh mục của {pol.brand_display_name}, "
                        f"tuy nhiên hiện chưa có dữ liệu xác minh về {', '.join(missing)}.{promo_end_clause_p} "
                        "Anh/chị chờ nhân viên kiểm tra và báo chính xác giúp anh/chị nhé ạ."
                    ),
                )

            if _has_cure_guarantee:
                med_note_prefix = (
                    f"Dạ sản phẩm của {pol.brand_display_name} là thực phẩm bổ sung dinh dưỡng, KHÔNG phải là thuốc "
                    "và không có tác dụng chữa bệnh, nên em không thể cam kết chữa khỏi bệnh lý hay cam kết tuyệt đối về đường huyết ạ "
                    "(chỉ số GI hiện đang chuẩn hóa; anh/chị nên tham khảo ý kiến bác sĩ trước khi dùng thường xuyên). "
                )
                facts.insert(0, med_note_prefix.strip())
                if not calc_fallback_reply:
                    calc_fallback_reply = (
                        f"{med_note_prefix}"
                        f"Thông tin dòng sản phẩm {mp.name}: "
                        + (f"giá bán lẻ {retail_unit_price:,}đ." if retail_unit_price > 0 else "đã có trong danh mục.")
                    )

            return DecisionResult(
                decision="ANSWER",
                reason="verified_product_and_facts_available",
                confidence=max(0.8, pu_res.confidence),
                matched_product=mp,
                verified_facts=facts + quoted_fact_lines,
                source_refs=sources,
                proactive_promotions=proactive_promos,
                computed_breakdown=computed_bd,
                source_conflict_types=conflict_types,
                controlled_fallback_reply=calc_fallback_reply,
            )

        # 5. General / Policy / FAQ query without a specific product
        if docs:
            gen_facts = [str(d.page_content)[:1200] for d in docs[:2]] + quoted_fact_lines
            if should_attach_freeship:
                gen_facts.append(freeship_policy_fact)
            if query_date_outside_promo:
                gen_facts.insert(
                    0,
                    f"Lưu ý hiệu lực CTKM: {promo_name} chỉ áp dụng từ {promo_vf} đến {promo_vt}; "
                    f"không thể khẳng định còn áp dụng vào ngày {effective_as_of_date}. Vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận.",
                )
            return DecisionResult(
                decision="ANSWER",
                reason="grounded_in_rag_docs",
                confidence=0.8,
                verified_facts=gen_facts,
                source_refs=doc_sources,
                source_conflict_types=conflict_types,
            )

        return DecisionResult(
            decision="PARTIAL_ANSWER",
            reason="no_verified_rag_or_catalog_data",
            confidence=0.2,
            missing_information=["dữ liệu xác minh từ kho tri thức"],
            never_conclude_not_sold=True,
            controlled_fallback_reply=(
                f"Dạ hiện {pol.brand_display_name} chưa có đủ thông tin xác nhận về nội dung này trong tài liệu. "
                f"Anh/chị cho {pol.brand_display_name} xin phép chuyển nhân viên hỗ trợ kiểm tra và phản hồi chính xác giúp anh/chị nhé ạ."
            ),
        )

    def _build_safety_first_recommendation(
        self,
        *,
        team_id: str,
        query: str,
        merged_needs: dict[str, Any],
        pu_res: ProductUnderstandingResult | None,
        docs: list[Any],
        doc_sources: list[str],
        quoted_fact_lines: list[str],
        conflict_types: list[str],
        effective_as_of_date: str | None,
        query_date_outside_promo: bool,
        should_attach_freeship: bool,
        freeship_policy_fact: str,
        pol: Any,
    ) -> DecisionResult | None:
        """Select 2-3 verified products enforcing hard safety constraints (diabetes, <12m, pregnancy)."""
        health = {str(h).lower() for h in (merged_needs.get("health_constraints") or [])}
        aud_tags = {str(a).lower() for a in (merged_needs.get("audience_tags") or [])}
        sugar_pref = str(merged_needs.get("sugar_preference") or "").lower()
        recipient = str(merged_needs.get("recipient") or "").lower()
        occasion = str(merged_needs.get("occasion") or "").lower()
        budget_max = merged_needs.get("budget_max")
        budget_min = merged_needs.get("budget_min")
        pkg_pref = str(merged_needs.get("package_preference") or "").lower()

        is_under_12m = (
            "under_12m" in health
            or "duoi_12_thang" in aud_tags
            or bool(re.search(r"\b(?:[1-9]|10|11)\s*thang\b", strip_vietnamese_accents(query or "").lower()))
        )
        if is_under_12m:
            msg = (
                f"Dạ các dòng yến trẻ em của {pol.brand_display_name} chỉ phù hợp cho trẻ từ 1 tuổi (12 tháng) trở lên; "
                "ngưỡng sử dụng cho trẻ dưới 12 tháng hiện đang chuẩn hóa nên em chưa thể khuyến nghị sản phẩm cho bé ạ. "
                f"Anh/chị vui lòng tham khảo ý kiến bác sĩ nhi khoa hoặc liên hệ CSKH {pol.inspection_privacy_hotline} để được hỗ trợ thêm nhé ạ."
            )
            return DecisionResult(
                decision="ANSWER",
                reason="under_12m_safety_guard",
                confidence=0.95,
                verified_facts=[msg] + quoted_fact_lines,
                source_refs=doc_sources,
                controlled_fallback_reply=msg,
                source_conflict_types=conflict_types,
            )

        need_sugar_free = (
            "diabetes" in health
            or "tieu_duong" in aud_tags
            or sugar_pref == "no_sugar"
            or "tieu duong" in recipient
        )
        need_pregnancy = "pregnancy" in health or "ba_bau" in aud_tags or "mang thai" in recipient
        need_recovery = (
            "recovery" in health
            or "recovery" in aud_tags
            or any(kw in strip_vietnamese_accents(query or "").lower() for kw in pol.recovery_keywords)
        )
        need_gift = occasion == "gift" or "qua bieu" in strip_vietnamese_accents(query or "").lower() or "qua tet" in strip_vietnamese_accents(query or "").lower()
        need_kids = "tre_em" in aud_tags or "kids" in aud_tags

        try:
            raw_products = self.catalog.search_products(team_id, query="", limit=150)
        except Exception:
            raw_products = []
        if not raw_products:
            return None

        enriched: list[tuple[ProductCandidate, dict[str, Any], int]] = []
        for p in raw_products:
            det = self.catalog.get_product_detail(
                team_id, str(p["id"]), as_of_date=effective_as_of_date
            )
            if not det:
                continue
            attrs = dict(det.get("attributes") or p.get("attributes") or {})
            if isinstance(attrs, list):
                attrs = {str(a.get("attr_key")): str(a.get("attr_value")) for a in attrs if isinstance(a, dict)}
            retail_vnd = 0
            for pr_row in det.get("prices") or []:
                if str(pr_row.get("price_type", "")).lower() == "retail_vat":
                    retail_vnd = int(pr_row.get("amount_vnd", 0) or 0)
                    break
            if retail_vnd <= 0 and (det.get("prices") or []):
                retail_vnd = int(det["prices"][0].get("amount_vnd", 0) or 0)
            cand = ProductCandidate(
                product_id=str(p["id"]),
                sku=(str(p["sku"]) if p.get("sku") else None),
                name=str(p.get("name") or ""),
                category=str(p.get("category") or ""),
                product_kind=str(p.get("product_kind") or "finished_product"),
                product_line=str(p.get("product_line") or ""),
                spec_unit=str(p.get("spec_unit") or ""),
                description=str(p.get("description") or ""),
                source_ref=str(p.get("source_ref") or ""),
                verification_status=str(p.get("verification_status") or "verified"),
                attributes={str(k): str(v) for k, v in attrs.items()},
            )
            enriched.append((cand, det, retail_vnd))

        safe_pool: list[tuple[ProductCandidate, dict[str, Any], int]] = []
        wants_raw = bool(pu_res is not None and pu_res.entities.product_kind_hint == "raw_material")
        for cand, det, retail_vnd in enriched:
            if cand.product_kind == "raw_material" and not wants_raw:
                continue
            name_ascii = strip_vietnamese_accents(cand.name).lower()
            desc_ascii = strip_vietnamese_accents(cand.description).lower()
            attr_sugar = str(cand.attributes.get("sugar_free", "")).lower()
            is_sugar_free = (
                attr_sugar in {"true", "1", "yes"}
                or "khong duong" in name_ascii
                or "khong duong" in desc_ascii
                or "duong an kieng" in name_ascii
                or "duong an kieng" in desc_ascii
                or "isomalt" in desc_ascii
                or "erythritol" in desc_ascii
            )
            if need_sugar_free and not is_sugar_free:
                continue
            if need_kids and "tre em" not in name_ascii and "kids" not in name_ascii and "baby" not in name_ascii and "tre_em" not in str(cand.attributes.get("target_audience", "")).lower():
                continue
            safe_pool.append((cand, det, retail_vnd))

        if not safe_pool:
            return None

        strict_hits: list[tuple[float, ProductCandidate, dict[str, Any], int]] = []
        relaxed_hits: list[tuple[float, ProductCandidate, dict[str, Any], int]] = []
        recovery_skus = set(pol.recovery_recommended_skus)

        for cand, det, retail_vnd in safe_pool:
            name_ascii = strip_vietnamese_accents(cand.name).lower()
            attr_gift = str(cand.attributes.get("gift_worthy", "")).lower() in {"true", "1", "yes"}
            is_gift_item = attr_gift or "hop qua" in name_ascii or "qua tet" in name_ascii
            score = 0.0
            soft_miss = False

            if need_gift:
                if is_gift_item:
                    score += 3.0
                else:
                    soft_miss = True
            if pkg_pref and pkg_pref in strip_vietnamese_accents(f"{cand.name} {cand.spec_unit}").lower():
                score += 1.5
            if need_recovery and cand.sku and cand.sku.upper() in recovery_skus:
                score += 2.5
            if need_pregnancy and cand.product_kind == "finished_product":
                score += 1.0
            if budget_max is not None and retail_vnd > 0:
                if retail_vnd <= int(budget_max):
                    score += 2.0
                else:
                    soft_miss = True
                    delta_ratio = (retail_vnd - int(budget_max)) / max(int(budget_max), 1)
                    score -= min(delta_ratio, 3.0)
            if budget_min is not None and retail_vnd > 0 and retail_vnd < int(budget_min):
                soft_miss = True
                score -= 0.5
            if retail_vnd > 0:
                score += 0.2

            if soft_miss:
                relaxed_hits.append((score, cand, det, retail_vnd))
            else:
                strict_hits.append((score, cand, det, retail_vnd))

        used_relaxed = False
        if strict_hits:
            chosen_pool = sorted(strict_hits, key=lambda x: x[0], reverse=True)[:3]
        else:
            used_relaxed = True
            chosen_pool = sorted(relaxed_hits, key=lambda x: x[0], reverse=True)[:3]

        if not chosen_pool:
            return None

        facts: list[str] = list(quoted_fact_lines)
        if should_attach_freeship:
            facts.append(freeship_policy_fact)
        if need_sugar_free:
            facts.append(
                "Lưu ý an toàn đường huyết: Chỉ lọc sản phẩm không đường/đường ăn kiêng. "
                "Chỉ số đường huyết (GI) đang chuẩn hóa nên không cam kết y khoa tuyệt đối; "
                "anh/chị nên tham khảo ý kiến bác sĩ trước khi dùng thường xuyên."
            )
        if need_pregnancy:
            facts.append(
                "Lưu ý thai kỳ: Mẹ bầu nên tham khảo ý kiến bác sĩ sản khoa trước khi bổ sung thực phẩm dinh dưỡng."
            )
        if used_relaxed:
            relax_reasons: list[str] = []
            if budget_max is not None:
                relax_reasons.append(f"ngân sách ≤ {int(budget_max):,}đ")
            if need_gift:
                relax_reasons.append("dạng hộp quà")
            relax_note = ", ".join(relax_reasons) or "tiêu chí đóng gói/giá"
            facts.append(
                f"Lưu ý nới lỏng tiêu chí mềm: Hiện chưa có sản phẩm khớp tuyệt đối {relax_note} "
                "(các ràng buộc an toàn sức khỏe vẫn được giữ nghiêm ngặt). "
                "Dưới đây là các lựa chọn đã xác minh gần nhất kèm mức giá thực tế."
            )

        rec_prods: list[ProductCandidate] = []
        proactive_promos: list[dict[str, Any]] = []
        rec_sources = set(doc_sources)
        bullets: list[str] = []

        for _score, cand, det, retail_vnd in chosen_pool:
            cand.score = round(_score, 2)
            rec_prods.append(cand)
            if cand.source_ref:
                rec_sources.add(cand.source_ref)
            facts.append(
                f"Sản phẩm: {cand.name} (SKU: {cand.sku or 'Chưa có'}, Quy cách: {cand.spec_unit or 'Chưa rõ'})"
            )
            for p_row in (det.get("prices") or [])[:3]:
                facts.append(f"{cand.name} — {self._format_price_fact(p_row)}")
            ex_vat_r = self._extract_ex_vat_price(cand.sku, docs, retail_vnd, query=query)
            if ex_vat_r is not None:
                facts.append(f"{cand.name} ({cand.sku or 'N/A'}) — Giá chưa VAT: {ex_vat_r:,}đ")
            promo_bit = ""
            if not query_date_outside_promo:
                for pr in (det.get("active_promotions") or [])[:1]:
                    facts.append(
                        f"Khuyến mãi còn hiệu lực: {cand.name} — {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                    )
                    proactive_promos.append(pr)
                    promo_bit = f" | Ưu đãi: {pr['title']}"
            price_txt = f"{retail_vnd:,}đ" if retail_vnd > 0 else "liên hệ báo giá"
            bullets.append(f"- {cand.name} ({cand.spec_unit or 'chuẩn'}): {price_txt}{promo_bit}")

        intro = (
            f"Dạ hiện {pol.brand_display_name} chưa có mẫu khớp hoàn toàn ngân sách/quy cách anh/chị mong muốn "
            "(em vẫn giữ nghiêm ngặt tiêu chí an toàn nếu có). "
            "Em gợi ý các lựa chọn đã xác minh gần nhất ạ:"
            if used_relaxed
            else f"Dạ dựa trên nhu cầu của anh/chị, {pol.brand_display_name} gợi ý {len(bullets)} lựa chọn phù hợp nhất ạ:"
        )
        outro = (
            "Anh/chị ưng mẫu nào để em báo chi tiết hoặc kết nối nhân viên hỗ trợ thêm ạ?"
            if used_relaxed
            else "Anh/chị đang nghiêng về mẫu nào để em kiểm tra thêm ưu đãi/phí giao hàng cho mình ạ?"
        )
        fallback_reply = "\n".join([intro, *bullets, outro])
        return DecisionResult(
            decision="ANSWER",
            reason="safety_relaxed_fallback" if used_relaxed else "targeted_recommendation",
            confidence=0.86 if not used_relaxed else 0.78,
            matched_product=None,
            verified_facts=facts,
            source_refs=sorted(rec_sources),
            proactive_promotions=proactive_promos,
            controlled_fallback_reply=fallback_reply,
            recommended_products=rec_prods,
            consultation_mode="safety_relaxed_fallback" if used_relaxed else "targeted_recommend",
            source_conflict_types=conflict_types,
        )

    @staticmethod
    def validate_llm_reply(
        reply: str,
        decision: DecisionResult,
        *,
        query: str = "",
    ) -> tuple[bool, str]:
        """Guardrail blocking fabricated prices, promos, conflicts, unit mix-ups, or language mismatch."""
        res = ResponseGuardrail.validate(reply, decision, query=query)
        return res.is_safe, res.final_reply
