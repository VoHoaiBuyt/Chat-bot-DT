"""Stage 2 Product Understanding: entity extraction, alias/attribute matching, disambiguation, and context resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import get_close_matches
import re
from typing import Any

from app.db import Database
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.policy_config import load_policy_rules, normalize_query_abbreviations
from app.services.rag_service import strip_vietnamese_accents

_DEFAULT_RECOVERY_KEYWORDS: tuple[str, ...] = (
    "moi om day", "om day", "suy nhuoc", "boi bo",
    "moi benh day", "phuc hoi suc khoe", "tang cuong suc khoe",
    "xuat vien", "moi xuat vien", "ra vien", "moi ra vien",
    "hoi met", "met moi",
    "nguoi lon tuoi", "nguoi gia",
)
_DEFAULT_RECOVERY_SKUS: frozenset[str] = frozenset({"KN-YDP70", "DT-YDP70", "DT-YDT70", "DT-YS70"})


def _get_recovery_audience_config() -> tuple[tuple[str, ...], frozenset[str]]:
    """Defensively read recovery_audience keywords & SKUs from policy_config (with safe defaults)."""
    try:
        pol = load_policy_rules()
    except Exception:
        return _DEFAULT_RECOVERY_KEYWORDS, _DEFAULT_RECOVERY_SKUS
    ra = getattr(pol, "recovery_audience", None)
    kws: list[str] = []
    skus: set[str] = set()
    if isinstance(ra, dict):
        kws = [str(k).strip().lower() for k in (ra.get("keywords") or []) if str(k).strip()]
        skus = {str(s).strip().upper() for s in (ra.get("recommended_skus") or []) if str(s).strip()}
    else:
        raw_kws = getattr(pol, "recovery_audience_keywords", None) or ()
        raw_skus = getattr(pol, "recovery_audience_skus", None) or ()
        kws = [str(k).strip().lower() for k in raw_kws if str(k).strip()]
        skus = {str(s).strip().upper() for s in raw_skus if str(s).strip()}
    final_kws = tuple(dict.fromkeys([*kws, "nguoi lon tuoi", "nguoi gia"])) if kws else _DEFAULT_RECOVERY_KEYWORDS
    final_skus = frozenset(skus) if skus else _DEFAULT_RECOVERY_SKUS
    return final_kws, final_skus


def _parse_budget_amount(num_str: str, unit_str: str) -> int | None:
    raw = (num_str or "").strip()
    unit = (unit_str or "").strip().lower()
    if not raw:
        return None
    try:
        if unit in {"k", "nghin", "ngan"}:
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw):
                return int(re.sub(r"[.,]", "", raw)) * 1000
            return int(round(float(raw.replace(",", ".")) * 1000))
        if unit in {"tr", "trieu"}:
            return int(round(float(raw.replace(",", ".")) * 1_000_000))
        digits = re.sub(r"[.,]", "", raw)
        if not digits.isdigit():
            return None
        val = int(digits)
        return val if val >= 10_000 else None
    except ValueError:
        return None


def _extract_budget_range(ascii_lower: str) -> tuple[int | None, int | None]:
    """Extract normalized (budget_min, budget_max) in VND without confusing weights/volumes/quantities."""
    amt_pat = r"(\d+(?:[.,]\d+)*)\s*(k|nghin|ngan|tr|trieu|d|vnd|dong)\b"

    # 1. Explicit range: "500k - 600k", "tu 200.000d den 500.000d", "khoang 300k den 500k"
    m_range = re.search(
        rf"(?:tu|tam|khoang|ngan\s+sach)?\s*{amt_pat}\s*(?:[-–—~]|den|toi)\s*{amt_pat}",
        ascii_lower,
    )
    if m_range:
        v1 = _parse_budget_amount(m_range.group(1), m_range.group(2))
        v2 = _parse_budget_amount(m_range.group(3), m_range.group(4))
        if v1 and v2:
            return (min(v1, v2), max(v1, v2))

    # 2. Upper bound: "duoi 300k", "khong qua 500k", "toi da 400.000d", "re hon 300k"
    m_max = re.search(
        rf"\b(?:duoi|khong\s+qua|toi\s+da|it\s+hon|re\s+hon|<=)\s*{amt_pat}",
        ascii_lower,
    )
    if m_max:
        v_max = _parse_budget_amount(m_max.group(1), m_max.group(2))
        if v_max:
            return (None, v_max)

    # 3. Lower bound: "tren 500k", "tu 500k tro len" (avoid freeship policy queries)
    if not any(k in ascii_lower for k in ("freeship", "mien phi ship", "phi ship", "phi van chuyen")):
        m_min = re.search(
            rf"\b(?:tren|tu|toi\s+thieu|>=)\s*{amt_pat}(?:\s*tro\s+len)?",
            ascii_lower,
        )
        if m_min and any(k in ascii_lower for k in ("ngan sach", "tam", "gia", "qua", "loai", "san pham", "tro len", "mua")):
            v_min = _parse_budget_amount(m_min.group(1), m_min.group(2))
            if v_min:
                return (v_min, None)

    # 4. Approximate target: "tam 500k", "khoang 300k", "ngan sach 500.000d", "gia khoang 200k"
    m_approx = re.search(
        rf"\b(?:tam|khoang|ngan\s+sach|co\s+tam|loanh\s+quanh|quanh)\s*{amt_pat}",
        ascii_lower,
    )
    if m_approx:
        v_mid = _parse_budget_amount(m_approx.group(1), m_approx.group(2))
        if v_mid:
            return (int(round(v_mid * 0.75)), int(round(v_mid * 1.25)))

    return (None, None)


@dataclass(frozen=True)
class ExtractedProductEntities:
    """Structured product signals extracted from a customer utterance."""

    raw_query: str
    normalized_ascii: str
    product_line: str | None = None
    product_kind_hint: str | None = None  # 'raw_material' | 'finished_product' | None
    package_form: str | None = None  # 'hũ' | 'thố' | 'chén' | 'lốc' | 'hộp' | 'khay' | 'túi/gói'
    volume_ml: str | None = None
    weight_g: str | None = None
    target_audience: str | None = None
    audience_tags: tuple[str, ...] = ()
    recipient: str | None = None
    budget_min: int | None = None
    budget_max: int | None = None
    sugar_preference: str = "any"  # 'no_sugar' | 'low_sugar' | 'any'
    health_constraints: tuple[str, ...] = ()
    occasion: str | None = None
    rejected_hint: str | None = None
    referential_markers: tuple[str, ...] = ()
    upgrade_hint: str | None = None  # e.g. 'cao_cap'
    raw_fresh_ambiguous: bool = False
    keywords: tuple[str, ...] = ()

    def to_consultation_needs(self) -> dict[str, Any]:
        """Build the normalized consultation_needs dict shared with DecisionEngine/Context/SessionState."""
        return {
            "recipient": self.recipient,
            "audience_tags": list(self.audience_tags),
            "budget_min": self.budget_min,
            "budget_max": self.budget_max,
            "sugar_preference": self.sugar_preference,
            "health_constraints": list(self.health_constraints),
            "occasion": self.occasion,
            "package_preference": self.package_form,
            "rejected_hint": self.rejected_hint,
        }


@dataclass
class ProductCandidate:
    """A grounded product candidate from SQLite product_catalog."""

    product_id: str
    sku: str | None
    name: str
    category: str
    product_kind: str
    product_line: str
    spec_unit: str
    description: str
    source_ref: str
    verification_status: str
    attributes: dict[str, str] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    score: float = 0.0
    matched_reasons: list[str] = field(default_factory=list)


@dataclass
class ProductUnderstandingResult:
    """Structured Stage 2 output consumed by Stage 3 (Context) and Stage 4 (Decision Engine)."""

    status: str  # 'matched' | 'ambiguous' | 'missing_context' | 'not_found_in_verified_catalog'
    entities: ExtractedProductEntities
    matched_product: ProductCandidate | None = None
    candidates: list[ProductCandidate] = field(default_factory=list)
    matched_attributes: dict[str, str] = field(default_factory=dict)
    unclear_attributes: list[str] = field(default_factory=list)
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    verification_status: str = "verified"
    pending_conflicts: list[dict[str, Any]] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    notes: list[str] = field(default_factory=list)
    audience_tags: list[str] = field(default_factory=list)
    consultation_needs: dict[str, Any] = field(default_factory=dict)


class ProductEntityExtractor:
    """Extracts product line, kind, package form, strict ml/g units, audience, and references."""

    _REFERENTIAL_PHRASES = (
        "loai luc nay",
        "san pham luc nay",
        "san pham do",
        "loai do",
        "loai nay",
        "san pham nay",
        "cai do",
        "cai nay",
        "cai tho",
        "loai con lai",
        "no",
    )
    _STOPWORDS = {
        "co", "ban", "khong", "ko", "kh", "shop", "em", "anh", "chi", "ad", "admin",
        "cho", "hoi", "muon", "tim", "mua", "tu", "van", "gia", "bao", "nhieu", "tien",
        "loai", "san", "pham", "nay", "do", "luc", "ua", "cho", "ma", "la", "y", "ay",
        "a", "nha", "nhe", "voi", "cua", "duoc", "khac", "hon", "nhat", "nao", "gi",
        "danh", "tre", "be", "dt", "food",  # handled explicitly via target_audience / brand name
    }

    @classmethod
    def extract(cls, query: str) -> ExtractedProductEntities:
        raw_input = (query or "").strip()
        raw, _ = normalize_query_abbreviations(raw_input)
        ascii_lower = strip_vietnamese_accents(raw).lower()

        product_line: str | None = None
        if "khanest" in ascii_lower or "kha nest" in ascii_lower:
            product_line = "KhaNest"
        elif "dtnest" in ascii_lower or "dt nest" in ascii_lower:
            product_line = "DTNest"
        elif "che yen" in ascii_lower:
            product_line = "Chè Yến"
        elif "okinawa" in ascii_lower or "rong nho" in ascii_lower or "thach" in ascii_lower:
            product_line = "Okinawa / Thạch"
        elif "baby joy" in ascii_lower:
            product_line = "Baby Joy"

        raw_lower = raw.lower()
        has_vi_accents = raw_lower != ascii_lower

        # Strip non-packaging Vietnamese idioms BEFORE both kind_hint and package_form detection
        # so "nước lọc", "hợp lý", "bị hư", "thở dài", "cháy túi" never trigger false packaging/kind signals.
        non_pkg_idioms_ascii = (
            "nuoc loc", "loc nuoc", "chay tui", "tui tien", "phu hop", "hop ly",
            "hop tac", "hop mat", "hop dong", "hop le", "goi dien", "goi lai",
            "goi cho", "bi hu", "hu hong", "hu hai", "tho dai", "tho o", "tho than",
        )
        cleaned_raw_for_pkg = raw_lower
        cleaned_ascii_for_pkg = ascii_lower
        for idiom in non_pkg_idioms_ascii:
            if idiom in cleaned_ascii_for_pkg:
                cleaned_ascii_for_pkg = re.sub(rf"\b{re.escape(idiom)}\b", " ", cleaned_ascii_for_pkg)
        if has_vi_accents:
            for idiom_vi in (
                "nước lọc", "lọc nước", "cháy túi", "túi tiền", "phù hợp", "hợp lý",
                "hợp tác", "họp mặt", "hợp đồng", "hợp lệ", "gọi điện", "gọi lại",
                "gọi cho", "bị hư", "hư hỏng", "hư hại", "thở dài", "thờ ơ", "thở than",
            ):
                if idiom_vi in cleaned_raw_for_pkg:
                    cleaned_raw_for_pkg = re.sub(rf"\b{re.escape(idiom_vi)}\b", " ", cleaned_raw_for_pkg)

        # Distinguish raw material vs finished product carefully.
        # Use accented raw text first so "thố" (finished bowl) is never confused with "thô" (raw),
        # and "lọc" / "hư" are never confused with "lốc" / "hũ".
        has_accented_tho_bowl = bool(re.search(r"\bthố\b", cleaned_raw_for_pkg))
        has_accented_tho_raw = bool(re.search(r"\bthô\b", raw_lower)) or any(
            m in raw_lower for m in ("yến tổ", "tổ yến thô", "tổ yến khô", "nguyên liệu thô")
        )

        raw_material_markers = (
            "yen tho", "yen to tho", "yen to kho",
            "to yen tho", "nguyen lieu tho", "co yen to khong", "yen to",
        )
        finished_markers = (
            "yen chung", "da chung", "chung san", "sua yen", "che yen",
            "hop qua", "thach",
        )
        has_weight_or_vol = bool(re.search(r"\b\d+\s*(ml|g|gr|kg)\b", ascii_lower))
        has_pkg_finished_token = (
            bool(re.search(r"\b(?:hũ|chén|lốc|log)\b", cleaned_raw_for_pkg))
            if has_vi_accents
            else bool(re.search(r"\b(?:hu|chen|loc|log)\b", cleaned_ascii_for_pkg))
        )
        has_finished_signal = (
            has_accented_tho_bowl
            or any(m in ascii_lower for m in finished_markers)
            or has_pkg_finished_token
            or (bool(re.search(r"\btho\b", cleaned_ascii_for_pkg)) and has_weight_or_vol and not has_accented_tho_raw)
        )

        kind_hint: str | None = None
        if has_accented_tho_raw:
            kind_hint = "raw_material"
        elif has_finished_signal:
            kind_hint = "finished_product"
        elif any(m in ascii_lower for m in raw_material_markers) or ("yen tuoi tho" in ascii_lower and not has_weight_or_vol):
            kind_hint = "raw_material"

        # Special ambiguity: "yến tươi" alone without "thố", "800g", "thô", "chưng"
        # Do NOT treat cold-chain *delivery* risk questions as raw-nest ambiguity;
        # keep raw_fresh_ambiguous=True for storage/cooking safety warnings like "để ngoài tủ lạnh 5 ngày xào sả ớt".
        is_cold_chain_delivery = any(
            k in ascii_lower
            for k in (
                "giao", "ship", "da gel", "chuoi lanh", "tinh ngoai", "hai phong",
                "thiu", "van chuyen",
            )
        )
        raw_fresh_ambiguous = (
            "yen tuoi" in ascii_lower
            and kind_hint is None
            and not has_weight_or_vol
            and not is_cold_chain_delivery
        )

        # Prioritize outer pack forms (lốc/hộp/khay) BEFORE inner units (hũ/chén/gói)
        # and NEVER assign package_form="thố" when raw_material ("yến thô") is detected.
        package_form: str | None = None
        if has_vi_accents:
            if re.search(r"\b(?:lốc|log)\b", cleaned_raw_for_pkg):
                package_form = "lốc"
            elif "hộp quà" in cleaned_raw_for_pkg or re.search(r"\bhộp\b", cleaned_raw_for_pkg):
                package_form = "hộp"
            elif re.search(r"\bkhay\b", cleaned_raw_for_pkg):
                package_form = "khay"
            elif kind_hint != "raw_material" and not has_accented_tho_raw and re.search(r"\bthố\b", cleaned_raw_for_pkg):
                package_form = "thố"
            elif re.search(r"\bchén\b", cleaned_raw_for_pkg):
                package_form = "chén"
            elif re.search(r"\bhũ\b", cleaned_raw_for_pkg):
                package_form = "hũ"
            elif re.search(r"\b(?:túi|gói)\b", cleaned_raw_for_pkg):
                package_form = "túi/gói"
        else:
            if re.search(r"\b(loc|log)\b", cleaned_ascii_for_pkg):
                package_form = "lốc"
            elif "hop qua" in cleaned_ascii_for_pkg or re.search(r"\bhop\b", cleaned_ascii_for_pkg):
                package_form = "hộp"
            elif re.search(r"\bkhay\b", cleaned_ascii_for_pkg):
                package_form = "khay"
            elif kind_hint != "raw_material" and not has_accented_tho_raw and re.search(r"\btho\b", cleaned_ascii_for_pkg):
                package_form = "thố"
            elif re.search(r"\bchen\b", cleaned_ascii_for_pkg):
                package_form = "chén"
            elif re.search(r"\bhu\b", cleaned_ascii_for_pkg):
                package_form = "hũ"
            elif re.search(r"\b(tui|goi)\b", cleaned_ascii_for_pkg):
                package_form = "túi/gói"

        # Strict separation of volume (ml) and weight (g/gr/kg)
        vol_m = re.search(r"\b(\d+)\s*ml\b", ascii_lower)
        volume_ml = f"{vol_m.group(1)}ml" if vol_m else None

        weight_g: str | None = None
        wt_m = re.search(r"\b(\d+)\s*(g|gr|gram|kg)\b", ascii_lower)
        if wt_m:
            num = int(wt_m.group(1))
            unit = wt_m.group(2)
            weight_g = f"{num * 1000}g" if unit == "kg" else f"{num}g"

        # Multi-tag audience, recipient, health constraints, occasion & budget extraction
        audience_tags_list: list[str] = []
        health_constraints_list: list[str] = []
        recipient: str | None = None
        sugar_preference = "any"
        occasion: str | None = None

        is_kids_q = any(k in ascii_lower for k in ("tre em", "cho be", "em be", "tre nho")) or bool(
            re.search(r"\bbe\b(?!\s+(?:vo|nap|chai|hu|ly|chen|coc|hop)\b)", ascii_lower)
        )
        if is_kids_q:
            audience_tags_list.append("trẻ em")
            recipient = recipient or "trẻ em"

        # Detect infant < 12 months hard safety constraint
        m_age_months = re.search(r"\b(\d{1,2})\s*thang(?:\s+tuoi)?\b", ascii_lower)
        if (
            (m_age_months and int(m_age_months.group(1)) < 12)
            or any(k in ascii_lower for k in ("duoi 12 thang", "duoi 1 tuoi", "so sinh", "duoi mot tuoi"))
        ):
            health_constraints_list.append("under_12m")
            if "trẻ em" not in audience_tags_list:
                audience_tags_list.append("trẻ em")
            recipient = "trẻ dưới 12 tháng"

        # Diabetes / sugar-free / low-sugar dietary constraints
        has_diabetes = any(
            k in ascii_lower
            for k in ("tieu duong", "tieu dg", "duong huyet", "dai thao duong", "diabetic", "diabetes")
        )
        has_no_sugar = (
            any(
                k in ascii_lower
                for k in (
                    "khong duong", "k dug", "an kieng", "giam can", "giu dang",
                    "tap gym", "giam mo", "eat clean", "keto", "low carb",
                    "sugar free", "sugar-free", "no sugar", "weight loss", "diet",
                )
            )
            or bool(re.search(r"\bgym\b", ascii_lower))
        )
        has_low_sugar = "it duong" in ascii_lower
        if has_diabetes or has_no_sugar or has_low_sugar:
            audience_tags_list.append("không đường / ăn kiêng")
            if has_diabetes:
                health_constraints_list.append("diabetes")
                sugar_preference = "no_sugar"
            elif has_no_sugar:
                sugar_preference = "no_sugar"
            elif has_low_sugar:
                sugar_preference = "low_sugar"

        # Pregnancy / breastfeeding health constraint
        if any(k in ascii_lower for k in ("ba bau", "me bau", "mang thai", "thai ky", "cho con bu", "phu nu mang thai")):
            health_constraints_list.append("pregnancy")
            recipient = recipient or "mẹ bầu"

        # Gift occasion
        if any(
            k in ascii_lower
            for k in (
                "qua bieu", "lam qua", "bieu tang", "hop qua", "qua tet",
                "qua tang", "tang tet", "bieu tet", "dip tet", "bieu sep", "tang sep",
                "bieu bo me", "tang bo me", "bieu ong ba", "tang ong ba",
            )
        ):
            audience_tags_list.append("quà biếu")
            occasion = "gift"

        # Recovery / elderly audience (loaded dynamically from policy_config)
        recovery_kws, _ = _get_recovery_audience_config()
        if any(k in ascii_lower for k in recovery_kws):
            audience_tags_list.append("bồi bổ / mới ốm dậy")
            if any(k in ascii_lower for k in ("nguoi lon tuoi", "nguoi gia", "ong ba", "bo me")):
                recipient = recipient or "người lớn tuổi"
            if any(
                k in ascii_lower
                for k in ("moi om day", "om day", "suy nhuoc", "moi benh day", "xuat vien", "ra vien", "phuc hoi")
            ):
                health_constraints_list.append("recovery")
                recipient = recipient or "người mới ốm dậy"

        if not audience_tags_list and re.search(r"\b(?:ca gia dinh|gia dinh|ca nha|moi lua tuoi)\b", ascii_lower):
            audience_tags_list.append("cả gia đình")

        if occasion is None and any(k in ascii_lower for k in ("uong hang ngay", "dung hang ngay", "gia dinh", "boi bo")):
            occasion = "daily"

        target_audience: str | None = audience_tags_list[0] if audience_tags_list else None
        budget_min, budget_max = _extract_budget_range(ascii_lower)

        upgrade_hint: str | None = None
        rejected_hint: str | None = None
        if any(k in ascii_lower for k in ("cao cap", "thuong hang", "tot hon", "xin hon", "sang hon")):
            upgrade_hint = "cao_cap"
            rejected_hint = "more_premium"
        elif any(k in ascii_lower for k in ("re hon", "mem hon", "it tien hon", "tiet kiem hon", "binh dan hon")):
            rejected_hint = "cheaper"

        # Fix referential marker "no" so Vietnamese "nở" ("rong nho ngâm bao lâu thì nở"), "nợ", "nổ", "nộ" never false-match.
        has_accents = ascii_lower != raw_lower
        refs_list: list[str] = []
        for phrase in cls._REFERENTIAL_PHRASES:
            if phrase == "no":
                if has_accents:
                    if re.search(r"(?<!\w)nó(?!\w)", raw_lower):
                        refs_list.append(phrase)
                else:
                    if (
                        re.search(r"(?<![a-z0-9])no(?![a-z0-9])", ascii_lower)
                        and not re.search(r"\b(?:thi|cho|de|se|da|bi|an)\s+no\b", ascii_lower)
                        and not any(k in ascii_lower for k in ("ngam", "rong nho", "no tuoi", "no gion"))
                    ):
                        refs_list.append(phrase)
            elif re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", ascii_lower):
                refs_list.append(phrase)
        refs = tuple(refs_list)

        tokens = re.findall(r"[^\W_]+", cleaned_ascii_for_pkg)
        keywords = tuple(
            tok for tok in tokens
            if len(tok) >= 2 and tok not in cls._STOPWORDS
        )

        return ExtractedProductEntities(
            raw_query=raw,
            normalized_ascii=ascii_lower,
            product_line=product_line,
            product_kind_hint=kind_hint,
            package_form=package_form,
            volume_ml=volume_ml,
            weight_g=weight_g,
            target_audience=target_audience,
            audience_tags=tuple(audience_tags_list),
            recipient=recipient,
            budget_min=budget_min,
            budget_max=budget_max,
            sugar_preference=sugar_preference,
            health_constraints=tuple(dict.fromkeys(health_constraints_list)),
            occasion=occasion,
            rejected_hint=rejected_hint,
            referential_markers=refs,
            upgrade_hint=upgrade_hint,
            raw_fresh_ambiguous=raw_fresh_ambiguous,
            keywords=keywords,
        )


class AliasMatcher:
    """Matches customer terms against product_catalog & product_aliases (supports typos & unaccented)."""

    _INFORMAL_SYNONYMS: dict[str, tuple[str, ...]] = {
        "sua yen": ("sua yen", "dt-stk70"),
        "tu vi": ("tu vi", "dt-ytv70"),
        "dong trung": ("dong trung ha thao", "dt-ydt70"),
        "nhan sam": ("nhan sam", "dt-ys70"),
        "duong phen": ("duong phen",),
        "khong duong": ("khong duong",),
        "rong nho": ("rong nho",),
        "yen chung": ("yen chung", "dtnest", "khanest"),
    }

    def __init__(self, db: Database) -> None:
        self.db = db

    def load_team_products(self, team_id: str) -> list[ProductCandidate]:
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM product_catalog WHERE team_id = ? AND is_active = 1 ORDER BY name ASC",
                    (team_id,),
                ).fetchall()
                if not rows:
                    return []

                # Bulk-load attributes & aliases in 2 queries instead of 2*N N+1 queries per turn
                attrs_by_pid: dict[str, dict[str, str]] = {}
                for ar in conn.execute(
                    "SELECT product_id, attr_key, attr_value FROM product_attributes WHERE team_id = ?",
                    (team_id,),
                ).fetchall():
                    attrs_by_pid.setdefault(str(ar["product_id"]), {})[str(ar["attr_key"])] = str(ar["attr_value"])

                aliases_by_pid: dict[str, list[str]] = {}
                for al in conn.execute(
                    "SELECT product_id, alias_text FROM product_aliases WHERE team_id = ?",
                    (team_id,),
                ).fetchall():
                    aliases_by_pid.setdefault(str(al["product_id"]), []).append(str(al["alias_text"]))

                candidates: list[ProductCandidate] = []
                for r in rows:
                    pid = str(r["id"])
                    candidates.append(
                        ProductCandidate(
                            product_id=pid,
                            sku=r["sku"],
                            name=str(r["name"]),
                            category=str(r["category"]),
                            product_kind=str(r["product_kind"]),
                            product_line=str(r["product_line"]),
                            spec_unit=str(r["spec_unit"]),
                            description=str(r["description"]),
                            source_ref=str(r["source_ref"]),
                            verification_status=str(r["verification_status"]),
                            attributes=attrs_by_pid.get(pid, {}),
                            aliases=aliases_by_pid.get(pid, []),
                        )
                    )
                return candidates
            finally:
                self.db._close_conn(conn)

    def match(
        self,
        team_id: str,
        entities: ExtractedProductEntities,
        pool: list[ProductCandidate] | None = None,
    ) -> list[ProductCandidate]:
        candidates = pool if pool is not None else self.load_team_products(team_id)
        if not candidates:
            return []

        expanded_terms = set(entities.keywords)
        for phrase, syns in self._INFORMAL_SYNONYMS.items():
            if phrase in entities.normalized_ascii:
                for s in syns:
                    expanded_terms.update(re.findall(r"[^\W_]+", s))

        # Build team vocabulary for light typo correction (STRICTLY from primary names/SKUs/lines/aliases,
        # never from incidental description prose which collides with everyday Vietnamese words).
        vocab: set[str] = set()
        cand_primary_tokens: list[set[str]] = []
        cand_desc_tokens: list[set[str]] = []
        for c in candidates:
            primary_hay = strip_vietnamese_accents(
                " ".join([c.name, c.sku or "", c.product_line, c.spec_unit, *c.aliases])
            ).lower()
            desc_hay = strip_vietnamese_accents(c.description).lower()
            p_toks = set(re.findall(r"[^\W_]+", primary_hay))
            d_toks = set(re.findall(r"[^\W_]+", desc_hay))
            cand_primary_tokens.append(p_toks)
            cand_desc_tokens.append(d_toks)
            vocab.update(t for t in p_toks if len(t) >= 3)

        fuzzy_skip_words = {
            "chua", "chieu", "sang", "trua", "ngay", "khong", "duoc", "cung",
            "nhung", "nguoi", "thang", "nuoc", "trong", "ngoai", "truoc",
            "tranh", "truc", "tiep", "lanh", "nang", "chay", "dung", "uong",
            "thich", "muon", "dang", "phai", "khac", "nhieu", "chut", "thoi",
            "khoan", "them", "cong", "hanh", "giao", "hang", "shop", "khach",
        }
        # Avoid homonym collision: "chứng nhận" (certification) splitting into "chung"+"nhan"
        # and falsely matching "Yến chưng ... Nhân Sâm" (DT-YS70).
        if re.search(r"\bchung\s+nhan\b", entities.normalized_ascii):
            fuzzy_skip_words.update({"chung", "nhan"})
            if not re.search(r"\byen\s+chung\b", entities.normalized_ascii):
                expanded_terms.discard("chung")
            if not re.search(r"\bnhan\s+sam\b", entities.normalized_ascii):
                expanded_terms.discard("nhan")
        corrected_terms = set(expanded_terms)
        for tok in expanded_terms:
            if len(tok) >= 4 and tok not in vocab and tok not in fuzzy_skip_words:
                close = get_close_matches(tok, vocab, n=1, cutoff=0.82)
                if close:
                    corrected_terms.add(close[0])

        direct_matches: list[ProductCandidate] = []
        desc_only_matches: list[ProductCandidate] = []
        for c, p_toks, d_toks in zip(candidates, cand_primary_tokens, cand_desc_tokens):
            score = 0.0
            reasons: list[str] = []
            has_direct_match = False

            if c.sku and re.search(
                rf"(?<![a-z0-9]){re.escape(c.sku.lower())}(?![a-z0-9])",
                entities.normalized_ascii,
            ):
                score += 1.0
                reasons.append(f"sku:{c.sku}")
                has_direct_match = True
            elif c.sku and "-" in c.sku:
                sku_suffix = c.sku.split("-", 1)[1].lower()
                if len(sku_suffix) >= 4 and re.search(
                    rf"(?<![a-z0-9\-]){re.escape(sku_suffix)}(?![a-z0-9])",
                    entities.normalized_ascii,
                ):
                    score += 0.55
                    reasons.append(f"sku_suffix:{c.sku}")
                    has_direct_match = True

            for al in c.aliases:
                al_ascii = strip_vietnamese_accents(al).lower()
                if not al_ascii or len(al_ascii) < 4:
                    continue
                is_sku_alias = al_ascii == (c.sku or "").lower() or bool(
                    re.fullmatch(r"[a-z]{2,4}-[a-z0-9]+", al_ascii)
                )
                matched_alias = (
                    bool(
                        re.search(
                            rf"(?<![a-z0-9]){re.escape(al_ascii)}(?![a-z0-9])",
                            entities.normalized_ascii,
                        )
                    )
                    if is_sku_alias
                    else al_ascii in entities.normalized_ascii
                )
                if matched_alias:
                    score += 0.65
                    reasons.append(f"alias:{al}")
                    has_direct_match = True
                    break

            p_overlap = corrected_terms & p_toks
            d_overlap = (corrected_terms & d_toks) - p_overlap
            all_overlap = p_overlap | d_overlap

            if all_overlap and corrected_terms:
                if p_overlap:
                    p_ratio = len(p_overlap) / max(1, len(corrected_terms))
                    p_cov = len(p_overlap) / max(1, len(p_toks))
                    strong_name_match = len(p_overlap) >= 3 or (len(p_overlap) >= 2 and p_cov >= 0.45)
                    if not reasons and len(corrected_terms) >= 2 and not strong_name_match and (
                        (len(p_overlap) < 2 and p_ratio < 0.5) or p_ratio < 0.35
                    ):
                        pass
                    else:
                        score += 0.55 * max(p_ratio, 0.7 * p_cov if strong_name_match else 0.0)
                        reasons.append(f"name_tokens:{','.join(sorted(p_overlap))}")
                        has_direct_match = True
                elif d_overlap:
                    desc_stopwords = {
                        "toi", "minh", "anh", "chi", "ban", "cho", "nay", "the", "nao",
                        "co", "la", "cua", "va", "hay", "duoc", "khong", "gi", "voi",
                        "them", "lai", "rat", "tot", "nhu", "lam", "xem", "can", "bi",
                        "hon", "nhieu", "thu", "thich", "dang", "hoc", "choi", "biet",
                        "nguoi", "dung", "moi", "ngay", "hom", "con", "khi", "tu",
                        # Generic policy/commerce terms that appear incidentally in product descriptions
                        "chinh", "sach", "hang", "giao", "kiem", "van", "chuyen",
                        "doi", "tra", "thanh", "toan", "cod", "ship", "freeship", "bao", "hanh",
                        # Everyday time, weather, sensory, motion, storage, and generic prose words
                        "sang", "trua", "chieu", "toi", "gio", "dau", "cuoi", "day",
                        "an", "uong", "chua", "chuan", "nang", "anh", "tranh", "truc", "tiep",
                        "lanh", "mat", "nong", "am", "kho", "rao", "ngon", "ngot", "thom",
                        "mem", "gion", "tuoi", "cu", "het", "xong", "roi", "chay", "tui",
                        "nuoc", "loc", "nha", "cua", "ghe", "qua", "len", "xuong", "di", "ve",
                        "den", "nhung", "cac", "mot", "hai", "bon", "nam", "sau", "bay", "tam",
                        "chin", "muoi", "quan", "huong", "dan", "cach", "pha", "che", "bien",
                        "khach", "shop", "thoi", "gian", "thuc", "pham", "cong", "ty", "san",
                        "xuat", "viet", "khanh", "hoa", "trang",
                    }
                    meaningful_d = {t for t in d_overlap if len(t) >= 3 and t not in desc_stopwords}
                    if not meaningful_d:
                        continue
                    d_ratio = len(meaningful_d) / max(1, len(corrected_terms))
                    if not reasons and len(corrected_terms) >= 2 and (len(meaningful_d) < 2 or d_ratio < 0.45):
                        continue
                    score += 0.25 * d_ratio
                    reasons.append(f"desc_tokens:{','.join(sorted(meaningful_d))}")

            if entities.product_line and c.product_line.lower() == entities.product_line.lower():
                score += 0.25
                reasons.append(f"line:{c.product_line}")
                has_direct_match = True

            # Slight boost when the product's primary name starts with the matched line/keyword
            # (e.g. "rong nho" -> "Okinawa - Rong nho tách nước" over "Baby Joy - Nước trái cây yến sào rong nho").
            if p_overlap and "rong" in p_overlap and "nho" in p_overlap:
                if "rong nho" in strip_vietnamese_accents(c.name).lower() and "nuoc trai cay" not in strip_vietnamese_accents(c.name).lower():
                    score += 0.08

            if score > 0.0:
                c.score = round(score, 4)
                c.matched_reasons = reasons
                if has_direct_match:
                    direct_matches.append(c)
                else:
                    desc_only_matches.append(c)

        # Prefer direct name/alias/SKU matches over incidental description-only mentions
        scored = direct_matches if direct_matches else desc_only_matches
        scored.sort(key=lambda x: (-x.score, x.name))
        return scored


class AttributeMatcher:
    """Applies strict ml/g, package_form, kind, and audience attribute matching."""

    @staticmethod
    def apply(
        candidates: list[ProductCandidate],
        entities: ExtractedProductEntities,
    ) -> tuple[list[ProductCandidate], dict[str, str], list[str]]:
        matched_attrs: dict[str, str] = {}
        unmatched_attrs: list[str] = []

        if entities.product_kind_hint:
            matched_attrs["product_kind"] = entities.product_kind_hint
        if entities.package_form:
            matched_attrs["package_form"] = entities.package_form
        if entities.volume_ml:
            matched_attrs["volume_ml"] = entities.volume_ml
        if entities.weight_g:
            matched_attrs["weight_g"] = entities.weight_g
        if entities.target_audience:
            matched_attrs["target_audience"] = entities.target_audience

        filtered = list(candidates)

        # Explicit product_line filtering when customer names a specific line (e.g. KhaNest vs DTNest)
        if entities.product_line and filtered:
            line_matches = [c for c in filtered if c.product_line.lower() == entities.product_line.lower()]
            if line_matches:
                filtered = line_matches
                matched_attrs["product_line"] = entities.product_line

        # Strict product_kind filtering (never conflate raw_material and finished_product)
        if entities.product_kind_hint:
            filtered = [c for c in filtered if c.product_kind == entities.product_kind_hint]
            if not filtered:
                unmatched_attrs.append(f"product_kind={entities.product_kind_hint}")

        # Strict ml filtering (must match ml, never g)
        if entities.volume_ml and filtered:
            vol_num = entities.volume_ml.replace("ml", "")
            vol_re = re.compile(rf"\b{re.escape(vol_num)}\s*ml\b", re.IGNORECASE)
            vol_matches = [
                c for c in filtered
                if vol_re.search(f"{c.name} {c.spec_unit} {c.description}")
            ]
            if not vol_matches:
                unmatched_attrs.append(f"volume={entities.volume_ml}")
                filtered = []
            else:
                for c in vol_matches:
                    c.score += 0.35
                    c.matched_reasons.append(f"volume:{entities.volume_ml}")
                filtered = vol_matches

        # Strict weight filtering (must match g/gr, never ml)
        if entities.weight_g and filtered:
            wt_num = entities.weight_g.replace("g", "")
            wt_re = re.compile(rf"\b{re.escape(wt_num)}\s*(g|gr|gram)\b", re.IGNORECASE)
            wt_matches = [
                c for c in filtered
                if wt_re.search(f"{c.name} {c.spec_unit} {c.description}")
            ]
            if not wt_matches:
                unmatched_attrs.append(f"weight={entities.weight_g}")
                filtered = []
            else:
                for c in wt_matches:
                    c.score += 0.35
                    c.matched_reasons.append(f"weight:{entities.weight_g}")
                filtered = wt_matches

        # Package form filtering (use word-boundary match so 'tho' does not match 'thoi'/'thong')
        if entities.package_form and filtered:
            pkg_ascii = strip_vietnamese_accents(entities.package_form).lower()
            if pkg_ascii == "tui/goi":
                pkg_re = re.compile(r"\b(tui|goi)\b")
            else:
                pkg_re = re.compile(rf"\b{re.escape(pkg_ascii)}\b")
            pkg_matches = [
                c for c in filtered
                if c.attributes.get("package_form") == entities.package_form
                or c.attributes.get("packaging") == entities.package_form
                or (entities.package_form == "túi/gói" and c.attributes.get("packaging") in {"túi", "gói", "túi/gói"})
                or pkg_re.search(strip_vietnamese_accents(f"{c.name} {c.spec_unit}").lower())
            ]
            if not pkg_matches:
                unmatched_attrs.append(f"package_form={entities.package_form}")
                filtered = []
            else:
                for c in pkg_matches:
                    c.score += 0.25
                    c.matched_reasons.append(f"package:{entities.package_form}")
                filtered = pkg_matches

        # Hard safety & multi-tag audience / dietary filtering
        def _is_sugar_free_candidate(c: ProductCandidate) -> bool:
            if c.attributes.get("sugar_free", "").lower() == "true":
                return True
            hay = strip_vietnamese_accents(
                f"{c.name} {c.description} {c.spec_unit} {c.attributes.get('target_audience', '')}"
            ).lower()
            return any(m in hay for m in ("khong duong", "isomalt"))

        def _is_gift_candidate(c: ProductCandidate) -> bool:
            if c.attributes.get("gift_worthy", "").lower() == "true":
                return True
            hay = strip_vietnamese_accents(
                f"{c.name} {c.spec_unit} {c.attributes.get('target_audience', '')}"
            ).lower()
            return any(m in hay for m in ("hop qua", "hop 2", "hop 4", "hop che yen", "qua bieu"))

        def _is_kids_candidate(c: ProductCandidate) -> bool:
            hay = strip_vietnamese_accents(
                f"{c.name} {c.description} {c.spec_unit} {c.attributes.get('target_audience', '')}"
            ).lower()
            return any(m in hay for m in ("tre em", "sua yen", "baby"))

        def _is_recovery_candidate(c: ProductCandidate, recovery_skus: frozenset[str]) -> bool:
            if (c.sku or "").upper() in recovery_skus:
                return True
            attr_aud = strip_vietnamese_accents(c.attributes.get("target_audience", "")).lower()
            return any(m in attr_aud for m in ("boi bo", "moi om day", "nguoi lon tuoi"))

        all_tags = list(entities.audience_tags) or ([entities.target_audience] if entities.target_audience else [])
        hard_safety_applied = False

        # 1. Hard safety constraint: infants < 12 months MUST NOT be recommended products requiring >= 12m
        if "under_12m" in entities.health_constraints and filtered:
            safe_infant = [
                c for c in filtered
                if c.attributes.get("min_age_months") and c.attributes["min_age_months"].isdigit()
                and int(c.attributes["min_age_months"]) < 12
            ]
            filtered = safe_infant
            hard_safety_applied = True
            if not filtered:
                unmatched_attrs.append("safety:under_12m")

        # 2. Hard safety constraint: diabetes / explicit no-sugar MUST NEVER fall back to sugared items
        requires_sugar_free = (
            "diabetes" in entities.health_constraints
            or entities.sugar_preference == "no_sugar"
            or "không đường / ăn kiêng" in all_tags
        )
        if requires_sugar_free and filtered:
            sf_matches = [c for c in filtered if _is_sugar_free_candidate(c)]
            if sf_matches:
                for c in sf_matches:
                    c.score += 0.35
                    c.matched_reasons.append("safety:sugar_free")
                filtered = sf_matches
                hard_safety_applied = True
            elif "diabetes" in entities.health_constraints or entities.sugar_preference == "no_sugar":
                # Never silently drop diabetic/no-sugar safety constraint!
                filtered = []
                unmatched_attrs.append("safety:sugar_free")
                hard_safety_applied = True

        # 3. Soft audience / occasion tags (intersect cleanly; if empty after safety filter, preserve safety set!)
        _, recovery_skus = _get_recovery_audience_config()
        for tag in all_tags:
            if not filtered or tag == "không đường / ăn kiêng":
                continue
            if tag == "quà biếu":
                gift_matches = [c for c in filtered if _is_gift_candidate(c)]
                if gift_matches:
                    for c in gift_matches:
                        c.score += 0.30
                        if "hop qua" in strip_vietnamese_accents(c.name).lower():
                            c.score += 0.25
                        c.matched_reasons.append(f"audience:{tag}")
                    filtered = gift_matches
                elif hard_safety_applied:
                    unmatched_attrs.append("soft_relaxed:quà biếu")
            elif tag == "bồi bổ / mới ốm dậy":
                sku_rec_matches = [c for c in filtered if (c.sku or "").upper() in recovery_skus]
                rec_matches = (
                    sku_rec_matches
                    if sku_rec_matches
                    else [c for c in filtered if _is_recovery_candidate(c, recovery_skus)]
                )
                if rec_matches:
                    for c in rec_matches:
                        c.score += 0.35
                        c.matched_reasons.append(f"audience:{tag}")
                    filtered = rec_matches
                elif hard_safety_applied:
                    unmatched_attrs.append("soft_relaxed:bồi bổ / mới ốm dậy")
            elif tag == "trẻ em":
                kids_matches = [c for c in filtered if _is_kids_candidate(c)]
                if kids_matches:
                    for c in kids_matches:
                        c.score += 0.30
                        c.matched_reasons.append(f"audience:{tag}")
                    filtered = kids_matches
                elif hard_safety_applied:
                    unmatched_attrs.append("soft_relaxed:trẻ em")
            elif tag == "cả gia đình":
                family_matches = [
                    c for c in filtered
                    if "yen" in strip_vietnamese_accents(f"{c.name} {c.category}").lower()
                    and c.product_kind == "finished_product"
                ]
                if family_matches:
                    for c in family_matches:
                        c.score += 0.20
                        c.matched_reasons.append(f"audience:{tag}")
                    filtered = family_matches
                elif hard_safety_applied:
                    unmatched_attrs.append("soft_relaxed:cả gia đình")

        # Upgrade hint ("cao cấp hơn")
        if entities.upgrade_hint == "cao_cap" and filtered:
            prem = [
                c for c in filtered
                if any(k in strip_vietnamese_accents(f"{c.name} {c.product_line}").lower() for k in ("dtnest", "che yen", "cao cap"))
            ]
            if prem:
                for c in prem:
                    c.score += 0.25
                    c.matched_reasons.append("tier:cao_cap")
                filtered = prem

        filtered.sort(key=lambda x: (-x.score, x.name))
        return filtered, matched_attrs, unmatched_attrs


class ProductDisambiguator:
    """Decides whether a unique product is identified or clarification is required."""

    @staticmethod
    def evaluate(
        candidates: list[ProductCandidate],
        entities: ExtractedProductEntities,
    ) -> tuple[ProductCandidate | None, bool, str | None]:
        if not candidates:
            return None, False, None

        if len(candidates) == 1:
            return candidates[0], False, None

        # If exactly one candidate explicitly matched by SKU token boundary, select it directly.
        sku_matched = [
            c for c in candidates if any(r.startswith("sku:") for r in c.matched_reasons)
        ]
        if len(sku_matched) == 1:
            return sku_matched[0], False, None

        # If a bare SKU suffix without brand prefix (e.g. "ydp70l6") matches >= 2 brand lines
        # (KN-YDP70L6 and DT-YDP70L6), always ask clarification instead of auto-picking one.
        suffix_matched = [
            c for c in candidates if any(r.startswith("sku_suffix:") for r in c.matched_reasons)
        ]
        if len(suffix_matched) >= 2 and not entities.product_line:
            preview = ", ".join(
                f"{c.name} ({c.sku})" if c.sku else c.name
                for c in suffix_matched[:4]
            )
            question = (
                f"DT Food hiện có nhiều dòng cùng quy cách mã này: {preview}. "
                "Anh/chị đang quan tâm dòng KhaNest hay DTNest để em báo giá chính xác nhất ạ?"
            )
            return None, True, question

        top = candidates[0]
        second = candidates[1]
        # Only auto-select if top clearly dominates second AND SKU or unambiguous attributes matched.
        # Never auto-collapse broad gift-box discovery queries ("hộp quà tết", "quà biếu sếp") without
        # an explicit SKU, product line, or specific flavor/dietary constraint.
        top_sku_hit = bool(
            top.sku
            and re.search(
                rf"(?<![a-z0-9]){re.escape(top.sku.lower())}(?![a-z0-9])",
                entities.normalized_ascii,
            )
        )
        specific_flavor_markers = (
            "duong phen", "khong duong", "nhan sam", "dong trung", "tu vi",
            "tre em", "sua yen", "rong nho", "ngu vi", "che yen", "thach", "baby joy",
        )
        is_broad_gift_query = (
            entities.occasion == "gift"
            and not top_sku_hit
            and not entities.product_line
            and entities.sugar_preference == "any"
            and not any(m in entities.normalized_ascii for m in specific_flavor_markers)
        )
        if not is_broad_gift_query and (top.score - second.score) >= 0.25 and (top_sku_hit or top.score >= 1.15):
            return top, False, None

        preview = ", ".join(
            f"{c.name}" + (f" ({c.spec_unit})" if c.spec_unit else "")
            for c in candidates[:4]
        )
        question = (
            f"DT Food hiện có một số sản phẩm phù hợp: {preview}. "
            "Anh/chị đang quan tâm cụ thể đến dòng hoặc quy cách nào để em báo thông tin chính xác nhất ạ?"
        )
        return None, True, question


class ProductContextResolver:
    """Resolves referential product mentions using per-customer conversation context."""

    @staticmethod
    def resolve(
        entities: ExtractedProductEntities,
        all_products: list[ProductCandidate],
        conversation_context: dict[str, Any] | None,
    ) -> tuple[list[ProductCandidate], bool, str | None]:
        """Return (resolved_candidates, missing_context, clarification_question)."""
        ctx = conversation_context or {}
        mentioned_ids = [str(x) for x in ctx.get("mentioned_products", []) if x]
        selected_id = str(ctx.get("selected_product_id") or "")

        by_id = {p.product_id: p for p in all_products}
        prior_candidates = [by_id[pid] for pid in ([selected_id] + mentioned_ids) if pid in by_id]
        # Deduplicate preserving order
        seen: set[str] = set()
        unique_prior: list[ProductCandidate] = []
        for p in prior_candidates:
            if p.product_id not in seen:
                seen.add(p.product_id)
                unique_prior.append(p)

        # Preserve hehe/main's active-product continuity for short follow-ups ("bao nhiêu", "được tặng mấy"),
        # while avoiding hijacking pure policy questions, off-topic chatter, or explicit flavor/line switches.
        selected_prod_early = by_id.get(selected_id) if selected_id else None
        selected_name_ascii = (
            strip_vietnamese_accents(selected_prod_early.name).lower()
            if selected_prod_early is not None
            else ""
        )
        msg_ascii = entities.normalized_ascii or ""
        flavor_keywords = (
            "dong trung", "tre em", "khong duong", "duong phen", "tu vi",
            "che yen", "rong nho", "thach", "baby joy", "sua yen", "nhan sam",
        )
        switched_flavor = any(
            kw in msg_ascii and kw not in selected_name_ascii
            for kw in flavor_keywords
        )
        asked_general_menu = any(
            w in msg_ascii
            for w in (
                "menu", "bang gia", "co nhung loai", "loai khac",
                "dong khac", "san pham khac", "ban gi", "con loai nao",
                "hop qua",
            )
        )
        is_policy_query = (
            any(
                w in msg_ascii
                for w in (
                    "chinh sach", "giao hang", "kiem hang", "doi tra", "hoan tra",
                    "van chuyen", "ship", "thanh toan", "cod", "freeship", "bao hanh",
                    "gia map", "chiet khau", "dai ly", "nha phan phoi",
                )
            )
            or bool(re.search(r"\bmap\b", msg_ascii))
        )
        has_explicit_sku = bool(
            re.search(
                r"\b(?:kn-[a-z0-9]+|dt-[a-z0-9]+|bdt-[a-z0-9]+|tm4v|hcytt|cyh4|cyh2|cyrn|cynv|ttrn\d*|bj[a-z0-9]+)\b",
                msg_ascii,
            )
        )
        is_topic_switch = bool(
            entities.product_line
            or entities.target_audience
            or has_explicit_sku
            or switched_flavor
            or asked_general_menu
            or is_policy_query
        )
        is_followup_signal = bool(
            re.search(
                r"\b(?:gia|bao nhieu|nhieu tien|mua|tang|may\s+(?:tho|hu|chen|hop|loc)|"
                r"can\s+(?:du\s+)?\d+|tong\s+(?:cong|tien|nhan)|khuyen mai|uu dai|"
                r"thanh phan|cach dung|bao quan|quy cach|dat|chot|lay)\b",
                msg_ascii,
            )
        )
        keep_active_product = (
            bool(selected_id)
            and selected_prod_early is not None
            and not is_topic_switch
            and is_followup_signal
        )

        if not entities.referential_markers and entities.upgrade_hint != "cao_cap":
            if not unique_prior or has_explicit_sku or is_policy_query:
                return [], False, None
            if entities.product_line or entities.volume_ml or entities.weight_g:
                return [], False, None
            other_family_markers = (
                "rong nho", "thach", "che yen", "nuoc yen", "khanest", "dtnest",
                "okinawa", "kids", "baby joy", "yem", "saffron", "dong trung",
                "nhan sam", "sua yen", "yen tuoi", "yen tho", "yen to",
                "tre em", "tu vi", "canxi", "taurine",
            )
            if any(m in entities.normalized_ascii for m in other_family_markers):
                return [], False, None
            if re.search(r"\bco\b.{1,40}\b(?:khong|k|ko)\b", entities.normalized_ascii) and not re.search(
                r"\b(?:freeship|ship|giao|khuyen mai|uu dai|tang|con hang|ton kho|bao hanh|doi tra)\b",
                entities.normalized_ascii,
            ):
                return [], False, None
            def _prior_matches_pkg(p: ProductCandidate) -> bool:
                if not entities.package_form:
                    return False
                if p.attributes.get("package_form") == entities.package_form:
                    return True
                if entities.package_form == "hộp":
                    p_norm = strip_vietnamese_accents(f"{p.name} {p.spec_unit}").lower()
                    return "hop qua" in p_norm or "hop 2 " in p_norm or "hop 4 " in p_norm
                return False

            if "hop qua" in entities.normalized_ascii:
                gift_prior = [
                    p for p in unique_prior
                    if _prior_matches_pkg(p) and "hop qua" in strip_vietnamese_accents(p.name).lower()
                ]
                if len(gift_prior) >= 2:
                    return gift_prior, False, None
                return [], False, None

            if selected_id and selected_id in by_id and _prior_matches_pkg(by_id[selected_id]):
                return [by_id[selected_id]], False, None
            pkg_match = [p for p in unique_prior if _prior_matches_pkg(p)]
            is_qty_price_followup = bool(
                re.search(
                    r"\b(?:bao nhieu|may\s+(?:tho|hu|chen|hop|loc)|can\s+(?:du\s+)?\d+|"
                    r"mua\s+(?:bao nhieu|may)|tang\s+(?:bao nhieu|may)|tong\s+(?:cong|tien|nhan))\b",
                    entities.normalized_ascii,
                )
            )
            if pkg_match:
                return pkg_match, False, None
            if is_qty_price_followup:
                if selected_id and selected_id in by_id:
                    return [by_id[selected_id]], False, None
                return unique_prior, False, None
            if keep_active_product and selected_prod_early is not None:
                return [selected_prod_early], False, None
            return [], False, None

        # If user explicitly named a new product line or full spec, treat as topic shift (don't force old product)
        if entities.product_line or (entities.volume_ml and entities.keywords) or (entities.weight_g and entities.keywords):
            return [], False, None

        if "loai con lai" in entities.referential_markers and len(unique_prior) >= 2:
            # Prefer the non-selected mentioned product
            alt = [p for p in unique_prior if p.product_id != selected_id]
            return (alt[:1] if alt else unique_prior[:1]), False, None

        if entities.upgrade_hint == "cao_cap":
            # Upgrade from KhaNest -> DTNest / Chè Yến
            prem = [
                p for p in all_products
                if p.product_line in {"DTNest", "Chè Yến"}
            ]
            if unique_prior and unique_prior[0].attributes.get("package_form"):
                pkg = unique_prior[0].attributes["package_form"]
                same_pkg = [p for p in prem if p.attributes.get("package_form") == pkg]
                if same_pkg:
                    return same_pkg, False, None
            return prem[:5], False, None

        if not unique_prior:
            return (
                [],
                True,
                "Dạ anh/chị đang muốn hỏi về sản phẩm hoặc quy cách nào ạ? Anh/chị nhắn giúp em tên sản phẩm để em kiểm tra chính xác nhé!",
            )

        if entities.package_form:
            def _ctx_matches_pkg(p: ProductCandidate) -> bool:
                if p.attributes.get("package_form") == entities.package_form:
                    return True
                if entities.package_form == "hộp":
                    p_norm = strip_vietnamese_accents(f"{p.name} {p.spec_unit}").lower()
                    return "hop qua" in p_norm or "hop 2 " in p_norm or "hop 4 " in p_norm
                return False

            # If user explicitly refers to the previously selected product ("5 hộp đó", "hộp này")
            # and that selected product matches the mentioned package form, keep it instead of
            # widening back to all mentioned candidates.
            if selected_id and selected_id in by_id and _ctx_matches_pkg(by_id[selected_id]):
                return [by_id[selected_id]], False, None

            pkg_prior = [p for p in unique_prior if _ctx_matches_pkg(p)]
            if pkg_prior:
                return pkg_prior, False, None

        if selected_id and selected_id in by_id:
            return [by_id[selected_id]], False, None

        return unique_prior, False, None


class ProductUnderstandingService:
    """Orchestrates Stage 2 product entity extraction, matching, disambiguation, and conflict lookup."""

    def __init__(self, db: Database, catalog: KnowledgeCatalogService | None = None) -> None:
        self.db = db
        self.catalog = catalog or KnowledgeCatalogService(db=db)
        self.alias_matcher = AliasMatcher(db=db)

    def filter_catalog_by_needs(
        self,
        team_id: str,
        needs: dict[str, Any],
        *,
        as_of_date: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Filter & rank verified catalog products with HARD safety constraints and SOFT budget/packaging relaxation."""
        all_products = self.alias_matcher.load_team_products(team_id)
        health_constraints = {str(h).strip().lower() for h in (needs.get("health_constraints") or []) if h}
        sugar_pref = str(needs.get("sugar_preference") or "any").strip().lower()
        audience_tags = [str(t).strip() for t in (needs.get("audience_tags") or []) if t]
        occasion = str(needs.get("occasion") or "").strip().lower()
        pkg_pref = str(needs.get("package_preference") or "").strip().lower()
        budget_min = needs.get("budget_min")
        budget_max = needs.get("budget_max")
        rejected_hint = str(needs.get("rejected_hint") or "").strip().lower()

        # 1. HARD safety gates (never relaxed)
        safety_reasons: list[str] = []
        if "under_12m" in health_constraints:
            safety_reasons.append("Trẻ dưới 12 tháng tuổi không khuyến nghị dùng các dòng yến chưng/sữa yến hiện có.")
            return {
                "strict_matches": [],
                "relaxed_matches": [],
                "relaxed_constraints": [],
                "safety_blocked": True,
                "safety_reasons": safety_reasons,
            }

        safe_pool: list[ProductCandidate] = []
        requires_no_sugar = ("diabetes" in health_constraints) or (sugar_pref == "no_sugar")
        for p in all_products:
            if p.product_kind != "finished_product":
                continue
            if requires_no_sugar:
                hay = strip_vietnamese_accents(
                    f"{p.name} {p.description} {p.attributes.get('target_audience', '')}"
                ).lower()
                is_sf = p.attributes.get("sugar_free", "").lower() == "true" or "khong duong" in hay or "isomalt" in hay
                if not is_sf:
                    continue
            safe_pool.append(p)

        if not safe_pool:
            if requires_no_sugar:
                safety_reasons.append("Không có sản phẩm không đường phù hợp trong danh mục đã xác minh.")
            return {
                "strict_matches": [],
                "relaxed_matches": [],
                "relaxed_constraints": [],
                "safety_blocked": bool(safety_reasons),
                "safety_reasons": safety_reasons,
            }

        # Attach verified retail prices for budget filtering/sorting
        enriched: list[tuple[ProductCandidate, int | None]] = []
        for p in safe_pool:
            det = self.catalog.get_product_detail(team_id, p.product_id, as_of_date=as_of_date)
            retail_vnd: int | None = None
            for pr in (det or {}).get("prices", []):
                if str(pr.get("price_type", "")).lower() == "retail_vat":
                    retail_vnd = int(pr.get("amount_vnd") or 0) or None
                    break
            enriched.append((p, retail_vnd))

        _, recovery_skus = _get_recovery_audience_config()

        def _matches_soft_audience(p: ProductCandidate) -> bool:
            hay = strip_vietnamese_accents(
                f"{p.name} {p.description} {p.spec_unit} {p.attributes.get('target_audience', '')}"
            ).lower()
            for tag in audience_tags:
                if tag == "không đường / ăn kiêng":
                    continue
                if tag == "quà biếu" and not (
                    p.attributes.get("gift_worthy", "").lower() == "true"
                    or any(m in hay for m in ("hop qua", "hop 2", "hop 4", "hop che yen", "qua bieu"))
                ):
                    return False
                if tag == "trẻ em" and not any(m in hay for m in ("tre em", "sua yen", "baby")):
                    return False
                if tag == "bồi bổ / mới ốm dậy" and not (
                    (p.sku or "").upper() in recovery_skus
                    or any(m in hay for m in ("boi bo", "moi om day", "nguoi lon tuoi", "duong phen", "khong duong", "nhan sam", "dong trung"))
                ):
                    return False
            if occasion == "gift" and "quà biếu" not in audience_tags:
                if not (
                    p.attributes.get("gift_worthy", "").lower() == "true"
                    or any(m in hay for m in ("hop qua", "hop 2", "hop 4", "hop che yen", "qua bieu"))
                ):
                    return False
            return True

        def _matches_pkg(p: ProductCandidate) -> bool:
            if not pkg_pref:
                return True
            if p.attributes.get("package_form", "").lower() == pkg_pref:
                return True
            pkg_ascii = strip_vietnamese_accents(pkg_pref).lower()
            return bool(re.search(rf"\b{re.escape(pkg_ascii)}\b", strip_vietnamese_accents(f"{p.name} {p.spec_unit}").lower()))

        def _matches_budget(price_vnd: int | None) -> bool:
            if budget_min is None and budget_max is None:
                return True
            if price_vnd is None:
                return False
            if budget_min is not None and price_vnd < int(budget_min):
                return False
            if budget_max is not None and price_vnd > int(budget_max):
                return False
            return True

        def _rank_key(item: tuple[ProductCandidate, int | None]) -> tuple[float, str]:
            p, price_vnd = item
            dist = 0.0
            if price_vnd is not None:
                if budget_max is not None and budget_min is not None:
                    mid = (int(budget_min) + int(budget_max)) / 2.0
                    dist = abs(price_vnd - mid)
                elif budget_max is not None:
                    dist = max(0.0, price_vnd - int(budget_max)) * 2.0 + abs(int(budget_max) - price_vnd) * 0.2
                elif budget_min is not None:
                    dist = max(0.0, int(budget_min) - price_vnd) * 2.0
                elif rejected_hint == "cheaper":
                    dist = float(price_vnd)
                elif rejected_hint == "more_premium":
                    dist = -float(price_vnd)
            else:
                dist = 1e12
            return (dist, p.name)

        # Strict intersection of all soft constraints on top of safety-compliant pool
        strict = [
            it for it in enriched
            if _matches_soft_audience(it[0]) and _matches_pkg(it[0]) and _matches_budget(it[1])
        ]
        strict.sort(key=_rank_key)
        if strict:
            return {
                "strict_matches": [p for p, _ in strict[:limit]],
                "relaxed_matches": [],
                "relaxed_constraints": [],
                "safety_blocked": False,
                "safety_reasons": [],
            }

        # Soft relaxation ladder (NEVER relaxing hard safety constraints)
        relaxed_constraints: list[str] = []
        cand_pool = list(enriched)

        # Step A: relax budget first while keeping audience + package
        no_budget = [it for it in cand_pool if _matches_soft_audience(it[0]) and _matches_pkg(it[0])]
        if no_budget and (budget_min is not None or budget_max is not None):
            relaxed_constraints.append("budget")
            no_budget.sort(key=_rank_key)
            return {
                "strict_matches": [],
                "relaxed_matches": [p for p, _ in no_budget[:limit]],
                "relaxed_constraints": relaxed_constraints,
                "safety_blocked": False,
                "safety_reasons": [],
            }

        # Step B: relax package preference while keeping audience + budget
        no_pkg = [it for it in cand_pool if _matches_soft_audience(it[0]) and _matches_budget(it[1])]
        if no_pkg and pkg_pref:
            relaxed_constraints.append("package_preference")
            no_pkg.sort(key=_rank_key)
            return {
                "strict_matches": [],
                "relaxed_matches": [p for p, _ in no_pkg[:limit]],
                "relaxed_constraints": relaxed_constraints,
                "safety_blocked": False,
                "safety_reasons": [],
            }

        # Step C: relax all soft constraints (budget, package, occasion) within the safety-compliant pool
        if budget_min is not None or budget_max is not None:
            relaxed_constraints.append("budget")
        if pkg_pref:
            relaxed_constraints.append("package_preference")
        if occasion or audience_tags:
            relaxed_constraints.append("occasion_or_audience")
        cand_pool.sort(key=_rank_key)
        return {
            "strict_matches": [],
            "relaxed_matches": [p for p, _ in cand_pool[:limit]],
            "relaxed_constraints": relaxed_constraints,
            "safety_blocked": False,
            "safety_reasons": [],
        }

    def understand(
        self,
        *,
        team_id: str,
        query: str,
        conversation_context: dict[str, Any] | None = None,
    ) -> ProductUnderstandingResult:
        entities = ProductEntityExtractor.extract(query)
        aud_tags_list = list(entities.audience_tags)
        needs_dict = entities.to_consultation_needs()
        all_products = self.alias_matcher.load_team_products(team_id)
        all_conflicts = self.catalog.list_conflicts(team_id, status="pending_verification")

        # 1. Ambiguous "yến tươi" alone (raw fresh nest vs finished fresh-nest products)
        if entities.raw_fresh_ambiguous:
            bowl_cands = [
                c for c in all_products
                if "yen tuoi" in strip_vietnamese_accents(c.name).lower()
            ]
            return ProductUnderstandingResult(
                status="ambiguous",
                entities=entities,
                candidates=bowl_cands[:4],
                unclear_attributes=["product_kind (nguyên liệu yến tươi thô vs thành phẩm yến chưng/thố)"],
                confidence=0.35,
                sources=sorted({c.source_ref for c in bowl_cands if c.source_ref}),
                needs_clarification=True,
                clarification_question=(
                    "Dạ anh/chị đang tìm nguyên liệu yến tươi thô để tự chưng hay thành phẩm yến chưng/yến tươi thố dùng sẵn của DT Food ạ?"
                ),
                audience_tags=aud_tags_list,
                consultation_needs=needs_dict,
            )

        # 2. Context resolution for referential expressions ("loại lúc nãy", "sản phẩm đó", "cái thố", "cao cấp hơn")
        ctx_candidates, missing_ctx, missing_q = ProductContextResolver.resolve(
            entities,
            all_products,
            conversation_context,
        )
        if missing_ctx:
            return ProductUnderstandingResult(
                status="missing_context",
                entities=entities,
                unclear_attributes=["product_reference"],
                confidence=0.0,
                needs_clarification=True,
                clarification_question=missing_q,
                audience_tags=aud_tags_list,
                consultation_needs=needs_dict,
            )

        if ctx_candidates:
            pool = ctx_candidates
        else:
            pool = self.alias_matcher.match(team_id, entities, pool=all_products)
            pool_is_desc_only = bool(
                pool
                and all(
                    c.matched_reasons and all(r.startswith("desc_tokens:") for r in c.matched_reasons)
                    for c in pool
                )
            )
            has_audience_signal = bool(
                entities.audience_tags or entities.health_constraints or entities.occasion
            )
            specific_flavor_markers = (
                "duong phen", "khong duong", "nhan sam", "dong trung", "tu vi",
                "tre em", "sua yen", "rong nho", "ngu vi", "che yen", "thach", "baby joy",
            )
            has_explicit_sku_hit = any(
                any(r.startswith("sku:") for r in c.matched_reasons) for c in pool
            )
            is_broad_gift_discovery = (
                entities.occasion == "gift"
                and not has_explicit_sku_hit
                and not entities.product_line
                and entities.sugar_preference == "any"
                and not any(m in entities.normalized_ascii for m in specific_flavor_markers)
            )
            if (
                (not pool and (entities.package_form or entities.volume_ml or entities.weight_g or has_audience_signal or entities.product_kind_hint or entities.budget_min or entities.budget_max))
                or (pool_is_desc_only and has_audience_signal)
                or is_broad_gift_discovery
            ):
                pool = list(all_products)

        filtered, matched_attrs, unmatched_attrs = AttributeMatcher.apply(pool, entities)

        if (
            not filtered
            and not ctx_candidates
            and not any(u.startswith("safety:") for u in unmatched_attrs)
            and pool
            and all(
                c.matched_reasons and all(r.startswith("desc_tokens:") for r in c.matched_reasons)
                for c in pool
            )
            and (entities.package_form or entities.volume_ml or entities.weight_g or entities.audience_tags)
        ):
            filtered, matched_attrs, unmatched_attrs = AttributeMatcher.apply(list(all_products), entities)

        if not filtered:
            notes = ["never_conclude_not_sold"]
            if entities.product_kind_hint == "raw_material":
                notes.append("raw_material_not_in_verified_catalog")
            if any(u.startswith("safety:") for u in unmatched_attrs):
                notes.append("safety_constraint_enforced")
            return ProductUnderstandingResult(
                status="not_found_in_verified_catalog",
                entities=entities,
                matched_attributes=matched_attrs,
                unclear_attributes=unmatched_attrs or ["product_match"],
                confidence=0.0,
                needs_clarification=False,
                notes=notes,
                audience_tags=aud_tags_list,
                consultation_needs=needs_dict,
            )

        matched_product, needs_clarif, clarif_q = ProductDisambiguator.evaluate(filtered, entities)

        # Attach any pending conflicts for the matched/candidate products
        relevant_refs = {
            c.sku for c in ([matched_product] if matched_product else filtered[:4]) if c.sku
        }
        pending_conflicts = [
            cf for cf in all_conflicts
            if cf.get("entity_ref") in relevant_refs
        ]
        ver_status = (
            "pending_verification"
            if pending_conflicts or (matched_product and matched_product.verification_status != "verified")
            else "verified"
        )
        sources = sorted({c.source_ref for c in ([matched_product] if matched_product else filtered[:4]) if c.source_ref})

        notes: list[str] = []
        if matched_product and matched_product.product_kind == "finished_product" and matched_product.attributes.get("package_form") == "thố":
            notes.append("finished_product_distinct_from_raw")

        if matched_product is not None:
            conf = min(1.0, round(matched_product.score / 1.2, 2)) if matched_product.score > 0 else 0.85
            return ProductUnderstandingResult(
                status="matched",
                entities=entities,
                matched_product=matched_product,
                candidates=[matched_product],
                matched_attributes=matched_attrs,
                confidence=conf,
                sources=sources,
                verification_status=ver_status,
                pending_conflicts=pending_conflicts,
                needs_clarification=False,
                notes=notes,
                audience_tags=aud_tags_list,
                consultation_needs=needs_dict,
            )

        return ProductUnderstandingResult(
            status="ambiguous",
            entities=entities,
            candidates=filtered[:5],
            matched_attributes=matched_attrs,
            unclear_attributes=["specific_product_or_spec"],
            confidence=0.45,
            sources=sources,
            verification_status=ver_status,
            pending_conflicts=pending_conflicts,
            needs_clarification=needs_clarif,
            clarification_question=clarif_q,
            notes=notes,
            audience_tags=aud_tags_list,
            consultation_needs=needs_dict,
        )
