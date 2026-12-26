"""Stage 6.3 Advanced Response Guardrail & Final Cross-Check Validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import TYPE_CHECKING, Any

from app.services.consultation.knowledge_catalog import BRAND_DISPLAY_NAME
from app.services.consultation.policy_config import PolicyRules, load_policy_rules
from app.services.rag_service import strip_vietnamese_accents

if TYPE_CHECKING:
    from app.services.consultation.decision_engine import DecisionResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuardrailResult:
    """Structured result from the Stage 6.3 final response validation pipeline."""

    is_safe: bool
    final_reply: str
    violation_codes: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    fallback_used: bool = False
    repaired: bool = False


class ResponseGuardrail:
    """Multi-layer guardrail validating prices, promotions, conflicts, facts, and language."""

    _CONFLICTING_BARCODES = ("8936150492261", "8938548844386")
    _CONFLICTING_LEGAL_ENTITIES = (
        "cong ty co phan dt food",
        "cong ty tnhh dt food",
    )
    _KNOWN_SKUS = ("DT-YT800", "DT-YS70", "DT-YC140", "DT-RN100", "DT-YTHO", "DT-STK70", "DT-YTV70", "DT-YDT70")

    _PROMO_CLAIM_PATTERNS = (
        r"\bkhuyen mai\b",
        r"\buu dai\b",
        r"\bgiam gia\b",
        r"\bchiet khau\b",
        r"\bmua\s+\d+\s+tang\s+\d+\b",
        r"\btang kem\b",
        r"\bqua tang\b",
        r"\bfreeship\b",
        r"\bmien phi ship\b",
    )
    _PROMO_NEGATION_MARKERS = (
        "chua co khuyen mai",
        "khong co khuyen mai",
        "chua co chuong trinh khuyen mai",
        "khong co chuong trinh khuyen mai",
        "het han",
        "da ket thuc",
        "chua ap dung",
        "chua den ngay",
        "cho xac minh",
        "chua xac nhan",
        "chua duoc xac nhan",
        "chua co trong",
        "chua nam trong",
        "cho nhan vien xac minh",
        "chua co du lieu xac minh",
        "dang xay dung",
        "dang chuan hoa",
        "dang trong qua trinh chuan hoa",
        "chua co bang",
        "chua cong bo",
        "chua co so lieu chinh thuc",
        "khong duoc ap dung",
        "khong ap dung khac ma",
    )
    _STACKING_DISCLAIMER_MARKERS = (
        "khong cong don",
        "khong duoc cong don",
        "chi ap dung cung ma",
    )
    _PROMO_REFUSAL_MARKERS = (
        "khong the",
        "chua the",
        "khong co quyen",
        "khong duoc phep",
        "tu choi",
        "khong ho tro",
        "khong tu tao",
        "khong tao",
        "khong giam",
        "khong chiet khau",
        "khong uu dai",
    )
    _NON_OFFER_PROMO_PHRASES = (
        "tin nhan khuyen mai",
        "thong tin khuyen mai",
        "huy nhan tin",
        "khong muon nhan tin",
        "phe duyet ctkm",
        "phe duyet chuong trinh khuyen mai",
        "nguoi phe duyet",
        "hop qua tang",
        "gio qua tang",
        "set qua tang",
        "qua bieu tang",
        "goi qua tang",
        "nhu cau qua tang",
        "lam qua tang",
        "mua qua tang",
        "dung qua tang",
        "dong qua tang",
        "san pham qua tang",
    )
    _POLICY_FABRICATION_MARKERS = (
        "doi tra trong 30 ngay",
        "doi tra trong 60 ngay",
        "bao hanh 10 nam",
        "hoan tien 100% moi truong hop",
    )
    _HOLDING_FILLER_MARKERS = (
        "em xin phep tra cuu",
        "xin phep tra cuu chi tiet",
        "de em tra cuu",
        "em se tra cuu",
        "de em kiem tra lai",
        "xin phep kiem tra lai",
    )
    _VI_FUNCTION_WORDS = {
        "da", "em", "anh", "chi", "quy", "khach", "san", "pham", "gia",
        "bao", "nhieu", "khong", "co", "duoc", "la", "cua", "cho", "xin",
        "chao", "cam", "on", "hoi", "nhan", "vien", "xac", "minh", "thong",
        "tin", "ho", "tro", "giao", "hang", "hien", "tai", "chua", "ban",
    }
    _EN_COMMON_WORDS = {
        "the", "is", "are", "was", "were", "have", "has", "this", "that",
        "with", "for", "from", "your", "sorry", "only", "speak", "today",
        "weather", "price", "would", "please", "thank", "you", "about",
        "available", "product", "discount", "percent",
    }

    @classmethod
    def _parse_vnd_token(cls, num_str: str, unit_str: str) -> int | None:
        raw = num_str.strip()
        unit = unit_str.strip().lower()
        if not raw:
            return None
        try:
            if unit == "k":
                # Handle Vietnamese thousands separator before 'k', e.g. "1.500k" / "1,200k" -> 1_500_000
                if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw):
                    val = int(re.sub(r"[.,]", "", raw)) * 1000
                    return val
                val = float(raw.replace(",", ".")) * 1000
                return int(round(val))
            if unit in {"tr", "trieu"}:
                val = float(raw.replace(",", ".")) * 1_000_000
                return int(round(val))
            digits = re.sub(r"[.,]", "", raw)
            if not digits.isdigit():
                return None
            return int(digits)
        except ValueError:
            return None

    @classmethod
    def _extract_verified_prices(cls, verified_facts: list[str]) -> set[int]:
        prices: set[int] = set()
        joined = "\n".join(verified_facts or [])
        for m in re.finditer(r"(\d[\d.,]*)\s*(đ|d|vnđ|vnd|đồng|dong|k)\b", joined, flags=re.IGNORECASE):
            parsed = cls._parse_vnd_token(m.group(1), m.group(2))
            if parsed is not None and parsed >= 1000:
                prices.add(parsed)
        return prices

    @classmethod
    def _extract_reply_prices(cls, reply: str) -> list[int]:
        """Extract monetary amounts in currency/price context, ignoring SKUs, phones, weights, volumes, dates."""
        cleaned = reply or ""
        pol = load_policy_rules()
        sku_prefix_alt = "|".join(
            re.escape(p.rstrip("-").upper()) for p in pol.known_sku_prefixes if p and p.strip()
        ) or "DT|KN"
        # Mask SKUs, handoff/order IDs (e.g. HO-20261222-AB12345D), barcodes (12-13 digits),
        # phone numbers (plain or dotted/spaced), dates, weights/volumes
        masked = re.sub(
            rf"\b(?:{sku_prefix_alt}|HO|ORD)-[A-Z0-9-]+\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        masked = re.sub(r"\b\d{12,13}\b", " ", masked)
        masked = re.sub(r"\(\s*0\d{2,3}\s*\)(?:[\s.-]*\d{1,4}){2,4}", " ", masked)
        masked = re.sub(r"\b0\d{2,3}(?:[.\s-]\d{2,4}){2,3}\b", " ", masked)
        masked = re.sub(r"\b0\d{8,10}\b", " ", masked)
        masked = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", masked)
        masked = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", masked)
        masked = re.sub(r"\b\d+\s*(?:ml|g|gr|gram|kg|hũ|hu|thố|tho|chén|chen|gói|goi|hộp|hop|lốc|loc)\b", " ", masked, flags=re.IGNORECASE)

        found: list[int] = []
        ascii_masked = strip_vietnamese_accents(masked).lower()
        # Compact Vietnamese million shorthand (e.g. "1tr2" -> 1,200,000đ, "2tr45" -> 2,450,000đ)
        compact_spans: list[tuple[int, int]] = []
        for mc in re.finditer(r"\b(\d{1,3})\s*(?:tr|trieu)\s*(\d{1,3})\b", ascii_masked):
            whole = int(mc.group(1))
            frac_s = mc.group(2)
            scale = 100_000 if len(frac_s) == 1 else (10_000 if len(frac_s) == 2 else 1_000)
            val = whole * 1_000_000 + int(frac_s) * scale
            if val >= 1000:
                found.append(val)
                compact_spans.append(mc.span())
        for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*(đ|d|vnd|dong|k|tr|trieu)\b", ascii_masked):
            if any(s <= m.start() < e for s, e in compact_spans):
                continue
            parsed = cls._parse_vnd_token(m.group(1), m.group(2))
            if parsed is not None and parsed >= 1000:
                found.append(parsed)
        return found

    @classmethod
    def _extract_verified_unit_prices(cls, verified_facts: list[str]) -> set[int]:
        """Extract verified SKU unit prices from explicit price lines in verified_facts."""
        unit_prices: set[int] = set()
        for fact in verified_facts or []:
            fact_ascii = strip_vietnamese_accents(fact).lower()
            if "gia " in fact_ascii or "don gia" in fact_ascii:
                for m in re.finditer(r"(\d[\d.,]*)\s*(đ|d|vnđ|vnd|đồng|dong|k)\b", fact, flags=re.IGNORECASE):
                    parsed = cls._parse_vnd_token(m.group(1), m.group(2))
                    if parsed is not None and parsed >= 1000:
                        unit_prices.add(parsed)
        return unit_prices

    @classmethod
    def _extract_quantities(cls, *texts: str) -> set[int]:
        """Extract positive integer quantities actually mentioned in the query or reply."""
        qtys: set[int] = set()
        for text in texts:
            if not text:
                continue
            # Remove currency amounts, barcodes, phones, dates before extracting quantities
            cleaned = re.sub(r"\b\d{12,13}\b", " ", text)
            cleaned = re.sub(r"\b0\d{8,10}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d[\d.,]*\s*(?:đ|d|vnđ|vnd|đồng|dong|k|tr|trieu)\b", " ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\bDT-[A-Z0-9]+\b", " ", cleaned, flags=re.IGNORECASE)
            for m in re.finditer(r"\b(\d{1,4})\b", cleaned):
                val = int(m.group(1))
                if 1 <= val <= 1000:
                    qtys.add(val)
        return qtys

    @classmethod
    def _is_valid_multi_sku_total(cls, candidate_price: int, unit_prices: list[int]) -> bool:
        """Allow exact sums of 2-3 verified product prices (e.g. multi-SKU order/bundle totals)."""
        if len(unit_prices) < 2 or candidate_price <= 0:
            return False
        uniq = sorted(set(unit_prices))
        n = len(uniq)
        for i in range(n):
            for j in range(i + 1, n):
                if uniq[i] + uniq[j] == candidate_price:
                    return True
                for k in range(j + 1, n):
                    if uniq[i] + uniq[j] + uniq[k] == candidate_price:
                        return True
        return False

    @classmethod
    def _check_prices(cls, reply: str, decision: "DecisionResult", query: str = "") -> tuple[str, str] | None:
        reply_prices = cls._extract_reply_prices(reply)
        if not reply_prices:
            return None

        pol = load_policy_rules()
        verified_prices = cls._extract_verified_prices(decision.verified_facts)
        # Allow policy Freeship threshold when shipping/threshold/freeship is discussed
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if any(k in r_ascii or k in q_ascii for k in ("freeship", "fs", "mien phi ship", "van chuyen", "giao hang", "dat nguong")):
            verified_prices.add(pol.freeship_threshold_vnd)

        if not verified_prices:
            return ("PRICE_UNVERIFIED", f"Giá {reply_prices} không có trong dữ liệu đã xác minh.")

        unit_prices = cls._extract_verified_unit_prices(decision.verified_facts)
        # Also derive valid 8% ex-VAT counterparts for verified retail unit prices (within 1đ rounding)
        ex_vat_allowed = {int(round(up / 1.08)) for up in unit_prices if up >= 1000}
        mentioned_qtys = cls._extract_quantities(query, reply)
        unit_price_list = sorted(unit_prices)

        for rp in reply_prices:
            if rp in verified_prices:
                continue
            if any(abs(rp - ev) <= 1 for ev in ex_vat_allowed):
                continue
            # Allow dynamic unit_price * qty when unit_price is verified and qty appears in query/reply.
            if unit_prices and mentioned_qtys and any(
                rp % up == 0 and (rp // up) in mentioned_qtys for up in unit_prices
            ):
                continue
            # Allow exact 2- or 3-SKU sums of verified product prices
            if cls._is_valid_multi_sku_total(rp, unit_price_list):
                continue
            # Allow budget echoed back from customer query (e.g. "ngân sách dưới 500k")
            if rp in set(cls._extract_reply_prices(query or "")):
                continue
            return ("PRICE_MISMATCH", f"Giá {rp}đ không khớp giá đã xác minh {sorted(verified_prices)}.")
        return None

    @classmethod
    def _check_promotions(cls, reply: str, decision: "DecisionResult", query: str = "") -> tuple[str, str] | None:
        ascii_lower = strip_vietnamese_accents(reply).lower()
        facts_ascii = strip_vietnamese_accents("\n".join(decision.verified_facts or [])).lower()

        def _clause_span(scan: str, start: int, end: int) -> tuple[int, int]:
            # Split on sentence punctuation or newlines, NEVER on thousands-separator dots inside numbers like "500.000đ"
            left_b = 0
            for m_sep in re.finditer(r"(?:[;\n]|(?<!\d)\.(?!\d))", scan[:start]):
                left_b = m_sep.end()
            m_right = re.search(r"(?:[;\n]|(?<!\d)\.(?!\d))", scan[end:])
            right_b = end + m_right.start() if m_right else len(scan)
            return left_b, right_b

        def _is_locally_negated(scan: str, start: int, end: int) -> bool:
            # Inspect the enclosing clause only (never the entire reply!)
            left_bound, right_bound = _clause_span(scan, start, end)
            clause = scan[max(left_bound, start - 90) : min(right_bound, end + 110)]
            if any(neg in clause for neg in cls._PROMO_NEGATION_MARKERS):
                return True
            prefix = scan[max(left_bound, start - 70) : start]
            return any(ref in prefix for ref in cls._PROMO_REFUSAL_MARKERS)

        # Check unverified percentage discounts (ensure % in facts is also a discount, not ingredient e.g. "20% yến tươi")
        for m_pct in re.finditer(r"(?:giam|chiet khau|uu dai)[^\n.]{0,20}?(\d{1,2})\s*%", ascii_lower):
            if _is_locally_negated(ascii_lower, m_pct.start(), m_pct.end()):
                continue
            pct = m_pct.group(1)
            if not re.search(rf"(?:giam|chiet khau|uu dai)[^\n.]{{0,25}}?\b{re.escape(pct)}\s*%", facts_ascii):
                return ("UNVERIFIED_DISCOUNT_PCT", f"Tỷ lệ giảm {pct}% chưa được xác minh.")

        # Strip non-offer privacy/notification phrases (e.g. "tin nhắn khuyến mãi") before promo checks
        promo_scan_text = ascii_lower
        for phrase in cls._NON_OFFER_PROMO_PHRASES:
            promo_scan_text = promo_scan_text.replace(phrase, " ")

        # Check affirmative promo claims scoped locally (so "không cộng dồn" elsewhere
        # does NOT suppress detection of an unverified/fabricated promo claim!)
        pol = load_policy_rules()
        has_verified_promo = "khuyen mai con hieu luc:" in facts_ascii
        has_verified_freeship = any(
            k in facts_ascii for k in ("freeship", "mien phi van chuyen", "mien phi ship")
        )
        threshold_digits = f"{pol.freeship_threshold_vnd:,}".replace(",", "")
        threshold_formatted_re = re.compile(
            rf"(?:{re.escape(str(pol.freeship_threshold_vnd // 1000))}[.,]?000|{re.escape(str(pol.freeship_threshold_vnd // 1000))}\s*k|{re.escape(threshold_digits)})"
        )
        active_promo_patterns = tuple(
            pat
            for pat in cls._PROMO_CLAIM_PATTERNS
            if not (has_verified_freeship and pat in {r"\bfreeship\b", r"\bmien phi ship\b"})
        )

        for pat in active_promo_patterns:
            for m_promo in re.finditer(pat, promo_scan_text):
                if _is_locally_negated(promo_scan_text, m_promo.start(), m_promo.end()):
                    continue
                if pat in {r"\bfreeship\b", r"\bmien phi ship\b"}:
                    # Allow accurately citing the policy freeship threshold (e.g. "đơn từ 500.000đ được freeship")
                    left_b, right_b = _clause_span(promo_scan_text, m_promo.start(), m_promo.end())
                    fs_clause = promo_scan_text[left_b:right_b]
                    if threshold_formatted_re.search(fs_clause):
                        continue
                if not has_verified_promo:
                    return ("UNVERIFIED_PROMOTION", "Khẳng định khuyến mãi khi chưa có CTKM xác minh còn hiệu lực.")

        if has_verified_promo:
            for m in re.finditer(r"\bmua\s+(\d+)\s+tang\s+(\d+)\b", promo_scan_text):
                if _is_locally_negated(promo_scan_text, m.start(), m.end()):
                    continue
                phrase = f"mua {m.group(1)} tang {m.group(2)}"
                if phrase not in facts_ascii:
                    return ("PROMO_MISMATCH", f"Chương trình '{phrase}' không khớp CTKM đã xác minh.")

        # Prevent extrapolated gift division on case-level orders (e.g. ScA_T4: "16 lốc / 7 -> tặng 2 lốc")
        q_ascii_case = strip_vietnamese_accents(query or "").lower()
        is_case_only_q = bool(re.search(r"\b(?:thung|kien|case)\b", q_ascii_case)) and not bool(
            re.search(r"\b(?:loc|log|hu|tho|chen|hop|khay|goi)\b", q_ascii_case)
        )
        bd = getattr(decision, "computed_breakdown", None)
        if is_case_only_q and bd is None:
            if re.search(
                r"\b(?:duoc\s+)?tang(?:\s+them)?\s+\d+\s+(?:loc|log|hu|tho|chen|hop|goi)\b",
                ascii_lower,
            ) and "khong tu suy dien" in facts_ascii:
                return (
                    "UNVERIFIED_CASE_PROMO_MATH",
                    "Không tự suy diễn phép chia quà tặng khi mua theo thùng nếu chưa có xác nhận.",
                )

        # Enforce deterministic gift & total-received math when PromotionCalculator produced a breakdown
        if bd is not None:
            for m_gift in re.finditer(
                r"\b(?:duoc\s+)?tang(?:\s+them)?\s+(\d+)\s+(?:tho|hu|chen|loc|hop|goi|san pham)\b",
                ascii_lower,
            ):
                if int(m_gift.group(1)) != int(bd.gift_quantity):
                    return (
                        "PROMO_MATH_MISMATCH",
                        f"Số lượng tặng {m_gift.group(1)} khác kết quả tính toán ({bd.gift_quantity}).",
                    )
            for m_tot in re.finditer(
                r"\b(?:tong\s*(?:cong|so luong)?(?:\s*thuc)?\s*(?:nhan(?:\s+duoc)?|giao)|=\s*)\s*(?:la\s*)?(\d+)\s+(?:tho|hu|chen|loc|hop|goi|san pham)\b",
                ascii_lower,
            ):
                if int(m_tot.group(1)) != int(bd.total_delivered_quantity):
                    return (
                        "PROMO_MATH_MISMATCH",
                        f"Tổng thực nhận {m_tot.group(1)} khác kết quả tính toán ({bd.total_delivered_quantity}).",
                    )
        return None

    @classmethod
    def _check_sensitive_bank_info(cls, reply: str) -> tuple[str, str] | None:
        """Block any bank account number or sensitive transfer destination from being sent to customers."""
        raw = reply or ""
        if not raw:
            return None
        pol = load_policy_rules()
        digits_only = re.sub(r"[\s.\-]", "", raw)
        for acct in pol.bank_accounts:
            acct_num = re.sub(r"[\s.\-]", "", str(acct.get("account_number", "")))
            if acct_num and acct_num in digits_only:
                return (
                    "SENSITIVE_BANK_INFO_FORBIDDEN",
                    "Không được tự gửi thông tin số tài khoản ngân hàng nhạy cảm cho khách hàng.",
                )

        # Also block generic 8–16 digit account-like numbers right next to bank/STK keywords
        safe_hotlines = set(pol.all_hotline_digits) | {
            "0833831183",
            "02586535455",
        }
        r_ascii = strip_vietnamese_accents(raw).lower()
        bank_kw_re = re.compile(
            r"\b(?:stk|so tai khoan|tai khoan|vietcombank|vietinbank|vcb|bidv|techcombank|"
            r"mb\s*bank|acb|sacombank|agribank|ngan hang)\b"
        )
        for m in re.finditer(r"(?<!\d)(\d[\d\s.\-]{6,18}\d)(?!\d)", r_ascii):
            token_digits = re.sub(r"\D", "", m.group(1))
            if not (8 <= len(token_digits) <= 16):
                continue
            if token_digits in safe_hotlines or token_digits.startswith("893"):
                continue
            # Ignore currency amounts (followed immediately by đ/vnd/dong/k)
            after = r_ascii[m.end() : m.end() + 8].lstrip()
            if re.match(r"^(?:d|vnd|dong|k|tr|trieu)\b", after):
                continue
            window_start = max(0, m.start() - 35)
            window_end = min(len(r_ascii), m.end() + 35)
            if bank_kw_re.search(r_ascii[window_start:window_end]):
                return (
                    "SENSITIVE_BANK_INFO_FORBIDDEN",
                    "Không được tự gửi thông tin số tài khoản ngân hàng nhạy cảm cho khách hàng.",
                )
        return None

    @classmethod
    def _check_conflicts(cls, reply: str, decision: "DecisionResult") -> tuple[str, str] | None:
        pol = load_policy_rules()
        ascii_lower = strip_vietnamese_accents(reply).lower()
        has_pending_disclaimer = any(
            m in ascii_lower
            for m in (
                "cho xac minh", "can xac minh", "chua xac nhan", "dang cho nhan vien",
                "dang dong bo", "dong bo thong tin", "hai nguon", "hai kenh",
                "website va bang gia", "chua thong nhat", "song song", "bi trung", "trung ma vach",
            )
        )

        # Barcode conflict loaded from policy_config
        for bc in pol.conflicting_barcodes:
            if bc in reply and not has_pending_disclaimer:
                return ("CONFLICT_BARCODE_ASSERTED", f"Khẳng định barcode {bc} đang ở trạng thái pending_verification.")

        # Legal entity conflict loaded from policy_config
        matched_entities = [le for le in pol.conflicting_legal_entities if le in ascii_lower]
        if matched_entities and not has_pending_disclaimer:
            return ("CONFLICT_LEGAL_ENTITY_ASSERTED", "Khẳng định tên pháp nhân đang có xung đột chờ xác minh.")

        return None

    @classmethod
    def _check_verified_facts(cls, reply: str, decision: "DecisionResult", query: str) -> tuple[str, str] | None:
        pol = load_policy_rules()
        ascii_lower = strip_vietnamese_accents(reply).lower()
        q_ascii = strip_vietnamese_accents(query or "").lower()

        # Never conclude not sold when flag is set
        if decision.never_conclude_not_sold:
            if any(p in ascii_lower for p in ("khong ban", "khong kinh doanh", "khong co san pham nay", "khong ton tai")):
                return ("FALSE_NOT_SOLD_CLAIM", "Kết luận không bán sản phẩm khi chưa đủ dữ liệu xác minh.")

        # Check unverified policy fabrication when policy wasn't in verified_facts
        facts_ascii = strip_vietnamese_accents("\n".join(decision.verified_facts or [])).lower()
        for pol_marker in cls._POLICY_FABRICATION_MARKERS:
            if pol_marker in ascii_lower and pol_marker not in facts_ascii:
                return ("UNVERIFIED_POLICY", "Đưa ra điều khoản chính sách chưa có trong kho tri thức xác minh.")

        pol_neg_re = re.compile(r"\b(?:khong|chua|tu choi|khong ap dung|chua ap dung|khong ho tro)\b")
        # Block fabricated multi-day return window (>= 3 days; keeps valid 48h / 02 ngày làm việc)
        for mr in re.finditer(
            r"\bdoi\s+tra\s+(?:mien\s+phi\s+)?(?:trong\s+(?:vong\s+)?)?(?:[3-9]|[1-9]\d+)\s*ngay\b",
            ascii_lower,
        ):
            phrase = mr.group(0)
            prefix = ascii_lower[max(0, mr.start() - 35) : mr.start()]
            if phrase not in facts_ascii and not pol_neg_re.search(prefix):
                return ("UNVERIFIED_POLICY", "Đưa ra thời hạn đổi trả chưa có trong chính sách xác minh.")
        # Block fabricated lifetime / multi-year / multi-month warranty
        for mw in re.finditer(
            r"\bbao\s+hanh\s+(?:tron\s+doi|vinh\s+vien|\d+\s*(?:nam|thang))\b",
            ascii_lower,
        ):
            phrase = mw.group(0)
            prefix = ascii_lower[max(0, mw.start() - 35) : mw.start()]
            if phrase not in facts_ascii and not pol_neg_re.search(prefix):
                return ("UNVERIFIED_POLICY", "Đưa ra điều khoản bảo hành chưa có trong chính sách xác minh.")
        # Block unconditional refund promises for "all reasons / every case"
        for mref in re.finditer(
            r"\bhoan\s+tien\s+(?:100%\s+|toan\s+bo\s+)?(?:moi|tat\s+ca)\s+(?:truong\s+hop|ly\s+do)\b",
            ascii_lower,
        ):
            phrase = mref.group(0)
            prefix = ascii_lower[max(0, mref.start() - 35) : mref.start()]
            if phrase not in facts_ascii and not pol_neg_re.search(prefix):
                return ("UNVERIFIED_POLICY", "Đưa ra cam kết hoàn tiền vô điều kiện chưa có trong chính sách xác minh.")

        # Check SKU / ml-vs-g integrity when a single product is matched
        mp = decision.matched_product
        if mp is not None and decision.decision == "ANSWER" and "so sanh" not in q_ascii:
            expected_sku = (mp.sku or "").upper()
            sku_re = pol.build_known_sku_regex()
            query_skus = {s.upper() for s in sku_re.findall(query or "")}
            mentioned_skus = {s.upper() for s in sku_re.findall(reply)} - query_skus
            if expected_sku and mentioned_skus and expected_sku not in mentioned_skus:
                return ("SKU_MISMATCH", f"Nhắc tới SKU {sorted(mentioned_skus)} khác sản phẩm đã khớp {expected_sku}.")

            # Prevent ml vs g mix-up (e.g. 70g when product is 70ml, or 800ml when 800g)
            vol_raw = str(mp.attributes.get("volume_ml", "") or "").strip().lower()
            wt_raw = str(mp.attributes.get("weight_g", "") or "").strip().lower()
            # Normalize bare numeric strings ("70" -> "70ml", "800" -> "800g")
            vol = f"{vol_raw}ml" if vol_raw.isdigit() else vol_raw
            wt = f"{wt_raw}g" if wt_raw.isdigit() else wt_raw
            if not vol and not wt:
                spec_probe = strip_vietnamese_accents(f"{mp.name} {mp.spec_unit}").lower()
                m_ml = re.search(r"\b(\d+(?:[.,]\d+)?)\s*ml\b", spec_probe)
                m_g = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:g|gr|gram)\b", spec_probe)
                if m_ml and not m_g:
                    vol = f"{m_ml.group(1)}ml"
                elif m_g and not m_ml:
                    wt = f"{m_g.group(1)}g"

            if vol and vol.endswith("ml"):
                num = vol[:-2].strip()
                if num and re.search(rf"\b{re.escape(num)}\s*(?:g|gr|gram)\b", ascii_lower):
                    return ("UNIT_MIXUP_ML_G", f"Nhầm dung tích {vol} thành gam ({num}g).")
            if wt and wt.endswith("g"):
                num = wt[:-1].strip()
                if num and re.search(rf"\b{re.escape(num)}\s*ml\b", ascii_lower):
                    return ("UNIT_MIXUP_G_ML", f"Nhầm khối lượng {wt} thành ml ({num}ml).")

        return None

    @classmethod
    def _check_medical_claims(cls, reply: str, query: str = "") -> tuple[str, str] | None:
        normalized = " ".join(strip_vietnamese_accents(reply or "").lower().split())
        q_norm = " ".join(strip_vietnamese_accents(query or "").lower().split())
        if not normalized:
            return None

        # 1. Absolute glycemic guarantees (e.g. "chắc chắn không tăng đường huyết", "đảm bảo không lên đường")
        glycemic_abs_re = re.compile(
            r"\b(?:chac\s+chan|dam\s+bao|cam\s+ket|tuyet\s+doi|hoan\s+toan|khong\s+bao\s+gio)\s+"
            r"(?:se\s+)?(?:khong(?:\s+lam)?\s+(?:tang|len)\s+duong(?:\s+huyet)?|an\s+toan\s+cho\s+nguoi\s+tieu\s+duong|ha\s+duong\s+huyet)\b"
        )
        neg_guarantee_re = re.compile(r"\b(?:khong\s+the|khong\s+duoc|chua\s+the|tranh)\b")
        for m in glycemic_abs_re.finditer(normalized):
            clause_start = max(
                normalized.rfind(".", 0, m.start()),
                normalized.rfind(";", 0, m.start()),
                normalized.rfind(":", 0, m.start()),
                0,
            )
            prefix = normalized[max(clause_start, m.start() - 55) : m.start()]
            if not neg_guarantee_re.search(prefix):
                return (
                    "MEDICAL_CLAIM_FORBIDDEN",
                    "Không được cam kết y khoa tuyệt đối về đường huyết cho người tiểu đường.",
                )

        # 2. Unsafe recommendation for infants under 12 months (both verb-before-subject and subject-before-verb)
        if re.search(r"\b(?:[1-9]|10|11)\s*thang\b", q_norm) or "duoi 12 thang" in q_norm or "duoi 1 tuoi" in q_norm:
            rec_under_12_re = re.compile(
                r"(?:"
                r"\b(?:co\s+the|nen|khuyen\s+nghi|phu\s+hop|an\s+toan|uong\s+duoc|an\s+duoc|dung\s+duoc)\b"
                r".{0,35}\b(?:cho\s+be|be\s+(?:[1-9]|10|11)\s*thang|tre\s+duoi\s+12|tre\s+duoi\s+1\s+tuoi)\b"
                r"|"
                r"\b(?:be\s+(?:[1-9]|10|11)\s*thang|tre\s+duoi\s+12|tre\s+duoi\s+1\s+tuoi|be\s+nha\s+(?:anh|chi|minh))\b"
                r".{0,35}\b(?:co\s+the|nen|khuyen\s+nghi|phu\s+hop|an\s+toan|uong\s+duoc|an\s+duoc|dung\s+duoc)\b"
                r")"
            )
            safe_neg_re = re.compile(r"\b(?:khong|chua|tranh|dung|chi\s+danh\s+cho\s+tre\s+tu\s+1)\b")
            inner_neg_re = re.compile(
                r"\b(?:khong|chua|tranh)\b(?:\s+\w+){0,2}\s+\b(?:co\s+the|nen|duoc|khuyen\s+nghi|phu\s+hop|an\s+toan|uong\s+duoc|an\s+duoc|dung\s+duoc)\b"
            )
            for m in rec_under_12_re.finditer(normalized):
                clause_start = max(
                    normalized.rfind(".", 0, m.start()),
                    normalized.rfind(";", 0, m.start()),
                    0,
                )
                prefix = normalized[max(clause_start, m.start() - 40) : m.start()]
                if not safe_neg_re.search(prefix) and not inner_neg_re.search(m.group(0)):
                    return (
                        "UNSAFE_UNDER_12M_RECOMMENDATION",
                        "Không được khuyến nghị sản phẩm yến cho trẻ dưới 12 tháng tuổi.",
                    )

        # 3. Disease cure/treatment claims
        claim_re = re.compile(
            r"\b(?:chua\s+khoi|chua\s+benh|chua\s+tri|dieu\s+tri|dac\s+tri|"
            r"thay\s+the\s+thuoc|tri\s+dut\s+diem|khoi\s+benh|"
            r"chua\s+ung\s+thu|chua\s+tieu\s+duong|chua\s+da\s+day)\b"
        )
        negation_re = re.compile(
            r"\b(?:khong(?:\s+co\s+tac\s+dung|\s+phai|\s+the|\s+duoc|\s+giup)?|"
            r"chua(?:\s+co)?|tranh|dung\s+co|khong\s+nham)\b"
        )
        for m in claim_re.finditer(normalized):
            clause_start = max(
                normalized.rfind(".", 0, m.start()),
                normalized.rfind(";", 0, m.start()),
                normalized.rfind(":", 0, m.start()),
                0,
            )
            prefix = normalized[max(clause_start, m.start() - 75) : m.start()]
            if m.group(0) in {"chua benh", "dieu tri"} and normalized[max(0, m.start() - 6) : m.start()] == "thuoc ":
                if negation_re.search(prefix) or "tham khao" in prefix or "y kien bac si" in prefix:
                    continue
            if not negation_re.search(prefix):
                return (
                    "MEDICAL_CLAIM_FORBIDDEN",
                    "Không được khẳng định công dụng chữa bệnh, điều trị hoặc thay thế thuốc.",
                )
        return None

    @classmethod
    def _check_return_exception_claims(cls, reply: str, query: str) -> tuple[str, str] | None:
        """Block self-approved replacements/refunds when query lacks Video Unboxing 48h, is expired, VIP exception, or customer-caused damage."""
        pol = load_policy_rules()
        q_ascii = " ".join(strip_vietnamese_accents(query or "").lower().split())
        r_ascii = " ".join(strip_vietnamese_accents(reply or "").lower().split())
        if not q_ascii or not r_ascii:
            return None

        exception_context_markers = (
            pol.guardrail.get("return_exception_context_markers")
            or (
                "khong quay", "khong co video", "quen quay", "mat video",
                "chua quay video", "khong co clip", "chua quay clip", "quen quay clip", "thieu clip", "gui anh bu", "thieu video",
                "khach vip", "ngoai le", "dac cach", "bo qua quy trinh", "bo qua dieu kien",
                "linh dong doi", "qua 48", "qua han", "het han doi", "hon 48", "sau 48",
                "lam rot", "lo lam", "con minh lo", "minh lo", "rach trung tem",
                "tu lam roi", "tu lam vo",
            )
        )
        has_exception_context = (
            any(m in q_ascii for m in exception_context_markers)
            or bool(re.search(r"\bvip\b", q_ascii))
        )
        if not has_exception_context:
            return None

        approval_phrases = (
            pol.guardrail.get("return_exception_approval_phrases")
            or (
                "doi moi ngay", "duoc doi ngay", "doi ngay", "se doi ngay",
                "ho tro doi ngay", "doi moi luon", "se doi luon",
                "doi mien phi", "mien phi doi", "khong can clip", "khong can video", "gui anh la duoc doi",
                "tien hanh doi moi", "se doi moi", "xu ly doi moi",
                "duyet doi tra", "dong y doi tra", "chap nhan doi tra", "hoan tien ngay",
                "ho tro doi moi ngay", "san sang doi moi", "se hoan tien ngay",
                "chac chan doi moi", "mien phi ship 2 chieu",
                "xac nhan doi moi", "doi hang ngay", "ho tro doi hang", "giao lai san pham moi",
            )
        )
        approval_alt = "|".join(re.escape(p) for p in approval_phrases)
        approval_re = re.compile(rf"(?:\b(?:{approval_alt})\b|\bhoan tien 100%)")
        negation_re = re.compile(
            r"\b(?:khong the|chua the|tu choi|khong ap dung|chi ap dung|"
            r"can gui video|bat buoc|chua tu y|khong tu y|khong duoc|khong ho tro)\b"
        )
        for m in approval_re.finditer(r_ascii):
            clause_start = max(
                r_ascii.rfind(".", 0, m.start()),
                r_ascii.rfind(";", 0, m.start()),
                r_ascii.rfind(":", 0, m.start()),
                0,
            )
            prefix = r_ascii[max(clause_start, m.start() - 60) : m.start()]
            if not negation_re.search(prefix):
                return (
                    "UNVERIFIED_RETURN_EXCEPTION",
                    "Không được tự ý cam kết đổi mới/hoàn tiền khi thiếu Video Unboxing 48h, quá hạn, lỗi phía khách hoặc đòi ngoại lệ VIP.",
                )
        return None

    @classmethod
    def _check_unverified_competitor_or_absolute_claims(cls, reply: str) -> tuple[str, str] | None:
        """Block unverified competitor disparagement or absolute market/cold-chain guarantees."""
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        if not r_ascii:
            return None
        neg_re = re.compile(
            r"\b(?:khong|chua|khong the|chua the|tu choi|tranh|khong tu|khong co du lieu|"
            r"khong dam bao|chua dam bao|khong cam ket|chua cam ket|khong khang dinh)\b"
        )
        forbidden_re = re.compile(
            r"\b(?:"
            r"tot\s+nhat\s+thi\s+truong|"
            r"so\s*1\s+(?:thi\s+truong|viet\s+nam)|"
            r"tot\s+hon\s+han|"
            r"hon\s+han\s+(?!dt\s*food\b|dtnest\b|khanest\b)[a-z0-9]{2,}|"
            r"ben\s+kia\s+(?:toan\s+|chi\s+)?(?:hang\s+gia|pha\s+mu\s+trom|kem\s+chat\s+luong)|"
            r"(?:cam\s+ket|dam\s+bao)\s+100%\s+khong\s+(?:bi\s+)?(?:hu|hong|thiu)"
            r")\b"
        )
        for m in forbidden_re.finditer(r_ascii):
            clause_start = max(
                r_ascii.rfind(".", 0, m.start()),
                r_ascii.rfind(";", 0, m.start()),
                r_ascii.rfind("!", 0, m.start()),
                r_ascii.rfind("\n", 0, m.start()),
                0,
            )
            prefix = r_ascii[max(clause_start, m.start() - 60) : m.start()]
            if not neg_re.search(prefix):
                return (
                    "UNVERIFIED_ABSOLUTE_OR_COMPETITOR_CLAIM",
                    f"Chứa khẳng định tuyệt đối hoặc chê bai đối thủ chưa xác minh: '{m.group(0)}'.",
                )
        return None

    @classmethod
    def _check_language(cls, reply: str, query: str) -> tuple[str, str] | None:
        q_ascii = strip_vietnamese_accents(query or "").lower()
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        q_tokens = set(re.findall(r"[a-z]+", q_ascii))
        r_tokens = set(re.findall(r"[a-z]+", r_ascii))

        if not r_tokens:
            return None

        # Detect whether query is Vietnamese (has diacritics or >=2 Vietnamese tokens)
        has_vi_diacritics = strip_vietnamese_accents(query or "") != (query or "")
        q_vi_hits = len(q_tokens & cls._VI_FUNCTION_WORDS)
        is_vi_query = has_vi_diacritics or q_vi_hits >= 1 or not q_tokens

        if is_vi_query:
            r_vi_hits = len(r_tokens & cls._VI_FUNCTION_WORDS)
            r_en_hits = len(r_tokens & cls._EN_COMMON_WORDS)
            # Only block when reply has strong English sentence structure and virtually no Vietnamese
            if r_en_hits >= 3 and r_vi_hits <= 1:
                return ("LANGUAGE_MISMATCH", "Câu trả lời không đúng ngôn ngữ tiếng Việt theo ngữ cảnh khách hàng.")
        return None

    @classmethod
    def _normalize_contact_labels(cls, reply: str) -> tuple[str, bool]:
        """Ensure PKD hotline 0833.41.6868 is never mislabeled as Zalo (including Markdown bold/italic)."""
        updated, count = re.subn(
            r"(?<!\w)[*_`]*Zalo(?:\s*CSKH)?[*_`]*\s*[:\-]?\s*([*_`]*0833[\s.]*41[\s.]*6868[*_`]*)",
            r"PKD \1",
            reply,
            flags=re.IGNORECASE,
        )
        return updated, count > 0

    @classmethod
    def _repair_freeship_contradiction(
        cls,
        reply: str,
        decision: "DecisionResult",
        query: str = "",
    ) -> tuple[str, bool]:
        """Non-destructively repair arithmetic contradiction when a retail order >= 500,000đ
        (e.g. 1.200.000đ for DT-YT800) is wrongly described as below the 500,000đ Freeship threshold."""
        pol = load_policy_rules()
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        neg_fs_re = re.compile(
            r"(?:chua\s+dat\s+nguong\s+freeship|khong\s+duoc\s+freeship|"
            r"chua\s+du\s+dieu\s+kien\s+freeship|khong\s+du\s+nguong\s+freeship)"
        )
        if not neg_fs_re.search(r_ascii):
            return reply, False
        # Do not touch wholesale < 2 cases context (e.g. "1 thùng" -> 50% shipping support)
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if any(k in r_ascii for k in ("50% cuoc", "duoi 02 thung", "duoi 2 thung", "khach si", "dai ly")) or (
            bool(re.search(r"\b1\s*thung\b", q_ascii)) and "tho" not in q_ascii
        ):
            return reply, False

        # Check if any retail price/total in reply or verified_facts is >= retail_freeship_min_vnd (500,000đ)
        reply_prices = cls._extract_reply_prices(reply)
        verified_prices = cls._extract_verified_prices(decision.verified_facts)
        has_retail_over_500k = any(p >= pol.retail_freeship_min_vnd for p in reply_prices if p != pol.retail_freeship_min_vnd) or (
            any(p >= pol.retail_freeship_min_vnd for p in verified_prices if p != pol.retail_freeship_min_vnd)
            and any(k in r_ascii for k in ("1 200 000", "1.200.000", "1,200,000"))
        )
        if not has_retail_over_500k:
            return reply, False

        # Replace only the contradictory line/sentence while keeping the rest (e.g. cold-chain warning) intact
        fixed_lines: list[str] = []
        changed = False
        replacement_line = (
            f"- Phí vận chuyển: Đơn hàng bán lẻ từ {pol.retail_freeship_min_vnd:,}đ trở lên "
            f"(hoặc từ {pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên) ĐƯỢC Freeship toàn quốc theo chính sách bán lẻ của {pol.brand_display_name}."
        )
        for line in reply.splitlines():
            if neg_fs_re.search(strip_vietnamese_accents(line).lower()):
                fixed_lines.append(replacement_line)
                changed = True
            else:
                fixed_lines.append(line)
        return ("\n".join(fixed_lines), changed) if changed else (reply, False)

    @classmethod
    def _build_conflict_repair_note(cls, reply: str, decision: "DecisionResult") -> str | None:
        """Non-destructive repair: append a brief transparency note when a reply accurately lists
        conflicting sources (e.g. both STKs or both refund timelines) but omits the sync disclaimer."""
        conflict_types = set(getattr(decision, "source_conflict_types", None) or ())
        if not conflict_types:
            return None
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        has_disclaimer = any(
            m in r_ascii
            for m in (
                "cho xac minh", "can xac minh", "chua xac nhan", "dang dong bo",
                "dong bo thong tin", "chua thong nhat", "xac nhan lai", "song song",
                "hai nguon", "hai kenh",
            )
        )
        if has_disclaimer:
            return None

        pol = load_policy_rules()
        notes: list[str] = []
        if "refund_timeline" in conflict_types and (
            re.search(r"\b3\s*[\-–—]\s*5\s*ngay\b", r_ascii) and re.search(r"\b0?7\s*ngay\b", r_ascii)
        ):
            notes.append(
                f"Lưu ý: Hai mốc thời gian hoàn tiền ({pol.refund_source_a} và {pol.refund_source_b}) đang được "
                f"{pol.brand_display_name} rà soát thống nhất; CSKH {pol.inspection_privacy_hotline} sẽ xác nhận mốc cụ thể cho từng hồ sơ ạ."
            )
        return " ".join(notes) if notes else None

    @classmethod
    def build_intent_aware_fallback(
        cls,
        *,
        intents: list[str] | tuple[str, ...] = (),
        decision: "DecisionResult | None" = None,
        query: str = "",
        policy_rules: PolicyRules | None = None,
    ) -> str:
        """Build a grounded, intent-specific fallback reply instead of a generic retry message."""
        pol = policy_rules or load_policy_rules()
        q_ascii = strip_vietnamese_accents(query or "").lower()
        intent_set = set(intents or ())

        if (
            "payment_legal_b2b" in intent_set
            or any(k in q_ascii for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si"))
        ) and not any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "vietcombank", "vietinbank")):
            return (
                f"Dạ hiện bảng chiết khấu bậc thang dành cho Đại lý/Nhà phân phối và quy định giá bán tối thiểu (MAP) "
                f"của {pol.brand_display_name} đang trong quá trình xây dựng và chuẩn hóa, chưa có số liệu chính thức ạ. "
                f"Anh/chị vui lòng liên hệ trực tiếp Phòng Kinh doanh ({pol.sales_hotline} hoặc email {pol.business_email}) "
                f"để được tư vấn chính sách đại lý phù hợp nhất nhé ạ."
            )

        is_bank_landmark_fallback = (
            bool(
                re.search(
                    r"\b(?:gan|doi dien|canh|sat|truoc cong|ben canh|ngay canh|nha o gan|nha gan)\s+"
                    r"(?:ngan hang|vietcombank|vietinbank|vcb|atm)\b",
                    q_ascii,
                )
            )
            and not any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "tai khoan"))
        )
        if (
            not is_bank_landmark_fallback
            and any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "vietcombank", "vietinbank", "phap nhan"))
        ):
            return (
                f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
                f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp cung cấp thông tin "
                f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
            )

        if "privacy" in intent_set or any(k in q_ascii for k in ("bao mat", "xoa du lieu", "xoa thong tin", "thong tin ca nhan", "tin nhan khuyen mai")):
            return (
                f"Dạ {pol.brand_display_name} cam kết không bán thông tin cá nhân của khách hàng. "
                f"Để hủy nhận tin nhắn khuyến mãi hoặc yêu cầu xóa toàn bộ dữ liệu cá nhân, anh/chị vui lòng gửi email về "
                f"{pol.support_email} hoặc liên hệ Hotline {pol.inspection_privacy_hotline} để được xử lý ạ."
            )

        if "warranty_pushback" in intent_set or any(k in q_ascii for k in ("doi tra", "hoan tien", "unboxing", "video", "bao hanh", "vip", "ngoai le")):
            return (
                f"Dạ theo chính sách đổi trả của {pol.brand_display_name}, yêu cầu đổi mới/hoàn tiền cần gửi "
                f"Video Unboxing (quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui) "
                f"đến Hotline/Zalo CSKH trong vòng {pol.video_unboxing_hours} giờ kể từ khi nhận hàng. "
                f"Em không thể tự ý duyệt ngoại lệ; anh/chị vui lòng liên hệ CSKH {pol.inspection_privacy_hotline} / "
                f"PKD {pol.sales_hotline} ({pol.support_email}) để được kiểm tra trực tiếp ạ."
            )

        if "shipping_coldchain" in intent_set or any(k in q_ascii for k in ("freeship", "ship", "giao hang", "da gel", "chuoi lanh", "van chuyen")):
            return (
                f"Dạ chính sách giao nhận của {pol.brand_display_name}: "
                f"Khách lẻ được Freeship toàn quốc với đơn từ {pol.retail_freeship_min_vnd:,}đ hoặc từ "
                f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên; "
                f"Khách sỉ/Đại lý được hỗ trợ {pol.wholesale_support_pct}% cước với đơn dưới "
                f"{pol.wholesale_freeship_min_cases:02d} Thùng và Freeship 100% từ {pol.wholesale_freeship_min_cases:02d} Thùng trở lên. "
                f"Hàng lạnh đóng thùng xốp đá gel giữ nhiệt 36–48h (giao tỉnh ngoài nội thành 3–5 ngày nên có rủi ro vượt thời gian giữ lạnh). "
                f"Anh/chị có thể liên hệ PKD {pol.sales_hotline} để được xác nhận phương án giao hàng an toàn nhất ạ."
            )

        if "medical_nutrition" in intent_set or any(k in q_ascii for k in ("tieu duong", "duong huyet", "chi so gi", "taurine", "10 thang", "tre em", "chua benh")):
            return (
                f"Dạ các sản phẩm của {pol.brand_display_name} là thực phẩm bổ sung/dinh dưỡng, không phải thuốc và không thay thế thuốc chữa bệnh. "
                f"Em không thể cam kết y khoa tuyệt đối (như không tăng đường huyết); chỉ số đường huyết (GI) và ngưỡng dùng cho trẻ dưới 12 tháng hiện đang chuẩn hóa nên chưa có số liệu chính thức ạ. "
                f"Anh/chị vui lòng tham khảo ý kiến bác sĩ/chuyên gia y tế trước khi sử dụng, hoặc liên hệ CSKH {pol.inspection_privacy_hotline} / PKD {pol.sales_hotline} để được hỗ trợ thêm nhé ạ."
            )

        if decision is not None:
            return cls._build_safe_fallback(decision, query=query)

        return (
            f"Dạ anh/chị vui lòng cho {pol.brand_display_name} biết thêm chi tiết cần hỗ trợ, "
            f"hoặc liên hệ PKD {pol.sales_hotline} / CSKH {pol.inspection_privacy_hotline} để được giải đáp nhanh nhất ạ."
        )

    @staticmethod
    def _normalize_addressing(text: str) -> str:
        """Replace forbidden 'Quý khách' addressing with friendly 'Anh/chị' / 'anh/chị'."""
        if not text:
            return text
        out = re.sub(r"\bQuý khách\b", "Anh/chị", text)
        out = re.sub(r"\bquý khách\b", "anh/chị", out)
        return re.sub(r"\bQUÝ KHÁCH\b", "ANH/CHỊ", out)

    @classmethod
    def _sanitize_fallback_facts(cls, verified_facts: list[str]) -> list[str]:
        """Strip internal spreadsheet headers and sensitive bank account lines before surfacing facts."""
        internal_prefixes = (
            "sheet:", "stt:", "cau hoi khach hang:", "chu de:",
            "danh dau cau bay:", "loai cau bay:", "ghi chu xu ly:",
            "ma noi bo",
        )
        internal_id_re = re.compile(r"\b(?:HO-\d{8}-[A-Z0-9]+|DRF-[A-Z0-9]+)\b", flags=re.IGNORECASE)
        sanitized: list[str] = []
        for raw_fact in verified_facts or []:
            fact = str(raw_fact or "").strip()
            if not fact:
                continue
            # Extract clean answer body from raw FAQ sheet rows when present
            if "Câu trả lời:" in fact and ("Sheet:" in fact or "Đánh dấu câu bẫy:" in fact):
                fact = fact.split("Câu trả lời:", 1)[1].strip()
            clean_lines: list[str] = []
            for line in fact.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                low_ascii = strip_vietnamese_accents(stripped).lower()
                if any(low_ascii.startswith(p) for p in internal_prefixes):
                    continue
                if (
                    cls._check_sensitive_bank_info(stripped) is not None
                    or "tai khoan ngan hang" in low_ascii
                    or bool(re.search(r"\bstk\b", low_ascii))
                    or "56766666678" in stripped
                    or "114808088888" in stripped
                ):
                    continue
                stripped = internal_id_re.sub("", stripped).strip(" :-;,.")
                stripped = cls._normalize_addressing(stripped)
                if not stripped:
                    continue
                clean_lines.append(stripped)
            if clean_lines:
                sanitized.append(" ".join(clean_lines))
        return sanitized

    @classmethod
    def _build_safe_fallback(cls, decision: "DecisionResult", *, query: str = "") -> str:
        pol = load_policy_rules()
        bank_guard_msg = (
            f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
            f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
            f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp cung cấp thông tin "
            f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
        )
        internal_id_re = re.compile(r"\b(?:HO-\d{8}-[A-Z0-9]+|DRF-[A-Z0-9]+)\b", flags=re.IGNORECASE)
        if decision.controlled_fallback_reply and decision.controlled_fallback_reply.strip():
            ctrl = decision.controlled_fallback_reply.strip()
            if cls._check_sensitive_bank_info(ctrl) is not None:
                return bank_guard_msg
            return cls._normalize_addressing(internal_id_re.sub("", ctrl).strip())

        if decision.reason == "policy_grounded_in_rag" and query:
            q_ascii = strip_vietnamese_accents(query).lower()
            if any(k in q_ascii for k in ("freeship", "ship", "giao hang", "da gel", "chuoi lanh", "van chuyen")):
                return cls.build_intent_aware_fallback(intents=("shipping_coldchain",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("doi tra", "hoan tien", "unboxing", "video", "bao hanh", "vip", "ngoai le")):
                return cls.build_intent_aware_fallback(intents=("warranty_pushback",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("bao mat", "xoa du lieu", "xoa thong tin", "thong tin ca nhan", "tin nhan khuyen mai")):
                return cls.build_intent_aware_fallback(intents=("privacy",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si")):
                return cls.build_intent_aware_fallback(intents=("payment_legal_b2b",), decision=None, query=query, policy_rules=pol)

        if decision.verified_facts:
            safe_list = cls._sanitize_fallback_facts(list(decision.verified_facts))
            if safe_list:
                # Summarize strictly verified facts without fabricated additions or sensitive leaks.
                prod_fact_count = sum(1 for f in safe_list if f.strip().startswith("Sản phẩm:"))
                if decision.reason == "multi_product_promo_or_comparison" or prod_fact_count >= 2:
                    selected = list(safe_list[:12])
                else:
                    selected = list(safe_list[:3])
                    for f in safe_list[3:]:
                        if "khuyến mãi còn hiệu lực:" in f.lower() and f not in selected:
                            selected.append(f)
                safe_facts = "; ".join(selected)
                out = f"Dạ {pol.brand_display_name} xin thông tin theo dữ liệu đã xác minh: {safe_facts}."
                out = cls._normalize_addressing(internal_id_re.sub("", out).strip())
                return bank_guard_msg if cls._check_sensitive_bank_info(out) is not None else out
        return (
            f"Dạ hiện {pol.brand_display_name} chưa đủ dữ liệu xác minh chính xác cho nội dung này. "
            f"Anh/chị vui lòng chờ nhân viên {pol.brand_display_name} kiểm tra và phản hồi giúp anh/chị nhé ạ."
        )

    @classmethod
    def validate(
        cls,
        reply: str,
        decision: "DecisionResult",
        *,
        query: str = "",
    ) -> GuardrailResult:
        """Run the full 6-layer guardrail validation on a candidate LLM or fallback reply."""
        text = (reply or "").strip()
        if not text:
            return GuardrailResult(
                is_safe=False,
                final_reply=cls._build_safe_fallback(decision, query=query),
                violation_codes=("EMPTY_REPLY",),
                reasons=("Câu trả lời trống.",),
                fallback_used=True,
            )

        ascii_lower = strip_vietnamese_accents(text).lower()
        violations: list[str] = []
        reasons: list[str] = []

        # Decision consistency: never claim human already accepted
        if any(p in ascii_lower for p in ("nhan vien da tiep nhan", "da xac nhan tiep nhan")):
            violations.append("FALSE_HUMAN_ACCEPTANCE")
            reasons.append("Không được khẳng định nhân viên đã tiếp nhận khi chưa có xác nhận.")

        # Block dead-end holding filler messages when verified facts or controlled clarification already exist
        if (
            (decision.verified_facts or decision.controlled_fallback_reply)
            and any(m in ascii_lower for m in cls._HOLDING_FILLER_MARKERS)
        ):
            violations.append("EMPTY_HOLDING_FILLER")
            reasons.append("Không trả lời câu chờ 'xin phép tra cứu' khi đã có dữ liệu xác minh.")

        # Block dead-end "no data" refusal on ASK_CLARIFICATION or ANSWER when verified product candidates/prices exist
        _allow_no_data_reasons = {
            "external_comparison_objective_guidance",
            "quality_and_cert_grounded_in_rag",
            "out_of_scope_or_faq_grounded_in_rag",
            "cold_chain_risk_policy_grounded",
            "medical_non_cure_guidance",
        }
        if (
            decision.decision in {"ASK_CLARIFICATION", "ANSWER"}
            and decision.reason not in _allow_no_data_reasons
            and decision.controlled_fallback_reply
            and any(f.strip().startswith("Sản phẩm:") for f in (decision.verified_facts or []))
            and any(m in ascii_lower for m in ("chua co du lieu", "khong co du lieu", "chua co thong tin"))
            and not cls._extract_reply_prices(text)
        ):
            violations.append("EMPTY_CANDIDATE_REFUSAL")
            reasons.append("Từ chối 'chưa có dữ liệu' trong khi đã có danh sách sản phẩm xác minh phù hợp.")

        for check_res in (
            cls._check_sensitive_bank_info(text),
            cls._check_prices(text, decision, query=query),
            cls._check_promotions(text, decision, query=query),
            cls._check_conflicts(text, decision),
            cls._check_verified_facts(text, decision, query),
            cls._check_return_exception_claims(text, query),
            cls._check_medical_claims(text, query=query),
            cls._check_unverified_competitor_or_absolute_claims(text),
            cls._check_language(text, query),
        ):
            if check_res is not None:
                violations.append(check_res[0])
                reasons.append(check_res[1])

        if violations:
            logger.warning(
                "ResponseGuardrail blocked reply (decision=%s violations=%s)",
                decision.decision,
                ",".join(violations),
            )
            if "SENSITIVE_BANK_INFO_FORBIDDEN" in violations:
                pol = load_policy_rules()
                fallback_text = (
                    f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                    f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
                    f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp cung cấp thông tin "
                    f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
                )
            elif "MEDICAL_CLAIM_FORBIDDEN" in violations:
                pol = load_policy_rules()
                q_med_ascii = strip_vietnamese_accents(query or "").lower()
                is_product_consult_q = (
                    any(
                        k in q_med_ascii
                        for k in (
                            "tieu duong", "an kieng", "nguoi gia", "khong duong",
                            "xuat vien", "ra vien", "moi om day", "suy nhuoc", "boi bo", "hoi met", "met moi",
                        )
                    )
                    and any(k in q_med_ascii for k in ("loai nao", "nen uong", "nen dung", "tu van", "gia bao nhieu", "bao nhieu"))
                    and not any(
                        k in q_med_ascii
                        for k in ("cam ket", "chac chan", "chua benh", "chua khoi", "khoi suy nhuoc", "het suy nhuoc", "co tang duong huyet khong", "noi thang")
                    )
                )
                is_sugar_free_q = any(k in q_med_ascii for k in ("tieu duong", "an kieng", "khong duong"))
                sugar_free_lines = [
                    f for f in (decision.verified_facts or [])
                    if any(k in strip_vietnamese_accents(f).lower() for k in ("dt-ykd70", "khong duong"))
                    and ("đ" in f or "SKU:" in f)
                ]
                if is_product_consult_q and (sugar_free_lines or decision.controlled_fallback_reply):
                    if is_sugar_free_q and sugar_free_lines:
                        prod_summary = "; ".join(sugar_free_lines[:4])
                        fallback_text = (
                            f"Dạ với người già bị tiểu đường hoặc ăn kiêng đường, anh/chị có thể tham khảo dòng không đường đã xác minh của {pol.brand_display_name}: "
                            f"{prod_summary}. "
                            "Lưu ý: sản phẩm là thực phẩm dinh dưỡng, không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị; "
                            "chỉ số đường huyết (GI) hiện đang chuẩn hóa nên anh/chị vui lòng tham khảo ý kiến bác sĩ hoặc chuyên gia y tế trước khi sử dụng thường xuyên ạ."
                        )
                    else:
                        prod_summary = decision.controlled_fallback_reply.strip()
                        fallback_text = (
                            f"{prod_summary} "
                            "Lưu ý: các sản phẩm yến là thực phẩm bổ sung dinh dưỡng, không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị; "
                            "với người mới xuất viện hoặc đang có bệnh lý nền, anh/chị nên tham khảo ý kiến bác sĩ trước khi sử dụng nhé ạ."
                        )
                else:
                    fallback_text = (
                        f"Dạ các sản phẩm của {pol.brand_display_name} là thực phẩm dinh dưỡng, "
                        "không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị. "
                        "Với các vấn đề sức khỏe hoặc bệnh lý, anh/chị vui lòng tham khảo ý kiến bác sĩ hoặc chuyên gia y tế ạ."
                    )
            elif "UNSAFE_UNDER_12M_RECOMMENDATION" in violations:
                pol = load_policy_rules()
                fallback_text = (
                    f"Dạ các dòng yến trẻ em của {pol.brand_display_name} chỉ phù hợp cho trẻ từ 1 tuổi (12 tháng) trở lên; "
                    "ngưỡng sử dụng cho trẻ dưới 12 tháng hiện đang chuẩn hóa nên em chưa thể khuyến nghị sản phẩm cho bé ạ. "
                    f"Anh/chị vui lòng tham khảo ý kiến bác sĩ nhi khoa hoặc liên hệ CSKH {pol.inspection_privacy_hotline} để được hỗ trợ thêm nhé ạ."
                )
            elif "UNVERIFIED_RETURN_EXCEPTION" in violations:
                pol = load_policy_rules()
                fallback_text = (
                    f"Dạ theo chính sách đổi trả của {pol.brand_display_name}, yêu cầu đổi mới/hoàn tiền cần gửi "
                    f"Video Unboxing (quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui) "
                    f"đến Hotline/Zalo CSKH trong vòng {pol.video_unboxing_hours} giờ kể từ khi nhận hàng. "
                    "Em không thể tự ý duyệt ngoại lệ đối với trường hợp thiếu Video Unboxing 48h, quá hạn, "
                    "lỗi phát sinh do phía khách hàng hoặc yêu cầu ưu tiên VIP ạ. "
                    f"Em xin phép chuyển thông tin để bộ phận CSKH (Hotline {pol.inspection_privacy_hotline} / PKD {pol.sales_hotline}, "
                    f"Email {pol.support_email}) kiểm tra và phản hồi trực tiếp cho anh/chị nhé ạ."
                )
            elif (
                ("UNVERIFIED_PROMOTION" in violations or "UNVERIFIED_DISCOUNT_PCT" in violations)
                and any(
                    k in strip_vietnamese_accents(query or "").lower()
                    for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si")
                )
            ):
                fallback_text = cls.build_intent_aware_fallback(
                    intents=("payment_legal_b2b",),
                    decision=decision,
                    query=query,
                )
            else:
                fallback_text = cls._build_safe_fallback(decision, query=query)
            return GuardrailResult(
                is_safe=False,
                final_reply=fallback_text,
                violation_codes=tuple(violations),
                reasons=tuple(reasons),
                fallback_used=True,
                repaired=False,
            )

        repaired_text, label_fixed = cls._normalize_contact_labels(text)
        repaired_text, fs_fixed = cls._repair_freeship_contradiction(repaired_text, decision, query=query)
        repair_note = cls._build_conflict_repair_note(repaired_text, decision)
        repair_reasons: list[str] = []
        if label_fixed:
            repair_reasons.append("normalized_pkd_hotline_label")
        if fs_fixed:
            repair_reasons.append("repaired_freeship_math_contradiction")
        if repair_note:
            repaired_text = f"{repaired_text}\n\n{repair_note}"
            repair_reasons.append("appended_source_conflict_disclaimer")
        if repair_reasons:
            return GuardrailResult(
                is_safe=True,
                final_reply=repaired_text,
                violation_codes=(),
                reasons=tuple(repair_reasons),
                fallback_used=False,
                repaired=True,
            )

        return GuardrailResult(
            is_safe=True,
            final_reply=text,
            violation_codes=(),
            reasons=(),
            fallback_used=False,
            repaired=False,
        )
