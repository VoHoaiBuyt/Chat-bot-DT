"""Deterministic Promotion Management, Promotion Calculator, and Price Calculator.

All promotion eligibility, gift quantities, discounts, and order totals are computed
strictly in code rather than delegated to LLM arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Literal

_VN_TZ = timezone(timedelta(hours=7))


def _today_vn_iso() -> str:
    return datetime.now(_VN_TZ).strftime("%Y-%m-%d")


def _parse_promo_vnd(num_str: str, unit_str: str = "") -> int | None:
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
        return int(digits) if digits.isdigit() else None
    except ValueError:
        return None

PromotionType = Literal[
    "buy_x_get_y",
    "percent_discount",
    "fixed_discount",
    "combo",
    "gift_item",
    "free_shipping",
    "invoice_threshold",
    "customer_tier",
]


@dataclass(frozen=True)
class PromotionRule:
    """Structured promotion definition supporting eligibility, limits, and verification status."""

    promotion_id: str
    promotion_name: str
    description: str
    promotion_type: PromotionType
    applicable_products: tuple[str, ...] = ()
    excluded_products: tuple[str, ...] = ()
    eligibility_rules: tuple[str, ...] = ()
    start_date: str | None = None
    end_date: str | None = None
    discount_value: float = 0.0
    gift_product: str = ""
    gift_quantity: int = 0
    minimum_quantity: int = 1
    maximum_quantity: int | None = None
    max_gift_quantity: int | None = None
    minimum_order_amount_vnd: int = 0
    repeatable: bool = True
    stackable: bool = False
    same_sku_only: bool = True
    customer_segment: str | None = None
    status: str = "active"
    source: str = ""
    verification_status: str = "verified"

    @classmethod
    def from_catalog_row_all(
        cls,
        pr_row: dict[str, Any],
        *,
        product_id: str,
        product_name: str = "",
    ) -> list[PromotionRule]:
        """Parse one or more deterministic PromotionRules from a verified SQLite promotions row."""
        if str(pr_row.get("verification_status", "")).strip().lower() != "verified":
            return []
        title = str(pr_row.get("title", "") or "").strip()
        cond = str(pr_row.get("conditions", "") or pr_row.get("description", "") or "").strip()
        combined = f"{title} {cond}".lower()
        from app.services.rag_service import strip_vietnamese_accents

        ascii_comb = strip_vietnamese_accents(combined).lower()
        pid = str(pr_row.get("id", "") or title)
        vf = pr_row.get("valid_from")
        vt = pr_row.get("valid_to")
        source = str(pr_row.get("source_ref", "") or "")
        app_prods = (product_id,) if product_id else ("*",)

        repeatable = not any(
            m in ascii_comb
            for m in ("khong luy tien", "khong lap lai", "chi ap dung 1 lan", "toi da 1 lan")
        )
        same_sku_only = not (
            ("khac ma" in ascii_comb or "cong don" in ascii_comb)
            and "khong cong don" not in ascii_comb
            and "cung ma" not in ascii_comb
        )
        stackable = any(m in ascii_comb for m in ("ap dung dong thoi", "cong don uu dai")) and "khong cong don" not in ascii_comb

        max_gift: int | None = None
        m_cap = re.search(
            r"\btoi\s+da\s+(\d{1,3})\s*(?:phan|qua|tang|hu|tho|loc|hop|khay|chen|goi|sp|san pham)?\b",
            ascii_comb,
        )
        if m_cap:
            cap_val = int(m_cap.group(1))
            if cap_val > 0:
                max_gift = cap_val

        min_order_vnd = 0
        m_min_ord = re.search(
            r"\b(?:don(?:\s+hang)?|hoa\s+don)[^.\n]{0,25}?(?:tu|tren|>=)\s*(\d+(?:[.,]\d+)*)\s*(k|nghin|ngan|tr|trieu|d|vnd|dong)\b",
            ascii_comb,
        )
        if m_min_ord:
            parsed_min = _parse_promo_vnd(m_min_ord.group(1), m_min_ord.group(2))
            if parsed_min and parsed_min >= 1000:
                min_order_vnd = parsed_min

        rules: list[PromotionRule] = []

        # 1. Buy X Get Y (supports multiple tiered clauses like "Mua 5 tặng 1, mua 10 tặng 3")
        bxy_matches = list(re.finditer(r"\bmua\s+(\d+)[^.,;\n]*?\btang\s+(\d+)\b", ascii_comb))
        for idx, m_bxy in enumerate(bxy_matches):
            buy_n = int(m_bxy.group(1))
            gift_n = int(m_bxy.group(2))
            if buy_n > 0 and gift_n > 0:
                rules.append(
                    cls(
                        promotion_id=pid if idx == 0 else f"{pid}#tier{idx + 1}",
                        promotion_name=title or f"Mua {buy_n} tặng {gift_n}",
                        description=cond,
                        promotion_type="buy_x_get_y",
                        applicable_products=app_prods,
                        start_date=str(vf) if vf else None,
                        end_date=str(vt) if vt else None,
                        gift_product=product_name,
                        gift_quantity=gift_n,
                        minimum_quantity=buy_n,
                        max_gift_quantity=max_gift,
                        minimum_order_amount_vnd=min_order_vnd,
                        repeatable=repeatable,
                        stackable=stackable,
                        same_sku_only=same_sku_only,
                        status="active",
                        source=source,
                        verification_status="verified",
                    )
                )

        if rules:
            return rules

        # 2. Percent discount
        m_pct = re.search(r"\b(?:giam|chiet\s+khau)\s+(\d+(?:[.,]\d+)?)\s*%", ascii_comb)
        if m_pct:
            pct = float(m_pct.group(1).replace(",", "."))
            if pct > 0:
                min_qty = 1
                m_mq = re.search(r"\b(?:mua|tu)\s+(\d{1,3})\s*(?:tho|hu|chen|loc|hop|khay|goi|thung|sp|san pham)\b", ascii_comb)
                if m_mq:
                    min_qty = max(1, int(m_mq.group(1)))
                rules.append(
                    cls(
                        promotion_id=pid,
                        promotion_name=title or f"Giảm {pct:g}%",
                        description=cond,
                        promotion_type="percent_discount",
                        applicable_products=app_prods,
                        start_date=str(vf) if vf else None,
                        end_date=str(vt) if vt else None,
                        discount_value=pct,
                        minimum_quantity=min_qty,
                        minimum_order_amount_vnd=min_order_vnd,
                        stackable=stackable,
                        same_sku_only=same_sku_only,
                        status="active",
                        source=source,
                        verification_status="verified",
                    )
                )
                return rules

        # 3. Fixed discount / combo / invoice_threshold ("giảm 50.000đ", "combo giảm 30k", "đơn từ 500k giảm 50k")
        m_fix = re.search(
            r"\bgiam(?:\s+ngay|\s+truc\s+tiep)?\s+(\d+(?:[.,]\d+)*)\s*(k|nghin|ngan|tr|trieu|d|vnd|dong)\b",
            ascii_comb,
        )
        if m_fix:
            disc_vnd = _parse_promo_vnd(m_fix.group(1), m_fix.group(2))
            if disc_vnd and disc_vnd >= 1000:
                if "combo" in ascii_comb:
                    ptype: PromotionType = "combo"
                elif min_order_vnd > 0:
                    ptype = "invoice_threshold"
                else:
                    ptype = "fixed_discount"
                rules.append(
                    cls(
                        promotion_id=pid,
                        promotion_name=title or f"Giảm {disc_vnd:,}đ",
                        description=cond,
                        promotion_type=ptype,
                        applicable_products=app_prods if ptype != "invoice_threshold" else ("*",),
                        start_date=str(vf) if vf else None,
                        end_date=str(vt) if vt else None,
                        discount_value=float(disc_vnd),
                        minimum_quantity=1,
                        minimum_order_amount_vnd=min_order_vnd,
                        stackable=stackable,
                        same_sku_only=(ptype == "fixed_discount" and same_sku_only),
                        status="active",
                        source=source,
                        verification_status="verified",
                    )
                )
                return rules

        # 4. Free shipping
        if any(k in ascii_comb for k in ("freeship", "mien phi ship", "mien phi van chuyen")):
            min_qty = 1
            m_mq = re.search(r"\btu\s+(\d{1,3})\s*(?:loc|khay|hop|thung|sp|san pham)\b", ascii_comb)
            if m_mq:
                min_qty = max(1, int(m_mq.group(1)))
            rules.append(
                cls(
                    promotion_id=pid,
                    promotion_name=title or "Miễn phí vận chuyển",
                    description=cond,
                    promotion_type="free_shipping",
                    applicable_products=("*",),
                    start_date=str(vf) if vf else None,
                    end_date=str(vt) if vt else None,
                    minimum_quantity=min_qty,
                    minimum_order_amount_vnd=min_order_vnd,
                    stackable=True,
                    same_sku_only=False,
                    status="active",
                    source=source,
                    verification_status="verified",
                )
            )
            return rules

        # 5. Standalone gift_item ("tặng 1 túi quà", "tặng kèm 2 gói ...")
        m_gift = re.search(r"\btang(?:\s+kem)?\s+(\d{1,3})\s+([^.,;\n]{2,50})", ascii_comb)
        if m_gift:
            g_qty = int(m_gift.group(1))
            g_name = m_gift.group(2).strip()
            if g_qty > 0:
                rules.append(
                    cls(
                        promotion_id=pid,
                        promotion_name=title or f"Tặng {g_qty} {g_name}",
                        description=cond,
                        promotion_type="gift_item",
                        applicable_products=app_prods,
                        start_date=str(vf) if vf else None,
                        end_date=str(vt) if vt else None,
                        gift_product=g_name or product_name,
                        gift_quantity=g_qty,
                        max_gift_quantity=max_gift,
                        minimum_quantity=1,
                        minimum_order_amount_vnd=min_order_vnd,
                        stackable=stackable,
                        same_sku_only=same_sku_only,
                        status="active",
                        source=source,
                        verification_status="verified",
                    )
                )
                return rules

        return rules

    @classmethod
    def from_catalog_row(
        cls,
        pr_row: dict[str, Any],
        *,
        product_id: str,
        product_name: str = "",
    ) -> PromotionRule | None:
        """Build a deterministic PromotionRule from a verified SQLite promotions row."""
        all_rules = cls.from_catalog_row_all(
            pr_row,
            product_id=product_id,
            product_name=product_name,
        )
        return all_rules[0] if all_rules else None

    def is_effective(
        self,
        *,
        as_of_date: str | None = None,
        product_ref: str | None = None,
        customer_segment: str | None = None,
    ) -> tuple[bool, str]:
        """Check status, date window, product applicability, exclusions, and customer segment."""
        if self.status.strip().lower() != "active":
            return False, "Chương trình khuyến mãi hiện không còn hoạt động."
        if self.verification_status.strip().lower() != "verified":
            return False, "Chương trình khuyến mãi đang chờ xác minh."

        check_day = (as_of_date or _today_vn_iso())[:10]
        if self.start_date and check_day < self.start_date:
            return False, f"Chương trình chưa bắt đầu (áp dụng từ {self.start_date})."
        if self.end_date and check_day > self.end_date:
            return False, f"Chương trình đã hết hạn vào ngày {self.end_date}."

        if product_ref:
            ref_norm = product_ref.strip().lower()
            if self.excluded_products and any(
                ex.strip().lower() == ref_norm for ex in self.excluded_products
            ):
                return False, "Sản phẩm nằm trong danh sách ngoại lệ của khuyến mãi."
            if self.applicable_products and not any(
                ap.strip().lower() in {ref_norm, "*"} for ap in self.applicable_products
            ):
                return False, "Khuyến mãi không áp dụng cho sản phẩm này."

        if self.customer_segment:
            seg = (customer_segment or "").strip().lower()
            if seg != self.customer_segment.strip().lower():
                return False, f"Khuyến mãi chỉ áp dụng cho nhóm khách hàng: {self.customer_segment}."

        return True, ""


@dataclass(frozen=True)
class OrderLineItem:
    """Single line item in an order or price calculation."""

    product_id: str
    product_name: str
    unit_price_vnd: int
    quantity: int


@dataclass(frozen=True)
class PriceBreakdown:
    """Deterministic breakdown of quantities, gifts, discounts, shipping, and total."""

    purchased_quantity: int
    gift_quantity: int
    total_delivered_quantity: int
    billable_quantity: int
    unit_price_vnd: int
    subtotal_vnd: int
    discount_vnd: int
    gift_value_vnd: int
    shipping_fee_vnd: int
    total_payable_vnd: int
    applied_promotion_ids: tuple[str, ...] = ()
    applied_promotion_names: tuple[str, ...] = ()
    free_shipping_applied: bool = False
    gift_product: str = ""
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromotionOptionComparison:
    """Comparison entry when multiple valid promotions are available."""

    promotion_id: str
    promotion_name: str
    breakdown: PriceBreakdown
    benefit_value_vnd: int
    summary: str


class PromotionCalculator:
    """Computes eligibility and promotional benefits strictly from structured rules."""

    @staticmethod
    def calculate_buy_x_get_y_gifts(
        purchased_qty: int,
        *,
        buy_qty: int,
        get_qty: int,
        repeatable: bool = True,
        max_gift_quantity: int | None = None,
    ) -> int:
        """Compute exact gift units for Buy X Get Y (supporting grouped + retail leftovers)."""
        if purchased_qty <= 0 or buy_qty <= 0 or get_qty <= 0:
            return 0
        if purchased_qty < buy_qty:
            return 0
        groups = (purchased_qty // buy_qty) if repeatable else 1
        gifts = groups * get_qty
        if max_gift_quantity is not None and max_gift_quantity >= 0:
            gifts = min(gifts, max_gift_quantity)
        return max(0, gifts)

    @classmethod
    def evaluate_rule(
        cls,
        rule: PromotionRule,
        *,
        items: list[OrderLineItem],
        shipping_fee_vnd: int = 0,
        as_of_date: str | None = None,
        customer_segment: str | None = None,
    ) -> tuple[bool, str, PriceBreakdown]:
        """Evaluate a single PromotionRule against one or more line items."""
        if not items:
            return False, "Chưa có sản phẩm để tính khuyến mãi.", PriceBreakdown(
                purchased_quantity=0,
                gift_quantity=0,
                total_delivered_quantity=0,
                billable_quantity=0,
                unit_price_vnd=0,
                subtotal_vnd=0,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=max(0, shipping_fee_vnd),
                total_payable_vnd=max(0, shipping_fee_vnd),
            )

        for it in items:
            if it.quantity < 0 or it.unit_price_vnd < 0:
                raise ValueError("Số lượng và đơn giá không được âm.")

        total_qty = sum(it.quantity for it in items)
        subtotal = sum(it.quantity * it.unit_price_vnd for it in items)
        base_ship = max(0, int(shipping_fee_vnd))

        # Identify eligible items for this promotion
        eligible_items: list[OrderLineItem] = []
        for it in items:
            ok_sku, _ = rule.is_effective(
                as_of_date=as_of_date,
                product_ref=it.product_id or it.product_name,
                customer_segment=customer_segment,
            )
            if ok_sku:
                eligible_items.append(it)

        if not eligible_items:
            ok_global, reason_global = rule.is_effective(
                as_of_date=as_of_date,
                product_ref=items[0].product_id or items[0].product_name,
                customer_segment=customer_segment,
            )
            return False, reason_global or "Không có sản phẩm phù hợp điều kiện khuyến mãi.", PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        eligible_qty = sum(it.quantity for it in eligible_items)
        eligible_subtotal = sum(it.quantity * it.unit_price_vnd for it in eligible_items)

        # Enforce same_sku_only grouping for buy_x_get_y so distinct SKUs are never summed together
        if rule.promotion_type == "buy_x_get_y" and rule.same_sku_only:
            sku_groups: dict[str, list[OrderLineItem]] = {}
            for it in eligible_items:
                key = (it.product_id or it.product_name).strip().lower()
                sku_groups.setdefault(key, []).append(it)

            if rule.minimum_order_amount_vnd > 0 and subtotal < rule.minimum_order_amount_vnd:
                return False, f"Đơn hàng cần tối thiểu {rule.minimum_order_amount_vnd:,}đ để áp dụng ưu đãi.", PriceBreakdown(
                    purchased_quantity=total_qty,
                    gift_quantity=0,
                    total_delivered_quantity=total_qty,
                    billable_quantity=total_qty,
                    unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                    subtotal_vnd=subtotal,
                    discount_vnd=0,
                    gift_value_vnd=0,
                    shipping_fee_vnd=base_ship,
                    total_payable_vnd=subtotal + base_ship,
                )

            total_gifts = 0
            total_gift_val = 0
            gift_names: list[str] = []
            remaining_cap = rule.max_gift_quantity
            any_qualified = False
            any_exceeded_max = False
            for grp in sku_groups.values():
                grp_qty = sum(it.quantity for it in grp)
                if grp_qty < rule.minimum_quantity:
                    continue
                if rule.maximum_quantity is not None and grp_qty > rule.maximum_quantity:
                    any_exceeded_max = True
                    continue
                any_qualified = True
                grp_gifts = cls.calculate_buy_x_get_y_gifts(
                    grp_qty,
                    buy_qty=max(1, rule.minimum_quantity),
                    get_qty=max(0, rule.gift_quantity),
                    repeatable=rule.repeatable,
                    max_gift_quantity=remaining_cap,
                )
                if remaining_cap is not None:
                    remaining_cap = max(0, remaining_cap - grp_gifts)
                if grp_gifts > 0:
                    total_gifts += grp_gifts
                    total_gift_val += grp_gifts * grp[0].unit_price_vnd
                    gname = (
                        rule.gift_product
                        if (rule.gift_product and len(sku_groups) == 1)
                        else grp[0].product_name
                    )
                    if gname and gname not in gift_names:
                        gift_names.append(gname)

            if not any_qualified:
                reason_msg = (
                    f"Khuyến mãi chỉ áp dụng tối đa {rule.maximum_quantity} sản phẩm cùng mã."
                    if any_exceeded_max
                    else f"Cần mua tối thiểu {rule.minimum_quantity} sản phẩm cùng mã để áp dụng ưu đãi."
                )
                return False, reason_msg, PriceBreakdown(
                    purchased_quantity=total_qty,
                    gift_quantity=0,
                    total_delivered_quantity=total_qty,
                    billable_quantity=total_qty,
                    unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                    subtotal_vnd=subtotal,
                    discount_vnd=0,
                    gift_value_vnd=0,
                    shipping_fee_vnd=base_ship,
                    total_payable_vnd=subtotal + base_ship,
                )

            unit_price = items[0].unit_price_vnd if len(items) == 1 else 0
            return True, "", PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=total_gifts,
                total_delivered_quantity=total_qty + total_gifts,
                billable_quantity=total_qty,
                unit_price_vnd=unit_price,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=total_gift_val,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
                applied_promotion_ids=(rule.promotion_id,),
                applied_promotion_names=(rule.promotion_name,),
                free_shipping_applied=False,
                gift_product=", ".join(gift_names),
            )

        if eligible_qty < rule.minimum_quantity:
            return False, f"Cần mua tối thiểu {rule.minimum_quantity} sản phẩm để áp dụng ưu đãi.", PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        if rule.maximum_quantity is not None and eligible_qty > rule.maximum_quantity:
            return False, f"Khuyến mãi chỉ áp dụng tối đa {rule.maximum_quantity} sản phẩm.", PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        if rule.minimum_order_amount_vnd > 0 and subtotal < rule.minimum_order_amount_vnd:
            return False, f"Đơn hàng cần tối thiểu {rule.minimum_order_amount_vnd:,}đ để áp dụng ưu đãi.", PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=items[0].unit_price_vnd if len(items) == 1 else 0,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        gift_qty = 0
        discount_vnd = 0
        gift_value_vnd = 0
        final_ship = base_ship
        free_ship = False
        gift_product = rule.gift_product or (eligible_items[0].product_name if rule.promotion_type == "buy_x_get_y" else "")

        if rule.promotion_type == "buy_x_get_y":
            gift_qty = cls.calculate_buy_x_get_y_gifts(
                eligible_qty,
                buy_qty=max(1, rule.minimum_quantity),
                get_qty=max(0, rule.gift_quantity),
                repeatable=rule.repeatable,
                max_gift_quantity=rule.max_gift_quantity,
            )
            ref_price = eligible_items[0].unit_price_vnd
            gift_value_vnd = gift_qty * ref_price
        elif rule.promotion_type == "gift_item":
            gift_qty = max(0, rule.gift_quantity)
            if rule.max_gift_quantity is not None:
                gift_qty = min(gift_qty, max(0, rule.max_gift_quantity))
            gift_value_vnd = int(max(0.0, rule.discount_value)) * gift_qty if rule.discount_value > 0 else 0
        elif rule.promotion_type == "percent_discount":
            pct = max(0.0, min(100.0, float(rule.discount_value)))
            discount_vnd = int(round(eligible_subtotal * (pct / 100.0)))
        elif rule.promotion_type in {"fixed_discount", "combo", "invoice_threshold", "customer_tier"}:
            discount_vnd = min(subtotal, max(0, int(round(rule.discount_value))))
        elif rule.promotion_type == "free_shipping":
            final_ship = 0
            free_ship = True

        discount_vnd = min(subtotal, max(0, discount_vnd))
        total_payable = max(0, subtotal - discount_vnd + final_ship)
        unit_price = items[0].unit_price_vnd if len(items) == 1 else 0

        return True, "", PriceBreakdown(
            purchased_quantity=total_qty,
            gift_quantity=gift_qty,
            total_delivered_quantity=total_qty + gift_qty,
            billable_quantity=total_qty,
            unit_price_vnd=unit_price,
            subtotal_vnd=subtotal,
            discount_vnd=discount_vnd,
            gift_value_vnd=gift_value_vnd,
            shipping_fee_vnd=final_ship,
            total_payable_vnd=total_payable,
            applied_promotion_ids=(rule.promotion_id,),
            applied_promotion_names=(rule.promotion_name,),
            free_shipping_applied=free_ship,
            gift_product=gift_product,
        )


class PriceCalculator:
    """Computes final order totals and compares valid non-stackable / stackable promotions."""

    @staticmethod
    def calculate(
        *,
        items: list[OrderLineItem],
        promotions: list[PromotionRule] | None = None,
        shipping_fee_vnd: int = 0,
        as_of_date: str | None = None,
        customer_segment: str | None = None,
    ) -> PriceBreakdown:
        """Compute deterministic order breakdown; never double-apply non-stackable promos."""
        if not items:
            raise ValueError("Đơn hàng phải có ít nhất 1 sản phẩm.")
        for it in items:
            if it.quantity <= 0:
                raise ValueError("Số lượng sản phẩm phải lớn hơn 0.")
            if it.unit_price_vnd <= 0:
                raise ValueError("Đơn giá sản phẩm phải được xác minh và lớn hơn 0.")

        total_qty = sum(it.quantity for it in items)
        subtotal = sum(it.quantity * it.unit_price_vnd for it in items)
        base_ship = max(0, int(shipping_fee_vnd))
        unit_price = items[0].unit_price_vnd if len(items) == 1 else 0

        if not promotions:
            return PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=unit_price,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        applicable_results: list[tuple[PromotionRule, PriceBreakdown]] = []
        for rule in promotions:
            ok, _reason, bd = PromotionCalculator.evaluate_rule(
                rule,
                items=items,
                shipping_fee_vnd=base_ship,
                as_of_date=as_of_date,
                customer_segment=customer_segment,
            )
            if ok:
                applicable_results.append((rule, bd))

        if not applicable_results:
            return PriceBreakdown(
                purchased_quantity=total_qty,
                gift_quantity=0,
                total_delivered_quantity=total_qty,
                billable_quantity=total_qty,
                unit_price_vnd=unit_price,
                subtotal_vnd=subtotal,
                discount_vnd=0,
                gift_value_vnd=0,
                shipping_fee_vnd=base_ship,
                total_payable_vnd=subtotal + base_ship,
            )

        # Separate non-stackable vs stackable; pick best non-stackable + eligible stackables
        non_stackable = [(r, b) for r, b in applicable_results if not r.stackable]
        stackable = [(r, b) for r, b in applicable_results if r.stackable]

        chosen: list[tuple[PromotionRule, PriceBreakdown]] = []
        if non_stackable:
            best_ns = max(
                non_stackable,
                key=lambda rb: (rb[1].discount_vnd + rb[1].gift_value_vnd + (base_ship - rb[1].shipping_fee_vnd)),
            )
            chosen.append(best_ns)
            # Only stackable promos can combine on top of a chosen promo
            chosen.extend(stackable)
        else:
            chosen.extend(stackable)

        # Apply discounts sequentially (avoiding double-counting stacked percent discounts against raw subtotal)
        total_gift = sum(b.gift_quantity for _, b in chosen)
        total_gift_val = sum(b.gift_value_vnd for _, b in chosen)
        running_discount = 0
        for idx, (rule, bd) in enumerate(chosen):
            remaining = max(0, subtotal - running_discount)
            if remaining <= 0:
                break
            if idx > 0 and rule.promotion_type == "percent_discount":
                pct = max(0.0, min(100.0, float(rule.discount_value)))
                step_disc = min(remaining, int(round(remaining * (pct / 100.0))))
            else:
                step_disc = min(remaining, max(0, bd.discount_vnd))
            running_discount += step_disc

        total_discount = min(subtotal, running_discount)
        free_ship = any(b.free_shipping_applied for _, b in chosen)
        final_ship = 0 if free_ship else base_ship
        total_payable = max(0, subtotal - total_discount + final_ship)
        gift_products = list(dict.fromkeys(b.gift_product for _, b in chosen if b.gift_product))

        return PriceBreakdown(
            purchased_quantity=total_qty,
            gift_quantity=total_gift,
            total_delivered_quantity=total_qty + total_gift,
            billable_quantity=total_qty,
            unit_price_vnd=unit_price,
            subtotal_vnd=subtotal,
            discount_vnd=total_discount,
            gift_value_vnd=total_gift_val,
            shipping_fee_vnd=final_ship,
            total_payable_vnd=total_payable,
            applied_promotion_ids=tuple(r.promotion_id for r, _ in chosen),
            applied_promotion_names=tuple(r.promotion_name for r, _ in chosen),
            free_shipping_applied=free_ship,
            gift_product=", ".join(gift_products),
        )

    @staticmethod
    def compare_promotions(
        *,
        items: list[OrderLineItem],
        promotions: list[PromotionRule],
        shipping_fee_vnd: int = 0,
        as_of_date: str | None = None,
        customer_segment: str | None = None,
    ) -> list[PromotionOptionComparison]:
        """Compare all eligible promotions by total benefit value (discount + gift + ship saved)."""
        base_ship = max(0, int(shipping_fee_vnd))
        options: list[PromotionOptionComparison] = []
        for rule in promotions:
            ok, _reason, bd = PromotionCalculator.evaluate_rule(
                rule,
                items=items,
                shipping_fee_vnd=base_ship,
                as_of_date=as_of_date,
                customer_segment=customer_segment,
            )
            if not ok:
                continue
            ship_saved = base_ship - bd.shipping_fee_vnd
            benefit = bd.discount_vnd + bd.gift_value_vnd + ship_saved
            summary = (
                f"{rule.promotion_name}: mua {bd.purchased_quantity}, tặng {bd.gift_quantity}, "
                f"tổng nhận {bd.total_delivered_quantity}, giảm {bd.discount_vnd:,}đ, "
                f"thanh toán {bd.total_payable_vnd:,}đ"
            )
            options.append(
                PromotionOptionComparison(
                    promotion_id=rule.promotion_id,
                    promotion_name=rule.promotion_name,
                    breakdown=bd,
                    benefit_value_vnd=benefit,
                    summary=summary,
                )
            )
        options.sort(key=lambda o: o.benefit_value_vnd, reverse=True)
        return options

    @staticmethod
    def calculate_for_target_total(
        *,
        product_id: str,
        product_name: str,
        unit_price_vnd: int,
        target_total_quantity: int,
        promotions: list[PromotionRule] | None = None,
        shipping_fee_vnd: int = 0,
        as_of_date: str | None = None,
        customer_segment: str | None = None,
    ) -> PriceBreakdown:
        """Find minimum paid quantity whose delivered quantity (paid + gift) reaches target_total_quantity."""
        target = max(1, int(target_total_quantity))
        for paid_qty in range(1, target + 1):
            bd = PriceCalculator.calculate(
                items=[OrderLineItem(product_id, product_name, unit_price_vnd, paid_qty)],
                promotions=promotions,
                shipping_fee_vnd=shipping_fee_vnd,
                as_of_date=as_of_date,
                customer_segment=customer_segment,
            )
            if bd.total_delivered_quantity >= target:
                return bd
        return PriceCalculator.calculate(
            items=[OrderLineItem(product_id, product_name, unit_price_vnd, target)],
            promotions=promotions,
            shipping_fee_vnd=shipping_fee_vnd,
            as_of_date=as_of_date,
            customer_segment=customer_segment,
        )


def is_target_total_quantity_query(query: str) -> bool:
    """Return True when customer specifies desired total received quantity and asks how many to purchase."""
    from app.services.rag_service import strip_vietnamese_accents

    ascii_lower = strip_vietnamese_accents(query or "").lower()
    has_target_total = bool(
        re.search(
            r"\b(?:chi\s+can[^\n?.]{0,20}?\d+|can\s+(?:du\s+)?\d+|"
            r"muon\s+(?:nhan|co|duoc|lay)\s+(?:du\s+)?\d+|"
            r"de\s+(?:nhan|duoc|co)\s+(?:du\s+)?\d+|nhan\s+du\s+\d+)\b",
            ascii_lower,
        )
    )
    asks_buy_qty = bool(
        re.search(
            r"\b(?:(?:can|phai|thi)\s+(?:mua|dat|tra|thanh\s+toan)\s+(?:bao\s+nhieu|may)|"
            r"(?:mua|dat)\s+(?:bao\s+nhieu|may))\b",
            ascii_lower,
        )
    )
    return has_target_total and asks_buy_qty


_VI_NUMBER_WORDS: dict[str, int] = {
    "nua chuc": 5,
    "mot": 1,
    "hai": 2,
    "doi": 2,
    "cap": 2,
    "ba": 3,
    "bon": 4,
    "tu": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
    "tam": 8,
    "chin": 9,
    "muoi": 10,
    "chuc": 10,
}

_QTY_UNIT_PAT = r"(?:tho|hu|chen|loc|log|hop(?:\s+qua)?|khay|goi|tui|chai|thung|sp|san pham|phan|combo|box|boxes|jar|jars|pack|packs|case|cases|bottle|bottles)"
_UNIT_WORDS_PATTERN = _QTY_UNIT_PAT


def has_negative_quantity_query(query: str) -> bool:
    """Return True when the customer supplies a negative quantity tied to a unit or buy verb (e.g. 'mua -3 hũ')."""
    from app.services.rag_service import strip_vietnamese_accents

    ascii_lower = strip_vietnamese_accents(query or "").lower()
    return bool(
        re.search(rf"(?:^|[\s(])-\s*\d+(?:[.,]\d+)?\s*{_QTY_UNIT_PAT}\b", ascii_lower)
        or re.search(r"\b(?:mua|dat|lay|order|buy)\s+-\s*\d+", ascii_lower)
    )


# Pack-size descriptors embedded inside product names/specs (e.g. "lốc 6 hũ", "hộp quà 6 hũ", "hộp 4 chén",
# "hộp 12 gói", "khay 6 hũ", "thùng 60 hũ", "hộp 15 cây") that MUST NOT be misread as order quantity.
_PACK_SIZE_DESCRIPTOR_RE = re.compile(
    r"\b(loc|log|khay|hop(?:\s+qua)?|thung|combo|set)\s+\d{1,3}\s*(?:hu|chen|goi|cay|tui|lo|tho|loc|hop)\b"
)
_PACK_SIZE_WEIGHT_INNER_RE = re.compile(
    r"\b(hop|tui|goi)\s+\d{1,4}\s*(?:g|gr|gram|ml)\s+\d{1,3}\s*(?:goi|tui|cay|hu|chen)\b"
)
_PACK_SIZE_BARE_TRAY_RE = re.compile(
    r"\b(khay)\s+(?:4|6)\b(?=\s*(?:$|[,.\?!]|cua|dtnest|khanest|sua|yen|gia|bao|nhieu|dt-|kn-))"
)


def extract_requested_quantity(query: str) -> int | None:
    """Extract requested item quantity (e.g. '7 thố', 'mua 2 lốc 6 hũ' -> 2, 'lốc 6 hũ giá sao' -> None)."""
    from app.services.rag_service import strip_vietnamese_accents

    ascii_lower = strip_vietnamese_accents(query or "").lower()
    unit_pat = _QTY_UNIT_PAT

    # Do not treat reversed promo verification phrasing (e.g. "tang 7 mua 1 dung ko") as a purchase quantity.
    if re.search(r"\btang\s+\d{1,3}\s+mua\s+\d{1,3}\b", ascii_lower):
        return None
    # Reject negative quantities tied to a unit or buy verb (e.g. "mua -3 hũ").
    if has_negative_quantity_query(query):
        return None
    # Strip embedded pack-size counts (e.g. "lốc 6 hũ" -> "lốc", "hộp 4 chén" -> "hộp", "thùng 60 hũ" -> "thùng")
    masked = _PACK_SIZE_WEIGHT_INNER_RE.sub(r"\1", ascii_lower)
    masked = _PACK_SIZE_DESCRIPTOR_RE.sub(r"\1", masked)
    masked = _PACK_SIZE_BARE_TRAY_RE.sub(r"\1", masked)

    # Reject fractional slash/half quantities (e.g. "mua 1/2 hộp", "mua nửa thùng").
    # Note: "nửa chục hũ" is intentionally NOT blocked because "chuc" is not in unit_pat.
    if (
        re.search(rf"\b\d+\s*/\s*\d+\s*{unit_pat}\b", masked)
        or re.search(r"\b(?:mua|dat|lay|order|buy)\s+\d+\s*/\s*\d+\b", masked)
        or re.search(rf"\bnua\s+{unit_pat}\b", masked)
    ):
        return None
    # Reject fractional/decimal quantities tied to a unit or buy verb (e.g. "mua 1.5 hộp").
    if re.search(rf"\b\d+[.,]\d+\s*{unit_pat}\b", masked) or re.search(
        r"\b(?:mua|dat|lay|order|buy)\s+\d+[.,]\d+\b", masked
    ):
        return None
    # Prefer explicit final additive total (e.g. "6 hũ cộng thêm 1 hũ nữa là 7 hũ thì được tặng mấy")
    # while ignoring gift-inclusive totals such as "mua 7 tặng 1 là 8 hũ".
    if any(k in masked for k in ("cong them", "them ", "tong cong", "tong la", "tong ", "+")):
        m_total = re.search(
            rf"\b(?:la|tong(?:\s+cong)?|thanh)\s+(?<![\d.,\-+/])(\d{{1,4}})(?![.,/]\d)\s*{unit_pat}\b",
            masked,
        )
        if m_total and not re.search(r"\btang\s+\d", masked[: m_total.start()]):
            total_qty = int(m_total.group(1))
            return total_qty if total_qty > 0 else None

    m_unit = re.search(rf"(?<![\d.,\-+/])(\d{{1,4}})(?![.,/]\d)\s*{unit_pat}\b", masked)
    if m_unit:
        qty = int(m_unit.group(1))
        return qty if qty > 0 else None

    m_buy = re.search(
        r"\b(?:mua|dat|lay|order|buy)\s+(?<![\d.,\-+/])(\d{1,4})(?![.,/]\d)\b(?!\s*(?:ml|g|gr|gram|kg|k|d|vnd|nghin|ngan|tr|trieu)\b)",
        masked,
    )
    if m_buy:
        qty = int(m_buy.group(1))
        return qty if qty > 0 else None
    # Vietnamese number words directly preceding a product unit (e.g. "mua hai lốc", "lấy nửa chục hũ", "một thùng")
    # Exclude non-quantity idioms like "một số", "một ít", "ba bầu" (unit list already prevents those).
    word_alt = "|".join(sorted(_VI_NUMBER_WORDS.keys(), key=len, reverse=True))
    m_vi = re.search(
        rf"(?<!\bthu\s)\b({word_alt})\s+{unit_pat}\b",
        masked,
    )
    if m_vi:
        word = m_vi.group(1)
        # Guard against "tứ vị" or "tư vấn" (only unit words follow, so safe, plus reject "tu" unless after buy verb)
        if word == "tu" and not re.search(r"\b(?:mua|dat|lay|can)\s+tu\b", masked):
            return None
        return _VI_NUMBER_WORDS.get(word)

    return None
