"""Structured product catalog, pricing, promotion, conflict detection, and FAQ classification."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any

from app.db import Database, utc_now_iso
from app.services.rag_service import strip_vietnamese_accents

if TYPE_CHECKING:
    from app.services.cache.semantic_cache import SemanticAnswerCache
    from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

BRAND_DISPLAY_NAME = "DT Food"
BRAND_SAMPLE_GREETING = "DT Food xin chào! Anh/chị cần tư vấn về sản phẩm nào ạ?"

_VN_TZ = timezone(timedelta(hours=7))


def _today_vn_iso() -> str:
    """Return consistent YYYY-MM-DD calendar date in Asia/Ho_Chi_Minh (UTC+7)."""
    return datetime.now(_VN_TZ).strftime("%Y-%m-%d")


def _parse_vnd(raw: str) -> int | None:
    text = (raw or "").strip().lower()
    if not text:
        return None
    m_k = re.search(r"(\d+(?:[.,]\d+)?)\s*k\b", text)
    if m_k:
        num_s = m_k.group(1)
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num_s):
            val = int(re.sub(r"[.,]", "", num_s)) * 1000
        else:
            val = int(round(float(num_s.replace(",", ".")) * 1000))
        return val if val > 0 else None
    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return None
    try:
        val = int(digits)
        return val if val > 0 else None
    except ValueError:
        return None


def _detect_package_form(name: str, spec: str) -> str:
    """Detect retail package form prioritizing outer pack formats (lốc/hộp/khay) over inner units (hũ/chén/gói)."""
    name_ascii = strip_vietnamese_accents(name or "").lower()
    spec_ascii = strip_vietnamese_accents(spec or "").lower()
    # Strip case-count denominator like "/thung" so "90 hu/thung" does not misclassify as "thung"
    spec_retail = re.sub(r"/\s*thung\b", "", spec_ascii)
    combined = f"{name_ascii} {spec_retail}"

    if re.search(r"\b(loc|log)\b", combined):
        return "lốc"
    if "hop qua" in combined or re.search(r"\bhop\b", combined):
        return "hộp"
    if re.search(r"\bkhay\b", combined):
        return "khay"
    is_raw_nest = any(k in combined for k in ("yen tho", "yen to tho", "to yen tho", "nguyen lieu tho"))
    if not is_raw_nest and ("tho 800" in combined or re.search(r"\btho\b", combined)):
        return "thố"
    if re.search(r"\bchen\b", combined):
        return "chén"
    if re.search(r"\bhu\b", combined):
        return "hũ"
    if re.search(r"\b(tui|goi)\b", combined):
        return "túi/gói"
    if re.search(r"\bthung\b", name_ascii):
        return "thùng"
    return ""


def _detect_product_line(name: str) -> str:
    lower = name.lower()
    if "khanest" in lower:
        return "KhaNest"
    if "dtnest" in lower:
        return "DTNest"
    if "chè yến" in lower or "che yen" in strip_vietnamese_accents(lower):
        return "Chè Yến"
    if "baby joy" in lower:
        return "Baby Joy"
    if "okinawa" in lower or "rong nho" in lower or "thạch" in lower or "thach" in strip_vietnamese_accents(lower):
        return "Okinawa / Thạch"
    return "Khác"


def _detect_product_kind(name: str, description: str = "") -> str:
    combined = strip_vietnamese_accents(f"{name} {description}").lower()
    # Finished retail Okinawa dehydrated sea grapes ("rong nho tach nuoc") are finished products, NOT raw_material.
    if any(k in combined for k in ("yen tho", "yen to tho", "yen to kho", "to yen tho", "to yen kho", "nguyen lieu tho")):
        return "raw_material"
    return "finished_product"


def _extract_structured_attributes(
    *,
    name: str,
    spec: str = "",
    description: str = "",
    sku: str | None = None,
    existing_attrs: dict[str, str] | None = None,
) -> dict[str, str]:
    """Derive normalized attributes (volume_ml, weight_g, sugar_free, min_age_months, gift_worthy, target_audience, pack_count)."""
    attrs = {k: str(v).strip() for k, v in (existing_attrs or {}).items() if k and v and str(v).strip()}
    name_spec_ascii = strip_vietnamese_accents(f"{name} {spec}").lower()
    full_ascii = strip_vietnamese_accents(f"{name} {spec} {description}").lower()
    sku_u = (sku or "").strip().upper()

    if "package_form" not in attrs:
        pkg = _detect_package_form(name, spec)
        if pkg:
            attrs["package_form"] = pkg

    # Volume (ml): extract from name/spec first, fallback to description if no explicit weight_g in name/spec
    if "volume_ml" not in attrs:
        vol_m = re.search(r"\b(\d+)\s*ml\b", name_spec_ascii)
        if vol_m:
            attrs["volume_ml"] = f"{vol_m.group(1)}ml"

    # Weight (g/kg): extract strictly from name/spec so ingredient weights like "6g sợi yến" in a 70ml jar
    # never collide with volume_ml and trigger false unit-mixup guardrail checks.
    if "weight_g" not in attrs:
        wt_m = re.search(r"\b(\d+)\s*(g|gr|gram|kg)\b", name_spec_ascii)
        if wt_m:
            num = int(wt_m.group(1))
            unit = wt_m.group(2)
            wt_val = num * 1000 if unit == "kg" else num
            # Exclude tiny ingredient gram figures if volume_ml is already present (e.g. "70ml ... 6g")
            if "volume_ml" not in attrs or wt_val >= 100:
                attrs["weight_g"] = f"{wt_val}g"

    # Sugar-free flag
    if "sugar_free" not in attrs:
        is_sf = any(k in full_ascii for k in ("khong duong", "isomalt")) or "YKD" in sku_u
        attrs["sugar_free"] = "true" if is_sf else "false"

    # Minimum recommended age in months
    if "min_age_months" not in attrs:
        if any(k in full_ascii for k in ("3-12 tuoi", "tu 3 tuoi", "canxi", "konjac", "thach")) or sku_u.startswith(("KN-YKC", "TM4V", "TTRN")):
            attrs["min_age_months"] = "36"
        elif any(k in full_ascii for k in ("tre em", "sua yen", "baby joy", "yen chung", "che yen", "yen tuoi")) or sku_u.startswith(("KN-", "DT-", "CY", "HCY", "BJ")):
            attrs["min_age_months"] = "12"

    # Gift-worthy flag
    if "gift_worthy" not in attrs:
        is_gift = (
            any(k in name_spec_ascii for k in ("hop qua", "hop 2", "hop 4", "hop premium", "hop che yen", "tho 800"))
            or sku_u.endswith("HQ")
            or sku_u in {"HCYTT", "CYH4", "CYH2", "DT-YT800"}
        )
        attrs["gift_worthy"] = "true" if is_gift else "false"

    # Pack count (number of retail units inside the SKU, e.g. 6 for Lốc 6 hũ / Hộp quà 6 hũ, 4 for Hộp 4 chén)
    if "pack_count" not in attrs:
        spec_no_case = re.sub(r"\d+\s*[^\s/]+/\s*thung\b", "", name_spec_ascii)
        m_pack = re.search(r"\b(?:loc|log|khay|hop(?:\s+qua)?)\s*(\d{1,2})\b", spec_no_case)
        if not m_pack:
            m_pack = re.search(r"\b(\d{1,2})\s*(?:hu|chen|goi|cay)\b", spec_no_case)
        attrs["pack_count"] = m_pack.group(1) if m_pack else "1"

    # Multi-value target_audience tags
    aud_tags: list[str] = []
    if attrs.get("target_audience"):
        for part in re.split(r"[,;/]", attrs["target_audience"]):
            clean_p = part.strip()
            if clean_p and clean_p not in aud_tags:
                aud_tags.append(clean_p)
    if attrs.get("sugar_free") == "true":
        for t in ("không đường / ăn kiêng", "tiểu đường"):
            if t not in aud_tags:
                aud_tags.append(t)
    if any(k in full_ascii for k in ("tre em", "sua yen", "baby joy", "kids")) or sku_u.startswith(("KN-YK", "DT-YK", "DT-STK", "BJ")):
        if "trẻ em" not in aud_tags:
            aud_tags.append("trẻ em")
    if attrs.get("gift_worthy") == "true":
        if "quà biếu" not in aud_tags:
            aud_tags.append("quà biếu")
    if any(k in full_ascii for k in ("duong phen", "khong duong", "nhan sam", "dong trung", "tu vi", "ngu vi", "yen tuoi")) and "trẻ em" not in aud_tags:
        for t in ("bồi bổ / mới ốm dậy", "người lớn tuổi"):
            if t not in aud_tags:
                aud_tags.append(t)
    if aud_tags:
        attrs["target_audience"] = ", ".join(aud_tags)

    return attrs


def _classify_faq_group(category: str, title: str, content: str) -> str:
    cat_ascii = strip_vietnamese_accents(f"{category} {title}").lower()
    if any(k in cat_ascii for k in ("khuyen mai", "uu dai", "giam gia")):
        return "promotions"
    if any(k in cat_ascii for k in ("gia", "bao gia", "chiet khau", "menu")):
        return "pricing"
    if any(k in cat_ascii for k in ("giao hang", "ship", "doi tra", "thanh toan", "kiem hang", "bao quan")):
        return "policies"
    if any(k in cat_ascii for k in ("cong ty", "chi nhanh", "dia chi", "uy tin", "nha phan phoi")):
        return "company_info"
    if any(k in cat_ascii for k in ("san pham", "sua yen", "yen to", "yen danh cho", "combo", "set", "qua")):
        return "products"
    return "faq"


def normalize_retail_spec_unit(
    sku: str | None,
    name: str | None,
    price_type: str | None,
    raw_spec_unit: str | None,
) -> str:
    """Normalize ambiguous retail_vat spec units (e.g. 'hũ' -> 'lốc 6 hũ') without altering case_vat."""
    raw = str(raw_spec_unit or "").strip()
    if "retail" not in str(price_type or "").lower():
        return raw
    sku_u = str(sku or "").strip().upper()
    name_l = str(name or "").strip().lower()
    m_jars = re.search(r"(\d+)\s*h[ũu]\b", name_l)
    jar_suffix = f" {m_jars.group(1)} hũ" if m_jars else ""

    if "lốc" in name_l or re.search(r"L\d+$", sku_u):
        return f"lốc{jar_suffix}".strip()
    if "hộp quà" in name_l or sku_u.endswith("HQ"):
        return f"hộp quà{jar_suffix}".strip()
    if "khay" in name_l or re.search(r"C\d*$", sku_u):
        return f"khay{jar_suffix}".strip()
    return raw


class KnowledgeCatalogService:
    """Manages structured product catalog, pricing, valid promotions, conflicts, and cache sync."""

    def __init__(
        self,
        db: Database,
        *,
        rag_service: RAGService | None = None,
        semantic_cache: SemanticAnswerCache | None = None,
    ) -> None:
        self.db = db
        self.rag_service = rag_service
        self.semantic_cache = semantic_cache

    def _invalidate_caches(self, team_id: str) -> None:
        self.db.bump_knowledge_version(team_id)
        if self.rag_service is not None:
            try:
                self.rag_service._invalidate_team_rag_cache(team_id)
            except Exception:
                pass
        if self.semantic_cache is not None and getattr(self.semantic_cache, "enabled", False):
            try:
                self.semantic_cache.invalidate_team(team_id)
            except Exception:
                logger.debug("Failed invalidating semantic cache for team=%s", team_id, exc_info=True)

    def upsert_product(
        self,
        *,
        team_id: str,
        name: str,
        sku: str | None = None,
        barcode: str = "",
        category: str = "",
        product_kind: str = "finished_product",
        product_line: str = "",
        spec_unit: str = "",
        description: str = "",
        source_ref: str = "manual",
        verification_status: str = "verified",
        attributes: dict[str, str] | None = None,
        aliases: list[str] | None = None,
        bump_version: bool = True,
    ) -> str:
        """Idempotently insert or update a team-scoped product and its attributes/aliases."""
        now = utc_now_iso()
        clean_sku = sku.strip() if sku and sku.strip() else None
        clean_name = name.strip()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = None
                if clean_sku is not None:
                    existing = conn.execute(
                        "SELECT id FROM product_catalog WHERE team_id = ? AND sku = ?",
                        (team_id, clean_sku),
                    ).fetchone()
                if existing is None:
                    existing = conn.execute(
                        "SELECT id FROM product_catalog WHERE team_id = ? AND name = ? AND spec_unit = ?",
                        (team_id, clean_name, spec_unit.strip()),
                    ).fetchone()

                if existing is not None:
                    product_id = str(existing["id"])
                    conn.execute(
                        """
                        UPDATE product_catalog
                        SET sku = COALESCE(?, sku),
                            barcode = CASE WHEN ? != '' THEN ? ELSE barcode END,
                            name = ?,
                            category = CASE WHEN ? != '' THEN ? ELSE category END,
                            product_kind = ?,
                            product_line = CASE WHEN ? != '' THEN ? ELSE product_line END,
                            spec_unit = CASE WHEN ? != '' THEN ? ELSE spec_unit END,
                            description = CASE WHEN ? != '' THEN ? ELSE description END,
                            source_ref = ?,
                            verification_status = ?,
                            updated_at = ?
                        WHERE id = ? AND team_id = ?
                        """,
                        (
                            clean_sku,
                            barcode.strip(),
                            barcode.strip(),
                            clean_name,
                            category.strip(),
                            category.strip(),
                            product_kind,
                            product_line.strip(),
                            product_line.strip(),
                            spec_unit.strip(),
                            spec_unit.strip(),
                            description.strip(),
                            description.strip(),
                            source_ref,
                            verification_status,
                            now,
                            product_id,
                            team_id,
                        ),
                    )
                else:
                    product_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT INTO product_catalog (
                            id, team_id, sku, barcode, name, category, product_kind,
                            product_line, spec_unit, description, source_ref,
                            verification_status, is_active, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            product_id,
                            team_id,
                            clean_sku,
                            barcode.strip(),
                            clean_name,
                            category.strip(),
                            product_kind,
                            product_line.strip(),
                            spec_unit.strip(),
                            description.strip(),
                            source_ref,
                            verification_status,
                            now,
                            now,
                        ),
                    )

                enriched_attrs = _extract_structured_attributes(
                    name=clean_name,
                    spec=spec_unit.strip(),
                    description=description.strip(),
                    sku=clean_sku,
                    existing_attrs=attributes,
                )
                for ak, av in enriched_attrs.items():
                    if ak and av and str(av).strip():
                        clean_ak = ak.strip()
                        clean_av = str(av).strip()
                        conn.execute(
                            """
                            DELETE FROM product_attributes
                            WHERE team_id = ? AND product_id = ? AND attr_key = ?
                            """,
                            (team_id, product_id, clean_ak),
                        )
                        conn.execute(
                            """
                            INSERT INTO product_attributes (
                                team_id, product_id, attr_key, attr_value, source_ref, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (team_id, product_id, clean_ak, clean_av, source_ref, now),
                        )

                alias_pool = list(aliases or [])
                alias_pool.append(clean_name)
                if clean_sku:
                    alias_pool.append(clean_sku)
                for al in alias_pool:
                    clean_al = (al or "").strip()
                    if not clean_al:
                        continue
                    ascii_al = strip_vietnamese_accents(clean_al).lower()
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO product_aliases (
                            team_id, product_id, alias_text, alias_ascii, source_ref
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (team_id, product_id, clean_al, ascii_al, source_ref),
                    )

                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

        if bump_version:
            self._invalidate_caches(team_id)
        return product_id

    def delete_product(self, team_id: str, product_id: str) -> bool:
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM product_catalog WHERE id = ? AND team_id = ?",
                    (product_id, team_id),
                )
                conn.commit()
                deleted = cur.rowcount > 0
            finally:
                self.db._close_conn(conn)
        if deleted:
            self._invalidate_caches(team_id)
        return deleted

    def upsert_price_rule(
        self,
        *,
        team_id: str,
        product_id: str,
        price_type: str,
        spec_unit: str,
        amount_vnd: int,
        vat_included: bool = True,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source_ref: str = "manual",
        verification_status: str = "verified",
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO price_rules (
                        team_id, product_id, price_type, spec_unit, amount_vnd,
                        currency, vat_included, valid_from, valid_to, source_ref,
                        verification_status, is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'VND', ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(team_id, product_id, price_type, spec_unit) DO UPDATE SET
                        amount_vnd = excluded.amount_vnd,
                        vat_included = excluded.vat_included,
                        valid_from = excluded.valid_from,
                        valid_to = excluded.valid_to,
                        source_ref = excluded.source_ref,
                        verification_status = excluded.verification_status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        product_id,
                        price_type,
                        spec_unit.strip(),
                        int(amount_vnd),
                        1 if vat_included else 0,
                        valid_from,
                        valid_to,
                        source_ref,
                        verification_status,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def upsert_promotion(
        self,
        *,
        team_id: str,
        title: str,
        description: str = "",
        product_id: str | None = None,
        conditions: str = "",
        valid_from: str | None = None,
        valid_to: str | None = None,
        source_ref: str = "manual",
        verification_status: str = "verified",
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO promotions (
                        team_id, title, description, product_id, conditions,
                        valid_from, valid_to, source_ref, verification_status,
                        is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(team_id, title, source_ref) DO UPDATE SET
                        description = excluded.description,
                        product_id = COALESCE(excluded.product_id, promotions.product_id),
                        conditions = excluded.conditions,
                        valid_from = excluded.valid_from,
                        valid_to = excluded.valid_to,
                        verification_status = excluded.verification_status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        title.strip(),
                        description.strip(),
                        product_id,
                        conditions.strip(),
                        valid_from,
                        valid_to,
                        source_ref,
                        verification_status,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def record_conflict(
        self,
        *,
        team_id: str,
        entity_type: str,
        entity_ref: str,
        conflict_reason: str,
        source_a: str,
        value_a: str,
        source_b: str,
        value_b: str,
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO knowledge_conflicts (
                        team_id, entity_type, entity_ref, conflict_reason,
                        source_a, value_a, source_b, value_b, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_verification', ?, ?)
                    ON CONFLICT(team_id, entity_type, entity_ref, conflict_reason) DO UPDATE SET
                        value_a = excluded.value_a,
                        value_b = excluded.value_b,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        entity_type,
                        entity_ref,
                        conflict_reason,
                        source_a,
                        value_a,
                        source_b,
                        value_b,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def search_products(
        self,
        team_id: str,
        *,
        query: str = "",
        product_kind: str | None = None,
        package_form: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clauses = ["p.team_id = ?", "p.is_active = 1"]
        params: list[Any] = [team_id]
        if product_kind:
            clauses.append("p.product_kind = ?")
            params.append(product_kind)

        where_sql = " AND ".join(clauses)
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT p.* FROM product_catalog p WHERE {where_sql} ORDER BY p.name ASC",
                    params,
                ).fetchall()
                if not rows:
                    return []

                # Bulk-load attributes and aliases in 2 queries (eliminating 2*N N+1 queries)
                attrs_by_pid: dict[str, dict[str, str]] = {}
                for ar in conn.execute(
                    "SELECT product_id, attr_key, attr_value FROM product_attributes WHERE team_id = ?",
                    (team_id,),
                ).fetchall():
                    attrs_by_pid.setdefault(str(ar["product_id"]), {})[str(ar["attr_key"])] = str(ar["attr_value"])

                aliases_by_pid: dict[str, list[str]] = {}
                for al in conn.execute(
                    "SELECT product_id, alias_ascii FROM product_aliases WHERE team_id = ?",
                    (team_id,),
                ).fetchall():
                    aliases_by_pid.setdefault(str(al["product_id"]), []).append(str(al["alias_ascii"]))

                results: list[dict[str, Any]] = []
                q_ascii = strip_vietnamese_accents(query).lower().strip()
                q_tokens = [t for t in re.findall(r"[^\W_]+", q_ascii) if len(t) >= 2]

                for r in rows:
                    prod = dict(r)
                    pid = str(prod["id"])
                    attrs = attrs_by_pid.get(pid, {})
                    if package_form and attrs.get("package_form", "") != package_form:
                        continue

                    aliases = aliases_by_pid.get(pid, [])

                    if q_tokens:
                        haystack = strip_vietnamese_accents(
                            " ".join([prod["name"], prod["sku"] or "", prod["description"], *aliases, *attrs.values()])
                        ).lower()
                        if not all(tok in haystack for tok in q_tokens):
                            continue

                    prod["attributes"] = attrs
                    results.append(prod)
                    if len(results) >= limit:
                        break
                return results
            finally:
                self.db._close_conn(conn)

    def get_product_detail(self, team_id: str, product_id: str, *, as_of_date: str | None = None) -> dict[str, Any] | None:
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM product_catalog WHERE team_id = ? AND id = ?",
                    (team_id, product_id),
                ).fetchone()
                if row is None:
                    return None
                prod = dict(row)
                prod["attributes"] = {
                    str(r["attr_key"]): str(r["attr_value"])
                    for r in conn.execute(
                        "SELECT attr_key, attr_value FROM product_attributes WHERE team_id = ? AND product_id = ?",
                        (team_id, product_id),
                    ).fetchall()
                }
                prod["aliases"] = [
                    str(r["alias_text"])
                    for r in conn.execute(
                        "SELECT alias_text FROM product_aliases WHERE team_id = ? AND product_id = ?",
                        (team_id, product_id),
                    ).fetchall()
                ]
                ref_day = (as_of_date or _today_vn_iso())[:10]
                raw_prices = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT * FROM price_rules
                        WHERE team_id = ? AND product_id = ? AND is_active = 1
                          AND verification_status = 'verified'
                          AND (valid_from IS NULL OR valid_from = '' OR valid_from <= ?)
                          AND (valid_to IS NULL OR valid_to = '' OR valid_to >= ?)
                        """,
                        (team_id, product_id, ref_day, ref_day),
                    ).fetchall()
                ]
                if not raw_prices:
                    raw_prices = [
                        dict(r)
                        for r in conn.execute(
                            """
                            SELECT * FROM price_rules
                            WHERE team_id = ? AND product_id = ? AND is_active = 1
                              AND verification_status = 'verified'
                              AND price_type IN ('retail_vat', 'retail_ex_vat', 'case_vat')
                            """,
                            (team_id, product_id),
                        ).fetchall()
                    ]
                for pr_row in raw_prices:
                    pr_row["spec_unit"] = normalize_retail_spec_unit(
                        prod.get("sku"),
                        prod.get("name"),
                        pr_row.get("price_type"),
                        pr_row.get("spec_unit"),
                    )
                prod["prices"] = raw_prices
            finally:
                self.db._close_conn(conn)

        prod["active_promotions"] = self.get_active_promotions(
            team_id, product_id=product_id, as_of_date=as_of_date
        )
        return prod

    def get_active_promotions(
        self,
        team_id: str,
        *,
        product_id: str | None = None,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return strictly valid promotions for ``as_of_date`` (YYYY-MM-DD); exclude expired ones."""
        check_day = (as_of_date or _today_vn_iso())[:10]
        clauses = ["team_id = ?", "is_active = 1", "verification_status = 'verified'"]
        params: list[Any] = [team_id]
        if product_id is not None:
            clauses.append("(product_id = ? OR product_id IS NULL)")
            params.append(product_id)

        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM promotions WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                    params,
                ).fetchall()
            finally:
                self.db._close_conn(conn)

        valid: list[dict[str, Any]] = []
        for r in rows:
            vf = r["valid_from"]
            vt = r["valid_to"]
            if not vf and not vt:
                continue
            if vf and check_day < str(vf):
                continue
            if vt and check_day > str(vt):
                continue
            valid.append(dict(r))
        return valid

    def list_conflicts(self, team_id: str, *, status: str | None = None) -> list[dict[str, Any]]:
        clauses = ["team_id = ?"]
        params: list[Any] = [team_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM knowledge_conflicts WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                    params,
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    @staticmethod
    def _extract_sku_from_paren(paren_text: str) -> tuple[str | None, str]:
        """Extract an explicit SKU token from a DOCX variant parenthetical, returning (sku, remaining_spec)."""
        parts = [p.strip() for p in paren_text.split(",") if p.strip()]
        found_sku: str | None = None
        remaining: list[str] = []
        sku_re = re.compile(
            r"^(?:(?:KN|DT|BDT)-[A-Z0-9]+|HCYTT|CYH[24]|CYRN|CYNV|TM4V|TTRN\d*|BJ[A-Z0-9]+)$"
        )
        for p in parts:
            cand = re.sub(r"\s+", "", p).upper()
            if found_sku is None and sku_re.fullmatch(cand):
                found_sku = cand
            else:
                remaining.append(p)
        return found_sku, ", ".join(remaining)

    @staticmethod
    def _parse_docx_price_pair(price_str: str) -> tuple[int | None, int | None]:
        """Parse 'ex_vat / inc_vat' or single retail price from DOCX price bullet."""
        if "/" in price_str:
            left, right = price_str.split("/", 1)
            ex_vat = _parse_vnd(left)
            inc_vat = _parse_vnd(right)
            if ex_vat and inc_vat:
                return ex_vat, inc_vat
            return None, inc_vat or ex_vat
        return None, _parse_vnd(price_str)

    def _parse_docx_product_row(
        self,
        *,
        team_id: str,
        line_s: str,
        source: str,
        sku_to_id: dict[str, str],
        doc_barcodes_by_sku: dict[str, tuple[str, str]],
        seen_product_ids: set[str],
        stats: dict[str, Any],
    ) -> bool:
        """Parse real DOCX table rows: 'Tên sản phẩm & Mã SKU: ... | Quy cách & Giá niêm yết: ... | Thành phần chính chi tiết: ...'."""
        if not line_s.startswith("Tên sản phẩm & Mã SKU:"):
            return False

        col_map: dict[str, str] = {}
        for seg in line_s.split("|"):
            if ":" in seg:
                k, v = seg.split(":", 1)
                col_map[k.strip()] = v.strip()

        col_name_sku = col_map.get("Tên sản phẩm & Mã SKU", "")
        col_spec_price = col_map.get("Quy cách & Giá niêm yết", "")
        col_ingredients = col_map.get("Thành phần chính chi tiết", "")
        if not col_name_sku:
            return False

        # Clean any glued/corrupted dashes and extract base name, base SKU(s), and barcode
        col_norm = re.sub(r"(?<!\s)(SKU:|Barcode:)", r" \1", col_name_sku)
        col_norm = re.sub(r"(?<=[A-Za-z0-9])\ufffd(?=[A-Za-z0-9])", "-", col_norm)
        bc_m = re.search(r"Barcode:\s*(\d{8,14})", col_norm, flags=re.IGNORECASE)
        base_barcode = bc_m.group(1).strip() if bc_m else ""
        sku_m = re.search(r"SKU:\s*([^|]+?)(?:\s+Barcode:|$)", col_norm, flags=re.IGNORECASE)
        raw_sku_block = sku_m.group(1).strip() if sku_m else ""
        # Strip trailing "(Bổ sung)" annotations from SKU block
        raw_sku_block = re.sub(r"\([^)]*\)", "", raw_sku_block).strip()
        base_skus = [
            re.sub(r"\s+", "", s).upper()
            for s in re.split(r"[,/]", raw_sku_block)
            if s.strip() and s.strip() not in {"—", "-"}
        ]
        base_name = re.split(r"\bSKU:", col_norm, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if not base_name:
            return False

        line_name = _detect_product_line(base_name)
        kind = _detect_product_kind(base_name, col_ingredients)

        # Split bullets in Quy cách & Giá niêm yết (• ...)
        raw_bullets = [b.strip() for b in re.split(r"\s*•\s*", col_spec_price) if b.strip()]
        if not raw_bullets:
            return False

        baby_joy_flavors = {
            "BJVD": "vị Dâu",
            "BJVDL": "vị Dưa lưới",
            "BJVX": "vị Xoài",
            "BJVV": "vị Vải",
            "BJVVQ": "vị Việt quất",
        }

        processed_any = False
        for b_idx, bullet in enumerate(raw_bullets):
            if ":" not in bullet:
                continue
            left_part, price_part = bullet.split(":", 1)
            left_part = left_part.strip()
            price_part = price_part.strip()

            paren_m = re.search(r"\(([^)]+)\)", left_part)
            variant_label = re.sub(r"\s*\([^)]+\)\s*", " ", left_part).strip()
            bullet_sku: str | None = None
            case_spec = ""
            if paren_m:
                bullet_sku, case_spec = self._extract_sku_from_paren(paren_m.group(1))

            ex_vat, inc_vat = self._parse_docx_price_pair(price_part)

            # Expand multi-SKU single-bullet rows (e.g. Baby Joy 5 flavors) into each canonical SKU
            if bullet_sku is None and len(base_skus) > 1 and len(raw_bullets) == 1:
                targets = [
                    (
                        s,
                        f"{base_name} - {baby_joy_flavors[s]}" if s in baby_joy_flavors else f"{base_name} ({s})",
                        "",
                    )
                    for s in base_skus
                ]
            else:
                resolved_sku = bullet_sku or (base_skus[0] if (b_idx == 0 and len(base_skus) == 1) else None)
                resolved_bc = base_barcode if (resolved_sku and len(base_skus) == 1 and resolved_sku == base_skus[0]) else ""
                # Build descriptive variant name
                v_label_ascii = strip_vietnamese_accents(variant_label).lower()
                base_ascii = strip_vietnamese_accents(base_name).lower()
                if variant_label and v_label_ascii not in {"hu le", "chen le", "tho 800g"} and v_label_ascii not in base_ascii:
                    if len(base_skus) > 1:
                        # Multi-SKU group header like "Hộp Chè Yến Cao Cấp (Premium / CYH4 / CYH2)"
                        clean_prefix = re.sub(r"\s*\([^)]*\)\s*", "", base_name).strip()
                        prod_name = f"{clean_prefix} - {variant_label}"
                    else:
                        prod_name = f"{base_name} - {variant_label}"
                else:
                    prod_name = base_name
                targets = [(resolved_sku, prod_name, resolved_bc)]

            for t_sku, t_name, t_bc in targets:
                spec_display = case_spec or variant_label
                pkg_form = _detect_package_form(f"{t_name} {variant_label}", spec_display)
                attrs: dict[str, str] = {}
                if col_ingredients:
                    attrs["ingredients"] = col_ingredients
                if spec_display:
                    attrs["spec"] = spec_display
                if pkg_form:
                    attrs["package_form"] = pkg_form
                if t_bc:
                    attrs["barcode"] = t_bc
                    if t_sku:
                        doc_barcodes_by_sku[t_sku] = (t_bc, f"{source}#DOCX")

                aliases = [t_name]
                if base_name != t_name:
                    aliases.append(f"{base_name} {variant_label}".strip())
                if pkg_form:
                    aliases.append(pkg_form)

                pid = self.upsert_product(
                    team_id=team_id,
                    name=t_name,
                    sku=t_sku,
                    barcode=t_bc,
                    category=line_name,
                    product_kind=kind,
                    product_line=line_name,
                    spec_unit=spec_display or pkg_form,
                    description=col_ingredients[:600],
                    source_ref=source,
                    attributes=attrs,
                    aliases=aliases,
                    bump_version=False,
                )
                seen_product_ids.add(pid)
                if t_sku:
                    sku_to_id[t_sku] = pid
                stats["products_processed"] += 1
                processed_any = True

                retail_spec = normalize_retail_spec_unit(
                    t_sku, t_name, "retail_vat", variant_label or pkg_form or "đơn vị"
                )
                if inc_vat:
                    self.upsert_price_rule(
                        team_id=team_id,
                        product_id=pid,
                        price_type="retail_vat",
                        spec_unit=retail_spec,
                        amount_vnd=inc_vat,
                        vat_included=True,
                        valid_from=None,
                        valid_to=None,
                        source_ref=source,
                    )
                    stats["prices_processed"] += 1
                if ex_vat:
                    self.upsert_price_rule(
                        team_id=team_id,
                        product_id=pid,
                        price_type="retail_ex_vat",
                        spec_unit=retail_spec,
                        amount_vnd=ex_vat,
                        vat_included=False,
                        valid_from=None,
                        valid_to=None,
                        source_ref=source,
                    )
                    stats["prices_processed"] += 1

        return processed_any

    def _parse_semi_structured_api_doc(
        self,
        *,
        team_id: str,
        item: dict[str, Any],
        source: str,
        seen_product_ids: set[str],
        stats: dict[str, Any],
    ) -> bool:
        """Parse semi-structured Markdown/bullet/key-value product items added via Knowledge API."""
        title = str(item.get("title", "")).strip()
        content = str(item.get("content", "")).strip()
        if not content:
            return False

        # Avoid mis-parsing pure policy/FAQ docs that happen to mention a threshold like "500.000đ"
        content_ascii = strip_vietnamese_accents(content).lower()
        has_explicit_prod_markers = bool(
            re.search(r"(?:^|\n)\s*[-*•]?\s*(?:tên sản phẩm|sản phẩm|sku|mã hàng|mã sp)\s*:", content, flags=re.IGNORECASE)
        )
        sku_inline_m = re.search(
            r"\b(?:sku|mã(?:\s+hàng|\s+sp|\s+sản\s+phẩm)?)\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,24})\b",
            content,
            flags=re.IGNORECASE,
        )
        price_inline_m = re.search(
            r"\bgiá(?:\s+bán(?:\s+lẻ)?|\s+niêm\s+yết)?\s*[:\-]?\s*([\d.,]+\s*(?:đ|vnđ|vnd|đồng|k)?)\b",
            content,
            flags=re.IGNORECASE,
        )
        if not has_explicit_prod_markers and not (sku_inline_m and price_inline_m):
            return False

        # Split into product blocks if multiple entries separated by blank lines or markdown headings
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", content) if b.strip()]
        if not blocks:
            blocks = [content]

        processed_any = False
        for blk in blocks:
            kv: dict[str, str] = {}
            for raw_line in blk.splitlines():
                clean_line = re.sub(r"^\s*(?:[-*•]+|#+\s*)", "", raw_line).strip()
                if ":" in clean_line:
                    k, v = clean_line.split(":", 1)
                    k_norm = strip_vietnamese_accents(k).lower().strip()
                    kv[k_norm] = v.strip()

            prod_name = kv.get("ten san pham") or kv.get("san pham") or ""
            sku = kv.get("sku") or kv.get("ma hang") or kv.get("ma sp") or kv.get("ma san pham") or None
            price_raw = (
                kv.get("gia ban le (da bao gom vat)")
                or kv.get("gia ban le")
                or kv.get("gia niem yet")
                or kv.get("gia ban")
                or kv.get("gia")
                or ""
            )
            spec = kv.get("quy cach dong goi") or kv.get("quy cach") or ""
            desc = kv.get("mo ta") or kv.get("thanh phan") or kv.get("thanh phan chinh") or blk[:500]
            prod_line = kv.get("dong san pham") or ""
            barcode = kv.get("barcode") or kv.get("ma vach") or ""

            if not sku:
                m_s = re.search(
                    r"\b(?:sku|mã(?:\s+hàng|\s+sp|\s+sản\s+phẩm)?)\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9_\-]{2,24})\b",
                    blk,
                    flags=re.IGNORECASE,
                )
                if m_s:
                    sku = m_s.group(1).strip()

            if not price_raw:
                m_p = re.search(
                    r"\bgiá(?:\s+bán(?:\s+lẻ)?|\s+niêm\s+yết)?\s*[:\-]?\s*([\d.,]+\s*(?:đ|vnđ|vnd|đồng|k)?)\b",
                    blk,
                    flags=re.IGNORECASE,
                )
                if m_p:
                    price_raw = m_p.group(1).strip()

            price_vnd = _parse_vnd(price_raw)
            if not prod_name:
                if sku and price_vnd and title:
                    prod_name = title
                else:
                    continue

            if sku in {"—", "-", ""}:
                sku = None
            if not sku and not price_vnd:
                continue
            # Guard against false positives on policy docs mentioning "500.000đ" without product context
            if not sku and any(k in content_ascii for k in ("freeship", "doi tra", "chinh sach", "bao hanh", "tai khoan")):
                continue

            pkg_form = _detect_package_form(prod_name, spec)
            detected_line = prod_line or _detect_product_line(prod_name)
            attrs: dict[str, str] = {}
            if spec:
                attrs["spec"] = spec
            if pkg_form:
                attrs["package_form"] = pkg_form
            if kv.get("doi tuong phu hop") or kv.get("doi tuong"):
                attrs["target_audience"] = kv.get("doi tuong phu hop") or kv.get("doi tuong") or ""

            pid = self.upsert_product(
                team_id=team_id,
                name=prod_name,
                sku=sku,
                barcode=barcode,
                category=detected_line,
                product_kind=_detect_product_kind(prod_name, desc),
                product_line=detected_line,
                spec_unit=spec or pkg_form,
                description=desc[:600],
                source_ref=source,
                attributes=attrs,
                aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                bump_version=False,
            )
            seen_product_ids.add(pid)
            stats["products_processed"] += 1
            processed_any = True

            if price_vnd and price_vnd >= 1000:
                self.upsert_price_rule(
                    team_id=team_id,
                    product_id=pid,
                    price_type="retail_vat",
                    spec_unit=normalize_retail_spec_unit(
                        sku, prod_name, "retail_vat", pkg_form or "đơn vị"
                    ),
                    amount_vnd=price_vnd,
                    vat_included=True,
                    valid_from=None,
                    valid_to=None,
                    source_ref=source,
                )
                stats["prices_processed"] += 1

        return processed_any

    def _prune_orphaned_entries(
        self,
        team_id: str,
        *,
        seen_product_ids: set[str],
        seen_promo_keys: set[tuple[str, str]],
    ) -> int:
        """Delete catalog products & promotions sourced from removed/updated knowledge_items."""
        pruned = 0
        auto_prefixes = ("seed:", "import:", "kb:", "api:")
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    "SELECT id, source_ref FROM product_catalog WHERE team_id = ?",
                    (team_id,),
                ).fetchall()
                for r in rows:
                    pid = str(r["id"])
                    src = str(r["source_ref"] or "").strip()
                    is_managed = src == "api" or src.startswith(auto_prefixes)
                    if is_managed and pid not in seen_product_ids:
                        conn.execute(
                            "DELETE FROM product_catalog WHERE id = ? AND team_id = ?",
                            (pid, team_id),
                        )
                        pruned += 1

                promo_rows = conn.execute(
                    "SELECT id, title, source_ref FROM promotions WHERE team_id = ?",
                    (team_id,),
                ).fetchall()
                for pr in promo_rows:
                    src = str(pr["source_ref"] or "").strip()
                    is_managed = src == "api" or src.startswith(auto_prefixes)
                    if is_managed and (str(pr["title"]), src) not in seen_promo_keys:
                        conn.execute(
                            "DELETE FROM promotions WHERE id = ? AND team_id = ?",
                            (pr["id"], team_id),
                        )
                        pruned += 1
                conn.commit()
            finally:
                self.db._close_conn(conn)
        return pruned

    def import_from_knowledge_items(
        self,
        team_id: str,
        *,
        prune_orphans: bool = False,
    ) -> dict[str, Any]:
        """Idempotently normalize existing knowledge_items into structured Stage 1 tables."""
        items = self.db.get_active_indexable_items(team_id)
        stats: dict[str, Any] = {
            "team_id": team_id,
            "products_processed": 0,
            "prices_processed": 0,
            "promotions_processed": 0,
            "conflicts_detected": 0,
            "pruned_orphans": 0,
            "faq_groups": {
                "company_info": 0,
                "products": 0,
                "pricing": 0,
                "promotions": 0,
                "policies": 0,
                "faq": 0,
            },
            "unverified_or_insufficient": [],
        }

        sku_to_id: dict[str, str] = {}
        doc_barcodes_by_sku: dict[str, tuple[str, str]] = {}
        seen_product_ids: set[str] = set()
        seen_promo_keys: set[tuple[str, str]] = set()

        for item in items:
            item_type = str(item.get("item_type", ""))
            raw_source = str(item.get("source", "")).strip()
            source = (
                raw_source
                if (raw_source and raw_source not in {"api", "manual"})
                else f"kb:{item['id']}"
            )
            title = str(item.get("title", ""))
            content = str(item.get("content", ""))

            if item_type == "faq":
                grp = _classify_faq_group(str(item.get("category", "")), title, content)
                stats["faq_groups"][grp] += 1
                if grp in {"promotions", "pricing"} and not re.search(r"\d{1,2}/\d{1,2}/\d{4}", content):
                    stats["unverified_or_insufficient"].append(
                        f"FAQ '{title}' ({source}) thiếu ngày hiệu lực rõ ràng cho giá/khuyến mãi."
                    )
                continue

            if item_type != "document":
                continue

            # Detect legal-name discrepancy inside consolidated document (entity_type='company' matches decision_engine)
            if "Công ty Cổ phần DT FOOD" in content and "Công ty TNHH DT Food" in content:
                self.record_conflict(
                    team_id=team_id,
                    entity_type="company",
                    entity_ref="legal_entity_name",
                    conflict_reason="Tài liệu ghi nhận hai tên pháp nhân khác nhau",
                    source_a=f"{source}#MUC_I",
                    value_a="Công ty Cổ phần DT FOOD",
                    source_b=f"{source}#website_policy",
                    value_b="Công ty TNHH DT Food",
                )

            # Format 1: Parse multi-line product document (CTKM T12/2026 format)
            if "Tên sản phẩm:" in content and "Mã hàng (SKU):" in content:
                fields_ml: dict[str, str] = {}
                for raw_line in content.splitlines():
                    for seg in raw_line.split("|"):
                        if ":" in seg:
                            k, v = seg.split(":", 1)
                            fields_ml[k.strip()] = v.strip()

                prod_name = fields_ml.get("Tên sản phẩm", "")
                if prod_name:
                    sku = fields_ml.get("Mã hàng (SKU)") or None
                    if sku in {"—", "-", ""}:
                        sku = None
                    barcode = fields_ml.get("Barcode", "")
                    if barcode in {"—", "-"}:
                        barcode = ""
                    spec = fields_ml.get("Quy cách đóng gói", "") or fields_ml.get("Quy cách", "")
                    product_line = fields_ml.get("Dòng sản phẩm", "") or _detect_product_line(prod_name)
                    pkg_form = _detect_package_form(prod_name, spec)

                    attrs = {
                        k: v
                        for k, v in {
                            "spec": spec,
                            "package_form": pkg_form,
                            "product_line_detail": fields_ml.get("Dòng sản phẩm", ""),
                            "ingredients": fields_ml.get("Thành phần chính", ""),
                            "target_audience": fields_ml.get("Đối tượng phù hợp", ""),
                            "usage": fields_ml.get("Hướng dẫn sử dụng & Bảo quản", ""),
                        }.items()
                        if v
                    }
                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=product_line,
                        product_kind=_detect_product_kind(prod_name, spec),
                        product_line=product_line,
                        spec_unit=spec or pkg_form,
                        description=fields_ml.get("Thành phần chính", "")[:600],
                        source_ref=source,
                        attributes=attrs,
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    seen_product_ids.add(pid)
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1

                    # Base prices remain valid indefinitely (valid_from=None, valid_to=None); dates stay on promotions.
                    retail_str = (
                        fields_ml.get("Giá bán lẻ (đã bao gồm VAT)")
                        or fields_ml.get("Giá bán lẻ (VNĐ)")
                        or ""
                    )
                    retail_vnd = _parse_vnd(retail_str)
                    if retail_vnd:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="retail_vat",
                            spec_unit=normalize_retail_spec_unit(
                                sku, prod_name, "retail_vat", pkg_form or "đơn vị"
                            ),
                            amount_vnd=retail_vnd,
                            vat_included=True,
                            valid_from=None,
                            valid_to=None,
                            source_ref=source,
                        )
                        stats["prices_processed"] += 1

                    case_str = (
                        fields_ml.get("Giá thùng (đã bao gồm VAT)")
                        or fields_ml.get("Giá thùng VAT (VNĐ)")
                        or ""
                    )
                    case_vnd = _parse_vnd(case_str)
                    if case_vnd and spec:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="case_vat",
                            spec_unit=spec,
                            amount_vnd=case_vnd,
                            vat_included=True,
                            valid_from=None,
                            valid_to=None,
                            source_ref=source,
                        )
                        stats["prices_processed"] += 1

                    promo_text = next(
                        (v for k, v in fields_ml.items() if k.lower().startswith("khuyến mãi")),
                        "",
                    )
                    if (
                        promo_text
                        and promo_text not in {"—", "-", "Không", "Không áp dụng"}
                        and "mã bổ sung" not in promo_text.lower()
                        and "chưa có trong bảng" not in promo_text.lower()
                    ):
                        promo_title = f"CTKM T12/2026 - {sku or prod_name}"
                        self.upsert_promotion(
                            team_id=team_id,
                            title=promo_title,
                            description=promo_text,
                            product_id=pid,
                            conditions=promo_text,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=source,
                        )
                        seen_promo_keys.add((promo_title, source))
                        stats["promotions_processed"] += 1
                    continue

            # Formats 2, 3, and 4: Line-based product tables (DOCX table, MỤC II, MỤC III)
            item_matched_structured = False
            for line in content.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue

                if line_s.startswith("Tên sản phẩm & Mã SKU:"):
                    if self._parse_docx_product_row(
                        team_id=team_id,
                        line_s=line_s,
                        source=source,
                        sku_to_id=sku_to_id,
                        doc_barcodes_by_sku=doc_barcodes_by_sku,
                        seen_product_ids=seen_product_ids,
                        stats=stats,
                    ):
                        item_matched_structured = True
                    continue

                if line_s.startswith("Sản phẩm & Mã SKU:"):
                    m = re.match(r"Sản phẩm & Mã SKU:\s*([^|(]+?)(?:\s*\(([^)]+)\))?\s*\|(.*)$", line_s)
                    if not m:
                        continue
                    prod_name = m.group(1).strip()
                    code_part = (m.group(2) or "").strip()
                    rest = m.group(3).strip()

                    sku = None
                    barcode = ""
                    if "|" in code_part:
                        parts = [p.strip() for p in code_part.split("|")]
                        sku = parts[0] if parts[0] and parts[0] != "—" else None
                        barcode = parts[1].split()[0] if len(parts) > 1 else ""
                    elif code_part and "," not in code_part and ":" not in code_part:
                        sku = code_part

                    ing_m = re.search(r"Thành phần chính chi tiết:\s*([^|]+)", rest)
                    ingredients = ing_m.group(1).strip() if ing_m else ""
                    pkg_form = _detect_package_form(prod_name, rest)
                    kind = _detect_product_kind(prod_name, rest)
                    line_name = _detect_product_line(prod_name)

                    attrs: dict[str, str] = {}
                    if ingredients:
                        attrs["ingredients"] = ingredients
                    if pkg_form:
                        attrs["package_form"] = pkg_form
                    if barcode:
                        attrs["barcode"] = barcode
                        if sku:
                            doc_barcodes_by_sku[sku] = (barcode, f"{source}#MUC_II")

                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=line_name,
                        product_kind=kind,
                        product_line=line_name,
                        spec_unit=pkg_form,
                        description=rest[:500],
                        source_ref=f"{source}#MUC_II",
                        attributes=attrs,
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    seen_product_ids.add(pid)
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1
                    item_matched_structured = True

                elif line_s.startswith("STT:") and "Mã hàng:" in line_s:
                    fields: dict[str, str] = {}
                    for seg in line_s.split("|"):
                        if ":" in seg:
                            k, v = seg.split(":", 1)
                            fields[k.strip()] = v.strip()

                    sku = fields.get("Mã hàng") or None
                    if sku == "—":
                        sku = None
                    barcode = fields.get("Mã Barcode", "")
                    if barcode == "—":
                        barcode = ""
                    prod_name = fields.get("Tên sản phẩm", "")
                    spec = fields.get("Quy cách", "")
                    if not prod_name:
                        continue

                    if sku and barcode and sku in doc_barcodes_by_sku:
                        prev_bc, prev_src = doc_barcodes_by_sku[sku]
                        if prev_bc and prev_bc != barcode:
                            self.record_conflict(
                                team_id=team_id,
                                entity_type="product",
                                entity_ref=sku,
                                conflict_reason="Mã Barcode khác nhau giữa Mục II và Mục III",
                                source_a=prev_src,
                                value_a=prev_bc,
                                source_b=f"{source}#MUC_III",
                                value_b=barcode,
                            )

                    pkg_form = _detect_package_form(prod_name, spec)
                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=_detect_product_line(prod_name),
                        product_kind=_detect_product_kind(prod_name, spec),
                        product_line=_detect_product_line(prod_name),
                        spec_unit=spec or pkg_form,
                        source_ref=f"{source}#MUC_III",
                        attributes={k: v for k, v in {"spec": spec, "package_form": pkg_form}.items() if v},
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    seen_product_ids.add(pid)
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1
                    item_matched_structured = True

                    # Base prices remain valid indefinitely; promotion windows stay strictly on promotions.
                    retail_vnd = _parse_vnd(fields.get("Giá bán lẻ (VNĐ)", ""))
                    if retail_vnd:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="retail_vat",
                            spec_unit=normalize_retail_spec_unit(
                                sku, prod_name, "retail_vat", pkg_form or "đơn vị"
                            ),
                            amount_vnd=retail_vnd,
                            vat_included=True,
                            valid_from=None,
                            valid_to=None,
                            source_ref=f"{source}#MUC_III",
                        )
                        stats["prices_processed"] += 1

                    case_vnd = _parse_vnd(fields.get("Giá thùng VAT (VNĐ)", ""))
                    if case_vnd and spec:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="case_vat",
                            spec_unit=spec,
                            amount_vnd=case_vnd,
                            vat_included=True,
                            valid_from=None,
                            valid_to=None,
                            source_ref=f"{source}#MUC_III",
                        )
                        stats["prices_processed"] += 1

                    promo_text = next(
                        (v for k, v in fields.items() if k.lower().startswith("khuyến mãi")),
                        "",
                    )
                    if promo_text and promo_text not in {"—", "-", "Không", "Không áp dụng"} and "mã bổ sung" not in promo_text.lower():
                        promo_title = f"CTKM T12/2026 - {sku or prod_name}"
                        promo_src = f"{source}#MUC_III"
                        self.upsert_promotion(
                            team_id=team_id,
                            title=promo_title,
                            description=promo_text,
                            product_id=pid,
                            conditions=promo_text,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=promo_src,
                        )
                        seen_promo_keys.add((promo_title, promo_src))
                        stats["promotions_processed"] += 1

            # Format 5: Semi-structured Knowledge API text (Markdown/bullet/key-value/inline SKU+price)
            if not item_matched_structured:
                self._parse_semi_structured_api_doc(
                    team_id=team_id,
                    item=item,
                    source=source,
                    seen_product_ids=seen_product_ids,
                    stats=stats,
                )

            if "DT-YS70" in content and any(
                p in content
                for p in (
                    "chưa có trong bảng CTKM T12/2026",
                    "chưa nằm trong bảng CTKM T12/2026",
                    "chưa áp dụng CTKM T12/2026",
                )
            ):
                self.record_conflict(
                    team_id=team_id,
                    entity_type="promotion",
                    entity_ref="DT-YS70",
                    conflict_reason="Mã bổ sung chưa có trong bảng CTKM T12/2026 chính thức",
                    source_a=source,
                    value_a="DTNest Đường phèn Nhân sâm 70ml (DT-YS70)",
                    source_b=source,
                    value_b="Chưa nằm trong bảng CTKM T12/2026",
                )

        if prune_orphans:
            stats["pruned_orphans"] = self._prune_orphaned_entries(
                team_id,
                seen_product_ids=seen_product_ids,
                seen_promo_keys=seen_promo_keys,
            )

        stats["conflicts_detected"] = len(self.list_conflicts(team_id, status="pending_verification"))
        if stats["pruned_orphans"] > 0 or stats["products_processed"] > 0:
            self._invalidate_caches(team_id)
        return stats
