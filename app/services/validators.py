"""Offline validation for Vietnamese phone numbers and administrative delivery addresses."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from app.services.rag_service import strip_vietnamese_accents

_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "vn_admin_divisions.json.gz"

_VN_CARRIER_PREFIXES: dict[str, str] = {
    **{f"0{p}": "Viettel" for p in range(32, 40)},
    "086": "Viettel",
    "096": "Viettel",
    "097": "Viettel",
    "098": "Viettel",
    **{f"0{p}": "Vinaphone" for p in range(81, 86)},
    "088": "Vinaphone",
    "091": "Vinaphone",
    "094": "Vinaphone",
    "070": "Mobifone",
    **{f"0{p}": "Mobifone" for p in range(76, 80)},
    "089": "Mobifone",
    "090": "Mobifone",
    "093": "Mobifone",
    "052": "Vietnamobile",
    "056": "Vietnamobile",
    "058": "Vietnamobile",
    "092": "Vietnamobile",
    "055": "Wintel",
    "059": "Gmobile",
    "087": "Itelecom",
    "099": "Gmobile",
    "095": "Khác",
}

_FAKE_PHONE_NUMBERS = {
    "0123456789",
    "0987654321",
    "0000000000",
    "0111111111",
    "0999999999",
}

_COUNTRY_ONLY_VALUES = {
    "viet nam",
    "vietnam",
    "vn",
    "nuoc viet nam",
}

_STREET_PREFIX_GUARD = {"duong", "pho", "ngo", "hem", "ngach", "kiet", "so"}

_FOREIGN_COUNTRIES = {
    "usa", "us", "united states", "united states of america", "america", "my",
    "canada", "ca", "uk", "united kingdom", "england", "anh", "australia", "uc",
    "japan", "nhat ban", "jp", "korea", "south korea", "han quoc", "kr",
    "singapore", "sg", "france", "phap", "germany", "duc", "taiwan", "dai loan",
    "china", "trung quoc", "thailand", "thai lan", "malaysia", "indonesia",
    "philippines", "new zealand", "switzerland", "thuy si", "netherlands", "ha lan",
    "sweden", "thuy dien", "norway", "denmark", "italy", "spain", "poland",
    "czech", "russia", "nga", "uae", "dubai",
}

_PROVINCE_ALIASES: dict[str, str] = {
    "hcm": "ho chi minh",
    "tphcm": "ho chi minh",
    "tp hcm": "ho chi minh",
    "thanh pho hcm": "ho chi minh",
    "sai gon": "ho chi minh",
    "saigon": "ho chi minh",
    "sg": "ho chi minh",
    "hn": "ha noi",
    "tphn": "ha noi",
    "tp hn": "ha noi",
    "dn": "da nang",
    "tpdn": "da nang",
    "hp": "hai phong",
    "tphp": "hai phong",
    "ct": "can tho",
    "tpct": "can tho",
    "hue": "thua thien hue",
    "tp hue": "thua thien hue",
    "thanh pho hue": "thua thien hue",
    "thua thien hue": "thua thien hue",
    "tinh thua thien hue": "thua thien hue",
    "brvt": "ba ria vung tau",
    "ba ria vung tau": "ba ria vung tau",
    "vung tau": "ba ria vung tau",
    "daklak": "dak lak",
    "dac lac": "dak lak",
    "dac lak": "dak lak",
    "daknong": "dak nong",
    "dac nong": "dak nong",
    "bmt": "dak lak",
    "binh phuoc": "binh phuoc",
    "kl": "khanh hoa",
    "kh": "khanh hoa",
}

_DETAIL_MARKERS = {
    "so", "duong", "pho", "ngo", "ngach", "hem", "kiet", "thon", "xom", "ap",
    "khu", "to", "cum", "lang", "ban", "buon", "kcn", "toa", "chung", "cu",
    "can", "ho", "lau", "tang", "lo", "block", "nha", "cho", "ben", "cang",
    "cong", "truong", "benh", "vien", "street", "st", "road", "rd", "ave",
    "avenue", "apt", "suite", "floor", "km", "ql", "tl", "dt",
    "gan", "cach", "doi", "dien", "sat", "nga", "cau", "ubnd", "tram",
}

_RURAL_UNIT_MARKERS = ("thon", "xom", "ap", "ban", "buon", "to dan pho", "khu pho", "doi", "cum")
_NO_HOUSE_NUMBER_RE = re.compile(r"\b(?:khong|ko|k)\s*(?:co\s*)?so\s*nha\b")
_LANDMARK_RE = re.compile(
    r"(?:gan|cach|doi dien|sat|ben canh|sau|truoc)\s+[^,.;]+",
)


def _normalize_text(text: str) -> str:
    """Strip Vietnamese accents, lowercase, and normalize dashes/whitespace."""
    ascii_text = strip_vietnamese_accents(text).lower()
    ascii_text = ascii_text.replace("-", " ")
    return re.sub(r"\s+", " ", ascii_text).strip()


def _normalize_admin_token(text: str) -> str:
    """Normalize Vietnamese admin division names including leading zeros."""
    norm = _normalize_text(text)
    norm = re.sub(r"\b0+(\d+)\b", r"\1", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _strip_province_prefix(norm_name: str) -> str:
    return re.sub(r"^(?:tinh|thanh pho)\s+", "", norm_name).strip()


def _strip_district_prefix(norm_name: str) -> str:
    return re.sub(r"^(?:quan|huyen|thi xa|thanh pho)\s+", "", norm_name).strip()


def _strip_ward_prefix(norm_name: str) -> str:
    return re.sub(r"^(?:phuong|xa|thi tran)\s+", "", norm_name).strip()


def _expand_address_shorthand(text: str) -> str:
    """Expand common Vietnamese address abbreviations such as Q1, P.1, TP.HCM."""
    norm = _normalize_text(text)
    norm = re.sub(r"\btp\.?\s*hcm\b", "thanh pho ho chi minh", norm)
    norm = re.sub(r"\btp\.?\s*hn\b", "thanh pho ha noi", norm)
    norm = re.sub(r"\btp\.?\s*dn\b", "thanh pho da nang", norm)
    norm = re.sub(r"\btp\.?\s*hp\b", "thanh pho hai phong", norm)
    norm = re.sub(r"\btp\.?\s*ct\b", "thanh pho can tho", norm)
    norm = re.sub(r"\btp\.?\s+", "thanh pho ", norm)
    norm = re.sub(r"\btt\.?\s+", "thi tran ", norm)
    norm = re.sub(r"\btx\.?\s+", "thi xa ", norm)
    norm = re.sub(r"\bq\.?\s*(\d+)\b", r"quan \1", norm)
    norm = re.sub(r"\bp\.?\s*(\d+)\b", r"phuong \1", norm)
    norm = re.sub(r"\bp\.\s*", "phuong ", norm)
    norm = re.sub(r"\bq\.\s*", "quan ", norm)
    norm = re.sub(r"\bh\.\s*", "huyen ", norm)
    norm = re.sub(r"\bx\.\s*", "xa ", norm)
    norm = re.sub(r"\b0+(\d+)\b", r"\1", norm)
    return re.sub(r"\s+", " ", norm).strip()


@dataclass(frozen=True)
class PhoneValidationResult:
    """Result of Vietnamese phone number validation."""

    is_valid: bool
    normalized: str = ""
    carrier: str = ""
    error: str | None = None


@dataclass(frozen=True)
class AddressValidationResult:
    """Result of delivery address validation against VN admin divisions."""

    is_valid: bool
    province: str = ""
    district: str = ""
    ward: str = ""
    is_international: bool = False
    error: str | None = None
    area_resolved: bool = False
    deliverable: bool = False
    carrier_ready: bool = False
    no_house_number: bool = False
    needs_clarification: bool = False
    delivery_note: str = ""
    address_components: dict[str, str | bool] = field(default_factory=dict)


@dataclass
class _ProvinceEntry:
    """Unified v1 + v2 administrative divisions for one province/city."""

    key: str
    display_name: str
    districts_full: dict[str, set[str]]  # full_dist -> set(full_ward)
    districts_bare: dict[str, set[str]]  # bare_dist -> set(full_dist)
    all_wards_full: set[str]
    all_wards_bare: dict[str, set[str]]  # bare_ward -> set(full_ward)


class VnAdminCatalog:
    """In-memory catalog of Vietnamese provinces, districts, and wards (v1 + v2)."""

    def __init__(self, catalog_path: Path = _CATALOG_PATH) -> None:
        raw = json.loads(gzip.decompress(catalog_path.read_bytes()).decode("utf-8"))
        self.provinces: dict[str, _ProvinceEntry] = {}
        self.alias_to_key: dict[str, str] = {}

        def _ensure_province(raw_name: str) -> _ProvinceEntry:
            norm_full = _normalize_admin_token(raw_name)
            bare = _strip_province_prefix(norm_full)
            key = "thua thien hue" if bare in {"hue", "thua thien hue"} else bare
            entry = self.provinces.get(key)
            if entry is None:
                entry = _ProvinceEntry(
                    key=key,
                    display_name=raw_name,
                    districts_full={},
                    districts_bare={},
                    all_wards_full=set(),
                    all_wards_bare={},
                )
                self.provinces[key] = entry
            self.alias_to_key[norm_full] = key
            self.alias_to_key[bare] = key
            return entry

        for prov_name, dists in raw.get("v1", {}).items():
            entry = _ensure_province(prov_name)
            for dist_name, wards in dists.items():
                d_full = _normalize_admin_token(dist_name)
                d_bare = _strip_district_prefix(d_full)
                ward_set = entry.districts_full.setdefault(d_full, set())
                entry.districts_bare.setdefault(d_bare, set()).add(d_full)
                for w_name in wards:
                    w_full = _normalize_admin_token(w_name)
                    w_bare = _strip_ward_prefix(w_full)
                    ward_set.add(w_full)
                    entry.all_wards_full.add(w_full)
                    entry.all_wards_bare.setdefault(w_bare, set()).add(w_full)

        for prov_name, wards in raw.get("v2", {}).items():
            entry = _ensure_province(prov_name)
            for w_name in wards:
                w_full = _normalize_admin_token(w_name)
                w_bare = _strip_ward_prefix(w_full)
                entry.all_wards_full.add(w_full)
                entry.all_wards_bare.setdefault(w_bare, set()).add(w_full)

        for alias, target in _PROVINCE_ALIASES.items():
            if target in self.provinces:
                self.alias_to_key[alias] = target

        self._sorted_aliases = sorted(
            self.alias_to_key.keys(),
            key=len,
            reverse=True,
        )


@lru_cache(maxsize=1)
def get_vn_admin_catalog() -> VnAdminCatalog:
    """Load and cache the bundled Vietnam administrative catalog."""
    return VnAdminCatalog()


def validate_phone_number(phone_number: str) -> PhoneValidationResult:
    """Validate and normalize a Vietnamese mobile phone number."""
    raw = str(phone_number or "").strip()
    if not raw:
        return PhoneValidationResult(
            is_valid=False,
            error="Số điện thoại còn trống. Vui lòng nhập số điện thoại 10 chữ số bắt đầu bằng số 0.",
        )

    cleaned = re.sub(r"[\s.\-()]+", "", raw)
    if cleaned.startswith("+84"):
        cleaned = "0" + cleaned[3:]
    elif cleaned.startswith("0084"):
        cleaned = "0" + cleaned[4:]
    elif cleaned.startswith("84") and len(cleaned) == 11:
        cleaned = "0" + cleaned[2:]

    if not cleaned.isdigit():
        return PhoneValidationResult(
            is_valid=False,
            error=(
                f"Số điện thoại '{raw}' chứa ký tự không hợp lệ. "
                "Vui lòng nhập số điện thoại đúng 10 chữ số bắt đầu bằng số 0."
            ),
        )

    if not cleaned.startswith("0") or len(cleaned) != 10:
        return PhoneValidationResult(
            is_valid=False,
            error=(
                f"Số điện thoại '{raw}' chưa hợp lệ (bạn vừa nhập {len(cleaned)} chữ số; "
                "số hợp lệ phải bắt đầu bằng số 0 và có đúng 10 chữ số)."
            ),
        )

    prefix = cleaned[:3]
    carrier = _VN_CARRIER_PREFIXES.get(prefix)
    if carrier is None:
        return PhoneValidationResult(
            is_valid=False,
            error=(
                f"Đầu số '{prefix}' của số '{cleaned}' không thuộc đầu số di động hợp lệ tại Việt Nam "
                "(ví dụ Viettel 03x/09x/086, Vinaphone 08x/091/094, Mobifone 07x/090/093/089). "
                "Vui lòng kiểm tra và nhập lại đúng số điện thoại."
            ),
        )

    tail = cleaned[3:]
    if (
        cleaned in _FAKE_PHONE_NUMBERS
        or len(set(tail)) == 1
        or tail in "0123456789"
        or tail in "9876543210"
    ):
        return PhoneValidationResult(
            is_valid=False,
            error=(
                f"Số điện thoại '{cleaned}' có dạng số mẫu/không có thật. "
                "Vui lòng cung cấp số điện thoại liên hệ chính xác của anh/chị."
            ),
        )

    return PhoneValidationResult(is_valid=True, normalized=cleaned, carrier=carrier)


def _match_preceded_by_street(text: str, start_idx: int) -> bool:
    before = text[:start_idx].rstrip()
    if not before:
        return False
    prev_word = before.split()[-1]
    return prev_word in _STREET_PREFIX_GUARD


def _find_province(
    segments: list[str],
    catalog: VnAdminCatalog,
) -> tuple[_ProvinceEntry | None, int | None, str]:
    """Match a Vietnamese province from rightmost comma segments or full text."""
    for idx in range(len(segments) - 1, -1, -1):
        seg = segments[idx]
        if seg in _COUNTRY_ONLY_VALUES:
            continue
        if seg in catalog.alias_to_key:
            return catalog.provinces[catalog.alias_to_key[seg]], idx, seg

        for alias in catalog._sorted_aliases:
            if len(alias) < 3 and seg != alias:
                continue
            pattern = rf"(?:^|\b){re.escape(alias)}$"
            match = re.search(pattern, seg)
            if match and not _match_preceded_by_street(seg, match.start()):
                return catalog.provinces[catalog.alias_to_key[alias]], idx, alias

    joined = " , ".join(segments)
    for alias in catalog._sorted_aliases:
        if len(alias) < 4:
            continue
        pattern = rf"\b{re.escape(alias)}\b"
        for match in re.finditer(pattern, joined):
            if not _match_preceded_by_street(joined, match.start()):
                return catalog.provinces[catalog.alias_to_key[alias]], None, alias

    return None, None, ""


def _validate_international_address(segments: list[str], full_norm: str) -> AddressValidationResult | None:
    if any(seg in _COUNTRY_ONLY_VALUES for seg in segments):
        return None
    last_seg = segments[-1].strip()
    last_tokens = set(re.findall(r"[a-z]+", last_seg))
    has_foreign_country = (
        last_seg in _FOREIGN_COUNTRIES
        or any(
            re.search(rf"\b{re.escape(country)}\b", last_seg)
            for country in _FOREIGN_COUNTRIES
            if len(country) >= 3 or country in last_tokens
        )
    )
    if not has_foreign_country:
        return None

    has_postal_code = bool(re.search(r"\b(?=[a-z0-9\-]*\d)[a-z0-9\-]{4,10}\b", full_norm))
    has_street = bool(re.search(r"\d+", segments[0])) or any(
        tok in _DETAIL_MARKERS for tok in segments[0].split()
    )
    if len(segments) >= 3 and has_postal_code and has_street:
        return AddressValidationResult(
            is_valid=True,
            province=segments[-1].title(),
            is_international=True,
        )
    return AddressValidationResult(
        is_valid=False,
        is_international=True,
        error=(
            "Địa chỉ quốc tế chưa đủ thông tin. Vui lòng cung cấp đầy đủ: "
            "địa chỉ chi tiết (số nhà, tên đường), thành phố, bang/tỉnh (nếu có), "
            "mã bưu chính (postal/ZIP code) và tên quốc gia."
        ),
    )

_SHORT_ADDR_NOTE = (
    "Khách cung cấp địa chỉ rút gọn, nhân viên gọi xác nhận lại trước khi giao."
)


def _append_short_addr_note(delivery_note: str) -> str:
    note = delivery_note.strip()
    return f"{note}; {_SHORT_ADDR_NOTE}" if note else _SHORT_ADDR_NOTE


def validate_address(address: str) -> AddressValidationResult:
    """Validate delivery address against the offline Vietnam administrative catalog."""
    raw = str(address or "").strip()
    if not raw:
        return AddressValidationResult(
            is_valid=False,
            error="Địa chỉ giao hàng còn trống. Vui lòng nhập địa chỉ cụ thể.",
        )

    expanded = _expand_address_shorthand(raw)
    no_house_number = bool(_NO_HOUSE_NUMBER_RE.search(expanded))
    landmark_matches = _LANDMARK_RE.findall(expanded)
    delivery_note = "; ".join(m.strip() for m in landmark_matches if m.strip())
    if no_house_number and not delivery_note:
        delivery_note = "không có số nhà"

    if expanded in _COUNTRY_ONLY_VALUES:
        return AddressValidationResult(
            is_valid=False,
            no_house_number=no_house_number,
            needs_clarification=True,
            delivery_note=delivery_note,
            error=(
                "Địa chỉ mới có tên quốc gia, chưa đủ để giao hàng. "
                "Vui lòng cung cấp thôn/xóm hoặc đường, phường/xã, quận/huyện và tỉnh/thành phố."
            ),
        )

    segments = [
        re.sub(r"\s+", " ", seg).strip()
        for seg in expanded.split(",")
        if seg.strip()
    ]
    if not segments:
        return AddressValidationResult(is_valid=False, error="Địa chỉ giao hàng chưa hợp lệ.")

    catalog = get_vn_admin_catalog()
    province_entry, prov_seg_idx, matched_prov_alias = _find_province(segments, catalog)

    if province_entry is None:
        intl_result = _validate_international_address(segments, expanded)
        if intl_result is not None:
            return intl_result

        words = [w for w in raw.split() if w]
        if len(raw) >= 8 and len(words) >= 2:
            return AddressValidationResult(
                is_valid=True,
                area_resolved=False,
                deliverable=True,
                carrier_ready=False,
                no_house_number=no_house_number,
                needs_clarification=True,
                delivery_note=_append_short_addr_note(delivery_note),
                address_components={
                    "detail": raw,
                    "no_house_number": no_house_number,
                },
            )

        return AddressValidationResult(
            is_valid=False,
            no_house_number=no_house_number,
            needs_clarification=True,
            delivery_note=delivery_note,
            error=(
                "Anh/chị vui lòng cung cấp thêm thông tin địa chỉ giao hàng "
                "(ví dụ số nhà/tên đường, thôn/ấp hoặc điểm mốc gần nhất và khu vực/tỉnh thành nếu có) để em ghi nhận đơn nhé."
            ),
        )

    # Separate non-province segments for district, ward, and street detail checks.
    work_segments: list[str] = []
    for idx, seg in enumerate(segments):
        if seg in _COUNTRY_ONLY_VALUES:
            continue
        if prov_seg_idx is not None and idx == prov_seg_idx:
            remainder = re.sub(
                rf"(?:^|\b){re.escape(matched_prov_alias)}$",
                "",
                seg,
            ).strip()
            if remainder:
                work_segments.append(remainder)
        else:
            work_segments.append(seg)

    if prov_seg_idx is None:
        joined = re.sub(rf"\b{re.escape(matched_prov_alias)}\b", "", " , ".join(work_segments))
        work_segments = [s.strip() for s in joined.split(",") if s.strip()]

    # Reject province-only addresses early.
    if not work_segments:
        return AddressValidationResult(
            is_valid=False,
            province=province_entry.display_name,
            error=(
                f"Địa chỉ mới có '{province_entry.display_name}', chưa đủ để giao hàng. "
                "Vui lòng bổ sung số nhà/tên đường (hoặc thôn/xóm), phường/xã và quận/huyện."
            ),
        )

    matched_district = ""
    matched_ward = ""
    remaining_segments: list[str] = []

    def _match_ward_candidate(candidate: str) -> str | None:
        if candidate in province_entry.all_wards_full:
            return candidate
        bare = _strip_ward_prefix(candidate)
        possible = province_entry.all_wards_bare.get(bare, set())
        if len(possible) == 1:
            return next(iter(possible))
        if possible and matched_district:
            in_dist = possible & province_entry.districts_full.get(matched_district, set())
            if in_dist:
                return next(iter(in_dist))
        return None

    def _match_district_candidate(candidate: str) -> str | None:
        if candidate in province_entry.districts_full:
            return candidate
        bare = _strip_district_prefix(candidate)
        possible = province_entry.districts_bare.get(bare, set())
        if len(possible) == 1:
            return next(iter(possible))
        return None

    # 1. Inspect comma-separated segments first (from right to left so district is resolved before ward).
    unmatched_rev: list[str] = []
    for seg in reversed(work_segments):
        is_dist_prefixed = bool(re.match(r"^(?:quan|huyen|thi xa|thanh pho)\s+", seg))
        is_ward_prefixed = bool(re.match(r"^(?:phuong|xa|thi tran)\s+", seg))

        if is_dist_prefixed and not matched_district:
            dist_hit = _match_district_candidate(seg)
            if dist_hit is not None:
                matched_district = dist_hit
                continue
            if catalog.alias_to_key.get(seg) == province_entry.key or catalog.alias_to_key.get(_strip_district_prefix(seg)) == province_entry.key:
                continue
            return AddressValidationResult(
                is_valid=False,
                province=province_entry.display_name,
                error=(
                    f"Quận/Huyện '{seg}' không thuộc {province_entry.display_name}. "
                    "Vui lòng kiểm tra và nhập lại đúng quận/huyện và tỉnh/thành phố."
                ),
            )

        if is_ward_prefixed and not matched_ward:
            ward_hit = _match_ward_candidate(seg)
            if ward_hit is not None:
                matched_ward = ward_hit
                continue
            return AddressValidationResult(
                is_valid=False,
                province=province_entry.display_name,
                district=matched_district,
                error=(
                    f"Phường/Xã '{seg}' không thuộc {province_entry.display_name}. "
                    "Vui lòng kiểm tra và nhập lại đúng tên phường/xã."
                ),
            )

        # Bare segment (no prefix): match district or ward only if not prefixed by street words/digits
        starts_as_street = bool(re.match(r"^(?:\d+|duong|pho|ngo|hem|ngach|kiet|so|thon|xom|ap|kcn)\b", seg))
        if not starts_as_street:
            if not matched_district and seg in province_entry.districts_bare:
                matched_district = next(iter(province_entry.districts_bare[seg]))
                continue
            if not matched_ward and seg in province_entry.all_wards_bare:
                candidates = province_entry.all_wards_bare[seg]
                if matched_district:
                    in_dist = candidates & province_entry.districts_full.get(matched_district, set())
                    if in_dist:
                        matched_ward = next(iter(in_dist))
                        continue
                else:
                    matched_ward = next(iter(candidates))
                    continue

        unmatched_rev.append(seg)

    remaining_segments = list(reversed(unmatched_rev))

    # 2. Fallback for comma-less segments containing embedded ward/district (e.g. "Thôn Tân Sơn xã Tân Định")
    if not matched_district or not matched_ward:
        for seg in reversed(remaining_segments):
            if not matched_district:
                for d_full in sorted(province_entry.districts_full.keys(), key=len, reverse=True):
                    for match in re.finditer(rf"\b{re.escape(d_full)}\b", seg):
                        if not _match_preceded_by_street(seg, match.start()):
                            matched_district = d_full
                            break
                    if matched_district:
                        break
            if not matched_ward:
                for w_full in sorted(province_entry.all_wards_full, key=len, reverse=True):
                    for match in re.finditer(rf"\b{re.escape(w_full)}\b", seg):
                        if not _match_preceded_by_street(seg, match.start()):
                            matched_ward = w_full
                            break
                    if matched_ward:
                        break
            if not matched_ward:
                for w_bare in sorted(province_entry.all_wards_bare.keys(), key=len, reverse=True):
                    if len(w_bare) < 4:
                        continue
                    cands = province_entry.all_wards_bare[w_bare]
                    if matched_district:
                        cands = cands & province_entry.districts_full.get(matched_district, set())
                    if len(cands) != 1:
                        continue
                    for match in re.finditer(rf"\b{re.escape(w_bare)}\b", seg):
                        if not _match_preceded_by_street(seg, match.start()) and (
                            match.start() > 0 or len(remaining_segments) > 1
                        ):
                            matched_ward = next(iter(cands))
                            break
                    if matched_ward:
                        break
            if matched_district and matched_ward:
                break

    if not matched_district and not matched_ward:
        remaining_text = " ".join(work_segments).strip()
        if len(remaining_text) >= 5:
            return AddressValidationResult(
                is_valid=True,
                province=province_entry.display_name,
                area_resolved=False,
                deliverable=True,
                carrier_ready=False,
                no_house_number=no_house_number,
                needs_clarification=True,
                delivery_note=_append_short_addr_note(delivery_note),
                address_components={
                    "province": province_entry.display_name,
                    "detail": remaining_text,
                    "no_house_number": no_house_number,
                },
            )
        return AddressValidationResult(
            is_valid=False,
            province=province_entry.display_name,
            error=(
                f"Địa chỉ tại {province_entry.display_name} còn hơi ngắn. "
                "Anh/chị bổ sung thêm tên đường, thôn/xóm hoặc điểm mốc gần nhất để shipper dễ tìm nhé."
            ),
        )

    if matched_district and matched_ward:
        dist_wards = province_entry.districts_full.get(matched_district, set())
        if matched_ward not in dist_wards:
            return AddressValidationResult(
                is_valid=False,
                province=province_entry.display_name,
                district=matched_district,
                error=(
                    f"Phường/Xã '{matched_ward}' không thuộc '{matched_district}' "
                    f"({province_entry.display_name}). Vui lòng kiểm tra lại địa chỉ."
                ),
            )

    # 4. Require specific street/house/hamlet/building details beyond admin names.
    # Also handle comma-less strings by stripping matched district/ward from remaining_segments.
    detail_parts: list[str] = []
    for seg in remaining_segments:
        cleaned_detail = seg
        if matched_district:
            cleaned_detail = re.sub(rf"\b{re.escape(matched_district)}\b", "", cleaned_detail)
            cleaned_detail = re.sub(
                rf"\b{re.escape(_strip_district_prefix(matched_district))}\b",
                "",
                cleaned_detail,
            )
        if matched_ward:
            cleaned_detail = re.sub(rf"\b{re.escape(matched_ward)}\b", "", cleaned_detail)
            cleaned_detail = re.sub(
                rf"\b{re.escape(_strip_ward_prefix(matched_ward))}\b",
                "",
                cleaned_detail,
            )
        cleaned_detail = re.sub(r"\s+", " ", cleaned_detail).strip(" ,.-")
        if cleaned_detail:
            detail_parts.append(cleaned_detail)

    detail_text = " ".join(detail_parts).strip()
    detail_tokens = re.findall(r"[a-z0-9]+", detail_text)
    has_meaningful_detail = bool(detail_tokens) and (
        any(any(ch.isdigit() for ch in tok) for tok in detail_tokens)
        or any(tok in _DETAIL_MARKERS for tok in detail_tokens)
        or len(detail_tokens) >= 2
    )
    if not has_meaningful_detail:
        return AddressValidationResult(
            is_valid=False,
            province=province_entry.display_name,
            district=matched_district,
            ward=matched_ward,
            area_resolved=True,
            deliverable=False,
            carrier_ready=False,
            no_house_number=no_house_number,
            needs_clarification=True,
            delivery_note=delivery_note,
            address_components={
                "province": province_entry.display_name,
                "district": matched_district,
                "ward": matched_ward,
                "detail": detail_text,
                "no_house_number": no_house_number,
            },
            error=(
                f"Địa chỉ tại {province_entry.display_name} chưa có thôn/xóm, tên đường hoặc địa điểm gần nhà cụ thể. "
                "Vui lòng bổ sung thôn/xóm hoặc điểm mốc gần nhà (không bắt buộc số nhà) để nhân viên giao hàng tìm được."
            ),
        )

    return AddressValidationResult(
        is_valid=True,
        province=province_entry.display_name,
        district=matched_district,
        ward=matched_ward,
        area_resolved=True,
        deliverable=True,
        carrier_ready=True,
        no_house_number=no_house_number,
        needs_clarification=False,
        delivery_note=delivery_note,
        address_components={
            "province": province_entry.display_name,
            "district": matched_district,
            "ward": matched_ward,
            "detail": detail_text,
            "no_house_number": no_house_number,
        },
    )


def build_validation_tool() -> BaseTool:
    """Build the LangChain tool for validating customer phone numbers and addresses."""

    @tool
    def validate_order_info(phone_number: str = "", address: str = "") -> str:
        """
        Kiểm tra tính hợp lệ của số điện thoại (đầu số nhà mạng Việt Nam, 10 chữ số)
        và địa chỉ giao hàng (đối chiếu danh mục Tỉnh/Thành, Quận/Huyện, Phường/Xã Việt Nam).
        Chấp nhận cả địa chỉ rút gọn hoặc địa chỉ theo điểm mốc và ghi chú để nhân viên xác nhận khi giao.
        """
        errors: list[str] = []
        ok_parts: list[str] = []

        if phone_number and phone_number.strip():
            phone_res = validate_phone_number(phone_number)
            if phone_res.is_valid:
                ok_parts.append(f"SĐT hợp lệ ({phone_res.normalized} - {phone_res.carrier})")
            elif phone_res.error:
                errors.append(phone_res.error)

        if address and address.strip():
            addr_res = validate_address(address)
            if addr_res.is_valid:
                admin_parts = [
                    p for p in (addr_res.ward, addr_res.district, addr_res.province) if p
                ]
                note_suffix = (
                    f" - Ghi chú: {addr_res.delivery_note}"
                    if addr_res.needs_clarification and addr_res.delivery_note
                    else ""
                )
                if admin_parts:
                    ok_parts.append(f"Địa chỉ hợp lệ ({', '.join(admin_parts)}){note_suffix}")
                else:
                    ok_parts.append(f"Địa chỉ rút gọn được ghi nhận ({address.strip()}){note_suffix}")
            elif addr_res.error:
                errors.append(addr_res.error)

        if not ok_parts and not errors:
            return "LỖI: Cần truyền ít nhất `phone_number` hoặc `address` để kiểm tra."

        if errors:
            return "LỖI: " + " | ".join(errors)

        return "HỢP LỆ: " + "; ".join(ok_parts)

    return validate_order_info