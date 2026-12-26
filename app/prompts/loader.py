"""Loader for version-controlled modular DT Food system prompts."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.services.rag_service import strip_vietnamese_accents

PROMPTS_DIR = Path(__file__).resolve().parent
CORE_PROMPT_PATH = PROMPTS_DIR / "core.md"
MODULES_PATH = PROMPTS_DIR / "modules.yaml"
TAIL_CONSTRAINTS_PATH = PROMPTS_DIR / "tail_constraints.md"

_WARRANTY_BOOST_RE = re.compile(
    r"\b(?:doi tra|doi moi|hoan tien|bao hanh|unboxing|video unboxing|clip unboxing|quay video|vip|ngoai le|tem niem phong|rach|lam rot|uong thu|vo)\b"
)
_GI_CONTEXT_RE = re.compile(r"\b(?:duong huyet|tieu duong|chi so)\b")
_PROMO_BUY_GET_RE = re.compile(r"\bmua\s+\d+(?:\s+\w+){0,4}\s+tang\s+\d+\b")
_NON_PRICE_BAO_NHIEU_RE = re.compile(
    r"\b(?:chi so gi|duong huyet|bao nhieu\s+(?:tuoi|thang|gio|phut|giay|do|gam|g|kg|ml|l|lit|cal|calo|kcal|phan tram|%)|ngam\s+bao\s+nhieu\s+phut)\b"
)
_REAL_PRICE_OR_PROMO_RE = re.compile(
    r"\b(?:tien|vnd|dong|khuyen mai|uu dai|giam gia|ctkm|tang|qua tang|tang kem|bao gia|gia le|gia thung|gia ban le)\b"
)


def _match_word_boundary_ascii(phrase: str, ascii_text: str) -> bool:
    p = phrase.strip().lower()
    if not p:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", ascii_text))


def _match_word_boundary_unicode(phrase: str, lower_text: str) -> bool:
    p = phrase.strip().lower()
    if not p:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", lower_text, flags=re.UNICODE))


@lru_cache(maxsize=1)
def load_core_prompt() -> str:
    return CORE_PROMPT_PATH.read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def load_prompt_modules() -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(MODULES_PATH.read_text(encoding="utf-8")) or {}
    return dict(raw.get("modules") or {})


@lru_cache(maxsize=1)
def load_tail_constraints() -> str:
    return TAIL_CONSTRAINTS_PATH.read_text(encoding="utf-8").strip()


def clear_prompt_cache() -> None:
    load_core_prompt.cache_clear()
    load_prompt_modules.cache_clear()
    load_tail_constraints.cache_clear()


def select_prompt_modules(
    *,
    intents: list[str] | tuple[str, ...] = (),
    query: str = "",
    interaction_mode: str = "inquiry",
) -> list[str]:
    """Select only relevant prompt module names using Vietnamese-aware word boundaries."""
    modules = load_prompt_modules()
    selected: list[str] = []
    q_raw_lower = (query or "").lower()
    q_ascii = strip_vietnamese_accents(q_raw_lower)
    has_accents = q_ascii != q_raw_lower

    # 1. Explicit intent labels (from TurnAnalysis or DecisionEngine)
    for intent in intents:
        if intent in modules and intent not in selected:
            selected.append(intent)

    # 2. Interaction mode boost: avoid pulling warranty_pushback on pure medical/B2B pushback
    if interaction_mode == "warranty_exclusion":
        if "warranty_pushback" not in selected and "warranty_pushback" in modules:
            selected.append("warranty_pushback")
    elif interaction_mode == "policy_pushback":
        has_warranty_signal = bool(_WARRANTY_BOOST_RE.search(q_ascii))
        has_other_specialized = any(
            m in selected
            for m in ("medical_nutrition", "payment_legal_b2b", "shipping_coldchain", "promo_pricing", "privacy")
        )
        if has_warranty_signal and (
            "warranty_pushback" not in selected and "warranty_pushback" in modules
        ):
            selected.append("warranty_pushback")
        elif not has_other_specialized and (
            "warranty_pushback" not in selected and "warranty_pushback" in modules
        ):
            # Only default to warranty_pushback when the pushback has no specialized topic at all
            selected.append("warranty_pushback")

    # 3. Context-aware & word-boundary keyword fallback scan
    promo_raw_lower = q_raw_lower.replace("tin nhắn khuyến mãi", " ")
    promo_ascii = q_ascii.replace("tin nhan khuyen mai", " ")
    has_non_price_bao_nhieu = bool(_NON_PRICE_BAO_NHIEU_RE.search(q_ascii))
    has_real_price_or_promo = bool(_REAL_PRICE_OR_PROMO_RE.search(promo_ascii)) or (
        _match_word_boundary_ascii("gia", promo_ascii)
        and "nguoi gia" not in promo_ascii
        and "gia ban toi thieu" not in promo_ascii
    )
    for name, spec in modules.items():
        if name in selected:
            continue
        accented_kws = spec.get("accented_keywords") or []
        ascii_kws = spec.get("ascii_keywords") or spec.get("keywords") or []
        scan_raw = promo_raw_lower if name == "promo_pricing" else q_raw_lower
        scan_ascii = promo_ascii if name == "promo_pricing" else q_ascii

        matched = False
        if has_accents and any(_match_word_boundary_unicode(str(kw), scan_raw) for kw in accented_kws):
            matched = True
        if not matched:
            for kw in ascii_kws:
                kw_str = str(kw)
                if name == "promo_pricing" and kw_str.strip().lower() == "bao nhieu":
                    if has_non_price_bao_nhieu and not has_real_price_or_promo:
                        continue
                if _match_word_boundary_ascii(kw_str, scan_ascii):
                    matched = True
                    break
        if matched:
            # Avoid matching B2B minimum retail price ("giá bán tối thiểu (MAP)") or "tăng đường huyết" as promo
            if name == "promo_pricing" and "gia ban toi thieu" in scan_ascii and "khuyen mai" not in scan_ascii and "tặng" not in scan_raw:
                matched = False
            elif name == "payment_legal_b2b" and _match_word_boundary_ascii("map", scan_ascii) and not any(
                _match_word_boundary_ascii(ctx, scan_ascii)
                for ctx in ("gia ban", "quy dinh", "dai ly", "chiet khau", "muc phat", "nha phan phoi")
            ):
                matched = False

        # Extra disambiguated rules
        if not matched and name == "medical_nutrition":
            if re.search(r"\bgi\b", q_ascii) and _GI_CONTEXT_RE.search(q_ascii):
                matched = True
        if not matched and name == "promo_pricing":
            if _PROMO_BUY_GET_RE.search(promo_ascii):
                matched = True

        if matched:
            selected.append(name)

    return selected


def render_modules_block(module_names: list[str]) -> str:
    modules = load_prompt_modules()
    blocks = [
        str(modules[name].get("content", "")).strip()
        for name in module_names
        if name in modules and str(modules[name].get("content", "")).strip()
    ]
    return "\n\n".join(blocks)


def compose_versioned_prompt(
    *,
    intents: list[str] | tuple[str, ...] = (),
    query: str = "",
    interaction_mode: str = "inquiry",
    extra_sections: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Compose ``core + selected dynamic modules + extra sections`` (tail added AFTER RAG context)."""
    selected = select_prompt_modules(
        intents=intents,
        query=query,
        interaction_mode=interaction_mode,
    )
    parts: list[str] = [load_core_prompt()]
    mod_block = render_modules_block(selected)
    if mod_block:
        parts.append(mod_block)
    if extra_sections:
        for sec in extra_sections:
            if sec and sec.strip():
                parts.append(sec.strip())
    return "\n\n".join(parts), selected


def append_tail_constraints(prompt_with_rag: str) -> str:
    """Place the strictest rules AFTER RAG context to counter lost-in-the-middle effects."""
    tail = load_tail_constraints()
    if not tail:
        return prompt_with_rag
    if tail in prompt_with_rag:
        return prompt_with_rag
    return f"{prompt_with_rag}\n\n{tail}"
