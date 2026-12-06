"""Entity resolution — collapse surface-form variants to canonical entities.

Problem (KG best-practice review §12, "Entity Resolution"):
    "Reserve Bank of India", "RBI", "the Reserve Bank", "the Bank" are all
    extracted as separate Entity nodes today, because normalized_text is just
    lowercase + whitespace-collapse. The result is duplicate nodes and a
    fragmented graph where a query for one alias misses chunks tagged with
    another.

Strategy (three layers, cheapest first):
    1. Curated alias dictionary for the RBI domain — exact, high-precision
       mappings (RBI -> reserve bank of india). This is authoritative.
    2. Deterministic normalization — strip leading articles ("the X" -> "X"),
       collapse whitespace, drop trailing punctuation, lowercase. Catches
       casing/article variants without a dictionary entry.
    3. Optional fuzzy match against already-seen canonical names within the
       same entity_type, gated by a high similarity threshold (default 0.92)
       so we never merge genuinely distinct entities. Uses difflib (stdlib,
       no extra dependency) — adequate at our scale; swap for rapidfuzz if
       the canonical set grows into the tens of thousands.

The resolver produces a stable ``canonical_id`` of the form
``{entity_type}:{slug}`` which becomes the Neo4j MERGE key, so all variants
fold into one node. The original surface form is preserved on the
relationship/node as ``surface_text`` for display and audit.

Design choices:
    * Resolution is deterministic and idempotent — same input always yields
      the same canonical_id, so re-ingestion never creates drift.
    * The fuzzy layer is *opt-in per call* and operates only against a caller
      -supplied set of known canonicals, so a single document's resolution is
      reproducible and doesn't depend on global mutable state.
    * No network / no model load — pure Python, safe to run in the API
      process or the worker.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

# --- Layer 1: curated RBI-domain alias dictionary -------------------------
# Maps any known surface variant (lowercased) -> canonical display name.
# Keep this conservative and high-precision: only add pairs that are
# unambiguously the same entity in the RBI regulatory domain.
ALIAS_TO_CANONICAL: dict[str, str] = {
    # Regulator
    "rbi": "Reserve Bank of India",
    "reserve bank": "Reserve Bank of India",
    "the reserve bank": "Reserve Bank of India",
    "reserve bank of india": "Reserve Bank of India",
    "the bank": "Reserve Bank of India",  # in RBI master directions "the Bank" = RBI
    "the reserve bank of india": "Reserve Bank of India",
    # Financial Intelligence Unit
    "fiu": "Financial Intelligence Unit - India",
    "fiu-ind": "Financial Intelligence Unit - India",
    "fiu ind": "Financial Intelligence Unit - India",
    "financial intelligence unit": "Financial Intelligence Unit - India",
    "financial intelligence unit india": "Financial Intelligence Unit - India",
    # Regulated-entity classes
    "nbfc": "Non-Banking Financial Company",
    "nbfcs": "Non-Banking Financial Company",
    "non-banking financial company": "Non-Banking Financial Company",
    "non banking financial company": "Non-Banking Financial Company",
    "ucb": "Urban Co-operative Bank",
    "ucbs": "Urban Co-operative Bank",
    "urban co-operative bank": "Urban Co-operative Bank",
    "urban cooperative bank": "Urban Co-operative Bank",
    "primary (urban) co-operative bank": "Urban Co-operative Bank",
    "rrb": "Regional Rural Bank",
    "rrbs": "Regional Rural Bank",
    "regional rural bank": "Regional Rural Bank",
    "sfb": "Small Finance Bank",
    "small finance bank": "Small Finance Bank",
    "arc": "Asset Reconstruction Company",
    "asset reconstruction company": "Asset Reconstruction Company",
    # Concepts commonly abbreviated
    "kyc": "Know Your Customer",
    "know your customer": "Know Your Customer",
    "cdd": "Customer Due Diligence",
    "customer due diligence": "Customer Due Diligence",
    "aml": "Anti-Money Laundering",
    "anti-money laundering": "Anti-Money Laundering",
    "anti money laundering": "Anti-Money Laundering",
    "cft": "Combating the Financing of Terrorism",
    "npa": "Non-Performing Asset",
    "npas": "Non-Performing Asset",
    "non-performing asset": "Non-Performing Asset",
    "crr": "Cash Reserve Ratio",
    "cash reserve ratio": "Cash Reserve Ratio",
    "slr": "Statutory Liquidity Ratio",
    "statutory liquidity ratio": "Statutory Liquidity Ratio",
    "lcr": "Liquidity Coverage Ratio",
    "liquidity coverage ratio": "Liquidity Coverage Ratio",
    # Internal bodies
    "the board": "Board of Directors",
    "board of directors": "Board of Directors",
    "the committee": "Committee",
    "audit committee": "Audit Committee",
    "risk management committee": "Risk Management Committee",
}

# Leading articles/determiners to strip in layer-2 normalization.
_LEADING_ARTICLES = ("the ", "a ", "an ")

# Generic fillers that, when they are the WHOLE string, are too vague to be a
# useful entity (these typically come from spaCy mislabeling). Resolver flags
# them so callers can drop them.
_TOO_GENERIC = {
    "company", "bank", "committee", "board", "entity", "entities",
    "institution", "institutions", "person", "authority", "department",
    "act", "section", "para", "paragraph", "clause", "provision",
}


@dataclass
class ResolvedEntity:
    canonical_id: str          # stable MERGE key: "{type}:{slug}"
    canonical_name: str        # human-readable display name
    surface_text: str          # original as-extracted form
    entity_type: str
    resolution_method: str     # alias | normalized | fuzzy | identity
    is_generic: bool = False   # True if the canonical form is too vague to keep


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def _slugify(text: str) -> str:
    text = _strip_accents(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def normalize_surface(text: str) -> str:
    """Layer-2 deterministic normalization (no dictionary)."""
    t = _strip_accents(text).lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = t.strip(" .,:;\"'()[]")
    for art in _LEADING_ARTICLES:
        if t.startswith(art):
            t = t[len(art):]
            break
    return t.strip()


# Lookups happen on the *normalized* surface form, so the alias keys must be
# stored normalized too (otherwise "the bank" -> "bank" never matches a raw
# "the bank" key). Build the lookup table once at import.
_ALIAS_LOOKUP: dict[str, str] = {
    normalize_surface(k): v for k, v in ALIAS_TO_CANONICAL.items()
}


class EntityResolver:
    """Resolve surface forms to canonical entities. Stateless and idempotent.

    Pass ``known_canonicals`` (a per-type set of already-resolved canonical
    names) to enable the fuzzy layer; omit it to use only the deterministic
    layers 1-2.
    """

    def __init__(self, fuzzy_threshold: float = 0.92):
        self.fuzzy_threshold = fuzzy_threshold

    def resolve(
        self,
        surface_text: str,
        entity_type: str,
        known_canonicals: dict[str, set[str]] | None = None,
    ) -> ResolvedEntity:
        normalized = normalize_surface(surface_text)

        # Layer 1: curated alias dictionary (highest precision)
        if normalized in _ALIAS_LOOKUP:
            canonical_name = _ALIAS_LOOKUP[normalized]
            return self._build(canonical_name, surface_text, entity_type, "alias")

        # Layer 3: fuzzy match against known canonicals of the SAME type
        if known_canonicals:
            pool = known_canonicals.get(entity_type, set())
            best_name, best_score = None, 0.0
            for candidate in pool:
                score = SequenceMatcher(None, normalized, normalize_surface(candidate)).ratio()
                if score > best_score:
                    best_name, best_score = candidate, score
            if best_name is not None and best_score >= self.fuzzy_threshold:
                return self._build(best_name, surface_text, entity_type, "fuzzy")

        # Layer 2: deterministic normalized form becomes its own canonical.
        # Title-case for display unless the surface already has internal caps
        # (acronyms / proper names extracted verbatim).
        canonical_name = surface_text.strip() if any(c.isupper() for c in surface_text[1:]) \
            else normalized.title()
        method = "normalized" if normalized != surface_text.strip().lower() else "identity"
        return self._build(canonical_name, surface_text, entity_type, method)

    def _build(self, canonical_name: str, surface_text: str, entity_type: str,
               method: str) -> ResolvedEntity:
        norm = normalize_surface(canonical_name)
        is_generic = norm in _TOO_GENERIC
        return ResolvedEntity(
            canonical_id=f"{entity_type}:{_slugify(canonical_name)}",
            canonical_name=canonical_name,
            surface_text=surface_text,
            entity_type=entity_type,
            resolution_method=method,
            is_generic=is_generic,
        )