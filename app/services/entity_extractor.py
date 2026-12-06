"""Hybrid spaCy + pattern entity extraction tuned for RBI regulatory text.

Strategy:
1. spaCy ``en_core_web_lg`` statistical NER → PERSON, ORG, DATE, MONEY, GPE
2. An EntityRuler loaded with 60+ RBI-specific patterns runs *before* NER so
   regulatory codes win over generic ORG guesses (hyphenated codes like
   ``RBI-UCB`` are preserved intact via the tokenizer-safe patterns below).
3. Dependency parsing extracts subject-predicate-object triples around
   obligation verbs (MUST / SHALL / REQUIRE / ENSURE), with position-based
   directionality: verb-before-entity ⇒ entity is the obligation *object*;
   entity-before-verb ⇒ entity is the obligation *subject*.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import structlog

log = structlog.get_logger(__name__)

# ----------------------------------------------------------------------------
# RBI domain vocabulary (60+ patterns)
# ----------------------------------------------------------------------------

RBI_REGULATION_CODES = [
    "RBI-UCB", "RBI-NBFC", "RBI-KYC", "RBI-AML", "RBI-FEMA", "RBI-IRACP",
    "RBI-SBR", "RBI-LRM", "RBI-CRR", "RBI-SLR", "RBI-PSL", "RBI-DPSS",
    "RBI-IT", "RBI-CYBER", "RBI-OUTSOURCING", "RBI-FRAUD", "RBI-GOV",
    "RBI-CAPITAL", "RBI-EXPOSURE", "RBI-RESOLUTION", "RBI-DEPOSITS", "RBI-CARDS",
]

FINANCIAL_METRICS = [
    "CRAR", "NSFR", "LCR", "NPA", "SMA", "SMA-0", "SMA-1", "SMA-2",
    "Leverage Ratio", "Provision Coverage Ratio", "PCR", "Tier 1 Capital",
    "Tier 2 Capital", "CET1", "Risk Weighted Assets", "RWA", "CRR", "SLR",
    "MCLR", "Base Rate", "Repo Rate", "Reverse Repo Rate", "Bank Rate", "MSF",
]

ORGANIZATIONS = [
    "RBI", "Reserve Bank of India", "FIU-IND", "SEBI", "IRDA", "IRDAI",
    "NSE", "BSE", "NPCI", "NABARD", "SIDBI", "NHB", "CCIL", "CERSAI",
    "DICGC", "BBPS", "CIBIL", "Clearing Corporation",
]

REGULATORY_CODES = [
    "ANBC", "Adjusted Net Bank Credit", "NOF", "Net Owned Funds",
    "CRILC", "CKYCR", "Central KYC Registry", "UCIC", "LEI",
    "Legal Entity Identifier", "PAN", "CIN",
]

DIRECTIVES = [
    "KYC", "AML", "CFT", "CDD", "Customer Due Diligence", "EDD",
    "Enhanced Due Diligence", "STR", "Suspicious Transaction Report",
    "CTR", "Cash Transaction Report", "PMLA", "Re-KYC", "V-CIP",
]

FRAMEWORKS = [
    "Basel III", "Basel II", "SBR", "Scale Based Regulation", "IRACP",
    "ICAAP", "Stress Testing", "Pillar 1", "Pillar 2", "Pillar 3",
    "Standardised Approach", "IRB Approach", "PCA", "Prompt Corrective Action",
]

ENTITY_CLASSES = [
    "Scheduled Commercial Bank", "Urban Cooperative Bank", "UCB",
    "NBFC", "NBFC-ML", "NBFC-UL", "NBFC-BL", "Small Finance Bank",
    "Payments Bank", "Housing Finance Company", "HFC", "ARC",
    "Asset Reconstruction Company", "Primary Dealer", "Regional Rural Bank", "RRB",
]

OBLIGATION_VERBS = {"must", "shall", "require", "requires", "required", "ensure", "ensures", "mandate", "mandates", "comply"}

SECTION_RE = re.compile(r"\b(Section\s+\d+[A-Z]?(\(\d+\))?|Schedule\s+[IVX0-9]+|Appendix\s+[A-Z0-9]+|Para(graph)?\s+\d+(\.\d+)*|Chapter\s+[IVX0-9]+)\b")
DATE_IN_RE = re.compile(r"\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}\b")
CIRCULAR_RE = re.compile(r"\b(?:RBI/\d{4}-\d{2,4}/\d+|DBR|DOR|DBOD|DNBR|DPSS|DCM)\.?[A-Za-z]*\.?(?:No\.)?\s*[\w./()-]*\d[\w./()-]*\b")

_PATTERN_GROUPS: list[tuple[str, list[str]]] = [
    ("REGULATION", RBI_REGULATION_CODES),
    ("FINANCIAL_METRIC", FINANCIAL_METRICS),
    ("ORGANIZATION", ORGANIZATIONS),
    ("REGULATORY_CODE", REGULATORY_CODES),
    ("DIRECTIVE", DIRECTIVES),
    ("FRAMEWORK", FRAMEWORKS),
    ("REGULATED_ENTITY", ENTITY_CLASSES),
]


@dataclass
class ExtractedEntityData:
    surface_text: str
    normalized_text: str
    entity_type: str
    confidence: float
    start_char: int
    end_char: int
    context_sentence: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ObligationTriple:
    subject: str
    predicate: str
    obj: str
    sentence: str
    directionality: str  # subject_of_obligation | object_of_obligation
    confidence: float = 0.6


class EntityExtractor:
    """Lazy-loads spaCy so the API process never pays the model cost."""

    _nlp = None

    @classmethod
    def _get_nlp(cls):
        if cls._nlp is None:
            import spacy

            try:
                nlp = spacy.load("en_core_web_lg")
            except OSError:
                log.warning("spacy.model_missing_falling_back_to_blank",
                            hint="rebuild image — model must install in builder stage as root")
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")

            ruler = nlp.add_pipe(
                "entity_ruler",
                before="ner" if "ner" in nlp.pipe_names else None,
                config={"overwrite_ents": True},
            )
            patterns = []
            for label, terms in _PATTERN_GROUPS:
                for term in terms:
                    # Token pattern keeps hyphenated codes (RBI-UCB) intact and
                    # is case-insensitive on multiword phrases.
                    if "-" in term and " " not in term:
                        # Hyphenated code (RBI-UCB). spaCy's tokenizer may keep
                        # it whole or split on the hyphen — register both forms
                        # so the code is matched intact, never fragmented.
                        patterns.append({"label": label, "pattern": term})
                        split_toks: list[dict] = []
                        parts = term.split("-")
                        for i, part in enumerate(parts):
                            split_toks.append({"LOWER": part.lower()})
                            if i < len(parts) - 1:
                                split_toks.append({"ORTH": "-"})
                        patterns.append({"label": label, "pattern": split_toks})
                    else:
                        toks = [{"LOWER": t.lower()} for t in term.split() if t]
                        patterns.append({"label": label, "pattern": toks})
            ruler.add_patterns(patterns)
            cls._nlp = nlp
            log.info("spacy.loaded", patterns=len(patterns), pipes=nlp.pipe_names)
        return cls._nlp

    # ------------------------------------------------------------------ API
    def extract(self, text: str) -> tuple[list[ExtractedEntityData], list[ObligationTriple]]:
        nlp = self._get_nlp()
        doc = nlp(text[:1_000_000])
        entities: list[ExtractedEntityData] = []
        seen: set[tuple[str, int]] = set()

        for ent in doc.ents:
            key = (ent.text.lower(), ent.start_char)
            if key in seen:
                continue
            seen.add(key)
            is_pattern = ent.label_ in {g[0] for g in _PATTERN_GROUPS}
            entities.append(ExtractedEntityData(
                surface_text=ent.text,
                normalized_text=self._normalize(ent.text),
                entity_type=ent.label_ if is_pattern else self._map_spacy_label(ent.label_),
                confidence=0.95 if is_pattern else 0.75,
                start_char=ent.start_char,
                end_char=ent.end_char,
                context_sentence=ent.sent.text.strip()[:500] if ent.sent else "",
            ))

        # Regex sweeps the model can't learn: section refs, circular numbers, dates
        for regex, label, conf in (
            (SECTION_RE, "SECTION_REFERENCE", 0.9),
            (CIRCULAR_RE, "CIRCULAR_REFERENCE", 0.85),
            (DATE_IN_RE, "REGULATORY_DATE", 0.9),
        ):
            for m in regex.finditer(text):
                key = (m.group(0).lower(), m.start())
                if key in seen:
                    continue
                seen.add(key)
                entities.append(ExtractedEntityData(
                    surface_text=m.group(0),
                    normalized_text=self._normalize(m.group(0)),
                    entity_type=label,
                    confidence=conf,
                    start_char=m.start(),
                    end_char=m.end(),
                ))

        triples = self._extract_obligations(doc)
        return entities, triples

    def _extract_obligations(self, doc) -> list[ObligationTriple]:
        """Position-based directionality around obligation verbs, with a
        confidence score per the KG best-practice review (§4):
          - base 0.5 for an explicit obligation verb being present at all
          - +0.2 if BOTH subject and object resolve (vs. one being
            'UNSPECIFIED') — a complete triple is more trustworthy
          - +0.15 if the resolved entity came from our high-precision
            pattern groups (REGULATION/REGULATED_ENTITY/etc., confidence
            0.95) rather than generic statistical NER (confidence 0.75)
          - capped at 0.95
        """
        triples: list[ObligationTriple] = []
        pattern_labels = {g[0] for g in _PATTERN_GROUPS}
        for sent in doc.sents:
            verbs = [t for t in sent if t.lemma_.lower() in OBLIGATION_VERBS]
            if not verbs:
                continue
            ents_in_sent = [e for e in doc.ents if e.sent == sent]
            for verb in verbs:
                before = [e for e in ents_in_sent if e.end_char <= verb.idx]
                after = [e for e in ents_in_sent if e.start_char >= verb.idx + len(verb.text)]
                subj_ent = before[-1] if before else None
                obj_ent = after[0] if after else None
                subj = subj_ent.text if subj_ent else None
                obj = obj_ent.text if obj_ent else None
                if not (subj or obj):
                    continue

                confidence = 0.5
                if subj and obj:
                    confidence += 0.2
                for ent in (subj_ent, obj_ent):
                    if ent is not None and ent.label_ in pattern_labels:
                        confidence += 0.15
                        break
                confidence = min(confidence, 0.95)

                triples.append(ObligationTriple(
                    subject=subj or "UNSPECIFIED",
                    predicate=verb.lemma_.upper(),
                    obj=obj or "UNSPECIFIED",
                    sentence=sent.text.strip()[:500],
                    directionality="subject_of_obligation" if subj else "object_of_obligation",
                    confidence=confidence,
                ))
        return triples

    # Keyword → category mapping. Real RBI documents never contain our
    # internal codes ("RBI-KYC"), so detection works on domain keywords.
    REGULATION_KEYWORDS: dict[str, tuple[str, ...]] = {
        "RBI-UCB": ("urban co-operative bank", "urban cooperative bank", "primary (urban) co-operative", "ucb"),
        "RBI-NBFC": ("non-banking financial company", "non banking financial company", "nbfc"),
        "RBI-KYC": ("know your customer", "kyc", "customer due diligence", "officially valid document", "ckycr"),
        "RBI-AML": ("anti-money laundering", "anti money laundering", "money laundering", "pmla",
                    "suspicious transaction", "fiu-ind", "counter financing of terrorism", "cft"),
        "RBI-FEMA": ("foreign exchange management act", "fema", "external commercial borrowing",
                     "liberalised remittance scheme"),
        "RBI-IRACP": ("income recognition", "asset classification", "provisioning norms",
                      "non-performing asset", "npa", "iracp"),
        "RBI-SBR": ("scale based regulation", "scale-based regulation", "upper layer", "middle layer nbfc"),
        "RBI-LRM": ("liquidity risk management", "liquidity coverage ratio", "net stable funding ratio",
                    "lcr", "nsfr"),
        "RBI-CRR": ("cash reserve ratio", "crr"),
        "RBI-SLR": ("statutory liquidity ratio", "slr"),
        "RBI-PSL": ("priority sector lending", "priority sector", "pslc", "adjusted net bank credit", "anbc"),
        "RBI-DPSS": ("payment and settlement", "payment system", "prepaid payment instrument",
                     "payment aggregator", "ppi"),
        "RBI-IT": ("information technology governance", "it governance", "it outsourcing",
                   "information technology framework"),
        "RBI-CYBER": ("cyber security", "cybersecurity", "cyber resilience", "security operations centre"),
        "RBI-OUTSOURCING": ("outsourcing of financial services", "outsourcing", "service provider due diligence"),
        "RBI-FRAUD": ("fraud risk", "frauds classification", "red flagged account", "fraud monitoring"),
        "RBI-GOV": ("corporate governance", "fit and proper", "board of directors", "remuneration of"),
        "RBI-CAPITAL": ("capital adequacy", "basel iii", "crar", "tier 1 capital", "cet1",
                        "capital to risk weighted assets"),
        "RBI-EXPOSURE": ("large exposures framework", "large exposure", "single borrower",
                         "group borrower", "concentration of credit"),
        "RBI-RESOLUTION": ("resolution of stressed assets", "prudential framework for resolution",
                           "inter-creditor agreement", "resolution plan"),
        "RBI-DEPOSITS": ("interest rate on deposits", "deposit accounts", "premature withdrawal",
                         "term deposit"),
        "RBI-CARDS": ("credit card", "debit card", "card issuance", "co-branded card"),
    }

    def detect_regulation_codes(self, text: str) -> list[str]:
        """Map raw document text to internal regulation category codes.

        Matches both the literal internal code (useful for our own metadata)
        and domain keywords (what actual RBI PDFs contain). Short acronyms
        are matched on word boundaries to avoid false positives.
        """
        found: set[str] = set()
        upper = text.upper()
        lower = text.lower()
        for code in RBI_REGULATION_CODES:
            if code in upper:
                found.add(code)
        for code, keywords in self.REGULATION_KEYWORDS.items():
            for kw in keywords:
                if len(kw) <= 5:  # acronyms: require word boundary
                    if re.search(rf"\b{re.escape(kw)}\b", lower):
                        found.add(code)
                        break
                elif kw in lower:
                    found.add(code)
                    break
        return sorted(found)

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    @staticmethod
    def _map_spacy_label(label: str) -> str:
        return {
            "ORG": "ORGANIZATION",
            # Titles like "Chief Compliance Officer" / "the Managing Director"
            # are roles, not named individuals — real RBI master directions
            # almost never name actual people. Reclassify rather than create
            # PERSON nodes (KG best-practice review, entity modeling §1).
            "PERSON": "ROLE",
            "DATE": "DATE",
            "MONEY": "MONETARY_AMOUNT",
            "GPE": "LOCATION",
            "LAW": "REGULATION",
            "PERCENT": "PERCENTAGE",
            "CARDINAL": "CARDINAL",
            "ORDINAL": "ORDINAL",
            "QUANTITY": "QUANTITY",
            "TIME": "TIME",
        }.get(label, label)
