"""RBI Obligation Registry.

Dataclass-based (no raw strings floating around), versioned by RBI circular
reference, with severity levels and cross-references between related
obligations (e.g., KYC ↔ AML). Extend per regulation category; a starter set
covering RBI-KYC / RBI-AML / RBI-IRACP / RBI-NBFC / RBI-UCB ships below.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass


class Severity(str, enum.Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass(frozen=True)
class Obligation:
    obligation_id: str
    regulation_code: str
    text: str
    severity: Severity
    circular_reference: str            # versioning anchor, e.g. RBI/2023-24/93
    related_obligations: tuple[str, ...] = ()
    sample_query: str = ""             # quick implementation-evidence probe
    tags: tuple[str, ...] = ()


REGISTRY: dict[str, Obligation] = {}


def _register(*obligations: Obligation) -> None:
    for o in obligations:
        REGISTRY[o.obligation_id] = o


_register(
    # ------------------------------------------------------------ RBI-KYC
    Obligation(
        obligation_id="KYC-001",
        regulation_code="RBI-KYC",
        text="Regulated entities shall carry out Customer Due Diligence (CDD) at the time of commencement of an account-based relationship.",
        severity=Severity.CRITICAL,
        circular_reference="RBI Master Direction - KYC Direction, 2016 (updated)",
        related_obligations=("AML-001", "KYC-002"),
        sample_query="customer due diligence at account opening",
        tags=("CDD", "onboarding"),
    ),
    Obligation(
        obligation_id="KYC-002",
        regulation_code="RBI-KYC",
        text="Periodic updation of KYC (Re-KYC) shall be carried out at least once every two years for high risk, eight years for medium risk and ten years for low risk customers.",
        severity=Severity.HIGH,
        circular_reference="RBI Master Direction - KYC Direction, 2016, Para 38",
        related_obligations=("KYC-001",),
        sample_query="periodic KYC updation risk based frequency",
        tags=("Re-KYC", "risk-categorisation"),
    ),
    Obligation(
        obligation_id="KYC-003",
        regulation_code="RBI-KYC",
        text="KYC records of customers shall be uploaded to the Central KYC Records Registry (CKYCR) within the prescribed timelines.",
        severity=Severity.HIGH,
        circular_reference="RBI Master Direction - KYC Direction, 2016, Para 56",
        related_obligations=("KYC-001",),
        sample_query="CKYCR upload customer records",
        tags=("CKYCR",),
    ),
    Obligation(
        obligation_id="KYC-004",
        regulation_code="RBI-KYC",
        text="Video-based Customer Identification Process (V-CIP) infrastructure, where used, shall comply with the prescribed security and audit requirements.",
        severity=Severity.MEDIUM,
        circular_reference="RBI Master Direction - KYC Direction, 2016, Para 18",
        sample_query="video customer identification V-CIP requirements",
        tags=("V-CIP",),
    ),
    # ------------------------------------------------------------ RBI-AML
    Obligation(
        obligation_id="AML-001",
        regulation_code="RBI-AML",
        text="Suspicious Transaction Reports (STRs) shall be furnished to FIU-IND within 7 working days of arriving at a conclusion that a transaction is suspicious.",
        severity=Severity.CRITICAL,
        circular_reference="PMLA Rules / RBI Master Direction - KYC, Chapter IX",
        related_obligations=("KYC-001", "AML-002"),
        sample_query="suspicious transaction report FIU-IND seven days",
        tags=("STR", "FIU-IND"),
    ),
    Obligation(
        obligation_id="AML-002",
        regulation_code="RBI-AML",
        text="Cash Transaction Reports (CTRs) for all cash transactions above ₹10 lakh shall be submitted to FIU-IND by the 15th of the succeeding month.",
        severity=Severity.HIGH,
        circular_reference="PMLA Rules, Rule 3",
        related_obligations=("AML-001",),
        sample_query="cash transaction report ten lakh monthly FIU",
        tags=("CTR",),
    ),
    Obligation(
        obligation_id="AML-003",
        regulation_code="RBI-AML",
        text="Records of transactions shall be preserved for at least five years from the date of transaction.",
        severity=Severity.MEDIUM,
        circular_reference="PMLA Section 12 / RBI Master Direction - KYC, Para 46",
        sample_query="record retention five years transactions",
        tags=("record-keeping",),
    ),
    # ---------------------------------------------------------- RBI-IRACP
    Obligation(
        obligation_id="IRACP-001",
        regulation_code="RBI-IRACP",
        text="An asset shall be classified as NPA where interest and/or instalment of principal remains overdue for more than 90 days.",
        severity=Severity.CRITICAL,
        circular_reference="RBI Master Circular - IRACP Norms",
        related_obligations=("IRACP-002",),
        sample_query="NPA classification 90 days overdue",
        tags=("NPA",),
    ),
    Obligation(
        obligation_id="IRACP-002",
        regulation_code="RBI-IRACP",
        text="Borrower accounts shall be flagged as SMA-0/1/2 based on days past due and reported to CRILC weekly for exposures of ₹5 crore and above.",
        severity=Severity.HIGH,
        circular_reference="RBI/2021-22/125 DOR.STR.REC.68",
        related_obligations=("IRACP-001",),
        sample_query="SMA classification CRILC reporting five crore",
        tags=("SMA", "CRILC"),
    ),
    # ----------------------------------------------------------- RBI-NBFC
    Obligation(
        obligation_id="NBFC-001",
        regulation_code="RBI-NBFC",
        text="NBFCs shall maintain minimum Net Owned Funds (NOF) as prescribed for their layer under the Scale Based Regulation framework.",
        severity=Severity.CRITICAL,
        circular_reference="RBI Scale Based Regulation (SBR) Framework, 2021",
        related_obligations=("NBFC-002",),
        sample_query="net owned funds minimum NOF requirement",
        tags=("NOF", "SBR"),
    ),
    Obligation(
        obligation_id="NBFC-002",
        regulation_code="RBI-NBFC",
        text="NBFCs in the Middle and Upper layers shall maintain a minimum CRAR of 15 percent of aggregate risk weighted assets.",
        severity=Severity.CRITICAL,
        circular_reference="RBI Master Direction - NBFC SBR Directions, 2023",
        related_obligations=("NBFC-001",),
        sample_query="CRAR fifteen percent risk weighted assets NBFC",
        tags=("CRAR",),
    ),
    # ------------------------------------------------------------ RBI-UCB
    Obligation(
        obligation_id="UCB-001",
        regulation_code="RBI-UCB",
        text="Urban Cooperative Banks shall maintain CRAR as per the glide path prescribed for their tier under the revised regulatory framework.",
        severity=Severity.CRITICAL,
        circular_reference="RBI/2022-23/91 DOR.CAP.REC.No.86",
        sample_query="UCB CRAR glide path tier",
        tags=("CRAR", "UCB"),
    ),
    Obligation(
        obligation_id="UCB-002",
        regulation_code="RBI-UCB",
        text="UCBs shall adhere to individual and group exposure ceilings linked to their Tier-I capital.",
        severity=Severity.HIGH,
        circular_reference="RBI/2019-20/171 DOR (PCB).BPD.Cir No.10",
        sample_query="exposure ceiling tier one capital single borrower",
        tags=("exposure",),
    ),
)


def obligations_for(regulation_codes: list[str]) -> list[Obligation]:
    codes = set(regulation_codes)
    return [o for o in REGISTRY.values() if o.regulation_code in codes]
