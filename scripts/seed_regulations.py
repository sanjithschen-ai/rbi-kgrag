#!/usr/bin/env python
"""Seed the `regulations` table with the 22 RBI regulation categories.

Idempotent — uses ON CONFLICT (code) DO UPDATE, safe to re-run.

Usage (from host, stack running):
    python scripts/seed_regulations.py
"""
from __future__ import annotations

import os
import uuid

import psycopg2

PG_HOST = os.getenv("KGRAG_PG_HOST", "127.0.0.1")  # IPv4 on purpose
PG_PORT = int(os.getenv("KGRAG_PG_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "kgrag_db")
PG_USER = os.getenv("POSTGRES_USER", "kgrag_user")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "kgrag_password_dev")

# code, title, category, description
REGULATIONS: list[tuple[str, str, str, str]] = [
    ("RBI-UCB", "Urban Co-operative Banks — Master Directions", "Co-operative Banking",
     "Prudential norms, governance and operations of primary (urban) co-operative banks."),
    ("RBI-NBFC", "NBFC Scale Based Regulation & Master Directions", "Non-Banking Finance",
     "Regulatory framework for Non-Banking Financial Companies including SBR layers."),
    ("RBI-KYC", "Know Your Customer (KYC) Direction, 2016", "Customer Compliance",
     "Customer identification, due diligence, periodic updation and CKYCR obligations."),
    ("RBI-AML", "Anti-Money Laundering / PMLA Obligations", "Customer Compliance",
     "AML/CFT obligations: monitoring, STR/CTR reporting to FIU-IND, record keeping."),
    ("RBI-FEMA", "Foreign Exchange Management Act Directions", "Foreign Exchange",
     "FEMA master directions covering ECB, exports/imports, LRS and forex exposure."),
    ("RBI-IRACP", "Income Recognition, Asset Classification & Provisioning", "Prudential Norms",
     "IRACP norms: NPA recognition, SMA classification and provisioning requirements."),
    ("RBI-SBR", "Scale Based Regulation Framework", "Non-Banking Finance",
     "Layered regulatory structure for NBFCs (Base, Middle, Upper, Top layers)."),
    ("RBI-LRM", "Liquidity Risk Management Framework", "Risk Management",
     "LCR, NSFR, liquidity buffers and intraday liquidity management norms."),
    ("RBI-CRR", "Cash Reserve Ratio Requirements", "Reserve Requirements",
     "Maintenance of CRR with the Reserve Bank under the RBI Act."),
    ("RBI-SLR", "Statutory Liquidity Ratio Requirements", "Reserve Requirements",
     "Maintenance of SLR in approved securities under the Banking Regulation Act."),
    ("RBI-PSL", "Priority Sector Lending — Targets & Classification", "Credit",
     "PSL targets, ANBC computation, PSLC trading and categorisation rules."),
    ("RBI-DPSS", "Payment & Settlement Systems Directions", "Payments",
     "Payment system authorisation, PPIs, payment aggregators and settlement norms."),
    ("RBI-IT", "Information Technology Governance & Controls", "Technology Risk",
     "IT governance, infrastructure, audit and outsourcing of IT services."),
    ("RBI-CYBER", "Cyber Security Framework for Banks", "Technology Risk",
     "Cyber resilience, SOC requirements, incident reporting and baseline controls."),
    ("RBI-OUTSOURCING", "Managing Risks in Outsourcing", "Operational Risk",
     "Due diligence, material outsourcing and risk management of outsourced services."),
    ("RBI-FRAUD", "Fraud Risk Management & Classification", "Operational Risk",
     "Fraud classification, reporting timelines, RFA accounts and staff accountability."),
    ("RBI-GOV", "Corporate Governance in Banks", "Governance",
     "Board composition, committees, fit-and-proper criteria and compensation norms."),
    ("RBI-CAPITAL", "Capital Adequacy — Basel III Framework", "Prudential Norms",
     "CRAR, CET1, Tier 1/2 capital, capital conservation buffer and leverage ratio."),
    ("RBI-EXPOSURE", "Large Exposures & Credit Concentration Norms", "Credit",
     "Single/group borrower limits, large exposure framework and concentration risk."),
    ("RBI-RESOLUTION", "Resolution of Stressed Assets Framework", "Prudential Norms",
     "Prudential framework for resolution of stressed assets, ICA and review periods."),
    ("RBI-DEPOSITS", "Interest Rate on Deposits & Deposit Accounts", "Deposits",
     "Directions on deposit interest rates, premature withdrawal and account conduct."),
    ("RBI-CARDS", "Credit Card & Debit Card Issuance Directions", "Payments",
     "Card issuance, billing, closure timelines, and customer protection norms."),
]


def main() -> None:
    conn = psycopg2.connect(
        host=PG_HOST, port=PG_PORT, dbname=PG_DB,
        user=PG_USER, password=PG_PASSWORD, connect_timeout=10,
    )
    with conn, conn.cursor() as cur:
        for code, title, category, description in REGULATIONS:
            cur.execute(
                """
                INSERT INTO regulations (id, code, title, category, description, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, now(), now())
                ON CONFLICT (code) DO UPDATE
                    SET title = EXCLUDED.title,
                        category = EXCLUDED.category,
                        description = EXCLUDED.description,
                        updated_at = now()
                """,
                (str(uuid.uuid4()), code, title, category, description),
            )
    conn.close()
    print(f"Seeded/updated {len(REGULATIONS)} regulation categories.")


if __name__ == "__main__":
    main()
