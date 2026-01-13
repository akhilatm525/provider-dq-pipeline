"""Data quality validation rules.

Checks for:
- missing required fields
- duplicates
- invalid formats (email/phone/IDs)
- invalid dates
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import re

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

VALID_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
    "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC"
}

REQUIRED_COLUMNS = [
    "account_id","first_name","last_name","email","phone","npi",
    "specialty","address_line1","city","state","postal_code",
    "credentialing_license_expiry","consent_to_contact","source_system",
    "vendor","created_date"
]

@dataclass
class DQIssue:
    rule: str
    severity: str  # "HIGH" | "MED" | "LOW"
    row_count: int
    example_ids: str  # pipe-delimited account_ids (small sample)


def _safe_examples(df: pd.DataFrame, mask: pd.Series, n: int = 5) -> str:
    ids = df.loc[mask, "account_id"].astype(str).head(n).tolist()
    return "|".join(ids)


def validate_schema(df: pd.DataFrame) -> List[DQIssue]:
    issues: List[DQIssue] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        issues.append(DQIssue(
            rule=f"Missing required columns: {missing}",
            severity="HIGH",
            row_count=len(missing),
            example_ids=""
        ))
    return issues


def validate_required_fields(df: pd.DataFrame) -> List[DQIssue]:
    issues: List[DQIssue] = []
    for col in ["account_id","first_name","last_name","email","state","created_date"]:
        mask = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if mask.any():
            issues.append(DQIssue(
                rule=f"Required field missing/blank: {col}",
                severity="HIGH",
                row_count=int(mask.sum()),
                example_ids=_safe_examples(df, mask)
            ))
    return issues


def validate_email(df: pd.DataFrame) -> List[DQIssue]:
    mask = ~df["email"].astype(str).str.match(EMAIL_RE)
    if mask.any():
        return [DQIssue(
            rule="Invalid email format",
            severity="HIGH",
            row_count=int(mask.sum()),
            example_ids=_safe_examples(df, mask)
        )]
    return []


def validate_state(df: pd.DataFrame) -> List[DQIssue]:
    st = df["state"].astype(str).str.upper().str.strip()
    mask = ~st.isin(VALID_STATES)
    if mask.any():
        return [DQIssue(
            rule="Invalid US state code (expected 2-letter code)",
            severity="MED",
            row_count=int(mask.sum()),
            example_ids=_safe_examples(df, mask)
        )]
    return []


def validate_phone(df: pd.DataFrame) -> List[DQIssue]:
    # Accept digits with optional separators; require 10 digits.
    digits = df["phone"].astype(str).str.replace(r"\D", "", regex=True)
    mask = digits.str.len() != 10
    if mask.any():
        return [DQIssue(
            rule="Phone not 10 digits after normalization",
            severity="MED",
            row_count=int(mask.sum()),
            example_ids=_safe_examples(df, mask)
        )]
    return []


def validate_npi(df: pd.DataFrame) -> List[DQIssue]:
    npi = df["npi"].astype(str)
    mask = ~npi.str.fullmatch(r"\d{10}")
    if mask.any():
        return [DQIssue(
            rule="NPI invalid (expected 10 digits)",
            severity="MED",
            row_count=int(mask.sum()),
            example_ids=_safe_examples(df, mask)
        )]
    return []


def validate_duplicates(df: pd.DataFrame) -> List[DQIssue]:
    issues: List[DQIssue] = []

    dupe_account = df["account_id"].astype(str).duplicated(keep=False)
    if dupe_account.any():
        issues.append(DQIssue(
            rule="Duplicate account_id",
            severity="HIGH",
            row_count=int(dupe_account.sum()),
            example_ids=_safe_examples(df, dupe_account)
        ))

    dupe_email = df["email"].astype(str).str.lower().duplicated(keep=False)
    if dupe_email.any():
        issues.append(DQIssue(
            rule="Potential duplicate accounts by email",
            severity="HIGH",
            row_count=int(dupe_email.sum()),
            example_ids=_safe_examples(df, dupe_email)
        ))

    return issues


def validate_credentialing(df: pd.DataFrame) -> List[DQIssue]:
    issues: List[DQIssue] = []

    # Missing expiry
    miss = df["credentialing_license_expiry"].isna() | (df["credentialing_license_expiry"].astype(str).str.strip()=="")
    if miss.any():
        issues.append(DQIssue(
            rule="Credentialing license expiry missing",
            severity="HIGH",
            row_count=int(miss.sum()),
            example_ids=_safe_examples(df, miss)
        ))

    # Expired
    exp = pd.to_datetime(df["credentialing_license_expiry"], errors="coerce").dt.date
    bad_parse = exp.isna()
    if bad_parse.any():
        issues.append(DQIssue(
            rule="Credentialing license expiry not parseable as date",
            severity="MED",
            row_count=int(bad_parse.sum()),
            example_ids=_safe_examples(df, bad_parse)
        ))
    else:
        expired = exp < date.today()
        if expired.any():
            issues.append(DQIssue(
                rule="Credentialing license expired",
                severity="HIGH",
                row_count=int(expired.sum()),
                example_ids=_safe_examples(df, expired)
            ))

    return issues


def run_all_checks(df: pd.DataFrame) -> pd.DataFrame:
    all_issues: List[DQIssue] = []
    all_issues += validate_schema(df)
    all_issues += validate_required_fields(df)
    # If schema is broken, stop early
    if any(i.severity=="HIGH" and i.rule.startswith("Missing required columns") for i in all_issues):
        return pd.DataFrame([i.__dict__ for i in all_issues])

    all_issues += validate_email(df)
    all_issues += validate_state(df)
    all_issues += validate_phone(df)
    all_issues += validate_npi(df)
    all_issues += validate_duplicates(df)
    all_issues += validate_credentialing(df)

    report = pd.DataFrame([i.__dict__ for i in all_issues]).sort_values(
        ["severity","row_count"], ascending=[True, False]
    )
    return report.reset_index(drop=True)


# Backward-compatible helper name (used by pipeline runner)

def generate_dq_report(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a data-quality report (alias for run_all_checks)."""
    return run_all_checks(df)
