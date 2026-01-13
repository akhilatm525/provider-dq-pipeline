
"""
ETL / standardization step:
- Loads raw CSV
- Applies consistent formatting (state, phone, names)
- Flags and removes obvious duplicates by email (keeps most recent record)
- Preserves an optional free-text notes field for issue triage (useful in ops/calls)
- Outputs cleaned dataset used for reporting
"""
from __future__ import annotations

import pandas as pd

def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def standardize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Basic string cleanup
    for c in ["first_name", "last_name", "city", "specialty", "vendor", "source_system"]:
        if c in out.columns:
            out[c] = out[c].astype(str).str.strip()

    # Standardize names: Title Case
    out["first_name"] = out["first_name"].astype(str).str.strip().str.title()
    out["last_name"] = out["last_name"].astype(str).str.strip().str.title()

    # Standardize email: lower
    out["email"] = out["email"].astype(str).str.strip().str.lower()

    # Standardize state: upper (2-letter)
    out["state"] = out["state"].astype(str).str.strip().str.upper()

    # Standardize phone: keep digits; format as ###-###-####
    digits = out["phone"].astype(str).str.replace(r"\D+", "", regex=True)
    out["phone"] = digits.where(digits.str.len() != 10, digits.str.replace(r"(\d{3})(\d{3})(\d{4})", r"\1-\2-\3", regex=True))

    # Clean NPI: 10 digits as string
    out["npi"] = out["npi"].astype(str).str.replace(r"\D+", "", regex=True)

    # strip + keep as-is (optional)
    if "account_notes" in out.columns:
        out["account_notes"] = out["account_notes"].astype("string").str.strip()

    # Ensure created_date is parseable for dedupe logic
    out["created_date"] = pd.to_datetime(out["created_date"], errors="coerce").dt.date.astype(str)

    # De-duplicate by email: keep most recently created record
    out = out.sort_values("created_date").drop_duplicates(subset=["email"], keep="last")

    # Keep columns in a clean order (include optional fields if present)
    cols = [
        "account_id","first_name","last_name","email","phone","npi",
        "specialty","address_line1","city","state","postal_code",
        "credentialing_license_expiry","credentialing_status","consent_to_contact",
        "source_system","vendor","created_date","account_notes"
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols]

def save_clean(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
