
"""Reporting module.

Generates operational KPIs, credentialing alerts, trend tables, and charts.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import pandas as pd

def build_operational_kpis(df_clean: pd.DataFrame) -> pd.DataFrame:
    today = date.today()

    total = len(df_clean)
    consent_rate = (df_clean["consent_to_contact"] == True).mean() if total else 0

    # Credentialing status derived from expiry date
    exp = pd.to_datetime(df_clean["credentialing_license_expiry"], errors="coerce").dt.date
    valid_rate = (exp >= today).mean() if total else 0
    expired_rate = (exp < today).mean() if total else 0

    # Duplicates (post-clean should be low)
    dup_email_rate = df_clean.duplicated(subset=["email"]).mean() if total else 0

    return pd.DataFrame([{
        "total_accounts": total,
        "consent_rate": round(float(consent_rate), 3),
        "valid_license_rate": round(float(valid_rate), 3),
        "expired_license_rate": round(float(expired_rate), 3),
        "duplicate_email_rate": round(float(dup_email_rate), 3),
        "run_date": str(today)
    }])

def build_credentialing_alerts(df_clean: pd.DataFrame, days: int = 60) -> pd.DataFrame:
    today = date.today()
    exp = pd.to_datetime(df_clean["credentialing_license_expiry"], errors="coerce").dt.date

    out = df_clean[["account_id","first_name","last_name","email","npi","specialty","state","source_system","credentialing_license_expiry"]].copy()
    out["expiry_date"] = exp

    out = out.dropna(subset=["expiry_date"])
    out["days_to_expiry"] = (out["expiry_date"] - today).apply(lambda d: d.days)

    out = out[out["days_to_expiry"] <= days].copy()
    out["alert_type"] = "Expiring Soon"
    out.loc[out["days_to_expiry"] < 0, "alert_type"] = "Expired"

    out = out.drop(columns=["expiry_date"])
    return out.sort_values(["alert_type","credentialing_license_expiry"], ascending=[True, True])

def segmentation_tables(df_clean: pd.DataFrame) -> dict:
    # Count by state & specialty
    by_state = df_clean.groupby("state").size().reset_index(name="accounts").sort_values("accounts", ascending=False)
    by_specialty = df_clean.groupby("specialty").size().reset_index(name="accounts").sort_values("accounts", ascending=False)

    # Monthly trend
    tmp = df_clean.copy()
    tmp["created_month"] = pd.to_datetime(tmp["created_date"], errors="coerce").dt.to_period("M").astype(str)
    trend = tmp.groupby("created_month").size().reset_index(name="new_accounts").sort_values("created_month")

    return {"accounts_by_state": by_state, "accounts_by_specialty": by_specialty, "new_accounts_trend": trend}

def notes_triage(df_clean: pd.DataFrame) -> dict:
    """Lightweight text analytics: useful to demonstrate practical triage of ops/customer notes."""
    if "account_notes" not in df_clean.columns:
        return {}

    notes = df_clean[["account_id","account_notes"]].copy()
    notes["account_notes"] = notes["account_notes"].astype("string")
    notes = notes.dropna(subset=["account_notes"])
    if notes.empty:
        return {}

    # keywordd flags 
    text = notes["account_notes"].str.lower()
    notes["flag_compliance"] = text.str.contains(r"expired|compliance|hold", regex=True)
    notes["flag_duplicate"] = text.str.contains(r"duplicate|merge", regex=True)
    notes["flag_contact"] = text.str.contains(r"phone|email|consent|contact", regex=True)
    notes["flag_address"] = text.str.contains(r"address|mail", regex=True)
    notes["flag_urgent"] = text.str.contains(r"urgent|escalation", regex=True)

    flags_out = notes.sort_values(["flag_compliance","flag_duplicate","flag_urgent"], ascending=False)

    # top terms (TF-IDF) 
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words="english", max_features=30)
        X = vec.fit_transform(notes["account_notes"].fillna(""))
        terms = vec.get_feature_names_out()
        scores = X.mean(axis=0).A1
        top_terms = pd.DataFrame({"term": terms, "tfidf_mean": scores}).sort_values("tfidf_mean", ascending=False)
    except Exception:
        top_terms = pd.DataFrame()

    return {"notes_flags": flags_out, "notes_top_terms": top_terms}

def build_figures(df_clean: pd.DataFrame, out_dir: str) -> list[str]:
    """Generate quick PNGs (helps for video + reviewer glance)."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return []

    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1) Accounts by source system
    if "source_system" in df_clean.columns:
        counts = df_clean["source_system"].value_counts()
        fig = plt.figure()
        counts.plot(kind="bar")
        plt.title("Accounts by Source System")
        plt.xlabel("Source System")
        plt.ylabel("Accounts")
        fp = outp / "accounts_by_source_system.png"
        fig.savefig(fp, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(fp))

    # 2) Credentialing status (derived from expiry date)
    exp = pd.to_datetime(df_clean["credentialing_license_expiry"], errors="coerce").dt.date
    today = date.today()
    status = pd.Series(["Valid" if (d is not pd.NaT and d >= today) else "Expired" for d in exp], name="license_status")
    counts2 = status.value_counts()
    fig = plt.figure()
    counts2.plot(kind="bar")
    plt.title("License Status (Derived)")
    plt.xlabel("Status")
    plt.ylabel("Accounts")
    fp = outp / "license_status.png"
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(fp))

    # 3) New accounts trend
    tmp = df_clean.copy()
    tmp["created_month"] = pd.to_datetime(tmp["created_date"], errors="coerce").dt.to_period("M").astype(str)
    trend = tmp.groupby("created_month").size()
    fig = plt.figure()
    trend.plot(kind="line", marker="o")
    plt.title("New Accounts Trend (Monthly)")
    plt.xlabel("Month")
    plt.ylabel("New Accounts")
    fp = outp / "new_accounts_trend.png"
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(fp))

    return saved
