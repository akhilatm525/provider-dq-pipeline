"""Trains a simple logistic regression model to flag credentialing risk.

Output:
- model metrics (AUC / precision / recall)
- confusion matrix
- model coefficients
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

RISK_LABELS = {"Expired", "ExpiringSoon"}


def _feature_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Build a simple feature set from cleaned account data."""
    x = df.copy()

    # Basic DQ-inspired features
    x["is_email_missing"] = x["email"].isna() | (x["email"].astype(str).str.strip() == "")
    x["is_phone_missing"] = x["phone"].isna() | (x["phone"].astype(str).str.strip() == "")
    x["is_npi_missing"] = x["npi"].isna()

    # NPI length check (10 digits is typical)
    npi_str = x["npi"].fillna("").astype(str).str.replace(r"\D", "", regex=True)
    x["npi_len"] = npi_str.str.len().clip(0, 20)

    # Deterministic time feature (created vs expiry)
    exp = pd.to_datetime(x["credentialing_license_expiry"], errors="coerce")
    created = pd.to_datetime(x["created_date"], errors="coerce")
    x["days_between_created_and_expiry"] = (exp - created).dt.days

    # Target: credentialing risk
    y = x["credentialing_status"].isin(RISK_LABELS).astype(int)

    features = pd.DataFrame({
        "state": x["state"],
        "specialty": x["specialty"],
        "source_system": x["source_system"],
        "vendor": x["vendor"],
        "consent_to_contact": x["consent_to_contact"],
        "is_email_missing": x["is_email_missing"],
        "is_phone_missing": x["is_phone_missing"],
        "is_npi_missing": x["is_npi_missing"],
        "npi_len": x["npi_len"],
        "days_between_created_and_expiry": x["days_between_created_and_expiry"],
    })

    # Cast bools to int for sklearn compatibility
    for c in ["consent_to_contact", "is_email_missing", "is_phone_missing", "is_npi_missing"]:
        features[c] = features[c].astype("Int64")

    return features, y


@dataclass
class ModelArtifacts:
    pipeline: Pipeline
    metrics: pd.DataFrame
    coefficients: pd.DataFrame
    confusion: pd.DataFrame


def train_credentialing_risk_model(df_clean: pd.DataFrame, outputs_dir: str | Path) -> ModelArtifacts:
    """Train logistic regression model; save artifacts into outputs."""
    outputs = Path(outputs_dir)
    outputs.mkdir(parents=True, exist_ok=True)

    X, y = _feature_frame(df_clean)

    cat_cols = ["state", "specialty", "source_system", "vendor"]
    num_cols = ["consent_to_contact", "is_email_missing", "is_phone_missing", "is_npi_missing", "npi_len", "days_between_created_and_expiry"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]), num_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = float(roc_auc_score(y_test, proba))
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)

    metrics = pd.DataFrame({
        "metric": ["roc_auc", "precision_risk", "recall_risk", "f1_risk", "support_risk"],
        "value": [
            auc,
            float(report.get("1", {}).get("precision", np.nan)),
            float(report.get("1", {}).get("recall", np.nan)),
            float(report.get("1", {}).get("f1-score", np.nan)),
            float(report.get("1", {}).get("support", np.nan)),
        ],
    })

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    confusion = pd.DataFrame(cm, index=["actual_ok", "actual_risk"], columns=["pred_ok", "pred_risk"])

    # Coefficients with feature names 
    coef_df = pd.DataFrame({"feature": [], "coefficient": []})
    try:
        ohe = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["ohe"]
        cat_feature_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names = cat_feature_names + num_cols
        coefs = pipe.named_steps["clf"].coef_.ravel()
        coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefs}).sort_values(
            by="coefficient", ascending=False
        )
    except Exception:
        pass

    metrics.to_csv(outputs / "model_metrics.csv", index=False)
    confusion.to_csv(outputs / "model_confusion_matrix.csv")
    coef_df.to_csv(outputs / "model_coefficients.csv", index=False)
    joblib.dump(pipe, outputs / "credentialing_risk_logreg.joblib")

    return ModelArtifacts(pipe, metrics, coef_df, confusion)
