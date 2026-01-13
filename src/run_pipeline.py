
"""Run the full pipeline end-to-end.

Usage:
  python -m src.run_pipeline
"""

from __future__ import annotations

from pathlib import Path

from src.etl import load_raw, standardize, save_clean
from src.validate import generate_dq_report
from src.analyze import (
    build_operational_kpis,
    build_credentialing_alerts,
    segmentation_tables,
    notes_triage,
    build_figures,
)

from src.modeling import train_credentialing_risk_model

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    raw_path = ROOT / "data" / "raw" / "customer_accounts_raw.csv"
    clean_path = ROOT / "data" / "processed" / "customer_accounts_clean.csv"
    outputs = ROOT / "outputs"
    figures = outputs / "figures"
    outputs.mkdir(parents=True, exist_ok=True)

    # 1) Load raw
    df_raw = load_raw(str(raw_path))

    # 2) Validate raw
    dq_raw = generate_dq_report(df_raw)
    dq_raw.to_csv(outputs / "data_quality_report_raw.csv", index=False)

    # 3) Standardize + clean
    df_clean = standardize(df_raw)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    save_clean(df_clean, str(clean_path))

    # 4) Validate clean
    dq_clean = generate_dq_report(df_clean)
    dq_clean.to_csv(outputs / "data_quality_report_clean.csv", index=False)

    # 5) Reporting outputs
    build_operational_kpis(df_clean).to_csv(outputs / "operational_kpis.csv", index=False)
    build_credentialing_alerts(df_clean).to_csv(outputs / "credentialing_alerts.csv", index=False)

    seg = segmentation_tables(df_clean)
    for name, table in seg.items():
        table.to_csv(outputs / f"{name}.csv", index=False)

    # 6) Notes triage 
    tri = notes_triage(df_clean)
    if tri:
        if "notes_flags" in tri:
            tri["notes_flags"].to_csv(outputs / "notes_flags.csv", index=False)
        if "notes_top_terms" in tri and not tri["notes_top_terms"].empty:
            tri["notes_top_terms"].to_csv(outputs / "notes_top_terms.csv", index=False)

    
    # 7) Predictive modeling (Logistic Regression) – credentialing risk
    artifacts = train_credentialing_risk_model(df_clean, outputs)
    # artifacts saved: model_metrics.csv, model_coefficients.csv, model_confusion_matrix.csv, model file

    # 8) Simple figures for quick check
    build_figures(df_clean, str(figures))

    print("Pipeline complete.")
    print(f"Raw DQ report: {outputs / 'data_quality_report_raw.csv'}")
    print(f"Clean DQ report: {outputs / 'data_quality_report_clean.csv'}")
    print(f"Credentialing alerts: {outputs / 'credentialing_alerts.csv'}")
    print(f"Figures: {figures}")

if __name__ == "__main__":
    main()
