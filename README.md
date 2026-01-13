# Provider Data Quality & Credentialing Analytics

This project builds an end-to-end pipeline to improve provider master data quality and generate operational reporting outputs. It takes a raw provider extract, validates key fields (completeness, accuracy, duplicates, and formatting rules), standardizes records into a consistent format, and produces credentialing/compliance alerts for follow-up. The pipeline exports cleaned data, KPI summaries, and charts for quick review.

## What this project does

### 1) Ingest
- Loads raw account data (CSV) that may contain inconsistencies, missing values, and duplicates.

### 2) Validate (Data Quality Checks)
Runs rule-based checks and produces a data quality report, including:
- Missing required fields
- Duplicate records (exact + near-duplicate patterns)
- Invalid formats (email/phone/IDs)
- Invalid or inconsistent dates
- Credential/registration status issues

### 3) Standardize & De-duplicate
Cleans and normalizes key fields to keep the dataset uniform:
- Name/address normalization (trim, casing, formatting)
- Standardized state/country values
- Phone/email standardization
- Record de-duplication using defined matching rules

### 4) Credentialing / Compliance Alerts
Creates an alerts output to highlight:
- Expired credentials
- Credentials expiring soon (configurable window)

### 5) Reporting & Insights
Generates stakeholder-ready outputs such as:
- Operational KPIs (valid/invalid rate, duplicate rate, volume by source)
- Segmentation tables (by state/specialty/source)
- Trend tables for new account creation activity

### 6) Optional Text Analytics on Notes
If notes fields exist, the project can:
- Flag operational themes using keyword-based tagging
- Summarize common terms using TF-IDF (lightweight NLP)

### 7) Explainable Modeling (Optional)
Trains an interpretable Logistic Regression model to estimate credentialing risk and exports:
- Model metrics
- Confusion matrix
- Coefficients (top drivers)

## Project structure

- `src/` – pipeline modules (ETL, validation, analysis, modeling)
- `data/` – input data (or generated demo data)
- `outputs/` – generated reports (CSV)
- `outputs/figures/` – generated charts (PNG)
- `sql/` – example SQL-style queries (optional)

## How to run

### 1) Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Run the pipeline
```bash
python -m src.run_pipeline
```

### 3) View outputs
Check the following folders after the run completes:
- `outputs/` for generated CSV reports
- `outputs/figures/` for generated PNG charts (if enabled)
