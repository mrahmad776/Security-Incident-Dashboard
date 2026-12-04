# Security Incident Dashboard (SID)

**Course:** Information Security (5th Semester)
**Team:** MNSUAM Group 4 (Ahmad Ismail, Muneeb Hussain, Ali Zafar)
**Stack:** Python 3.10+, Streamlit, Plotly, Pandas, NumPy

## Project Scope

Security Incident Dashboard (SID) is an interactive Security Operations Center (SOC) analytics workbench for triaging network security incidents, tracking response SLAs, and quantifying organizational exposure. The application ingests 40,000 processed incident records, applies vectorized multi-dimensional filtering, evaluates automated operational thresholds, renders seven synchronized Plotly visualizations, and maps departmental exposure directly to NIST SP 800-61 Rev. 2 incident response controls.

## Architecture Summary

The codebase separates data engineering, quantitative analytics, and presentation into three modules:

1. `data_preprocessing.py`: Reproducible ETL pipeline (`SEED = 42`) that loads the raw Kaggle dataset (`cybersecurity_attacks.csv`), parses timestamps, imputes structural nulls, escalates corroborated High-severity events to Critical, maps `(Network Segment, Log Source)` pairs to six organizational departments, simulates Gamma-distributed MTTD/MTTR timings, computes `Likelihood`, `Impact`, and `Risk_Score`, removes PII columns, and exports `cleaned_security_incidents.csv`.
2. `risk_engine.py`: Pure vectorized Pandas/NumPy analytics module providing Boolean AND masking (`filter_incidents`), null-safe executive metrics (`compute_kpis`), threshold alerting (`evaluate_alerts`), 5x5 risk cross-tabulation (`build_risk_matrix`), and monthly Z-score spike detection (`detect_monthly_anomalies`).
3. `app.py`: Streamlit interface featuring a 5-filter synchronized sidebar, operational alert strip, 5-card KPI bar, zero-crash empty-state fail-safe, six telemetry charts, an interactive 5x5 risk matrix with Critical zone framing (`Risk_Score >= 17`), a sortable high-risk drill-down table with CSV export, and a dynamic NIST SP 800-61 policy control tab.

## Repository Structure

```text
Security-Incident-Dashboard/
├── app.py                            # Main Streamlit + Plotly interactive web dashboard
├── risk_engine.py                    # Vectorized filtering, KPIs, 5x5 matrix, anomaly flag & alert rules
├── data_preprocessing.py             # Reproducible ETL & feature engineering script (SEED = 42)
├── cleaned_security_incidents.csv    # Processed dataset (40,000 rows x 27 columns)
├── requirements.txt                  # Minimal Python package dependencies
└── README.md                         # Setup guide, usage instructions, architecture & dataset attribution
