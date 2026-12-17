# Security Incident Dashboard (SID)

**Course:** Information Security 3(2-1) | BS Data Science (5th Semester, Section A)  
**Institution:** Department of Data Science & AI, Faculty of Computing, MNSUAM  
**Course Instructor:** Mr. Hafeez Ahmed  
**Team (Group 4):** Ahmad Ismail (`2024-uam-4635`), Muneeb Hussain (`2024-uam-4618`), Ali Zafar (`2024-uam-4632`)  
**Tech Stack:** Python 3.10+, Streamlit, Plotly, Pandas, NumPy

---

## Project Overview

Security Incident Dashboard (SID) is an interactive Security Operations Center (SOC) analytics and quantitative risk workbench built to transform raw multi-column cybersecurity logs into actionable triage intelligence and NIST SP 800-61 Rev. 2 policy recommendations.

Using a reproducible Python ETL pipeline (`SEED = 42`), the project processes a 40,000-record anonymized network security benchmark into a clean 27-column SOC schema, then serves real-time synchronized filtering, quantitative risk scoring (`Likelihood x Impact`), automated threshold alerts, root-cause diagnostics, SLA monitoring, and CSV exports through a restrained enterprise Streamlit interface.

---

## Repository Structure

```text
Security-Incident-Dashboard/
├── .gitignore                          # Git exclusion rules
├── README.md                           # Project documentation and setup instructions
├── app.py                              # Main Streamlit + Plotly interactive SOC dashboard
├── cleaned_security_incidents.csv      # Cleaned analytical dataset (40,000 rows x 27 columns, 0 nulls)
├── load_and_prepare_data.py            # Reproducible ETL & feature engineering pipeline (SEED = 42)
├── requirements.txt                    # Locked Python dependencies
└── risk_engine.py                      # Vectorized O(N) filtering, KPIs, 5x5 matrix, anomaly & root-cause engine
