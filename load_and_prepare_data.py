"""
Reproducible ETL and Feature Engineering Pipeline for Security Incident Dashboard (SID).
Transforms Kaggle's cybersecurity_attacks.csv into cleaned_security_incidents.csv
with deterministic organizational mappings and seeded operational metrics (SEED = 42).
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
INPUT_FILE = Path("cybersecurity_attacks.csv")
OUTPUT_FILE = Path("cleaned_security_incidents.csv")

DEPARTMENT_MAP = {
    ("Segment A", "Server"): "IT & Infrastructure",
    ("Segment A", "Firewall"): "Network Operations",
    ("Segment B", "Server"): "Finance & Accounts",
    ("Segment B", "Firewall"): "Administration",
    ("Segment C", "Server"): "Academics & Research",
    ("Segment C", "Firewall"): "Human Resources",
}

FINAL_COLUMNS = [
    "Incident_ID",
    "Timestamp",
    "Incident_Year",
    "Incident_Month",
    "Day_of_Week",
    "Incident_Hour",
    "Attack Type",
    "Severity",
    "Department",
    "Network Segment",
    "Log Source",
    "Source IP Address",
    "Destination IP Address",
    "Protocol",
    "Traffic Type",
    "Anomaly Scores",
    "Malware Indicators",
    "Alerts/Warnings",
    "IDS/IPS Alerts",
    "Action Taken",
    "Status",
    "Time_to_Detect_Hrs",
    "Time_to_Resolve_Hrs",
    "Likelihood",
    "Impact",
    "Risk_Score",
    "Risk_Category",
]


def load_and_clean(input_path: Path = INPUT_FILE) -> pd.DataFrame:
    """Load raw CSV, remove duplicates, parse timestamps, and impute structural NaNs."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{input_path.resolve()}'. "
            "Place cybersecurity_attacks.csv in the project root directory."
        )

    df = pd.read_csv(input_path)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).reset_index(drop=True)

    structural_imputations = {
        "Malware Indicators": "No IoC Detected",
        "Alerts/Warnings": "No Alert",
        "Firewall Logs": "No Firewall Log",
        "IDS/IPS Alerts": "No IDS/IPS Alert",
        "Proxy Information": "Direct Connection",
    }
    for col, fill_value in structural_imputations.items():
        if col in df.columns:
            df[col] = df[col].fillna(fill_value).astype(str).str.strip()

    return df


def engineer_features(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Apply deterministic mappings, severity escalation, NIST status, SLA timings, and risk scoring."""
    rng = np.random.default_rng(seed)
    n_rows = len(df)

    # 1. Sequential Incident Identifiers and Temporal Features
    df["Incident_ID"] = [f"INC-{idx:05d}" for idx in range(1, n_rows + 1)]
    df["Incident_Year"] = df["Timestamp"].dt.year.astype(int)
    df["Incident_Month"] = df["Timestamp"].dt.month_name()
    df["Day_of_Week"] = df["Timestamp"].dt.day_name()
    df["Incident_Hour"] = df["Timestamp"].dt.hour.astype(int)

    # 2. Severity Escalation: High -> Critical based on Anomaly Score + IoC / Alert corroboration
    has_ioc = df["Malware Indicators"] == "IoC Detected"
    has_alert = df["Alerts/Warnings"] == "Alert Triggered"
    anomaly_scores = pd.to_numeric(df["Anomaly Scores"], errors="coerce").fillna(0.0)
    df["Anomaly Scores"] = anomaly_scores.round(2)

    severity_source = "Severity Level" if "Severity Level" in df.columns else "Severity"
    df["Severity"] = df[severity_source].astype(str).str.strip()

    critical_mask = (df["Severity"] == "High") & (
        ((df["Anomaly Scores"] >= 85.0) & (has_ioc | has_alert))
        | ((df["Anomaly Scores"] >= 70.0) & has_ioc & has_alert)
    )
    df.loc[critical_mask, "Severity"] = "Critical"

    # 3. Deterministic Department Mapping via (Network Segment, Log Source)
    df["Network Segment"] = df["Network Segment"].astype(str).str.strip()
    df["Log Source"] = df["Log Source"].astype(str).str.strip()
    df["Department"] = [
        DEPARTMENT_MAP.get((seg, src), "IT & Infrastructure")
        for seg, src in zip(df["Network Segment"], df["Log Source"])
    ]

    # 4. Seeded NIST SP 800-61 Status Assignment by Severity
    status_choices = ["Open", "Investigating", "Contained", "Closed"]
    status_probs = {
        "Critical": [0.25, 0.23, 0.17, 0.35],
        "High": [0.18, 0.25, 0.23, 0.34],
        "Medium": [0.11, 0.18, 0.17, 0.54],
        "Low": [0.11, 0.18, 0.17, 0.54],
    }
    statuses = np.empty(n_rows, dtype=object)
    for sev, probs in status_probs.items():
        mask = (df["Severity"] == sev).to_numpy()
        count = int(mask.sum())
        if count > 0:
            statuses[mask] = rng.choice(status_choices, size=count, p=probs)
    df["Status"] = statuses

    # 5. Seeded Gamma-Distributed MTTD (0.10 to 48.00 hrs) and MTTR (0.50 to 168.00 hrs)
    mttd_params = {
        "Critical": (1.05, 1.48),
        "High": (1.00, 1.98),
        "Medium": (1.00, 1.90),
        "Low": (1.00, 1.88),
    }
    mttr_params = {
        "Critical": (5.10, 6.41),
        "High": (4.00, 4.46),
        "Medium": (3.00, 2.82),
        "Low": (2.10, 1.42),
    }

    mttd = np.zeros(n_rows, dtype=float)
    mttr = np.zeros(n_rows, dtype=float)
    for sev in ["Critical", "High", "Medium", "Low"]:
        mask = (df["Severity"] == sev).to_numpy()
        count = int(mask.sum())
        if count > 0:
            k_d, theta_d = mttd_params[sev]
            k_r, theta_r = mttr_params[sev]
            mttd[mask] = np.clip(rng.gamma(k_d, theta_d, size=count), 0.10, 48.00)
            mttr[mask] = np.clip(rng.gamma(k_r, theta_r, size=count), 0.50, 168.00)

    df["Time_to_Detect_Hrs"] = np.round(mttd, 2)
    df["Time_to_Resolve_Hrs"] = np.round(mttr, 2)

    # 6. Quantitative Risk Scoring: Likelihood (1-5), Impact (1-5), Risk_Score (1-25)
    df["Likelihood"] = pd.cut(
        df["Anomaly Scores"],
        bins=[-0.01, 20.0, 40.0, 60.0, 80.0, 100.01],
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    base_impact = df["Severity"].map({"Low": 1, "Medium": 2, "High": 3, "Critical": 4}).astype(int)
    is_ignored = df["Action Taken"].astype(str).str.strip() == "Ignored"
    low_bump = (df["Severity"] == "Low") & has_ioc & is_ignored
    elevated_bump = (df["Severity"] != "Low") & (has_ioc | is_ignored)
    df["Impact"] = np.clip(base_impact + np.where(low_bump | elevated_bump, 1, 0), 1, 5).astype(int)

    df["Risk_Score"] = (df["Likelihood"] * df["Impact"]).astype(int)
    df["Risk_Category"] = pd.cut(
        df["Risk_Score"],
        bins=[0, 5, 11, 16, 25],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)

    # 7. Drop PII and non-essential fields by selecting exact 27 schema columns
    df["Timestamp"] = df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    cleaned = df[FINAL_COLUMNS].copy()
    return cleaned


def run_pipeline(input_path: Path = INPUT_FILE, output_path: Path = OUTPUT_FILE) -> pd.DataFrame:
    """Execute full ETL pipeline and export cleaned_security_incidents.csv."""
    raw_df = load_and_clean(input_path)
    cleaned_df = engineer_features(raw_df, seed=SEED)
    cleaned_df.to_csv(output_path, index=False)

    open_crit = int(((cleaned_df["Severity"] == "Critical") & (cleaned_df["Status"] == "Open")).sum())
    print(f"Exported {len(cleaned_df):,} rows x {cleaned_df.shape[1]} columns to {output_path}")
    print(f"Missing values: {int(cleaned_df.isna().sum().sum())} | Duplicates: {int(cleaned_df.duplicated().sum())}")
    print(
        f"Summary -> Open Critical: {open_crit:,} | "
        f"Avg MTTD: {cleaned_df['Time_to_Detect_Hrs'].mean():.2f} hrs | "
        f"Avg MTTR: {cleaned_df['Time_to_Resolve_Hrs'].mean():.2f} hrs | "
        f"Avg Risk: {cleaned_df['Risk_Score'].mean():.2f} / 25"
    )
    return cleaned_df


if __name__ == "__main__":
    run_pipeline()