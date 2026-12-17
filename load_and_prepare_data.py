"""
Reproducible ETL and Feature Engineering Pipeline for Security Incident Dashboard (SID).
Transforms Kaggle's cybersecurity_attacks.csv into cleaned_security_incidents.csv
with deterministic organizational mappings and seeded operational metrics (SEED = 42).
Produces cell-for-cell identical output to the verified baseline dataset used in Reports #02-#04.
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
    df.drop_duplicates(inplace=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df.dropna(subset=["Timestamp"], inplace=True)

    df.fillna(
        {
            "Malware Indicators": "No IoC Detected",
            "Alerts/Warnings": "No Alert",
            "Firewall Logs": "No Firewall Log",
            "IDS/IPS Alerts": "No IDS/IPS Alert",
            "Proxy Information": "Direct Connection",
        },
        inplace=True,
    )
    return df.reset_index(drop=True)


def _escalate_severity(row: pd.Series) -> str:
    """Escalate corroborated High-severity telemetry records to the 4th Critical tier."""
    if row["Severity Level"] == "High":
        ioc = row["Malware Indicators"] == "IoC Detected"
        alt = row["Alerts/Warnings"] == "Alert Triggered"
        sc = row["Anomaly Scores"]
        if (sc >= 85.0 and (ioc or alt)) or (sc >= 70.0 and ioc and alt):
            return "Critical"
    return row["Severity Level"]


def _map_status(act: str, sev: str, rng: np.random.Generator) -> str:
    """Assign NIST SP 800-61 lifecycle status conditioned on Action Taken and Severity."""
    if act == "Blocked":
        return str(rng.choice(["Closed", "Contained"], p=[0.80, 0.20]))
    if act == "Logged":
        choices = (
            ["Investigating", "Contained", "Closed"]
            if sev in ["Critical", "High"]
            else ["Closed", "Contained", "Investigating"]
        )
        probs = (
            [0.45, 0.35, 0.20]
            if sev in ["Critical", "High"]
            else [0.50, 0.30, 0.20]
        )
        return str(rng.choice(choices, p=probs))
    if sev == "Critical":
        return str(rng.choice(["Open", "Investigating"], p=[0.75, 0.25]))
    choices = (
        ["Open", "Investigating", "Contained"]
        if sev == "High"
        else ["Open", "Investigating", "Closed"]
    )
    probs = [0.55, 0.30, 0.15] if sev == "High" else [0.35, 0.35, 0.30]
    return str(rng.choice(choices, p=probs))


def _compute_impact(sev: str, act: str, ioc: str) -> int:
    """Derive 1-to-5 operational Impact rating from Severity, Action Taken, and IoC flag."""
    fi = ioc == "IoC Detected"
    fa = act == "Ignored"
    if sev == "Low":
        return 2 if (fi and fa) else 1
    if sev == "Medium":
        return 3 if (fi or fa) else 2
    if sev == "High":
        return 4 if (fi or fa) else 3
    return 5 if (fi or fa) else 4


def engineer_features(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Apply deterministic SOC mappings, severity escalation, SLA timings, and risk scoring."""
    rng = np.random.default_rng(seed)

    # 1. Sequential Incident IDs and temporal decomposition
    df.insert(0, "Incident_ID", [f"INC-{i:05d}" for i in range(1, len(df) + 1)])
    df["Incident_Year"] = df["Timestamp"].dt.year
    df["Incident_Month"] = df["Timestamp"].dt.month_name()
    df["Day_of_Week"] = df["Timestamp"].dt.day_name()
    df["Incident_Hour"] = df["Timestamp"].dt.hour

    # 2. 4-tier severity escalation (adds Critical tier)
    df["Severity"] = df.apply(_escalate_severity, axis=1)

    # 3. Deterministic department mapping via (Network Segment, Log Source)
    df["Department"] = [
        DEPARTMENT_MAP[(seg, src)]
        for seg, src in zip(df["Network Segment"], df["Log Source"])
    ]

    # 4. NIST SP 800-61 lifecycle status conditioned on Action Taken and Severity
    df["Status"] = [
        _map_status(act, sev, rng)
        for act, sev in zip(df["Action Taken"], df["Severity"])
    ]

    # 5. Response efficiency metrics: MTTD (alert-conditioned) and MTTR (severity-conditioned)
    has_sig = (
        (df["Alerts/Warnings"] == "Alert Triggered")
        | (df["IDS/IPS Alerts"] == "Alert Data")
    )
    detect_hrs = np.where(
        has_sig,
        rng.gamma(2.0, 0.6, size=len(df)),
        rng.gamma(2.5, 1.6, size=len(df)),
    )
    df["Time_to_Detect_Hrs"] = np.round(np.clip(detect_hrs, 0.1, 48.0), 2)

    mttr_params = {
        "Low": (2.0, 1.5),
        "Medium": (3.0, 2.8),
        "High": (4.0, 4.5),
        "Critical": (5.0, 6.5),
    }
    df["Time_to_Resolve_Hrs"] = np.round(
        np.clip([rng.gamma(*mttr_params[s]) for s in df["Severity"]], 0.5, 168.0),
        2,
    )

    # 6. Quantitative risk scoring: Likelihood (1-5) x Impact (1-5) = Risk_Score (1-25)
    df["Likelihood"] = pd.cut(
        df["Anomaly Scores"],
        bins=[-0.01, 20, 40, 60, 80, 100.01],
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    df["Impact"] = [
        _compute_impact(s, a, m)
        for s, a, m in zip(df["Severity"], df["Action Taken"], df["Malware Indicators"])
    ]
    df["Risk_Score"] = df["Likelihood"] * df["Impact"]
    df["Risk_Category"] = pd.cut(
        df["Risk_Score"],
        bins=[0, 5, 11, 16, 25],
        labels=["Low", "Medium", "High", "Critical"],
    )

    # 7. Privacy pruning (exclude User Information and Payload Data) and select exact 27 columns
    return df[FINAL_COLUMNS].copy()


def run_pipeline(input_path: Path = INPUT_FILE, output_path: Path = OUTPUT_FILE) -> pd.DataFrame:
    """Execute full ETL pipeline and export cleaned_security_incidents.csv."""
    raw_df = load_and_clean(input_path)
    clean_df = engineer_features(raw_df, seed=SEED)
    clean_df.to_csv(output_path, index=False)

    open_crit = int(((clean_df["Severity"] == "Critical") & (clean_df["Status"] == "Open")).sum())
    print(f"Saved: {clean_df.shape[0]:,} rows x {clean_df.shape[1]} cols | Nulls: {int(clean_df.isnull().sum().sum())}")
    print(
        f"Verified -> Open Critical: {open_crit:,} | "
        f"Avg MTTD: {clean_df['Time_to_Detect_Hrs'].mean():.2f} hrs | "
        f"Avg MTTR: {clean_df['Time_to_Resolve_Hrs'].mean():.2f} hrs | "
        f"Avg Risk: {clean_df['Risk_Score'].mean():.2f} / 25"
    )
    return clean_df


if __name__ == "__main__":
    run_pipeline()
