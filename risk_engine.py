"""
Core Analytics, Vectorized Filtering, Risk Matrix, Anomaly Detection, and Alert Engine
for Security Incident Dashboard (SID).
"""

from datetime import date, datetime
from typing import Any, Sequence, Union
import numpy as np
import pandas as pd

DateRangeType = Union[date, datetime, Sequence[Union[date, datetime]]]

SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]
STATUS_ORDER = ["Closed", "Investigating", "Contained", "Open"]
DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Alert Threshold Constants
BACKLOG_THRESHOLD = 5
EXPOSURE_THRESHOLD = 15.0
SLA_MTTR_THRESHOLD = 24.0


def filter_incidents(
    df: pd.DataFrame,
    date_range: DateRangeType,
    attack_types: Sequence[str],
    severities: Sequence[str],
    departments: Sequence[str],
    statuses: Sequence[str],
) -> pd.DataFrame:
    """
    Filter incidents using vectorized Pandas Boolean AND masking.
    Handles single-date intermediate picker states and empty selections safely.
    """
    if df.empty or not (attack_types and severities and departments and statuses):
        return df.iloc[0:0].copy()

    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_dt = pd.Timestamp(date_range[0])
            end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        elif len(date_range) == 1:
            start_dt = pd.Timestamp(date_range[0])
            end_dt = start_dt + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        else:
            return df.iloc[0:0].copy()
    else:
        start_dt = pd.Timestamp(date_range)
        end_dt = start_dt + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt

    mask = (
        (df["Timestamp"] >= start_dt)
        & (df["Timestamp"] <= end_dt)
        & (df["Attack Type"].isin(attack_types))
        & (df["Severity"].isin(severities))
        & (df["Department"].isin(departments))
        & (df["Status"].isin(statuses))
    )
    return df.loc[mask].copy()


def compute_kpis(sub_df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute the 5 executive KPIs safely.
    Returns zero/None metrics on empty DataFrames to prevent NaN crashes.
    """
    if sub_df.empty:
        return {
            "total": 0,
            "open_critical": 0,
            "avg_mttd": None,
            "avg_mttr": None,
            "avg_risk": None,
        }

    total = int(len(sub_df))
    open_critical = int(
        ((sub_df["Severity"] == "Critical") & (sub_df["Status"] == "Open")).sum()
    )
    avg_mttd = float(sub_df["Time_to_Detect_Hrs"].mean())
    avg_mttr = float(sub_df["Time_to_Resolve_Hrs"].mean())
    avg_risk = float(sub_df["Risk_Score"].mean())

    return {
        "total": total,
        "open_critical": open_critical,
        "avg_mttd": avg_mttd,
        "avg_mttr": avg_mttr,
        "avg_risk": avg_risk,
    }


def evaluate_alerts(kpis: dict[str, Any]) -> list[dict[str, str]]:
    """
    Evaluate the 3 operational SOC alert thresholds against active KPIs:
    1. Backlog Alert: open_critical >= 5
    2. Exposure Alert: avg_risk >= 15.0
    3. SLA Breach Alert: avg_mttr > 24.0
    """
    alerts: list[dict[str, str]] = []
    if not kpis or kpis.get("total", 0) == 0:
        return alerts

    open_critical = kpis.get("open_critical", 0)
    avg_risk = kpis.get("avg_risk")
    avg_mttr = kpis.get("avg_mttr")

    if open_critical >= BACKLOG_THRESHOLD:
        alerts.append(
            {
                "id": "backlog",
                "level": "critical",
                "label": "BACKLOG ALERT",
                "detail": (
                    f"{open_critical:,} Open Critical incidents detected "
                    f"(threshold: >= {BACKLOG_THRESHOLD}). Immediate Tier-2/3 escalation required."
                ),
            }
        )

    if avg_risk is not None and avg_risk >= EXPOSURE_THRESHOLD:
        alerts.append(
            {
                "id": "exposure",
                "level": "critical",
                "label": "EXPOSURE ALERT",
                "detail": (
                    f"Average Risk Score reached {avg_risk:.2f} / 25 "
                    f"(threshold: >= {EXPOSURE_THRESHOLD:.1f}). Organizational risk exposure is elevated."
                ),
            }
        )

    if avg_mttr is not None and avg_mttr > SLA_MTTR_THRESHOLD:
        alerts.append(
            {
                "id": "sla_breach",
                "level": "warning",
                "label": "SLA BREACH ALERT",
                "detail": (
                    f"Average MTTR is {avg_mttr:.2f} hrs "
                    f"(threshold: > {SLA_MTTR_THRESHOLD:.1f} hrs). Recovery time exceeds 24-hour SLA target."
                ),
            }
        )

    return alerts


def build_risk_matrix(sub_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a complete 5x5 quantitative risk cross-tabulation.
    Rows: Likelihood sorted 5 down to 1.
    Columns: Impact sorted 1 to 5.
    Missing combinations are filled with 0.
    """
    likelihood_axis = [5, 4, 3, 2, 1]
    impact_axis = [1, 2, 3, 4, 5]

    if sub_df.empty:
        return pd.DataFrame(0, index=likelihood_axis, columns=impact_axis, dtype=int)

    matrix = pd.crosstab(sub_df["Likelihood"], sub_df["Impact"])
    matrix = matrix.reindex(index=likelihood_axis, columns=impact_axis, fill_value=0)
    matrix.index.name = "Likelihood"
    matrix.columns.name = "Impact"
    return matrix.astype(int)


def aggregate_monthly_volume(
    sub_df: pd.DataFrame,
    exclude_oct_2023: bool = False,
) -> pd.DataFrame:
    """Aggregate incident volume by calendar month using version-safe Period conversion."""
    if sub_df.empty:
        return pd.DataFrame(columns=["Month_Start", "Incident_Count"])

    monthly = (
        sub_df.assign(Month_Start=sub_df["Timestamp"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month_Start", as_index=False)
        .size()
        .rename(columns={"size": "Incident_Count"})
        .sort_values("Month_Start")
        .reset_index(drop=True)
    )

    if exclude_oct_2023:
        monthly = monthly[monthly["Month_Start"] != pd.Timestamp("2023-10-01")].reset_index(drop=True)

    return monthly


def detect_monthly_anomalies(
    monthly_df: pd.DataFrame,
    z_thresh: float = 1.5,
) -> pd.DataFrame:
    """
    Flag unusual positive monthly incident spikes using population Z-score.
    Adds 'z_score' (float) and 'is_anomaly' (bool) columns without mutating caller input.
    """
    result = monthly_df.copy()
    if result.empty:
        result["z_score"] = pd.Series(dtype=float)
        result["is_anomaly"] = pd.Series(dtype=bool)
        return result

    if len(result) < 2:
        result["z_score"] = 0.0
        result["is_anomaly"] = False
        return result

    mean_count = float(result["Incident_Count"].mean())
    std_count = float(result["Incident_Count"].std(ddof=0))

    if std_count == 0.0 or np.isnan(std_count):
        result["z_score"] = 0.0
        result["is_anomaly"] = False
    else:
        result["z_score"] = (result["Incident_Count"] - mean_count) / std_count
        result["is_anomaly"] = result["z_score"] >= z_thresh

    return result


def build_department_summary(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-department volume, Open Critical backlog, average risk, and Critical MTTR."""
    columns = [
        "Department",
        "Total_Incidents",
        "Critical_Incidents",
        "Open_Critical",
        "Avg_Risk_Score",
        "Avg_MTTR_Hrs",
        "Critical_MTTR_Hrs",
    ]
    if sub_df.empty:
        return pd.DataFrame(columns=columns)

    is_critical = sub_df["Severity"] == "Critical"
    is_open_critical = is_critical & (sub_df["Status"] == "Open")

    enriched = sub_df.assign(
        _is_crit=is_critical.astype(int),
        _is_open_crit=is_open_critical.astype(int),
        _crit_mttr=np.where(is_critical, sub_df["Time_to_Resolve_Hrs"], np.nan),
    )

    summary = (
        enriched.groupby("Department", as_index=False)
        .agg(
            Total_Incidents=("Incident_ID", "count"),
            Critical_Incidents=("_is_crit", "sum"),
            Open_Critical=("_is_open_crit", "sum"),
            Avg_Risk_Score=("Risk_Score", "mean"),
            Avg_MTTR_Hrs=("Time_to_Resolve_Hrs", "mean"),
            Critical_MTTR_Hrs=("_crit_mttr", "mean"),
        )
        .sort_values(["Open_Critical", "Avg_Risk_Score"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return summary