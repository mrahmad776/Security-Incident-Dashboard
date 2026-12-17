"""
Core Analytics, Vectorized Filtering, Risk Matrix, Anomaly Detection, Root-Cause
Diagnostics, and Alert Engine for Security Incident Dashboard (SID).
"""

from datetime import date, datetime
from typing import Any, Sequence, Union
import numpy as np
import pandas as pd

DateRangeType = Union[date, datetime, Sequence[Union[date, datetime]]]

SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]
STATUS_ORDER = ["Closed", "Investigating", "Contained", "Open"]
TRIAGE_STATUS_PRIORITY = {"Open": 0, "Investigating": 1, "Contained": 2, "Closed": 3}
ACTION_ORDER = ["Blocked", "Logged", "Ignored"]
DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Known incomplete trailing calendar month in the source benchmark (ends 2023-10-11)
PARTIAL_MONTH_TS = pd.Timestamp("2023-10-01")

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
        monthly = monthly[monthly["Month_Start"] != PARTIAL_MONTH_TS].reset_index(drop=True)

    return monthly


def detect_monthly_anomalies(
    monthly_df: pd.DataFrame,
    z_thresh: float = 1.5,
    exclude_partial_from_baseline: bool = True,
) -> pd.DataFrame:
    """
    Flag unusual positive monthly incident spikes using sample Z-score (ddof=1).
    Excludes partial Oct 2023 from baseline mean/std so its 11-day truncation
    does not inflate standard deviation and suppress genuine monthly spikes.
    """
    result = monthly_df.copy()
    if result.empty:
        result["is_partial"] = pd.Series(dtype=bool)
        result["baseline_mean"] = pd.Series(dtype=float)
        result["z_score"] = pd.Series(dtype=float)
        result["is_anomaly"] = pd.Series(dtype=bool)
        return result

    result["is_partial"] = result["Month_Start"] == PARTIAL_MONTH_TS

    if exclude_partial_from_baseline:
        baseline_rows = result[~result["is_partial"]]
    else:
        baseline_rows = result

    if len(baseline_rows) < 2:
        mean_count = float(result["Incident_Count"].mean())
        result["baseline_mean"] = mean_count
        result["z_score"] = 0.0
        result["is_anomaly"] = False
        return result

    mean_count = float(baseline_rows["Incident_Count"].mean())
    std_count = float(baseline_rows["Incident_Count"].std(ddof=1))
    result["baseline_mean"] = mean_count

    if std_count == 0.0 or np.isnan(std_count):
        result["z_score"] = 0.0
        result["is_anomaly"] = False
    else:
        result["z_score"] = (result["Incident_Count"] - mean_count) / std_count
        result["is_anomaly"] = (~result["is_partial"]) & (result["z_score"] >= z_thresh)

    return result


def build_department_summary(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-department volume, Open Critical backlog, average risk, and Critical MTTR."""
    columns = [
        "Department",
        "Total_Incidents",
        "Critical_Incidents",
        "Open_Critical",
        "Avg_Risk_Score",
        "Avg_MTTD_Hrs",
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
            Avg_MTTD_Hrs=("Time_to_Detect_Hrs", "mean"),
            Avg_MTTR_Hrs=("Time_to_Resolve_Hrs", "mean"),
            Critical_MTTR_Hrs=("_crit_mttr", "mean"),
        )
        .sort_values(["Open_Critical", "Avg_Risk_Score"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return summary


def build_action_backlog_summary(sub_df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyze how initial Action Taken (Blocked, Logged, Ignored) drives lifecycle Status.
    Focuses on Critical incidents when available; falls back to all active records otherwise.
    """
    if sub_df.empty:
        empty_ct = pd.DataFrame(0, index=ACTION_ORDER, columns=STATUS_ORDER, dtype=int)
        return {
            "scope_label": "No Records",
            "crosstab": empty_ct,
            "total_in_scope": 0,
            "open_total": 0,
            "ignored_open": 0,
            "ignored_open_share_pct": 0.0,
        }

    crit_df = sub_df[sub_df["Severity"] == "Critical"]
    if not crit_df.empty:
        target_df = crit_df
        scope_label = "Critical Incidents"
    else:
        target_df = sub_df
        scope_label = "Active Filtered Scope"

    ct = pd.crosstab(target_df["Action Taken"], target_df["Status"]).reindex(
        index=ACTION_ORDER,
        columns=STATUS_ORDER,
        fill_value=0,
    ).astype(int)

    open_total = int(ct["Open"].sum())
    ignored_open = int(ct.loc["Ignored", "Open"]) if "Ignored" in ct.index else 0
    ignored_share = (ignored_open / open_total * 100.0) if open_total > 0 else 0.0

    return {
        "scope_label": scope_label,
        "crosstab": ct,
        "total_in_scope": int(len(target_df)),
        "open_total": open_total,
        "ignored_open": ignored_open,
        "ignored_open_share_pct": round(ignored_share, 1),
    }


def build_alerting_roi(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Compare MTTD between automatically alerted incidents and unflagged incidents."""
    if sub_df.empty:
        return {
            "alerted_count": 0,
            "unflagged_count": 0,
            "alerted_mttd": None,
            "unflagged_mttd": None,
            "reduction_pct": None,
        }

    has_signal = (
        (sub_df["Alerts/Warnings"] == "Alert Triggered")
        | (sub_df["IDS/IPS Alerts"] == "Alert Data")
    )
    alerted = sub_df.loc[has_signal]
    unflagged = sub_df.loc[~has_signal]

    alerted_mttd = round(float(alerted["Time_to_Detect_Hrs"].mean()), 2) if not alerted.empty else None
    unflagged_mttd = round(float(unflagged["Time_to_Detect_Hrs"].mean()), 2) if not unflagged.empty else None

    reduction_pct = None
    if alerted_mttd is not None and unflagged_mttd is not None and unflagged_mttd > 0:
        reduction_pct = round((unflagged_mttd - alerted_mttd) / unflagged_mttd * 100.0, 1)

    return {
        "alerted_count": int(len(alerted)),
        "unflagged_count": int(len(unflagged)),
        "alerted_mttd": alerted_mttd,
        "unflagged_mttd": unflagged_mttd,
        "reduction_pct": reduction_pct,
    }


def build_severity_sla_summary(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-severity incident count, Mean MTTD, Mean MTTR, Avg Risk, and SLA breach flag."""
    cols = ["Severity", "Count", "Mean_MTTD", "Mean_MTTR", "Avg_Risk", "SLA_Breached"]
    if sub_df.empty:
        return pd.DataFrame(columns=cols)

    grouped = (
        sub_df.groupby("Severity", as_index=False)
        .agg(
            Count=("Incident_ID", "count"),
            Mean_MTTD=("Time_to_Detect_Hrs", "mean"),
            Mean_MTTR=("Time_to_Resolve_Hrs", "mean"),
            Avg_Risk=("Risk_Score", "mean"),
        )
    )
    grouped["Severity"] = pd.Categorical(grouped["Severity"], categories=SEVERITY_ORDER, ordered=True)
    grouped = grouped.sort_values("Severity").reset_index(drop=True)
    grouped["Severity"] = grouped["Severity"].astype(str)
    grouped["SLA_Breached"] = grouped["Mean_MTTR"] > SLA_MTTR_THRESHOLD
    return grouped


def build_triage_queue(
    sub_df: pd.DataFrame,
    active_only: bool = True,
    search_query: str = "",
    limit: int = 250,
) -> pd.DataFrame:
    """
    Build an actionable SOC triage queue prioritizing unresolved tickets first
    (Open -> Investigating -> Contained -> Closed), then highest Risk_Score and MTTR.
    """
    triage_cols = [
        "Incident_ID",
        "Timestamp",
        "Department",
        "Attack Type",
        "Severity",
        "Action Taken",
        "Status",
        "Source IP Address",
        "Destination IP Address",
        "Time_to_Resolve_Hrs",
        "Risk_Score",
        "Risk_Category",
    ]
    if sub_df.empty:
        return pd.DataFrame(columns=triage_cols)

    work = sub_df.copy()
    if active_only:
        work = work[work["Status"] != "Closed"]

    query = search_query.strip()
    if query and not work.empty:
        q_mask = (
            work["Incident_ID"].astype(str).str.contains(query, case=False, na=False)
            | work["Source IP Address"].astype(str).str.contains(query, case=False, na=False)
            | work["Destination IP Address"].astype(str).str.contains(query, case=False, na=False)
            | work["Department"].astype(str).str.contains(query, case=False, na=False)
        )
        work = work.loc[q_mask]

    if work.empty:
        return pd.DataFrame(columns=triage_cols)

    work = work.assign(_status_rank=work["Status"].map(TRIAGE_STATUS_PRIORITY).fillna(9))
    work = work.sort_values(
        ["_status_rank", "Risk_Score", "Time_to_Resolve_Hrs"],
        ascending=[True, False, False],
    ).head(limit)

    out = work[triage_cols].copy()
    out["Timestamp"] = out["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out
