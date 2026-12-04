"""
Security Incident Dashboard (SID)
Interactive Enterprise SOC Analytics & Quantitative Risk Workbench.
Built for 5th-Semester Information Security Course (MNSUAM Group 4).
"""

from datetime import date
from pathlib import Path
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk_engine import (
    DAY_ORDER,
    SEVERITY_ORDER,
    STATUS_ORDER,
    aggregate_monthly_volume,
    build_department_summary,
    build_risk_matrix,
    compute_kpis,
    detect_monthly_anomalies,
    evaluate_alerts,
    filter_incidents,
)

# ---------------------------------------------------------------------------
# Page Configuration (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Security Incident Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design Tokens (Operational Light Mode, Flat Hairline Geometry)
# ---------------------------------------------------------------------------
DATA_PATH = Path("cleaned_security_incidents.csv")
DEFAULT_START_DATE = date(2020, 1, 1)
DEFAULT_END_DATE = date(2023, 10, 11)
MAX_PICKER_DATE = date(2026, 12, 31)

COLOR_CANVAS = "#F5F6F4"
COLOR_SIDEBAR = "#ECEEEB"
COLOR_SURFACE = "#FAFBFA"
COLOR_BORDER = "#D5D9DF"
COLOR_GRID = "#E2E6EC"
COLOR_INK_PRIMARY = "#243447"
COLOR_INK_TEXT = "#1F2933"
COLOR_INK_MUTED = "#52606D"

SEVERITY_COLORS = {
    "Low": "#2E6B47",
    "Medium": "#B8861B",
    "High": "#C2591A",
    "Critical": "#A62626",
}

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# ---------------------------------------------------------------------------
# Custom CSS Injection
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply restrained enterprise typography, flat surfaces, and hairline borders."""
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

            html, body, [class*="css"], .stApp {{
                font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                color: {COLOR_INK_TEXT};
                background-color: {COLOR_CANVAS};
            }}

            .stApp {{
                background-color: {COLOR_CANVAS};
            }}

            [data-testid="stHeader"] {{
                background-color: {COLOR_CANVAS};
                border-bottom: 1px solid {COLOR_BORDER};
            }}

            section[data-testid="stSidebar"] {{
                background-color: {COLOR_SIDEBAR};
                border-right: 1px solid {COLOR_BORDER};
            }}

            section[data-testid="stSidebar"] > div {{
                padding-top: 1.25rem;
            }}

            .block-container {{
                padding-top: 1.35rem;
                padding-bottom: 2.25rem;
                max-width: 1480px;
            }}

            /* Header Masthead */
            .sid-masthead {{
                display: flex;
                justify-content: space-between;
                align-items: flex-end;
                flex-wrap: wrap;
                gap: 0.75rem;
                padding-bottom: 0.9rem;
                margin-bottom: 1.0rem;
                border-bottom: 1px solid {COLOR_BORDER};
            }}

            .sid-kicker {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_MUTED};
                margin: 0 0 0.25rem 0;
            }}

            .sid-title {{
                font-size: 24px;
                font-weight: 600;
                letter-spacing: -0.01em;
                color: {COLOR_INK_TEXT};
                margin: 0;
                line-height: 1.2;
            }}

            .sid-meta {{
                font-family: 'IBM Plex Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 12px;
                color: {COLOR_INK_MUTED};
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 0.35rem 0.65rem;
            }}

            /* Sidebar Labels and Summary */
            .sidebar-section-title {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_MUTED};
                margin: 0 0 0.6rem 0;
                padding-bottom: 0.35rem;
                border-bottom: 1px solid {COLOR_BORDER};
            }}

            .sidebar-summary-box {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 0.75rem 0.85rem;
                margin: 0.75rem 0;
            }}

            .sidebar-summary-label {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_MUTED};
                margin-bottom: 0.25rem;
            }}

            .sidebar-summary-value {{
                font-family: 'IBM Plex Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 16px;
                font-weight: 600;
                color: {COLOR_INK_TEXT};
            }}

            .sidebar-summary-sub {{
                font-family: 'IBM Plex Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 11px;
                color: {COLOR_INK_MUTED};
                margin-top: 0.15rem;
            }}

            /* Operational Alert Strip (Flat, Uniform 1px Border, No Shadows, No Left Stripes) */
            .alert-stack {{
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
                margin-bottom: 1.0rem;
            }}

            .alert-banner {{
                display: flex;
                align-items: center;
                gap: 0.65rem;
                padding: 0.6rem 0.9rem;
                border-radius: 4px;
                border-width: 1px;
                border-style: solid;
                box-shadow: none;
                font-size: 13px;
                line-height: 1.4;
            }}

            .alert-critical {{
                background-color: #FBEAEA;
                border-color: #A62626;
                color: #A62626;
            }}

            .alert-warning {{
                background-color: #FDF4E3;
                border-color: #8A5A00;
                color: #8A5A00;
            }}

            .alert-nominal {{
                background-color: #EBF3EE;
                border-color: #2E6B47;
                color: #2E6B47;
            }}

            .status-dot {{
                width: 6px;
                height: 6px;
                border-radius: 50%;
                flex-shrink: 0;
            }}

            .dot-critical {{ background-color: #A62626; }}
            .dot-warning {{ background-color: #8A5A00; }}
            .dot-nominal {{ background-color: #2E6B47; }}

            .alert-tag {{
                font-family: 'IBM Plex Mono', monospace;
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.05em;
                text-transform: uppercase;
                white-space: nowrap;
            }}

            /* 5-Column KPI Grid */
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0.75rem;
                margin-bottom: 1.15rem;
            }}

            @media (max-width: 1100px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }}
            }}

            .kpi-card {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 0.85rem 1.0rem;
                box-shadow: none;
            }}

            .kpi-label {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_MUTED};
                margin-bottom: 0.4rem;
                display: flex;
                align-items: center;
                gap: 0.4rem;
            }}

            .kpi-value {{
                font-family: 'IBM Plex Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 25px;
                font-weight: 600;
                color: {COLOR_INK_TEXT};
                line-height: 1.15;
            }}

            .kpi-value-alert {{
                color: #A62626;
            }}

            .kpi-value-warn {{
                color: #8A5A00;
            }}

            .kpi-sub {{
                font-family: 'IBM Plex Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 11px;
                color: {COLOR_INK_MUTED};
                margin-top: 0.35rem;
            }}

            /* Section Headers */
            .section-heading {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_MUTED};
                margin: 1.15rem 0 0.6rem 0;
                padding-bottom: 0.3rem;
                border-bottom: 1px solid {COLOR_BORDER};
            }}

            /* Flat Chart and Panel Frames */
            .chart-frame {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 0.5rem 0.65rem 0.25rem 0.65rem;
                margin-bottom: 0.85rem;
                box-shadow: none;
            }}

            .empty-state-panel {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 2.25rem 1.5rem;
                text-align: center;
                margin: 1.0rem 0 1.5rem 0;
            }}

            .empty-state-title {{
                font-size: 15px;
                font-weight: 600;
                color: {COLOR_INK_TEXT};
                margin-bottom: 0.35rem;
            }}

            .empty-state-body {{
                font-size: 13px;
                color: {COLOR_INK_MUTED};
                margin: 0;
            }}

            /* Policy Cards on Tab 2 */
            .policy-card {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                padding: 0.95rem 1.1rem;
                margin-bottom: 0.75rem;
                box-shadow: none;
            }}

            .policy-phase {{
                font-family: 'IBM Plex Mono', monospace;
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.05em;
                text-transform: uppercase;
                color: {COLOR_INK_PRIMARY};
                margin-bottom: 0.3rem;
            }}

            .policy-title {{
                font-size: 15px;
                font-weight: 600;
                color: {COLOR_INK_TEXT};
                margin-bottom: 0.4rem;
            }}

            .policy-body {{
                font-size: 13px;
                color: {COLOR_INK_MUTED};
                line-height: 1.55;
                margin: 0;
            }}

            /* Skeleton Loader */
            @keyframes sidPulse {{
                0% {{ opacity: 0.45; }}
                50% {{ opacity: 0.85; }}
                100% {{ opacity: 0.45; }}
            }}

            .skeleton-grid {{
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0.75rem;
                margin-bottom: 1.0rem;
            }}

            .skeleton-card {{
                height: 88px;
                background-color: #E6E9ED;
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                animation: sidPulse 1.2s ease-in-out infinite;
            }}

            .skeleton-chart-row {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.75rem;
            }}

            .skeleton-chart {{
                height: 300px;
                background-color: #E6E9ED;
                border: 1px solid {COLOR_BORDER};
                border-radius: 4px;
                animation: sidPulse 1.2s ease-in-out infinite;
            }}

            /* Streamlit Input and Button Restraint */
            .stButton > button, .stDownloadButton > button {{
                border-radius: 4px;
                border: 1px solid {COLOR_BORDER};
                background-color: {COLOR_SURFACE};
                color: {COLOR_INK_TEXT};
                font-family: 'IBM Plex Sans', sans-serif;
                font-size: 13px;
                font-weight: 500;
                box-shadow: none;
                transition: none;
            }}

            .stButton > button:hover, .stDownloadButton > button:hover {{
                border-color: {COLOR_INK_PRIMARY};
                background-color: #EFF2F5;
                color: {COLOR_INK_TEXT};
                box-shadow: none;
            }}

            div[data-baseweb="select"] > div,
            div[data-baseweb="input"] > div {{
                border-radius: 4px !important;
                border-color: {COLOR_BORDER} !important;
                background-color: {COLOR_SURFACE} !important;
                box-shadow: none !important;
            }}

            /* Tabs Restraint */
            button[data-baseweb="tab"] {{
                font-family: 'IBM Plex Sans', sans-serif;
                font-size: 13px;
                font-weight: 500;
                color: {COLOR_INK_MUTED};
            }}

            button[data-baseweb="tab"][aria-selected="true"] {{
                color: {COLOR_INK_PRIMARY};
                font-weight: 600;
            }}

            /* Governance Footer */
            .sid-footer {{
                margin-top: 2.0rem;
                padding-top: 1.0rem;
                border-top: 1px solid {COLOR_BORDER};
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 1.25rem;
                color: {COLOR_INK_MUTED};
                font-size: 12px;
                line-height: 1.5;
            }}

            @media (max-width: 900px) {{
                .sid-footer {{
                    grid-template-columns: 1fr;
                }}
            }}

            .sid-footer-heading {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: {COLOR_INK_TEXT};
                margin-bottom: 0.25rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Data Ingestion + Startup Skeleton
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_incident_data(csv_path: str) -> pd.DataFrame:
    """Load preprocessed security incidents once and cache parsed timestamps."""
    df = pd.read_csv(csv_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    return df


def render_skeleton_loader(placeholder: st.delta_generator.DeltaGenerator) -> None:
    """Render neutral flat skeleton blocks during initial CSV ingestion."""
    placeholder.markdown(
        """
        <div class="skeleton-grid">
            <div class="skeleton-card"></div>
            <div class="skeleton-card"></div>
            <div class="skeleton-card"></div>
            <div class="skeleton-card"></div>
            <div class="skeleton-card"></div>
        </div>
        <div class="skeleton-chart-row">
            <div class="skeleton-chart"></div>
            <div class="skeleton-chart"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Shared Plotly Layout Helper
# ---------------------------------------------------------------------------
def build_chart_layout(title: str, height: int = 340, margin_override: dict | None = None) -> dict:
    """Return consistent operational Plotly layout tokens."""
    margin = dict(l=48, r=20, t=46, b=44)
    if margin_override:
        margin.update(margin_override)

    return dict(
        title=dict(
            text=title,
            font=dict(family="IBM Plex Sans, sans-serif", size=14, color=COLOR_INK_TEXT),
            x=0.0,
            xanchor="left",
            pad=dict(b=8),
        ),
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color=COLOR_INK_MUTED),
        paper_bgcolor=COLOR_SURFACE,
        plot_bgcolor=COLOR_SURFACE,
        height=height,
        margin=margin,
        hoverlabel=dict(
            bgcolor=COLOR_INK_TEXT,
            bordercolor=COLOR_INK_TEXT,
            font=dict(family="IBM Plex Sans, sans-serif", size=12, color=COLOR_SURFACE),
        ),
    )


# ---------------------------------------------------------------------------
# 7 Synchronized Plotly Chart Builders
# ---------------------------------------------------------------------------
def chart_incidents_by_category(sub_df: pd.DataFrame) -> go.Figure:
    """Chart 1: Vertical bar chart of incident volume by Attack Type."""
    counts = sub_df["Attack Type"].value_counts().reset_index()
    counts.columns = ["Attack Type", "Count"]
    max_val = int(counts["Count"].max()) if not counts.empty else 1

    fig = go.Figure(
        go.Bar(
            x=counts["Attack Type"],
            y=counts["Count"],
            marker_color=COLOR_INK_PRIMARY,
            width=0.52,
            text=[f"{v:,}" for v in counts["Count"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color=COLOR_INK_TEXT),
            hovertemplate="<b>%{x}</b><br>Incidents: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(**build_chart_layout("Incidents by Attack Category"))
    fig.update_xaxes(showgrid=False, linecolor=COLOR_GRID, tickfont=dict(color=COLOR_INK_TEXT))
    fig.update_yaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        zerolinecolor=COLOR_GRID,
        range=[0, max_val * 1.18],
        tickformat=",",
    )
    return fig


def chart_severity_distribution(sub_df: pd.DataFrame) -> go.Figure:
    """Chart 2: Donut chart of Severity Distribution using muted operational pigments."""
    counts = sub_df["Severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    active_labels = [sev for sev in SEVERITY_ORDER if counts[sev] > 0]
    active_values = [int(counts[sev]) for sev in active_labels]
    active_colors = [SEVERITY_COLORS[sev] for sev in active_labels]

    fig = go.Figure(
        go.Pie(
            labels=active_labels,
            values=active_values,
            hole=0.58,
            sort=False,
            marker=dict(colors=active_colors, line=dict(color=COLOR_SURFACE, width=2)),
            textinfo="percent",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color=COLOR_SURFACE),
            hovertemplate="<b>%{label}</b><br>Incidents: %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        **build_chart_layout("Severity Distribution", margin_override=dict(l=20, r=20, t=46, b=36)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.12,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=COLOR_INK_TEXT),
        ),
        annotations=[
            dict(
                text=f"<b>{len(sub_df):,}</b><br><span style='font-size:10px'>TOTAL</span>",
                x=0.5,
                y=0.5,
                font=dict(family="IBM Plex Mono, monospace", size=13, color=COLOR_INK_TEXT),
                showarrow=False,
            )
        ],
    )
    return fig


def chart_monthly_trend(sub_df: pd.DataFrame, exclude_oct_2023: bool) -> go.Figure:
    """Chart 3: Monthly Incident Trend with mean reference line, Oct 2023 note, and Z-score spikes."""
    monthly = aggregate_monthly_volume(sub_df, exclude_oct_2023=exclude_oct_2023)
    monthly = detect_monthly_anomalies(monthly, z_thresh=1.5)

    fig = go.Figure()
    if monthly.empty:
        fig.update_layout(**build_chart_layout("Monthly Incident Trend Over Time"))
        return fig

    mean_val = float(monthly["Incident_Count"].mean())

    fig.add_trace(
        go.Scatter(
            x=monthly["Month_Start"],
            y=monthly["Incident_Count"],
            mode="lines+markers",
            name="Monthly Volume",
            line=dict(color=COLOR_INK_PRIMARY, width=2),
            marker=dict(size=4, color=COLOR_INK_PRIMARY),
            hovertemplate="<b>%{x|%b %Y}</b><br>Incidents: %{y:,}<extra></extra>",
        )
    )

    anomalies = monthly[monthly["is_anomaly"]]
    if not anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies["Month_Start"],
                y=anomalies["Incident_Count"],
                mode="markers",
                name="Anomaly Spike (Z >= 1.5)",
                marker=dict(
                    size=9,
                    color=SEVERITY_COLORS["Critical"],
                    line=dict(color=COLOR_SURFACE, width=1.5),
                ),
                customdata=anomalies["z_score"],
                hovertemplate=(
                    "<b>%{x|%b %Y} (Spike)</b><br>"
                    "Incidents: %{y:,}<br>"
                    "Z-Score: +%{customdata:.2f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=mean_val,
        line_dash="dot",
        line_color="#7B8794",
        line_width=1.4,
        annotation_text=f"Mean: {mean_val:.1f}/mo",
        annotation_position="top left",
        annotation_font=dict(family="IBM Plex Mono, monospace", size=10, color=COLOR_INK_MUTED),
    )

    # Annotate October 2023 when present in the active series
    oct_row = monthly[monthly["Month_Start"] == pd.Timestamp("2023-10-01")]
    if not exclude_oct_2023 and not oct_row.empty:
        oct_count = int(oct_row["Incident_Count"].iloc[0])
        fig.add_annotation(
            x=pd.Timestamp("2023-10-01"),
            y=oct_count,
            text=f"Oct 2023 partial (11 days: {oct_count:,})",
            showarrow=True,
            arrowhead=1,
            arrowsize=0.8,
            arrowwidth=1,
            arrowcolor=COLOR_INK_MUTED,
            ax=-85,
            ay=-32,
            font=dict(family="IBM Plex Mono, monospace", size=10, color=COLOR_INK_MUTED),
            bgcolor=COLOR_SURFACE,
            bordercolor=COLOR_BORDER,
            borderwidth=1,
            borderpad=3,
        )

    fig.update_layout(
        **build_chart_layout("Monthly Incident Trend Over Time", margin_override=dict(l=48, r=24, t=46, b=44)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=COLOR_INK_MUTED),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLOR_GRID)
    fig.update_yaxes(showgrid=True, gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID, rangemode="tozero")
    return fig


def chart_temporal_heatmap(sub_df: pd.DataFrame) -> go.Figure:
    """Chart 4: Day-of-Week x Hour-of-Day activity heatmap in restrained single-hue slate."""
    pivot = pd.crosstab(sub_df["Day_of_Week"], sub_df["Incident_Hour"]).reindex(
        index=DAY_ORDER,
        columns=list(range(24)),
        fill_value=0,
    )

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[f"{hour:02d}" for hour in range(24)],
            y=DAY_ORDER,
            colorscale=[
                [0.00, "#EFF2F5"],
                [0.35, "#BCC6D1"],
                [0.70, "#5B7087"],
                [1.00, "#1E2D3D"],
            ],
            colorbar=dict(
                title=dict(text="Count", font=dict(size=11, color=COLOR_INK_MUTED)),
                thickness=10,
                len=0.82,
                tickfont=dict(family="IBM Plex Mono, monospace", size=10, color=COLOR_INK_MUTED),
            ),
            hovertemplate="<b>%{y}, %{x}:00</b><br>Incidents: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **build_chart_layout(
            "Temporal Activity Heatmap (Day x Hour)",
            margin_override=dict(l=88, r=24, t=46, b=44),
        )
    )
    fig.update_xaxes(
        title=dict(text="Hour of Day (00 to 23)", font=dict(size=11, color=COLOR_INK_MUTED)),
        showgrid=False,
        tickfont=dict(family="IBM Plex Mono, monospace", size=10),
    )
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickfont=dict(size=11, color=COLOR_INK_TEXT),
    )
    return fig


def chart_top_departments(sub_df: pd.DataFrame) -> go.Figure:
    """Chart 5: Horizontal bar chart of affected departments ranked by total volume with Open Critical counts."""
    summary = build_department_summary(sub_df).sort_values("Total_Incidents", ascending=True)
    max_val = int(summary["Total_Incidents"].max()) if not summary.empty else 1

    fig = go.Figure(
        go.Bar(
            x=summary["Total_Incidents"],
            y=summary["Department"],
            orientation="h",
            marker_color=COLOR_INK_PRIMARY,
            text=[
                f"{int(tot):,}  (Open Crit: {int(oc)})"
                for tot, oc in zip(summary["Total_Incidents"], summary["Open_Critical"])
            ],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=10.5, color=COLOR_INK_TEXT),
            customdata=np.stack(
                [summary["Open_Critical"], summary["Avg_Risk_Score"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Total Incidents: %{x:,}<br>"
                "Open Critical: %{customdata[0]:,}<br>"
                "Avg Risk Score: %{customdata[1]:.2f} / 25<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **build_chart_layout(
            "Top Affected Departments",
            margin_override=dict(l=146, r=125, t=46, b=40),
        )
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=COLOR_GRID,
        zerolinecolor=COLOR_GRID,
        range=[0, max_val * 1.38],
        tickformat=",",
    )
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11.5, color=COLOR_INK_TEXT))
    return fig


def chart_status_by_severity(sub_df: pd.DataFrame) -> go.Figure:
    """Chart 6: Stacked bar chart of Incident Status segmented by Severity."""
    crosstab = pd.crosstab(sub_df["Status"], sub_df["Severity"]).reindex(
        index=STATUS_ORDER,
        columns=SEVERITY_ORDER,
        fill_value=0,
    )

    fig = go.Figure()
    for sev in SEVERITY_ORDER:
        fig.add_trace(
            go.Bar(
                name=sev,
                x=STATUS_ORDER,
                y=crosstab[sev].values,
                marker_color=SEVERITY_COLORS[sev],
                hovertemplate=f"<b>%{{x}} | {sev}</b><br>Incidents: %{{y:,}}<extra></extra>",
            )
        )

    fig.update_layout(
        **build_chart_layout("Incident Status by Severity", margin_override=dict(l=52, r=20, t=46, b=48)),
        barmode="stack",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=COLOR_INK_TEXT),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLOR_GRID, tickfont=dict(color=COLOR_INK_TEXT))
    fig.update_yaxes(showgrid=True, gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID, tickformat=",")
    return fig


def chart_risk_matrix(matrix_df: pd.DataFrame) -> go.Figure:
    """
    Chart 7: Interactive 5x5 Quantitative Risk Matrix Heatmap (Likelihood 1-5 vs Impact 1-5).
    Displays both incident count and RS = LxI in each cell, with a dark outline around Critical Risk (RS >= 17).
    """
    # Align ascending numeric y=[1..5] so Likelihood 5 renders at the top and 1 at the bottom
    matrix_asc = matrix_df.reindex(index=[1, 2, 3, 4, 5], columns=[1, 2, 3, 4, 5], fill_value=0)

    tier_z = np.zeros((5, 5), dtype=int)
    score_grid = np.zeros((5, 5), dtype=int)
    for r_idx, l_val in enumerate([1, 2, 3, 4, 5]):
        for c_idx, i_val in enumerate([1, 2, 3, 4, 5]):
            rs = l_val * i_val
            score_grid[r_idx, c_idx] = rs
            if rs <= 5:
                tier_z[r_idx, c_idx] = 0
            elif rs <= 11:
                tier_z[r_idx, c_idx] = 1
            elif rs <= 16:
                tier_z[r_idx, c_idx] = 2
            else:
                tier_z[r_idx, c_idx] = 3

    discrete_scale = [
        [0.00, "#E6F0EA"],
        [0.25, "#E6F0EA"],
        [0.25, "#F6ECD6"],
        [0.50, "#F6ECD6"],
        [0.50, "#F5E1D4"],
        [0.75, "#F5E1D4"],
        [0.75, "#F4D6D6"],
        [1.00, "#F4D6D6"],
    ]

    customdata = np.stack([matrix_asc.values, score_grid], axis=-1)

    fig = go.Figure(
        go.Heatmap(
            z=tier_z,
            x=[1, 2, 3, 4, 5],
            y=[1, 2, 3, 4, 5],
            colorscale=discrete_scale,
            zmin=0,
            zmax=3,
            showscale=False,
            xgap=2,
            ygap=2,
            customdata=customdata,
            hovertemplate=(
                "<b>Likelihood %{y} x Impact %{x}</b><br>"
                "Risk Score (RS): %{customdata[1]} / 25<br>"
                "Incidents: %{customdata[0]:,}<extra></extra>"
            ),
        )
    )

    for l_val in [1, 2, 3, 4, 5]:
        for i_val in [1, 2, 3, 4, 5]:
            count = int(matrix_asc.loc[l_val, i_val])
            rs = l_val * i_val
            cell_color = "#8A1C1C" if rs >= 17 else COLOR_INK_TEXT
            fig.add_annotation(
                x=i_val,
                y=l_val,
                text=f"<b>{count:,}</b><br><span style='font-size:10px'>RS = {rs}</span>",
                showarrow=False,
                font=dict(family="IBM Plex Mono, monospace", size=11, color=cell_color),
            )

    # Exact polygon boundary around Critical Risk cells: (I=4,L=5), (I=5,L=5), (I=5,L=4) where RS >= 17
    fig.add_shape(
        type="path",
        path="M 3.5,5.5 L 5.5,5.5 L 5.5,3.5 L 4.5,3.5 L 4.5,4.5 L 3.5,4.5 Z",
        line=dict(color=COLOR_INK_TEXT, width=2.5),
        fillcolor="rgba(0,0,0,0)",
    )

    fig.add_annotation(
        x=4.5,
        y=5.42,
        text="CRITICAL ZONE (RS >= 17)",
        showarrow=False,
        font=dict(family="IBM Plex Mono, monospace", size=9.5, color=COLOR_INK_TEXT),
        yshift=10,
    )

    fig.update_layout(
        **build_chart_layout(
            "5x5 Quantitative Risk Matrix (Likelihood x Impact)",
            height=410,
            margin_override=dict(l=58, r=20, t=54, b=52),
        )
    )
    fig.update_xaxes(
        title=dict(text="Impact (1 = Minimal to 5 = Severe)", font=dict(size=11.5, color=COLOR_INK_MUTED)),
        tickmode="array",
        tickvals=[1, 2, 3, 4, 5],
        range=[0.5, 5.5],
        showgrid=False,
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=COLOR_INK_TEXT),
    )
    fig.update_yaxes(
        title=dict(text="Likelihood (1 = Rare to 5 = Almost Certain)", font=dict(size=11.5, color=COLOR_INK_MUTED)),
        tickmode="array",
        tickvals=[1, 2, 3, 4, 5],
        range=[0.5, 5.5],
        showgrid=False,
        tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=COLOR_INK_TEXT),
    )
    return fig


# ---------------------------------------------------------------------------
# UI Renderers (Alerts, KPI Strip, Footer, Tab 2)
# ---------------------------------------------------------------------------
def render_alert_strip(alerts: list[dict[str, str]], has_records: bool) -> None:
    """Render flat bordered operational alert banners."""
    if not has_records:
        return

    if not alerts:
        st.markdown(
            """
            <div class="alert-stack">
                <div class="alert-banner alert-nominal">
                    <span class="status-dot dot-nominal"></span>
                    <span class="alert-tag">OPERATIONAL STATUS: NOMINAL</span>
                    <span>All active thresholds are within normal operating limits (Open Critical &lt; 5, Avg Risk &lt; 15.0, Avg MTTR &lt;= 24.0 hrs).</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    banners_html = []
    for alert in alerts:
        level_class = "alert-critical" if alert["level"] == "critical" else "alert-warning"
        dot_class = "dot-critical" if alert["level"] == "critical" else "dot-warning"
        banners_html.append(
            f'<div class="alert-banner {level_class}">'
            f'<span class="status-dot {dot_class}"></span>'
            f'<span class="alert-tag">{alert["label"]}</span>'
            f'<span>{alert["detail"]}</span>'
            f"</div>"
        )

    st.markdown(f'<div class="alert-stack">{"".join(banners_html)}</div>', unsafe_allow_html=True)


def render_kpi_strip(kpis: dict[str, object]) -> None:
    """Render the 5-metric executive KPI bar using tabular monospace figures."""
    total_str = f"{kpis['total']:,}"
    open_crit = int(kpis["open_critical"])
    open_crit_str = f"{open_crit:,}"
    mttd_str = f"{kpis['avg_mttd']:.2f}" if kpis["avg_mttd"] is not None else "N/A"
    mttr_str = f"{kpis['avg_mttr']:.2f}" if kpis["avg_mttr"] is not None else "N/A"
    risk_str = f"{kpis['avg_risk']:.2f}" if kpis["avg_risk"] is not None else "N/A"

    crit_val_cls = "kpi-value kpi-value-alert" if open_crit >= 5 else "kpi-value"
    mttr_val_cls = (
        "kpi-value kpi-value-warn"
        if (kpis["avg_mttr"] is not None and kpis["avg_mttr"] > 24.0)
        else "kpi-value"
    )
    risk_val_cls = (
        "kpi-value kpi-value-alert"
        if (kpis["avg_risk"] is not None and kpis["avg_risk"] >= 15.0)
        else "kpi-value"
    )

    crit_dot = '<span class="status-dot dot-critical"></span>' if open_crit >= 5 else ""
    mttr_dot = (
        '<span class="status-dot dot-warning"></span>'
        if (kpis["avg_mttr"] is not None and kpis["avg_mttr"] > 24.0)
        else ""
    )
    risk_dot = (
        '<span class="status-dot dot-critical"></span>'
        if (kpis["avg_risk"] is not None and kpis["avg_risk"] >= 15.0)
        else ""
    )

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total Incidents</div>
                <div class="kpi-value">{total_str}</div>
                <div class="kpi-sub">Active filtered scope</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">{crit_dot}Open Critical</div>
                <div class="{crit_val_cls}">{open_crit_str}</div>
                <div class="kpi-sub">Alert threshold: &gt;= 5</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Avg MTTD (hrs)</div>
                <div class="kpi-value">{mttd_str}</div>
                <div class="kpi-sub">Mean time to detect</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">{mttr_dot}Avg MTTR (hrs)</div>
                <div class="{mttr_val_cls}">{mttr_str}</div>
                <div class="kpi-sub">SLA ceiling: 24.0 hrs</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">{risk_dot}Avg Risk Score</div>
                <div class="{risk_val_cls}">{risk_str}</div>
                <div class="kpi-sub">Scale: 1 to 25 (Alert &gt;= 15)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_governance_footer() -> None:
    """Render compact institutional governance and privacy notice footer."""
    st.markdown(
        """
        <div class="sid-footer">
            <div>
                <div class="sid-footer-heading">Data Governance &amp; Usage Terms</div>
                <div>
                    Security Incident Dashboard (SID) is an academic analytical workbench developed by
                    MNSUAM Group 4 for the 5th-Semester Information Security course. Threshold evaluations,
                    SLA benchmarks, and NIST SP 800-61 mappings are intended strictly for educational
                    demonstration and coursework assessment.
                </div>
            </div>
            <div>
                <div class="sid-footer-heading">Privacy &amp; Anonymization Notice</div>
                <div>
                    All 40,000 incident records originate from a public anonymized cybersecurity benchmark
                    dataset enriched with deterministic synthetic organizational mappings (SEED = 42).
                    Zero real personally identifiable information (PII), user credentials, or live
                    institutional network logs are stored or processed by this application.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_policy_tab(filtered_df: pd.DataFrame) -> None:
    """Render Tab 2: Dynamic Department Risk Assessment and NIST SP 800-61 Policy Controls."""
    st.markdown('<div class="section-heading">Dynamic Department Risk &amp; Backlog Assessment</div>', unsafe_allow_html=True)

    if filtered_df.empty:
        st.markdown(
            """
            <div class="empty-state-panel">
                <div class="empty-state-title">No records available for risk assessment</div>
                <p class="empty-state-body">
                    Adjust or reset the sidebar filters to compute departmental risk summaries and SLA exposure.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    dept_summary = build_department_summary(filtered_df)
    top_backlog = dept_summary.iloc[0]
    second_backlog = dept_summary.iloc[1] if len(dept_summary) > 1 else None
    crit_subset = filtered_df[filtered_df["Severity"] == "Critical"]
    crit_mttr = float(crit_subset["Time_to_Resolve_Hrs"].mean()) if not crit_subset.empty else 0.0

    # Dynamic operational briefing derived from active filtered data
    second_clause = (
        f" followed by {second_backlog['Department']} ({int(second_backlog['Open_Critical'])} Open Critical, "
        f"Avg Risk {second_backlog['Avg_Risk_Score']:.2f})"
        if second_backlog is not None
        else ""
    )
    sla_status_note = (
        f"Critical-severity MTTR currently averages {crit_mttr:.2f} hrs, exceeding the 24.0-hour SLA ceiling "
        f"by {crit_mttr - 24.0:.2f} hrs."
        if crit_mttr > 24.0
        else f"Critical-severity MTTR currently averages {crit_mttr:.2f} hrs, within the 24.0-hour SLA ceiling."
    )

    st.markdown(
        f"""
        <div class="policy-card">
            <div class="policy-phase">LIVE EXPOSURE FINDING (ACTIVE FILTER SCOPE)</div>
            <div class="policy-title">Departmental Backlog &amp; Critical SLA Posture</div>
            <p class="policy-body">
                In the active dataset slice ({len(filtered_df):,} incidents), <strong>{top_backlog['Department']}</strong>
                carries the highest unresolved Critical backlog with <strong>{int(top_backlog['Open_Critical'])} Open Critical</strong>
                incidents (Avg Risk {top_backlog['Avg_Risk_Score']:.2f} / 25){second_clause}.
                {sla_status_note} Priority triage should focus on Segment C Firewall logs (Human Resources) and
                Segment A Server endpoints (IT &amp; Infrastructure) where unresolved high-impact alerts concentrate.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    display_dept = dept_summary.copy()
    display_dept["Avg_Risk_Score"] = display_dept["Avg_Risk_Score"].round(2)
    display_dept["Avg_MTTR_Hrs"] = display_dept["Avg_MTTR_Hrs"].round(2)
    display_dept["Critical_MTTR_Hrs"] = display_dept["Critical_MTTR_Hrs"].round(2)

    st.dataframe(
        display_dept,
        width="stretch",
        hide_index=True,
        column_config={
            "Department": st.column_config.TextColumn("Department"),
            "Total_Incidents": st.column_config.NumberColumn("Total Incidents", format="%d"),
            "Critical_Incidents": st.column_config.NumberColumn("Critical Total", format="%d"),
            "Open_Critical": st.column_config.NumberColumn("Open Critical", format="%d"),
            "Avg_Risk_Score": st.column_config.NumberColumn("Avg Risk (/25)", format="%.2f"),
            "Avg_MTTR_Hrs": st.column_config.NumberColumn("Avg MTTR (hrs)", format="%.2f"),
            "Critical_MTTR_Hrs": st.column_config.NumberColumn("Critical MTTR (hrs)", format="%.2f"),
        },
    )

    st.markdown('<div class="section-heading">NIST SP 800-61 Rev. 2 Incident Response Policy Controls</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown(
            """
            <div class="policy-card">
                <div class="policy-phase">PHASE 1 : PREPARATION</div>
                <div class="policy-title">Asset Criticality Tiering &amp; Escalation Playbooks</div>
                <p class="policy-body">
                    Assign dedicated Tier-2 incident owners for Segment C Firewall (Human Resources) and
                    Segment A Server (IT &amp; Infrastructure) infrastructure. Enforce mandatory runbook drills
                    for DDoS, Malware, and Intrusion scenarios, and establish automated paging whenever
                    Open Critical counts reach 5 or higher.
                </p>
            </div>
            <div class="policy-card">
                <div class="policy-phase">PHASE 2 : DETECTION &amp; ANALYSIS</div>
                <div class="policy-title">Correlated SIEM Triage &amp; Anomaly Scoring</div>
                <p class="policy-body">
                    Correlate Anomaly Scores (&gt;= 70.0) with Malware Indicators (IoC Detected) and
                    Alerts/Warnings directly inside SIEM correlation rules to auto-promote High-severity
                    events to Critical. Review monthly Z-score spikes (&gt;= 1.5) during weekly SOC
                    capacity briefings to distinguish sustained campaigns from baseline noise.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="policy-card">
                <div class="policy-phase">PHASE 3 : CONTAINMENT, ERADICATION &amp; RECOVERY</div>
                <div class="policy-title">24-Hour Critical MTTR SLA Enforcement</div>
                <p class="policy-body">
                    Eliminate the Critical-tier MTTR gap (baseline 32.71 hrs against a 24.0-hour SLA) by
                    pre-authorizing automated firewall blocklists and endpoint network isolation for events
                    scoring Risk_Score &gt;= 17. Require mandatory supervisor review for any Ignored action
                    paired with an active IoC indicator.
                </p>
            </div>
            <div class="policy-card">
                <div class="policy-phase">PHASE 4 : POST-INCIDENT ACTIVITY</div>
                <div class="policy-title">Closed-Loop Evidence Review &amp; Metric Governance</div>
                <p class="policy-body">
                    Conduct blameless post-mortems within 5 business days of every Critical closure to audit
                    root cause, containment bottlenecks, and false-positive ratios. Export monthly filtered
                    incident ledgers from SID to track Open Critical burn-down across all six departments.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main Application Flow
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    if not DATA_PATH.exists():
        st.error(
            f"Dataset file '{DATA_PATH}' not found in the working directory. "
            "Run load_and_prepare_data.py or place cleaned_security_incidents.csv next to app.py."
        )
        st.stop()

    # Initial startup skeleton loader (shown once per browser session)
    if "sid_initialized" not in st.session_state:
        skeleton_slot = st.empty()
        render_skeleton_loader(skeleton_slot)
        df = load_incident_data(str(DATA_PATH))
        time.sleep(0.25)
        skeleton_slot.empty()
        st.session_state["sid_initialized"] = True
    else:
        df = load_incident_data(str(DATA_PATH))

    all_attacks = sorted(df["Attack Type"].unique().tolist())
    all_severities = [s for s in SEVERITY_ORDER if s in df["Severity"].unique()]
    all_departments = sorted(df["Department"].unique().tolist())
    all_statuses = ["Open", "Investigating", "Contained", "Closed"]

    # Initialize session state keys for deterministic filter reset
    default_state = {
        "flt_date_range": (DEFAULT_START_DATE, DEFAULT_END_DATE),
        "flt_attacks": all_attacks,
        "flt_severities": all_severities,
        "flt_departments": all_departments,
        "flt_statuses": all_statuses,
        "flt_exclude_oct": False,
    }
    for key, default_val in default_state.items():
        if key not in st.session_state:
            st.session_state[key] = default_val

    def reset_all_filters() -> None:
        st.session_state["flt_date_range"] = (DEFAULT_START_DATE, DEFAULT_END_DATE)
        st.session_state["flt_attacks"] = all_attacks
        st.session_state["flt_severities"] = all_severities
        st.session_state["flt_departments"] = all_departments
        st.session_state["flt_statuses"] = all_statuses
        st.session_state["flt_exclude_oct"] = False

    # -----------------------------------------------------------------------
    # Left Sidebar: 5 Synchronized Filters + Controls
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown('<div class="sidebar-section-title">SOC Filter Controls</div>', unsafe_allow_html=True)

        date_selection = st.date_input(
            "Date Range",
            min_value=DEFAULT_START_DATE,
            max_value=MAX_PICKER_DATE,
            key="flt_date_range",
            help="Dataset covers 2020-01-01 to 2023-10-11. Select a future range up to 2026-12-31 to test empty-state handling.",
        )

        selected_attacks = st.multiselect(
            "Attack Type",
            options=all_attacks,
            key="flt_attacks",
        )

        selected_severities = st.multiselect(
            "Severity",
            options=all_severities,
            key="flt_severities",
        )

        selected_departments = st.multiselect(
            "Department",
            options=all_departments,
            key="flt_departments",
        )

        selected_statuses = st.multiselect(
            "Incident Status",
            options=all_statuses,
            key="flt_statuses",
        )

        exclude_oct_2023 = st.checkbox(
            "Exclude partial final month (Oct 2023) in trend chart",
            key="flt_exclude_oct",
        )

        # Compute live filtered slice using vectorized engine
        filtered_df = filter_incidents(
            df=df,
            date_range=date_selection,
            attack_types=selected_attacks,
            severities=selected_severities,
            departments=selected_departments,
            statuses=selected_statuses,
        )

        pct_active = (len(filtered_df) / len(df) * 100.0) if len(df) > 0 else 0.0
        st.markdown(
            f"""
            <div class="sidebar-summary-box">
                <div class="sidebar-summary-label">Active Record Scope</div>
                <div class="sidebar-summary-value">{len(filtered_df):,} / {len(df):,}</div>
                <div class="sidebar-summary-sub">{pct_active:.1f}% of baseline ledger</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button("Reset Filters", on_click=reset_all_filters, width="stretch")

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_bytes,
            file_name="filtered_security_incidents.csv",
            mime="text/csv",
            disabled=filtered_df.empty,
            width="stretch",
            key="sidebar_csv_download",
        )

    # -----------------------------------------------------------------------
    # Masthead Header
    # -----------------------------------------------------------------------
    if isinstance(date_selection, (tuple, list)):
        if len(date_selection) == 2:
            window_label = f"{date_selection[0].isoformat()} to {date_selection[1].isoformat()}"
        elif len(date_selection) == 1:
            window_label = f"{date_selection[0].isoformat()} (single day)"
        else:
            window_label = "No window selected"
    else:
        window_label = f"{date_selection.isoformat()}"

    st.markdown(
        f"""
        <div class="sid-masthead">
            <div>
                <div class="sid-kicker">Enterprise Security Operations Center : MNSUAM Group 4</div>
                <h1 class="sid-title">Security Incident Dashboard (SID)</h1>
            </div>
            <div class="sid-meta">WINDOW: {window_label} | RECORDS: {len(filtered_df):,}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Primary Navigation Tabs
    # -----------------------------------------------------------------------
    tab_dashboard, tab_policy = st.tabs(
        ["Live SOC Dashboard", "Risk Assessment & NIST SP 800-61 Policy Controls"]
    )

    with tab_dashboard:
        kpis = compute_kpis(filtered_df)
        alerts = evaluate_alerts(kpis)

        # Executive Alert Strip and 5-Metric KPI Bar
        render_alert_strip(alerts, has_records=not filtered_df.empty)
        render_kpi_strip(kpis)

        # Zero-Crash Empty-State Fail-Safe
        if filtered_df.empty:
            st.markdown(
                """
                <div class="empty-state-panel">
                    <div class="empty-state-title">No Matching Security Incidents</div>
                    <p class="empty-state-body">
                        No incidents match the selected filter combination. Adjust or reset the sidebar filters to restore records.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_governance_footer()
            return

        # -------------------------------------------------------------------
        # Central Analytics Grid (6 Synchronized Plotly Charts)
        # -------------------------------------------------------------------
        st.markdown('<div class="section-heading">Incident Distribution &amp; Temporal Telemetry</div>', unsafe_allow_html=True)

        row1_col1, row1_col2 = st.columns([1.15, 0.85], gap="medium")
        with row1_col1:
            with st.container(border=True):
                st.plotly_chart(
                    chart_incidents_by_category(filtered_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
        with row1_col2:
            with st.container(border=True):
                st.plotly_chart(
                    chart_severity_distribution(filtered_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )

        row2_col1, row2_col2 = st.columns([1.1, 0.9], gap="medium")
        with row2_col1:
            with st.container(border=True):
                st.plotly_chart(
                    chart_monthly_trend(filtered_df, exclude_oct_2023=exclude_oct_2023),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
        with row2_col2:
            with st.container(border=True):
                st.plotly_chart(
                    chart_temporal_heatmap(filtered_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )

        row3_col1, row3_col2 = st.columns([1.1, 0.9], gap="medium")
        with row3_col1:
            with st.container(border=True):
                st.plotly_chart(
                    chart_top_departments(filtered_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
        with row3_col2:
            with st.container(border=True):
                st.plotly_chart(
                    chart_status_by_severity(filtered_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )

        # -------------------------------------------------------------------
        # Bottom Risk & Triage Panel (5x5 Risk Matrix + Drill-Down Table)
        # -------------------------------------------------------------------
        st.markdown('<div class="section-heading">Quantitative Risk Matrix &amp; High-Risk Incident Triage</div>', unsafe_allow_html=True)

        risk_col, table_col = st.columns([0.92, 1.08], gap="medium")

        with risk_col:
            with st.container(border=True):
                matrix_df = build_risk_matrix(filtered_df)
                st.plotly_chart(
                    chart_risk_matrix(matrix_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )

        with table_col:
            with st.container(border=True):
                hdr_col, btn_col = st.columns([0.68, 0.32], vertical_alignment="center")
                with hdr_col:
                    st.markdown(
                        "<div style='font-size:14px; font-weight:600; color:#1F2933; margin-bottom:0.25rem;'>"
                        "High-Risk Incident Drill-Down (Top 250 by Risk Score)</div>",
                        unsafe_allow_html=True,
                    )
                with btn_col:
                    st.download_button(
                        label="Export Table CSV",
                        data=csv_bytes,
                        file_name="high_risk_incident_triage.csv",
                        mime="text/csv",
                        width="stretch",
                        key="triage_csv_download",
                    )

                triage_cols = [
                    "Incident_ID",
                    "Timestamp",
                    "Department",
                    "Attack Type",
                    "Severity",
                    "Status",
                    "Source IP Address",
                    "Destination IP Address",
                    "Time_to_Resolve_Hrs",
                    "Risk_Score",
                    "Risk_Category",
                ]
                triage_df = (
                    filtered_df[triage_cols]
                    .sort_values(["Risk_Score", "Time_to_Resolve_Hrs"], ascending=[False, False])
                    .head(250)
                    .copy()
                )
                triage_df["Timestamp"] = triage_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

                st.dataframe(
                    triage_df,
                    width="stretch",
                    height=352,
                    hide_index=True,
                    column_config={
                        "Incident_ID": st.column_config.TextColumn("Incident ID"),
                        "Timestamp": st.column_config.TextColumn("Timestamp"),
                        "Department": st.column_config.TextColumn("Department"),
                        "Attack Type": st.column_config.TextColumn("Attack Type"),
                        "Severity": st.column_config.TextColumn("Severity"),
                        "Status": st.column_config.TextColumn("Status"),
                        "Source IP Address": st.column_config.TextColumn("Source IP"),
                        "Destination IP Address": st.column_config.TextColumn("Dest IP"),
                        "Time_to_Resolve_Hrs": st.column_config.NumberColumn("MTTR (hrs)", format="%.2f"),
                        "Risk_Score": st.column_config.NumberColumn("Risk Score", format="%d"),
                        "Risk_Category": st.column_config.TextColumn("Risk Tier"),
                    },
                )

    with tab_policy:
        render_policy_tab(filtered_df)

    render_governance_footer()


if __name__ == "__main__":
    main()