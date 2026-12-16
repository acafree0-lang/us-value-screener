"""Streamlit main dashboard for US Mega-Cap Quality & Value Screener."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config as _config_mod
import macro_engine as _macro_mod
import ai_analyst as _ai_mod
import stock_engine as _stock_mod
import scorer as _scorer_mod

# Streamlit Cloud hot-deploy guard: reload updated modules if an older version is still cached in sys.modules
if (
    not hasattr(_config_mod, "RSI_PERIOD")
    or not hasattr(_config_mod, "FALLBACK_GEMINI_MODELS")
    or "타점" in getattr(_config_mod, "ACTION_SIGNAL_LABELS", {}).get("STRONG_BUY", "")
):
    _config_mod = importlib.reload(_config_mod)
if getattr(_macro_mod, "MACRO_CACHE_KEY", "") != "macro:official_3tier_v4":
    _macro_mod = importlib.reload(_macro_mod)
if getattr(_ai_mod, "AI_CACHE_PREFIX", "") != "ai_report:v3:":
    _ai_mod = importlib.reload(_ai_mod)
if not hasattr(_stock_mod, "build_short_term_timing_summary"):
    _stock_mod = importlib.reload(_stock_mod)
if "타점" in getattr(_scorer_mod, "ACTION_SIGNAL_LABELS", {}).get("STRONG_BUY", ""):
    _scorer_mod = importlib.reload(_scorer_mod)

from ai_analyst import (
    analyze_stock_with_gemini,
    fetch_ticker_news,
    get_gemini_status_summary,
    reset_unavailable_models,
)
from config import (
    ACTION_SIGNAL_LABELS,
    DEFAULT_CATEGORY_WEIGHTS,
)
from db_cache import clear_all_cache, default_cache
from scorer import score_universe
from stock_engine import build_short_term_timing_summary, build_universe_dataset
from universe import build_universe, parse_custom_tickers

# ---------------------------------------------------------------------------
# Page Configuration & Custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="US Mega-Cap Quality & Value Screener",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
    }
    /* Global Typography Hierarchy & Light/Dark Contrast */
    h1 {
        font-size: 1.85rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        color: var(--text-color) !important;
    }
    .stTabs [data-baseweb="tab-list"] button p {
        font-size: 0.96rem !important;
        font-weight: 700 !important;
    }
    .stTabs h3 {
        font-size: 1.12rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    .stTabs h4 {
        font-size: 1.02rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: var(--text-color) !important;
        opacity: 0.84 !important;
        font-size: 0.84rem !important;
        line-height: 1.48 !important;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: var(--text-color);
    }
    [data-testid="stSidebar"] h2 {
        font-size: 1.18rem !important;
        font-weight: 800 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stSidebar"] h3 {
        font-size: 1.00rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: var(--text-color) !important;
        opacity: 0.88 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.28rem !important;
        font-weight: 700 !important;
    }

    /* Unified Stage 1~3 Headers */
    .tier-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin: 18px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.35);
    }
    .tier-title {
        font-size: 1.30rem;
        font-weight: 800;
        line-height: 1.3;
        color: var(--text-color);
        letter-spacing: -0.01em;
    }
    .group-header {
        font-size: 0.94rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 10px 0 6px 0;
    }

    /* High-Contrast Top Strategy Banner */
    .action-banner {
        border-radius: 12px;
        padding: 15px 19px;
        margin-bottom: 16px;
        border: 1px solid #94a3b8;
        color: #0f172a;
    }
    .banner-red { background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%); border-left: 6px solid #dc2626; }
    .banner-purple { background: linear-gradient(135deg, #faf5ff 0%, #eff6ff 100%); border-left: 6px solid #7c3aed; }
    .banner-blue { background: linear-gradient(135deg, #eff6ff 0%, #ecfdf5 100%); border-left: 6px solid #2563eb; }
    .banner-orange { background: linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%); border-left: 6px solid #ea580c; }
    .banner-yellow { background: linear-gradient(135deg, #fffbeb 0%, #fefce8 100%); border-left: 6px solid #d97706; }
    .banner-green { background: linear-gradient(135deg, #f0fdf4 0%, #f8fafc 100%); border-left: 6px solid #16a34a; }
    .banner-title {
        font-size: 1.12rem;
        font-weight: 800;
        color: #0f172a;
    }
    .banner-budget {
        font-size: 0.94rem;
        font-weight: 800;
        color: #0f172a;
        background: #ffffff;
        padding: 5px 12px;
        border-radius: 8px;
        border: 1px solid #94a3b8;
    }
    .banner-guide {
        font-size: 0.90rem;
        color: #0f172a;
        margin-top: 8px;
        font-weight: 500;
        line-height: 1.5;
    }
    .banner-meta-row {
        margin-top: 7px;
        font-size: 0.82rem;
        color: #1e293b;
        line-height: 1.45;
    }

    /* High-Contrast Macro & Timing Cards */
    .macro-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        min-height: 136px;
        color: #0f172a;
    }
    .macro-card-red { border-left: 4px solid #dc2626; background: #fef2f2; }
    .macro-card-yellow { border-left: 4px solid #d97706; background: #fffbeb; }
    .macro-card-green { border-left: 4px solid #16a34a; background: #f0fdf4; }
    .macro-card-blue { border-left: 4px solid #2563eb; background: #eff6ff; }
    .macro-card-orange { border-left: 4px solid #ea580c; background: #fff7ed; }
    .macro-card-redblue { border-left: 4px solid #dc2626; border-right: 4px solid #2563eb; background: linear-gradient(135deg, #fef2f2 0%, #eff6ff 100%); }
    .macro-title {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 4px;
        flex-wrap: wrap;
    }
    .freq-tag {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        color: #0f172a;
        background: #cbd5e1;
        border-radius: 4px;
        padding: 1px 6px;
        margin-right: 5px;
    }
    .bottom-pill {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        color: #1e3a8a;
        background: #dbeafe;
        border: 1px solid #60a5fa;
        border-radius: 999px;
        padding: 1px 7px;
        margin-left: 4px;
    }
    .lock-pill {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        color: #7f1d1d;
        background: #fee2e2;
        border: 1px solid #f87171;
        border-radius: 6px;
        padding: 3px 8px;
        margin-top: 5px;
    }
    .macro-val {
        font-size: 1.22rem;
        font-weight: 800;
        color: #0f172a;
        margin: 6px 0 3px 0;
    }
    .macro-sub {
        font-size: 0.80rem;
        color: #1e293b;
        line-height: 1.42;
    }
    .macro-sub-muted {
        font-size: 0.78rem;
        color: #334155;
        line-height: 1.40;
    }

    /* Badges & Chips */
    .chip-warn {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 3px 5px 0 0;
        background: #ffe4e6;
        color: #881337;
        border: 1px solid #fda4af;
    }
    .chip-btm {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 3px 5px 0 0;
        background: #dbeafe;
        color: #1e3a8a;
        border: 1px solid #93c5fd;
    }
    .chip-tag {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 3px 5px 0 0;
        background: #e2e8f0;
        color: #0f172a;
        border: 1px solid #94a3b8;
    }
    .gate-badge-green { background: #dcfce7; color: #14532d; border: 1px solid #86efac; padding: 3px 11px; border-radius: 999px; font-weight: 700; font-size: 0.84rem; }
    .gate-badge-yellow { background: #fef3c7; color: #78350f; border: 1px solid #fcd34d; padding: 3px 11px; border-radius: 999px; font-weight: 700; font-size: 0.84rem; }
    .gate-badge-red { background: #fee2e2; color: #7f1d1d; border: 1px solid #fca5a5; padding: 3px 11px; border-radius: 999px; font-weight: 700; font-size: 0.84rem; }
    .gate-badge-turn { background: #ede9fe; color: #4c1d95; border: 1px solid #a78bfa; padding: 3px 11px; border-radius: 999px; font-weight: 700; font-size: 0.84rem; margin-left: 6px; }
    .scale-pill {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        background: #dbeafe;
        color: #1e3a8a;
        border: 1px solid #93c5fd;
        margin-top: 5px;
    }

    /* High-Contrast Stock Pick Cards */
    .pick-card {
        box-sizing: border-box;
        overflow: hidden;
        border: 1px solid #94a3b8;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 14px;
        background: #ffffff;
        color: #0f172a;
    }
    .pick-header-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 8px 12px;
    }
    .pick-score-box {
        text-align: right;
        margin-left: auto;
        max-width: 100%;
    }
    .pick-card-buy {
        border-top: 4px solid #16a34a;
        background: #fcfdfc;
    }
    .pick-card-watch {
        border-top: 4px solid #2563eb;
        background: #fafcff;
    }
    .pick-card-custom {
        border-top: 4px solid #f59e0b;
        background: #fffdf7;
    }
    .pick-ticker {
        font-size: 1.20rem;
        font-weight: 800;
        color: #0f172a;
    }
    .pick-company {
        font-size: 0.92rem;
        font-weight: 600;
        color: #1e293b;
        margin-left: 6px;
    }
    .pick-meta {
        font-size: 0.81rem;
        color: #334155;
        margin-top: 3px;
    }
    .pick-score {
        font-size: 1.24rem;
        font-weight: 800;
        color: #1d4ed8;
    }
    .pick-score-sub {
        font-size: 0.79rem;
        color: #334155;
        font-weight: 600;
    }
    .pick-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 8px;
        margin-top: 10px;
        font-size: 0.86rem;
        color: #0f172a;
        line-height: 1.45;
    }
    .target-box {
        background: #f1f5f9;
        border: 1px solid #94a3b8;
        border-radius: 8px;
        padding: 9px 12px;
        margin: 10px 0 2px 0;
        font-size: 0.86rem;
        color: #0f172a;
        line-height: 1.45;
    }
    .chart-guide-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.38);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        padding: 12px 15px;
        margin: 4px 0 12px 0;
        font-size: 0.86rem;
        line-height: 1.55;
        color: var(--text-color);
    }
    .chart-guide-status {
        margin-top: 7px;
        padding-top: 7px;
        border-top: 1px dashed rgba(148, 163, 184, 0.42);
        font-size: 0.85rem;
        color: var(--text-color);
    }

    /* Scoreboard Column Legend Cards (Light & Dark Adaptive) */
    .legend-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.42);
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        color: var(--text-color);
    }
    .legend-cat {
        font-size: 0.95rem;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 8px;
        padding-bottom: 5px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.35);
    }
    .legend-item {
        font-size: 0.83rem;
        line-height: 1.52;
        color: var(--text-color);
        margin-bottom: 4px;
    }
    .legend-col {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.79rem;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 4px;
        background: rgba(148, 163, 184, 0.24);
        color: var(--text-color);
        margin-right: 6px;
    }

    /* Tab 3 Compact Short-Term Timing Summary Box (Light & Dark Adaptive) */
    .st-timing-wrap {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.45);
        border-radius: 12px;
        padding: 13px 16px;
        margin: 12px 0 6px 0;
        color: var(--text-color);
    }
    .st-timing-head {
        font-size: 0.94rem;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 8px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
    }
    .st-timing-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        border-radius: 9px;
        padding: 10px 13px;
        border: 1px solid #cbd5e1;
        color: #0f172a;
        font-size: 0.87rem;
        line-height: 1.45;
    }
    .st-bar-blocked { background: #fef2f2; border-left: 5px solid #dc2626; }
    .st-bar-orange { background: #fff7ed; border-left: 5px solid #ea580c; }
    .st-bar-red { background: #fff1f2; border-left: 5px solid #e11d48; }
    .st-bar-green { background: #f0fdf4; border-left: 5px solid #16a34a; }
    .st-bar-yellow { background: #fffbeb; border-left: 5px solid #d97706; }
    .st-bar-neutral { background: #f8fafc; border-left: 5px solid #64748b; }
    .st-verdict-badge {
        font-weight: 800;
        font-size: 0.90rem;
        color: #0f172a;
        margin-right: 6px;
    }
    .st-dday-warn {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
    }
    .st-dday-info {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: #e2e8f0;
        color: #1e293b;
        border: 1px solid #94a3b8;
    }
    .st-mini-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 9px;
        margin-top: 10px;
    }
    .st-mini-cell {
        background: var(--background-color);
        border: 1px solid rgba(148, 163, 184, 0.38);
        border-radius: 8px;
        padding: 9px 11px;
        color: var(--text-color);
    }
    .st-mini-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.86;
        margin-bottom: 3px;
    }
    .st-mini-val {
        font-size: 0.96rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.35;
    }
    .st-mini-sub {
        font-size: 0.78rem;
        color: var(--text-color);
        opacity: 0.84;
        margin-top: 2px;
        line-height: 1.35;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session-Cached Core Data Pipeline Loader
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def load_core_screener_data(
    custom_tickers_str: str,
    force_flag: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Load universe snapshots, 5Y technicals, and 5Y quarterly fundamentals (backed by SQLite TTL cache)."""
    do_force = force_flag > 0 and st.session_state.get("_trigger_hard_refresh", False)
    _, universe_df = build_universe(
        custom_tickers=custom_tickers_str,
        top_n=30,
        force_refresh=do_force,
    )
    metrics_df, histories = build_universe_dataset(
        universe_df=universe_df,
        force_refresh=do_force,
    )
    return metrics_df, histories


ACTION_SIGNAL_DISPLAY: dict[str, str] = {
    ACTION_SIGNAL_LABELS["WARNING"]: "⚠️ 실적 하향 주의",
    ACTION_SIGNAL_LABELS["STRONG_BUY"]: "🟢 강력 분할매수 — 목표 매수가 도달",
    ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]: "👀 저평가 우량 Top 5 — 목표 매수가 대기",
    ACTION_SIGNAL_LABELS["HOLD"]: "⚪ 보유 · 관망",
}


def _display_signal(sig: Any) -> str:
    s = str(sig or "")
    return ACTION_SIGNAL_DISPLAY.get(s, s)


def _fmt_num(val: Any, prefix: str = "", suffix: str = "", decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        return f"{prefix}{float(val):,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_signed_pct(val: Any, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        return f"{float(val):+.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/A"


# ---------------------------------------------------------------------------
# Plotly Chart Builders for Tab 3 (3 Institutional Deep-Dive Charts)
# ---------------------------------------------------------------------------
def build_earnings_trend_chart(
    ticker: str,
    ttm_df: pd.DataFrame,
    price_df: pd.DataFrame,
    track: str,
) -> go.Figure:
    """Chart ①: 3-Stage Quarterly TTM Earnings Trend (Revenue, Margins %, EBITDA/FCF) overlaid with Stock Price."""
    margin_title = (
        "수익성 마진율 추세 (영업이익률 · 순이익률 %)"
        if track == "Financial"
        else "수익성 마진율 추세 (매출총이익률 · 영업이익률 · 순이익률 %)"
    )
    cash_title = (
        "수익창출력 분기 TTM 순이익 ($B) & 주가 오버레이"
        if track == "Financial"
        else "현금창출력 분기 TTM EBITDA · FCF ($B) & 주가 오버레이"
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.075,
        row_heights=[0.35, 0.30, 0.35],
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            f"{ticker} 분기 TTM 매출액 ($B) & 주가 추이",
            margin_title,
            cash_title,
        ),
    )

    has_q = ttm_df is not None and not ttm_df.empty and "period_end" in ttm_df.columns
    has_p = price_df is not None and not price_df.empty and "Close" in price_df.columns

    # Filter price series to 5Y range matching quarterly chart
    if has_p:
        p_weekly = price_df["Close"].resample("W-FRI").last().dropna()
    else:
        p_weekly = pd.Series(dtype="float64")

    if has_q:
        q = ttm_df.copy().sort_values("period_end")
        q["period_end"] = pd.to_datetime(q["period_end"])
        # Keep up to last 22 quarters (~5.5 years)
        q = q.tail(22)
        x_q = q["period_end"]

        # Row 1: TTM Revenue ($B) + Stock Price
        if q["ttm_revenue"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_q,
                    y=(q["ttm_revenue"] / 1e9).round(2),
                    name="TTM 매출 ($B)",
                    marker=dict(
                        color="rgba(59, 130, 246, 0.58)",
                        line=dict(color="#60a5fa", width=1.1),
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

        # Row 2: Margin % lines (high-visibility palette for both Dark & Light themes)
        if track != "Financial" and q["ttm_gross_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_gross_margin_pct"].round(2),
                    name="매출총이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#06b6d4", width=2.8),
                    marker=dict(size=7, color="#22d3ee", line=dict(color="#0e7490", width=1.2)),
                ),
                row=2,
                col=1,
            )
        if q["ttm_op_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_op_margin_pct"].round(2),
                    name="영업이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#22c55e", width=3.0),
                    marker=dict(size=7, color="#4ade80", line=dict(color="#15803d", width=1.2)),
                ),
                row=2,
                col=1,
            )
        if q["ttm_net_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_net_margin_pct"].round(2),
                    name="순이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#ec4899", width=2.6, dash="dash"),
                    marker=dict(size=7, color="#f472b6", line=dict(color="#be185d", width=1.2)),
                ),
                row=2,
                col=1,
            )

        # Row 3: TTM EBITDA & TTM FCF ($B) (or TTM Net Income for Financials)
        if track == "Financial" and q["ttm_net_income"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_q,
                    y=(q["ttm_net_income"] / 1e9).round(2),
                    name="TTM 순이익 ($B)",
                    marker=dict(
                        color="rgba(16, 185, 129, 0.66)",
                        line=dict(color="#34d399", width=1.1),
                    ),
                ),
                row=3,
                col=1,
                secondary_y=False,
            )
        else:
            if q["ttm_ebitda"].notna().any():
                fig.add_trace(
                    go.Bar(
                        x=x_q,
                        y=(q["ttm_ebitda"] / 1e9).round(2),
                        name="TTM EBITDA ($B)",
                        marker=dict(
                            color="rgba(14, 165, 233, 0.60)",
                            line=dict(color="#38bdf8", width=1.1),
                        ),
                    ),
                    row=3,
                    col=1,
                    secondary_y=False,
                )
            if q["ttm_fcf"].notna().any():
                fig.add_trace(
                    go.Bar(
                        x=x_q,
                        y=(q["ttm_fcf"] / 1e9).round(2),
                        name="TTM FCF ($B)",
                        marker=dict(
                            color="rgba(34, 197, 94, 0.68)",
                            line=dict(color="#4ade80", width=1.1),
                        ),
                    ),
                    row=3,
                    col=1,
                    secondary_y=False,
                )

    if not p_weekly.empty:
        # High-contrast vibrant orange line visible on both dark (#0e1117) & light (#ffffff) backgrounds and over blue/green bars
        fig.add_trace(
            go.Scatter(
                x=p_weekly.index,
                y=p_weekly.values.round(2),
                name="주가 ($)",
                legendgroup="stock_price",
                mode="lines",
                line=dict(color="#f97316", width=3.0),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=p_weekly.index,
                y=p_weekly.values.round(2),
                name="주가 ($)",
                legendgroup="stock_price",
                mode="lines",
                line=dict(color="#fb923c", width=2.4, dash="dot"),
                showlegend=False,
            ),
            row=3,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="매출 ($B)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="이익률 (%)", row=2, col=1)
    fig.update_yaxes(title_text="EBITDA / FCF ($B)" if track != "Financial" else "순이익 ($B)", row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=3, col=1, secondary_y=True, showgrid=False)

    fig.update_layout(
        height=800,
        template="plotly_white",
        barmode="group",
        hovermode="x unified",
        margin=dict(l=55, r=55, t=112, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.075,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
    )
    return fig


def build_valuation_band_chart(
    ticker: str,
    val_ts_df: pd.DataFrame,
    stock_row: dict[str, Any],
) -> go.Figure:
    """Chart ②: 5-Year & 1-Year Historical Valuation Median Band Chart (PER & EV/EBITDA or PBR for Financial Track)."""
    track = str(stock_row.get("Track", "Standard"))
    second_col = "PBR" if track == "Financial" else "EV_EBITDA"
    second_label = "PBR (배)" if track == "Financial" else "EV/EBITDA (배)"
    second_5y_med = stock_row.get("PBR_5Y_Median") if track == "Financial" else stock_row.get("EV_EBITDA_5Y_Median")
    second_1y_med = stock_row.get("PBR_1Y_Median") if track == "Financial" else stock_row.get("EV_EBITDA_1Y_Median")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=(
            f"{ticker} 5년 PER 밸류에이션 밴드 (5년 중앙값 vs 1년 중앙값)",
            f"{ticker} 5년 {second_label} 밸류에이션 밴드 (5년 중앙값 vs 1년 중앙값)",
        ),
    )

    if val_ts_df is None or val_ts_df.empty:
        fig.add_annotation(text="밸류에이션 시계열 데이터가 부족합니다.", showarrow=False, font=dict(size=14))
        fig.update_layout(height=580, template="plotly_white")
        return fig

    ts = val_ts_df.copy().sort_values("Date")
    ts["Date"] = pd.to_datetime(ts["Date"])

    def _clip_series_for_plot(s: pd.Series, med_ref: Any) -> pd.Series:
        clean = pd.to_numeric(s, errors="coerce")
        clean = clean.where(clean > 0, np.nan)
        valid = clean.dropna()
        if valid.empty:
            return clean
        q97 = float(valid.quantile(0.97))
        ref = float(med_ref) if (med_ref is not None and pd.notna(med_ref) and float(med_ref) > 0) else q97
        upper_cap = max(q97 * 1.25, ref * 2.5, 15.0)
        return clean.clip(upper=upper_cap)

    per_plot = _clip_series_for_plot(ts["PER"], stock_row.get("PER_5Y_Median"))
    sec_plot = _clip_series_for_plot(ts[second_col], second_5y_med) if second_col in ts.columns else pd.Series(np.nan, index=ts.index)

    # Panel 1: PER + 5Y/1Y Median horizontal lines + Price overlay
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=per_plot.round(2),
            name="TTM PER (배)",
            mode="lines",
            line=dict(color="#3b82f6", width=2.8),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=ts["Close"].round(2),
            name="주가 ($)",
            legendgroup="val_price",
            mode="lines",
            line=dict(color="rgba(249, 115, 22, 0.88)", width=2.2),
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    per_5y = stock_row.get("PER_5Y_Median")
    per_1y = stock_row.get("PER_1Y_Median")
    if per_5y is not None and pd.notna(per_5y):
        fig.add_hline(
            y=float(per_5y),
            line_dash="dash",
            line_color="#ef4444",
            line_width=2.3,
            annotation_text=f"<b>5Y 중앙 PER {float(per_5y):.1f}x</b>",
            annotation_position="top left",
            annotation_font=dict(color="#ef4444", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=1,
            col=1,
            secondary_y=False,
        )
    if per_1y is not None and pd.notna(per_1y):
        fig.add_hline(
            y=float(per_1y),
            line_dash="dot",
            line_color="#eab308",
            line_width=2.1,
            annotation_text=f"<b>1Y 중앙 PER {float(per_1y):.1f}x</b>",
            annotation_position="bottom left",
            annotation_font=dict(color="#eab308", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=1,
            col=1,
            secondary_y=False,
        )

    # Panel 2: EV/EBITDA (or PBR) + 5Y/1Y Median horizontal lines + Price overlay
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=sec_plot.round(2),
            name=second_label,
            mode="lines",
            line=dict(color="#22c55e", width=2.8),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=ts["Close"].round(2),
            name="주가 ($)",
            legendgroup="val_price",
            mode="lines",
            line=dict(color="rgba(249, 115, 22, 0.88)", width=2.2),
            showlegend=False,
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    if second_5y_med is not None and pd.notna(second_5y_med):
        fig.add_hline(
            y=float(second_5y_med),
            line_dash="dash",
            line_color="#ef4444",
            line_width=2.3,
            annotation_text=f"<b>5Y 중앙 {float(second_5y_med):.1f}x</b>",
            annotation_position="top left",
            annotation_font=dict(color="#ef4444", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=2,
            col=1,
            secondary_y=False,
        )
    if second_1y_med is not None and pd.notna(second_1y_med):
        fig.add_hline(
            y=float(second_1y_med),
            line_dash="dot",
            line_color="#eab308",
            line_width=2.1,
            annotation_text=f"<b>1Y 중앙 {float(second_1y_med):.1f}x</b>",
            annotation_position="bottom left",
            annotation_font=dict(color="#eab308", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=2,
            col=1,
            secondary_y=False,
        )

    # Single non-duplicated legend reference items for 5Y & 1Y median lines
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            name="5년 중앙값 기준선 (빨간 파선)",
            mode="lines",
            line=dict(color="#ef4444", width=2.3, dash="dash"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            name="1년 중앙값 기준선 (노란 점선)",
            mode="lines",
            line=dict(color="#eab308", width=2.1, dash="dot"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    fig.update_yaxes(title_text="PER (배)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text=second_label, row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=2, col=1, secondary_y=True, showgrid=False)

    fig.update_layout(
        height=700,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=55, r=55, t=108, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.085,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
    )
    return fig


def build_technical_entry_chart(
    ticker: str,
    price_df: pd.DataFrame,
    lookback_years: int = 3,
) -> go.Figure:
    """Chart ③: Daily Candlestick + Blue 200-Day SMA + Red BB(40,2) Lower Band + Historical Touch Markers."""
    fig = go.Figure()
    if price_df is None or price_df.empty:
        fig.add_annotation(text="주가 데이터가 없습니다.", showarrow=False)
        fig.update_layout(height=560, template="plotly_white")
        return fig

    df = price_df.copy().sort_index()
    cutoff = df.index.max() - pd.DateOffset(years=lookback_years)
    df = df[df.index >= cutoff]

    has_ohlc = {"Open", "High", "Low", "Close"}.issubset(df.columns)
    if has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"].round(2),
                high=df["High"].round(2),
                low=df["Low"].round(2),
                close=df["Close"].round(2),
                name="일봉 캔들",
                increasing_line_color="#22c55e",
                decreasing_line_color="#94a3b8",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"].round(2),
                mode="lines",
                name="종가 ($)",
                line=dict(color="#f97316", width=2.4),
            )
        )

    # Upper & Mid Bollinger Bands (40, 2)
    if "BB40_upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_upper"].round(2),
                mode="lines",
                name="BB(40,2) 상단",
                line=dict(color="rgba(148, 163, 184, 0.88)", width=1.5, dash="dot"),
            )
        )
    if "BB40_mid" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_mid"].round(2),
                mode="lines",
                name="BB(40,2) 중심선(40MA)",
                line=dict(color="rgba(168, 85, 247, 0.85)", width=1.6, dash="dash"),
            )
        )

    # Blue 200-Day SMA (SPEC.md: 200-Day SMA Blue)
    if "SMA_200" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA_200"].round(2),
                mode="lines",
                name="200일 이동평균선 (파란선)",
                line=dict(color="#3b82f6", width=3.0),
            )
        )

    # Red Bollinger Band (40, 2) Lower Band (SPEC.md: BB(40,2) Lower Band Red)
    if "BB40_lower" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_lower"].round(2),
                mode="lines",
                name="볼린저밴드(40,2) 하단 (빨간선)",
                line=dict(color="#ef4444", width=2.8),
            )
        )

    # Historical Mechanical Buy Touch Markers: Close < SMA_200 AND Low <= BB40_lower
    if {"SMA_200", "BB40_lower", "Close"}.issubset(df.columns):
        low_series = df["Low"] if "Low" in df.columns else df["Close"]
        touch_mask = (df["Close"] < df["SMA_200"]) & (low_series <= df["BB40_lower"])
        touches = df[touch_mask]
        if not touches.empty:
            y_pos = (touches["Low"] if "Low" in touches.columns else touches["Close"]) * 0.975
            fig.add_trace(
                go.Scatter(
                    x=touches.index,
                    y=y_pos.round(2),
                    mode="markers",
                    name=f"과거 목표 매수가 도달 ({len(touches)}일)",
                    marker=dict(
                        symbol="triangle-up",
                        size=11,
                        color="#fbbf24",
                        line=dict(color="#b45309", width=1.2),
                    ),
                    hovertemplate="<b>목표 매수가 도달</b><br>날짜: %{x|%Y-%m-%d}<br>하단 마커: $%{y:.2f}<extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(
            text=f"{ticker} 목표 매수가 차트 — 일봉 캔들 + 200일선(파란선) + 볼린저밴드(40,2) 하단(빨간선)",
            y=0.96,
        ),
        height=640,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=55, r=45, t=90, b=82),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.11,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=6, label="6개월", step="month", stepmode="backward"),
                    dict(count=1, label="1년", step="year", stepmode="backward"),
                    dict(count=2, label="2년", step="year", stepmode="backward"),
                    dict(step="all", label="전체"),
                ]
            )
        ),
        yaxis_title="주가 ($)",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar UI
# ---------------------------------------------------------------------------
if "ai_reports" not in st.session_state:
    st.session_state["ai_reports"] = {}
if "_force_counter" not in st.session_state:
    st.session_state["_force_counter"] = 0

def _clear_custom_tickers() -> None:
    st.session_state["custom_tickers_raw"] = ""
    st.session_state["_last_watchlist_tuple"] = ()


with st.sidebar:
    st.markdown("## ⚙️ 스크리너 제어판")
    if st.button("🔄 실시간 데이터 강제 새로고침", type="primary", width="stretch"):
        clear_all_cache()
        reset_unavailable_models()
        st.cache_data.clear()
        st.session_state["ai_reports"] = {}
        st.session_state["_force_counter"] += 1
        st.session_state["_trigger_hard_refresh"] = True
        st.rerun()

    st.divider()
    st.markdown("### ➕ 관심 티커 수동 추가")
    custom_tickers_input = st.text_input(
        "티커 입력 (쉼표 구분, Enter 또는 적용 클릭)",
        key="custom_tickers_raw",
        placeholder="예: AVGO, AZN, WFC, NKE",
        help="기본 45개 유니버스 포함 종목(예: AVGO)이나 외부 미국 주식(예: NKE)을 입력하면 탭 1 최상단에 전용 진단 카드가 즉시 표시되고 탭 3 차트 기본 종목으로 선택됩니다.",
    )
    btn_apply_col, btn_clear_col = st.columns(2)
    with btn_apply_col:
        st.button("🔍 티커 적용", width="stretch")
    with btn_clear_col:
        st.button("✖ 초기화", on_click=_clear_custom_tickers, width="stretch")
    sidebar_watchlist_box = st.container()

    st.divider()
    st.markdown("### ⚖️ 채점 가중치 미세조정")
    w_quality = st.slider("우량도 & 실적 추세", min_value=0, max_value=80, value=DEFAULT_CATEGORY_WEIGHTS["quality"], step=5)
    w_valuation = st.slider("역사적 저평가", min_value=0, max_value=80, value=DEFAULT_CATEGORY_WEIGHTS["valuation"], step=5)
    w_timing = st.slider("목표 매수가 근접도", min_value=0, max_value=60, value=DEFAULT_CATEGORY_WEIGHTS["timing"], step=5)
    w_total_raw = max(1, w_quality + w_valuation + w_timing)
    st.caption(
        f"실효 반영 비율 (100점 환산): **우량도 {w_quality/w_total_raw*100:.0f}%** · "
        f"**저평가 {w_valuation/w_total_raw*100:.0f}%** · **매수가 근접 {w_timing/w_total_raw*100:.0f}%**"
    )


# ---------------------------------------------------------------------------
# Load Macro + Stock Universe Data
# ---------------------------------------------------------------------------
hard_refresh_now = st.session_state.get("_trigger_hard_refresh", False)

with st.spinner("거시경제 지표·시장 타이밍 및 우량주 데이터를 분석 중입니다..."):
    macro_dash = _macro_mod.get_macro_dashboard(force_refresh=hard_refresh_now)
    if not isinstance(macro_dash, dict) or "macro_status" not in macro_dash:
        _config_mod = importlib.reload(_config_mod)
        _macro_mod = importlib.reload(_macro_mod)
        macro_dash = _macro_mod.get_macro_dashboard(force_refresh=True)
    metrics_df, histories_map = load_core_screener_data(
        custom_tickers_str=custom_tickers_input,
        force_flag=st.session_state["_force_counter"],
    )
    scored_df = score_universe(
        metrics_df,
        custom_weights={"quality": w_quality, "valuation": w_valuation, "timing": w_timing},
    )

if hard_refresh_now:
    st.session_state["_trigger_hard_refresh"] = False

user_watchlist = parse_custom_tickers(custom_tickers_input)
user_watchlist_set = set(user_watchlist)

# Auto-focus Tab 3 Deep-Dive selector onto newly added user watchlist ticker
prev_wl = st.session_state.get("_last_watchlist_tuple", ())
if tuple(user_watchlist) != prev_wl:
    new_added = [t for t in user_watchlist if t not in prev_wl]
    target_focus = new_added[0] if new_added else (user_watchlist[0] if user_watchlist else None)
    if target_focus and target_focus in set(scored_df["Ticker"]):
        st.session_state["deep_dive_ticker_select"] = target_focus
    st.session_state["_last_watchlist_tuple"] = tuple(user_watchlist)

if user_watchlist:
    with sidebar_watchlist_box:
        matched_lines: list[str] = []
        invalid_syms: list[str] = []
        for sym in user_watchlist:
            sub_r = scored_df[scored_df["Ticker"] == sym]
            if sub_r.empty or pd.isna(sub_r.iloc[0].get("Close")):
                invalid_syms.append(sym)
            else:
                r0 = sub_r.iloc[0]
                origin = "신규 추가" if r0["Index_Tag"] == "CUSTOM" else f"기본 유니버스({r0['Index_Tag']})"
                matched_lines.append(f"- **{sym}**: {origin} · **{int(r0['Rank'])}위** ({r0['Total_Score']:.1f}점)")
        if matched_lines:
            st.success("⭐ **관심 티커 반영됨 (탭 1 상단 표시)**\n" + "\n".join(matched_lines))
        if invalid_syms:
            st.warning(f"⚠️ 시세 미확인 티커: `{', '.join(invalid_syms)}`")

with st.sidebar:
    st.divider()
    cache_stats = default_cache.stats()
    gemini_status = get_gemini_status_summary(cache=default_cache)
    if gemini_status["configured"]:
        mode_kr = "수동 고정" if gemini_status["mode"] == "pinned" else "최신 Stable 자동"
        gemini_line = f"🤖 Gemini 모델: `{gemini_status['primary_model']}` ({mode_kr})"
    else:
        gemini_line = "🤖 Gemini 모델: ⚠️ `GEMINI_API_KEY` 미설정"
    st.caption(
        f"📦 유니버스: **{len(scored_df)}개 종목** | SQLite 활성 캐시: **{cache_stats['active_entries']}건**\n\n"
        f"{gemini_line}\n\n"
        f"🕒 매크로 기준시각(UTC): `{str(macro_dash.get('fetched_at', ''))[:19].replace('T', ' ')}`"
    )


# ---------------------------------------------------------------------------
# Header, Top Strategy Banner, Stage 1 (Macro) & Stage 2 (Market Timing)
# ---------------------------------------------------------------------------
st.markdown("# 🇺🇸 미국 우량 · 저평가 주식 스크리너")
st.caption(
    "3단계 투자 점검: 1단계 거시경제 점검 → 2단계 시장 타이밍 → "
    "3단계 S&P 500 · Nasdaq-100 우량 저평가 종목 선별"
)

macro_status = str(macro_dash.get("macro_status", "GREEN"))
macro_bottom_turn = bool(macro_dash.get("macro_bottom_turn", False))
macro_details = macro_dash.get("macro_details", {})
tactical_action = str(macro_dash.get("tactical_action", "NORMAL_HOLD"))
tactical_details = macro_dash.get("tactical_details", {})
position_scale = float(macro_dash.get("position_scale", 1.0))
default_scale_map = {1.0: "평소 예산의 100%", 0.5: "평소 예산의 50%", 0.35: "평소 예산의 30~50%", 0.0: "신규 매수 보류 (0%)"}
scale_label = str(tactical_details.get("position_scale_label", default_scale_map.get(position_scale, "평소 예산의 100%")))
active_warnings = macro_dash.get("active_warnings", [])
active_bottom_signals = macro_dash.get("active_bottom_signals", [])
sub_tags = tactical_details.get("sub_tags", [])
is_buy_locked = tactical_action == "LOCK_DEFENSE"
is_overheated = tactical_action == "OVERHEATED_CAUTION"
is_active_buy_mode = tactical_action == "BOTTOM_SCOUT" or tactical_action.startswith("BUY_STEP_")

banner_color_map = {
    "RED": "banner-red",
    "PURPLE": "banner-purple",
    "BLUE": "banner-blue",
    "ORANGE": "banner-orange",
    "YELLOW": "banner-yellow",
    "GREEN": "banner-green",
}
banner_cls = banner_color_map.get(str(tactical_details.get("action_color", "GREEN")), "banner-green")

sub_tags_html = "".join(f'<span class="chip-tag">🏷️ {t}</span>' for t in sub_tags)
warn_chips_html = (
    "".join(f'<span class="chip-warn">{w}</span>' for w in active_warnings)
    if active_warnings
    else '<span class="chip-tag">현재 주의·경고 지표 없음</span>'
)
btm_chips_html = (
    "".join(f'<span class="chip-btm">{b}</span>' for b in active_bottom_signals)
    if active_bottom_signals
    else '<span class="chip-tag">현재 고점 통과·분할매수 신호 없음</span>'
)

def _render_html(raw_html: str) -> None:
    """Render compact HTML safely in Streamlit without blank-line / 4-space CommonMark code-block artifacts."""
    compact = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


_render_html(
    f"""
    <div class="action-banner {banner_cls}">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
            <div class="banner-title">
                🧭 오늘의 투자 전략: {tactical_details.get('action_badge', '🟢 정상 구간 — 기존 보유 및 적립 유지')}
            </div>
            <div class="banner-budget">
                💰 권장 매수 금액: <span style="color:#1d4ed8;">{scale_label}</span>
            </div>
        </div>
        <div class="banner-guide">
            📌 <b>전략 안내:</b> {tactical_details.get('one_line_guide', '')}
        </div>
        {f'<div style="margin-top:7px;">{sub_tags_html}</div>' if sub_tags_html else ''}
        <div class="banner-meta-row">
            <b>주의·경고 지표:</b> {warn_chips_html}
        </div>
        <div class="banner-meta-row" style="margin-top:5px;">
            <b>고점 통과·분할매수 신호:</b> {btm_chips_html}
        </div>
    </div>
    """
)

tone_css_map = {
    "RED": "macro-card-red",
    "YELLOW": "macro-card-yellow",
    "GREEN": "macro-card-green",
    "BLUE": "macro-card-blue",
    "ORANGE": "macro-card-orange",
    "RED_BLUE": "macro-card-redblue",
}


def _render_indicator_card(card: dict[str, Any], lock_override: bool = False) -> None:
    tone = str(card.get("display_tone", card.get("risk_level", "GREEN")))
    cls = tone_css_map.get(tone, "macro-card-green")
    btm_html = '<span class="bottom-pill">🔵 고점 통과 · 하락 전환</span>' if card.get("is_bottom_signal") and card.get("group") in ("A", "B") else ""
    lock_html = (
        '<div class="lock-pill">🔒 거시경제 위험으로 신규 매수 중단 중</div>'
        if lock_override
        else ""
    )
    cooldown_html = (
        f'<div class="macro-sub" style="color:#92400e; font-weight:700; margin-top:3px;">⏱️ {card["cooldown_note"]}</div>'
        if card.get("cooldown_note")
        else ""
    )
    btm_note_html = (
        f'<div class="macro-sub" style="color:#1e3a8a; font-weight:700; margin-top:3px;">🔵 {card["bottom_note"]}</div>'
        if card.get("is_bottom_signal") and card.get("bottom_note") and card.get("group") in ("A", "B")
        else ""
    )
    _render_html(
        f"""
        <div class="macro-card {cls}">
            <div class="macro-title">
                <span><span class="freq-tag">{card['frequency']}</span>{card['name']}</span>
                <span style="color:#0f172a;">{card['status_label']}{btm_html}</span>
            </div>
            <div class="macro-val">{card['display_value']}</div>
            <div class="macro-sub-muted"><b>{card['delta_text']}</b> · 기준일 {card['as_of']} · {card['source']}</div>
            <div class="macro-sub" style="margin-top:4px;">{card['interpretation']}</div>
            {btm_note_html}
            {cooldown_html}
            {lock_html}
        </div>
        """
    )


# --- Section 1: 1단계: 거시경제 점검 ---
gate_badge_cls = {
    "GREEN": "gate-badge-green",
    "YELLOW": "gate-badge-yellow",
    "RED": "gate-badge-red",
}.get(macro_status, "gate-badge-green")
gate_status_kr = {
    "GREEN": "🟢 경제 여건 양호",
    "YELLOW": "🟡 경제 지표 주의 — 매수 금액 50% 축소",
    "RED": "🔴 거시경제 위험 — 신규 매수 중단",
}.get(macro_status, "🟢 경제 여건 양호")
turn_badge_html = '<span class="gate-badge-turn">🌟 거시경제 고점 통과 · 완화 전환</span>' if macro_bottom_turn else ""

_render_html(
    f"""
    <div class="tier-header">
        <div class="tier-title">
            🛡️ 1단계: 거시경제 점검
        </div>
        <div>
            <span class="{gate_badge_cls}">{gate_status_kr}</span>
            {turn_badge_html}
        </div>
    </div>
    """
)

_render_html('<div class="group-header">그룹 A — 채권 · 신용 위험 (High Yield Spread · MOVE · 10년물 Term Premium)</div>')
ga_cols = st.columns(3)
for idx, key in enumerate(("hy_spread", "move", "term_premium_10y")):
    if key in macro_details:
        with ga_cols[idx]:
            _render_indicator_card(macro_details[key])

_render_html('<div class="group-header">그룹 B — 금융 여건 · 고용 · 물가 추세 (NFCI · Sahm Rule · PPI vs CPI)</div>')
gb_cols = st.columns(3)
for idx, key in enumerate(("nfci", "sahm", "inflation_cross")):
    if key in macro_details:
        with gb_cols[idx]:
            _render_indicator_card(macro_details[key])

# --- Section 2: 2단계: 시장 타이밍 ---
_render_html(
    """
    <div class="tier-header">
        <div class="tier-title">
            🎯 2단계: 시장 타이밍
        </div>
    </div>
    """
)
t_cards = tactical_details.get("cards", tactical_details)
t_cols = st.columns(4)
for idx, key in enumerate(("vix", "sp500_drawdown", "sp500_rsi14", "skew")):
    if key in t_cards:
        with t_cols[idx]:
            _render_indicator_card(
                t_cards[key],
                lock_override=(key == "vix" and is_buy_locked),
            )

st.divider()
_render_html(
    """
    <div class="tier-header">
        <div class="tier-title">
            💎 3단계: 우량 저평가 종목 선별
        </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# Main 3-Tab Interface
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "🎯 핵심 추천 & 관심 Top 5",
        f"📋 전체 유니버스 스코어보드 ({len(scored_df)}개)",
        "📈 종목 딥다이브 차트 3종 & AI 분석",
    ]
)


def _render_stock_recommendation_card(row: pd.Series, card_kind: str, key_prefix: str) -> None:
    """Render an actionable pick, watchlist, or user-added custom ticker card with mechanical buy triggers and AI button."""
    sym = str(row["Ticker"])
    track = str(row["Track"])
    if card_kind == "buy":
        card_cls = "pick-card-buy"
    elif card_kind == "custom":
        card_cls = "pick-card-custom"
    else:
        card_cls = "pick-card-watch"

    if track == "Financial":
        sec_val_text = (
            f"PBR {_fmt_num(row.get('Current_PBR'), suffix='x')} "
            f"(5Y 중앙 {_fmt_num(row.get('PBR_5Y_Median'), suffix='x')}, 할인율 {_fmt_signed_pct(row.get('PBR_5Y_Discount_Pct'))})"
        )
    else:
        sec_val_text = (
            f"EV/EBITDA {_fmt_num(row.get('Current_EV_EBITDA'), suffix='x')} "
            f"(5Y 중앙 {_fmt_num(row.get('EV_EBITDA_5Y_Median'), suffix='x')}, 할인율 {_fmt_signed_pct(row.get('EV_EBITDA_5Y_Discount_Pct'))})"
        )

    rank_badge = (
        f"전체 {int(row['Rank'])}위 · {_display_signal(row.get('Action_Signal', ''))}"
        if "Rank" in row
        else _display_signal(row.get("Action_Signal", ""))
    )
    track_kr = "금융주 평가" if track == "Financial" else "일반기업 평가"

    if is_buy_locked:
        macro_alloc_html = '<div class="lock-pill">🔒 신규 매수 중단 구간 — 권장 매수 금액: 신규 매수 보류 (0%)</div>'
    elif is_active_buy_mode:
        macro_alloc_html = f'<div class="scale-pill">💰 권장 매수 금액: {scale_label}</div>'
    elif is_overheated:
        macro_alloc_html = '<div class="lock-pill" style="background:#ffedd5;color:#9a3412;border-color:#fdba74;">🟠 단기 과열 주의 — 추격 매수 자제 (목표 매수가 도달 시에만 검토)</div>'
    else:
        macro_alloc_html = f'<div class="scale-pill" style="background:#e2e8f0;color:#0f172a;border-color:#94a3b8;">💰 목표 매수가 도달 시 권장 매수 금액: {scale_label}</div>'

    _render_html(
        f"""
        <div class="pick-card {card_cls}">
            <div class="pick-header-row">
                <div style="min-width:0; flex:1 1 220px;">
                    <span class="pick-ticker">{sym}</span>
                    <span class="pick-company">{row.get('Company', '')}</span>
                    <div class="pick-meta">
                        {row.get('Sector', '')} · {track_kr} · 지수: <b>{row.get('Index_Tag', '')}</b> · <b>{rank_badge}</b>
                    </div>
                    {macro_alloc_html}
                </div>
                <div class="pick-score-box">
                    <div class="pick-score">{row['Total_Score']:.1f}점</div>
                    <div class="pick-score-sub">
                        우량 {row['Quality_Score']:.1f}/40 · 저평가 {row['Valuation_Score']:.1f}/40 · 매수가 근접 {row['Timing_Score']:.1f}/20
                    </div>
                </div>
            </div>
            <div class="pick-grid">
                <div>💰 <b>현재 주가:</b> {_fmt_num(row.get('Close'), prefix='$')} (올해 수익률 {_fmt_signed_pct(row.get('Perf_YTD_Pct'))})</div>
                <div>📉 <b>현재 위치:</b> 200일선 대비 {_fmt_signed_pct(row.get('SMA_200_diff_pct'))} | 밴드 위치(%B) {_fmt_num(row.get('BB40_pct_b'), decimals=2)}</div>
                <div>📊 <b>5년 평균 PER 비교:</b> 현재 {_fmt_num(row.get('Current_PER'), suffix='배')} (5년 평균 {_fmt_num(row.get('PER_5Y_Median'), suffix='배')}, 할인율 <b>{_fmt_signed_pct(row.get('PER_5Y_Discount_Pct'))}</b>)</div>
                <div>🏢 <b>보조 가치지표:</b> {sec_val_text}</div>
            </div>
            <div class="target-box">
                🎯 <b>목표 매수가:</b>
                ① 200일 이동평균선 <b>{_fmt_num(row.get('Target_SMA200'), prefix='$')}</b> &nbsp;|&nbsp;
                ② 볼린저밴드(40,2) 하단 <b>{_fmt_num(row.get('Target_BB40_Lower'), prefix='$')}</b>
                &nbsp;(두 기준 동시 충족 목표 매수가: <b>{_fmt_num(row.get('Mechanical_Buy_Trigger'), prefix='$')}</b>, 현재가 대비 {_fmt_signed_pct(row.get('Distance_To_Trigger_Pct'))})
            </div>
        </div>
        """
    )

    btn_col, status_col = st.columns([1, 2])
    with btn_col:
        run_ai = st.button(
            f"🤖 {sym} AI 하락 원인 & 리스크 진단",
            key=f"ai_btn_{key_prefix}_{sym}",
            width="stretch",
        )
    if run_ai:
        with st.spinner(f"Gemini AI가 {sym} 최신 뉴스와 단기·장기 지표를 분석 중입니다..."):
            card_short_timing = build_short_term_timing_summary(
                ticker=sym,
                price_df=histories_map.get(sym, {}).get("price_df", pd.DataFrame()),
                stock_row=row,
                macro_dash=macro_dash,
            )
            st.session_state["ai_reports"][sym] = analyze_stock_with_gemini(
                row,
                macro_context=macro_dash,
                short_term_timing=card_short_timing,
            )

    if sym in st.session_state["ai_reports"]:
        rep = st.session_state["ai_reports"][sym]
        with status_col:
            cache_tag = "24h 캐시" if rep.get("from_cache") else "신규 생성"
            st.caption(f"모델: `{rep.get('model_used') or 'N/A'}` ({cache_tag})")
        with st.expander(f"📄 {sym} Gemini AI 정성 진단 리포트 보기", expanded=True):
            st.markdown(rep["markdown"])


# ===========================================================================
# TAB 1: Actionable Strong Buys (🟢) & Top 5 Undervalued Watchlist (👀)
# ===========================================================================
with tab1:
    if is_buy_locked:
        st.error("🔴 신규 매수 중단 — 거시경제 위험 경보가 켜져 있어 관심종목 관찰만 권장합니다 (권장 매수 금액: 신규 매수 보류 0%).")
    elif is_overheated:
        st.warning("🟠 단기 과열 주의 — 성급한 추격 매수를 자제하고 목표 매수가까지 기다리세요.")
    elif is_active_buy_mode:
        st.info(
            f"🔵 **{tactical_details.get('action_badge', '')}** — 아래 추천 및 관심 Top 5 종목 매수 시 **권장 매수 금액({scale_label})** 기준을 적용하세요."
        )

    if user_watchlist:
        user_cards_df = scored_df[
            scored_df["Ticker"].isin(user_watchlist_set) & scored_df["Close"].notna()
        ].copy()
        # Preserve the order in which the user typed tickers
        order_map = {sym: i for i, sym in enumerate(user_watchlist)}
        user_cards_df["_wl_order"] = user_cards_df["Ticker"].map(order_map)
        user_cards_df = user_cards_df.sort_values("_wl_order")

        st.markdown(f"### ⭐ 내 관심 티커 실시간 진단 ({len(user_cards_df)}종목)")
        st.caption(
            "사이드바에 직접 입력하신 관심 종목의 실시간 점수·5년 평균 대비 할인율·목표 매수가입니다. "
            "(기본 45개 유니버스에 이미 포함된 종목도 이곳에 즉시 고정 표시됩니다.)"
        )
        if user_cards_df.empty:
            st.warning("입력하신 티커의 시세 데이터를 찾을 수 없습니다. 미국 상장 티커 심볼(예: AVGO, NKE, BRK-B)을 확인해 주세요.")
        else:
            u_cols = st.columns(2)
            for idx, (_, u_row) in enumerate(user_cards_df.iterrows()):
                with u_cols[idx % 2]:
                    _render_stock_recommendation_card(u_row, card_kind="custom", key_prefix="usr")
        st.divider()

    strong_buys_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["STRONG_BUY"]].copy()
    watchlist_df = (
        scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]]
        .sort_values(by=["Fundamental_Score", "Total_Score"], ascending=[False, False])
        .copy()
    )
    warnings_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WARNING"]].copy()

    st.markdown(f"### 🟢 Section A. 강력 분할매수 — 목표 매수가 도달 ({len(strong_buys_df)}종목)")
    st.caption("선정 기준: 실적 하향 경고 없음 + 기본 기업가치(우량도+저평가) 55점/80점 이상 + 현재 주가가 200일선 아래이면서 볼린저밴드(40,2) 하단 부근(%B ≤ 0.15) 도달")

    if strong_buys_df.empty:
        st.info(
            "현재 목표 매수가(200일선 아래 & 볼린저밴드 하단 부근)까지 충분히 조정받은 종목이 없습니다. "
            "아래 **Section B (상시 저평가 우량주 Top 5)**의 목표 매수가에 가격 알림을 설정해 두세요."
        )
    else:
        sb_cols = st.columns(2)
        for idx, (_, sb_row) in enumerate(strong_buys_df.iterrows()):
            with sb_cols[idx % 2]:
                _render_stock_recommendation_card(sb_row, card_kind="buy", key_prefix="sb")

    st.divider()
    st.markdown("### 👀 Section B. 상시 저평가 우량주 Top 5 — 목표 매수가 대기")
    st.caption("선정 기준: 아직 목표 매수가에 도달하지 않은 우량 종목 중 **(우량도 + 역사적 저평가 점수)** 합계 최상위 5개 종목과 목표 매수가입니다.")

    if watchlist_df.empty:
        st.warning("표시할 예비 관심종목이 없습니다.")
    else:
        wl_cols = st.columns(2)
        for idx, (_, wl_row) in enumerate(watchlist_df.iterrows()):
            with wl_cols[idx % 2]:
                _render_stock_recommendation_card(wl_row, card_kind="watch", key_prefix="wl")

    if not warnings_df.empty:
        st.divider()
        with st.expander(f"⚠️ 실적 하향 주의 종목 ({len(warnings_df)}개 — 밸류에이션 무관 추천 제외)", expanded=False):
            st.dataframe(
                warnings_df[
                    ["Ticker", "Company", "Sector", "Total_Score", "Rev_YoY_Pct", "OM_YoY_Diff_Pct", "EPS_Next_Y_Pct", "Warning_Reason"]
                ],
                width="stretch",
                hide_index=True,
            )


# ===========================================================================
# TAB 2: Full ~45-Stock Universe Scoreboard
# ===========================================================================
with tab2:
    if is_overheated:
        st.warning("🟠 단기 과열 주의 — 성급한 추격 매수를 자제하고 목표 매수가까지 기다리세요.")
    elif is_buy_locked:
        st.error("🔴 신규 매수 중단 — 거시경제 위험 경보가 켜져 있어 관심종목 관찰만 권장합니다 (권장 매수 금액: 신규 매수 보류 0%).")

    st.markdown("### 📋 전체 유니버스 멀티팩터 스코어보드")

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.2, 1.4, 2.2, 1.2])
    all_sectors = sorted(scored_df["Sector"].dropna().unique().tolist())
    all_signals = [
        ACTION_SIGNAL_LABELS["STRONG_BUY"],
        ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"],
        ACTION_SIGNAL_LABELS["HOLD"],
        ACTION_SIGNAL_LABELS["WARNING"],
    ]
    present_signals = [s for s in all_signals if s in set(scored_df["Action_Signal"])]

    with f_col1:
        sel_sectors = st.multiselect("섹터 필터", options=all_sectors, default=all_sectors)
    with f_col2:
        idx_filter_opts = ["전체", "⭐ 내 관심 티커", "BOTH", "SP500", "NDX100", "CUSTOM"] if user_watchlist else ["전체", "BOTH", "SP500", "NDX100", "CUSTOM"]
        sel_index = st.selectbox("소속 지수 필터", options=idx_filter_opts)
    with f_col3:
        sel_signals = st.multiselect(
            "투자 신호 필터",
            options=present_signals,
            default=present_signals,
            format_func=_display_signal,
        )
    with f_col4:
        track_label_map = {"전체": "전체", "Standard": "일반기업 평가", "Financial": "금융주 평가"}
        sel_track = st.selectbox("평가 기준", options=["전체", "Standard", "Financial"], format_func=lambda k: track_label_map.get(k, k))

    filtered_df = scored_df[
        scored_df["Sector"].isin(sel_sectors) & scored_df["Action_Signal"].isin(sel_signals)
    ].copy()
    if sel_index == "⭐ 내 관심 티커":
        filtered_df = filtered_df[filtered_df["Ticker"].isin(user_watchlist_set)]
    elif sel_index != "전체":
        filtered_df = filtered_df[filtered_df["Index_Tag"] == sel_index]
    if sel_track != "전체":
        filtered_df = filtered_df[filtered_df["Track"] == sel_track]

    board_cols = [
        "Rank",
        "Ticker",
        "Company",
        "Index_Tag",
        "Sector",
        "Track",
        "Action_Signal",
        "Total_Score",
        "Quality_Score",
        "Valuation_Score",
        "Timing_Score",
        "Close",
        "Target_SMA200",
        "Target_BB40_Lower",
        "SMA_200_diff_pct",
        "BB40_pct_b",
        "Current_PER",
        "PER_5Y_Median",
        "PER_5Y_Discount_Pct",
        "Current_EV_EBITDA",
        "EV_EBITDA_5Y_Median",
        "EV_EBITDA_5Y_Discount_Pct",
        "Current_PBR",
        "PBR_5Y_Median",
        "Fwd_PER",
        "Fwd_PEG",
        "ROE_Pct",
        "ROIC_Pct",
        "Oper_Margin_Pct",
        "Rev_YoY_Pct",
    ]
    view_df = filtered_df[[c for c in board_cols if c in filtered_df.columns]].copy()
    if "Action_Signal" in view_df.columns:
        view_df["Action_Signal"] = view_df["Action_Signal"].map(_display_signal)

    def _style_signal(val: Any) -> str:
        s = str(val)
        if "강력 분할매수" in s:
            return "background-color: #dcfce7; color: #14532d; font-weight: 700;"
        if "Top 5" in s:
            return "background-color: #dbeafe; color: #1e3a8a; font-weight: 700;"
        if "주의" in s:
            return "background-color: #fee2e2; color: #7f1d1d; font-weight: 700;"
        return ""

    def _style_total_score(val: Any) -> str:
        if pd.isna(val):
            return ""
        v = float(val)
        if v >= 80:
            return "background-color: #dcfce7; color: #14532d; font-weight: 700;"
        if v >= 65:
            return "background-color: #f0fdf4; color: #166534; font-weight: 600;"
        if v < 45:
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        return ""

    def _style_discount(val: Any) -> str:
        if pd.isna(val):
            return ""
        v = float(val)
        if v >= 15:
            return "background-color: #dcfce7; color: #14532d; font-weight: 700;"
        if v <= -15:
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        return ""

    def _style_sma_diff(val: Any) -> str:
        if pd.isna(val):
            return ""
        v = float(val)
        if v < 0:
            return "background-color: #eff6ff; color: #1d4ed8; font-weight: 600;"
        return ""

    styled_board = (
        view_df.style.map(_style_signal, subset=["Action_Signal"])
        .map(_style_total_score, subset=["Total_Score"])
        .map(
            _style_discount,
            subset=[c for c in ["PER_5Y_Discount_Pct", "EV_EBITDA_5Y_Discount_Pct"] if c in view_df.columns],
        )
        .map(_style_sma_diff, subset=["SMA_200_diff_pct"])
        .format(
            {
                "Total_Score": "{:.1f}",
                "Quality_Score": "{:.1f}",
                "Valuation_Score": "{:.1f}",
                "Timing_Score": "{:.1f}",
                "Close": "${:,.2f}",
                "Target_SMA200": "${:,.2f}",
                "Target_BB40_Lower": "${:,.2f}",
                "SMA_200_diff_pct": "{:+.1f}%",
                "BB40_pct_b": "{:.2f}",
                "Current_PER": "{:.1f}x",
                "PER_5Y_Median": "{:.1f}x",
                "PER_5Y_Discount_Pct": "{:+.1f}%",
                "Current_EV_EBITDA": "{:.1f}x",
                "EV_EBITDA_5Y_Median": "{:.1f}x",
                "EV_EBITDA_5Y_Discount_Pct": "{:+.1f}%",
                "Current_PBR": "{:.2f}x",
                "PBR_5Y_Median": "{:.2f}x",
                "Fwd_PER": "{:.1f}x",
                "Fwd_PEG": "{:.2f}",
                "ROE_Pct": "{:.1f}%",
                "ROIC_Pct": "{:.1f}%",
                "Oper_Margin_Pct": "{:.1f}%",
                "Rev_YoY_Pct": "{:+.1f}%",
            },
            na_rep="-",
        )
    )

    st.dataframe(styled_board, width="stretch", height=560, hide_index=True)

    csv_bytes = filtered_df.drop(columns=["Score_Details"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
    dl_col, info_col = st.columns([1, 3])
    with dl_col:
        st.download_button(
            label=f"📥 필터 결과 CSV 다운로드 ({len(filtered_df)}종목)",
            data=csv_bytes,
            file_name="us_value_screener_scoreboard.csv",
            mime="text/csv",
            width="stretch",
        )
    with info_col:
        st.caption("💡 5Y PER 할인율 양수(+)는 5년 역사적 중앙값 대비 저평가 할인율을, 음수(-)는 고평가 프리미엄을 의미합니다.")

    SCOREBOARD_COLUMN_GUIDE: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "① 종목 기본 · 종합 평가",
            [
                ("Rank", "전체 유니버스 내 종합 점수 순위 (1위가 최상위)"),
                ("Ticker", "미국 증시 종목 코드 (예: AAPL, MSFT)"),
                ("Company", "기업명"),
                ("Index_Tag", "소속 지수 (BOTH: S&P 500·Nasdaq-100 동시 편입, SP500, NDX100, CUSTOM: 수동 추가)"),
                ("Sector", "산업 섹터 (IT, 금융, 헬스케어 등)"),
                ("Track", "평가 방식 (Standard: 일반기업, Financial: 은행·보험·자산운용 금융주)"),
                ("Action_Signal", "현재 투자 판단 신호 (강력 분할매수 / 저평가 우량 Top 5 / 보유·관망 / 실적 하향 주의)"),
                ("Total_Score", "종합 점수 (100점 만점 = 우량도 + 저평가 + 매수가 근접도)"),
                ("Quality_Score", "기업 우량도 및 실적 추세 점수 (기본 40점 만점)"),
                ("Valuation_Score", "과거 5년·1년 평균 대비 역사적 저평가 점수 (기본 40점 만점)"),
                ("Timing_Score", "목표 매수가(200일선·볼린저 하단) 근접도 점수 (기본 20점 만점)"),
            ],
        ),
        (
            "② 주가 · 목표 매수가 · 차트 위치",
            [
                ("Close", "최근 종가 (미국 달러 기준)"),
                ("Target_SMA200", "200일 이동평균선 가격 (장기 추세 기준 1차 목표 매수가)"),
                ("Target_BB40_Lower", "볼린저밴드(40일, 2표준편차) 하단 가격 (단기 과매도 기준 목표 매수가)"),
                ("SMA_200_diff_pct", "현재 주가와 200일선 간 이격률 (음수 -일수록 200일선 아래에서 거래 중)"),
                ("BB40_pct_b", "볼린저밴드(40,2) 내 주가 위치 (0.0 이하이면 하단선 이탈 과매도, 1.0 이상이면 상단선 돌파)"),
            ],
        ),
        (
            "③ 역사적 밸류에이션 — PER · EV/EBITDA · PBR",
            [
                ("Current_PER", "현재 주가수익비율 (최근 12개월 순이익 대비 주가 배수)"),
                ("PER_5Y_Median", "최근 5년간 PER 중앙값 (해당 기업의 평소 적정 PER 기준선)"),
                ("PER_5Y_Discount_Pct", "5년 중앙값 대비 PER 할인율 (양수 +는 평소보다 저렴, 음수 -는 고평가)"),
                ("Current_EV_EBITDA", "현재 기업가치(EV) 대비 현금영업이익(EBITDA) 배수 (일반기업 핵심 지표)"),
                ("EV_EBITDA_5Y_Median", "최근 5년간 EV/EBITDA 중앙값"),
                ("EV_EBITDA_5Y_Discount_Pct", "5년 중앙값 대비 EV/EBITDA 할인율 (양수 +일수록 저평가)"),
                ("Current_PBR", "현재 주가순자산비율 (자기자본 대비 주가 배수, 금융주 핵심 지표)"),
                ("PBR_5Y_Median", "최근 5년간 PBR 중앙값"),
                ("Fwd_PER", "향후 12개월 예상 실적 기준 선행 PER (현재 PER보다 낮으면 이익 성장 기대)"),
                ("Fwd_PEG", "선행 PER을 이익 성장률로 나눈 값 (1.5 이하이면 성장성 대비 저평가)"),
            ],
        ),
        (
            "④ 수익성 · 성장성 핵심 지표",
            [
                ("ROE_Pct", "자기자본이익률 (%) — 주주 자본으로 얼마나 효율적으로 이익을 내는지 표시"),
                ("ROIC_Pct", "투하자본이익률 (%) — 기업이 투입한 전체 자본 대비 영업이익 효율성"),
                ("Oper_Margin_Pct", "영업이익률 (%) — 매출 중 본업 영업이익이 차지하는 비율"),
                ("Rev_YoY_Pct", "최근 12개월(TTM) 매출액의 전년 동기 대비 성장률 (%)"),
            ],
        ),
    ]

    with st.expander("📖 스코어보드 전체 칼럼 설명 (초보자 가이드)", expanded=True):
        present_cols = list(view_df.columns)
        documented_cols: set[str] = set()
        cards_to_render: list[tuple[str, list[tuple[str, str]]]] = []

        for cat_title, col_items in SCOREBOARD_COLUMN_GUIDE:
            active_items = [(col, desc) for col, desc in col_items if col in present_cols]
            if active_items:
                cards_to_render.append((cat_title, active_items))
                documented_cols.update(col for col, _ in active_items)

        extra_cols = [c for c in present_cols if c not in documented_cols]
        if extra_cols:
            cards_to_render.append(("⑤ 기타 지표", [(c, f"{c} 지표") for c in extra_cols]))

        leg_cols = st.columns(2)
        for idx, (cat_title, col_items) in enumerate(cards_to_render):
            items_html = "".join(
                f'<div class="legend-item"><span class="legend-col">{col}</span>{desc}</div>'
                for col, desc in col_items
            )
            with leg_cols[idx % 2]:
                _render_html(
                    f"""
                    <div class="legend-card">
                        <div class="legend-cat">{cat_title} ({len(col_items)}개)</div>
                        {items_html}
                    </div>
                    """
                )


# ===========================================================================
# TAB 3: Stock Deep-Dive 3 Institutional Charts & Gemini AI Analysis
# ===========================================================================
with tab3:
    base_ticker_options = scored_df["Ticker"].tolist()
    pinned_first = [t for t in user_watchlist if t in set(base_ticker_options)]
    remaining_opts = [t for t in base_ticker_options if t not in set(pinned_first)]
    ticker_options = pinned_first + remaining_opts

    if st.session_state.get("deep_dive_ticker_select") not in set(ticker_options):
        st.session_state["deep_dive_ticker_select"] = ticker_options[0]

    option_labels = {
        r["Ticker"]: (
            f"{'⭐ ' if r['Ticker'] in user_watchlist_set else ''}"
            f"{r['Ticker']} — {r['Company']} ({int(r['Rank'])}위 · {r['Total_Score']:.1f}점 | {_display_signal(r['Action_Signal'])})"
        )
        for _, r in scored_df.iterrows()
    }

    sel_col1, sel_col2 = st.columns([3, 1])
    with sel_col1:
        selected_ticker = st.selectbox(
            "딥다이브 분석 종목 선택",
            options=ticker_options,
            key="deep_dive_ticker_select",
            format_func=lambda t: option_labels.get(t, t),
        )
    with sel_col2:
        candle_years = st.selectbox("목표 매수가 차트 기간", options=[2, 3, 5, 1], index=1, format_func=lambda y: f"최근 {y}년 일봉")

    sel_row = scored_df[scored_df["Ticker"] == selected_ticker].iloc[0]
    sel_dict = sel_row.to_dict()
    sel_hist = histories_map.get(selected_ticker, {})
    sel_track = str(sel_row["Track"])

    # Summary KPI strip
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("현재 주가", _fmt_num(sel_row.get("Close"), prefix="$"), f"YTD {_fmt_signed_pct(sel_row.get('Perf_YTD_Pct'))}")
    m2.metric(
        "종합 점수",
        f"{sel_row['Total_Score']:.1f} / 100",
        f"Q {sel_row['Quality_Score']:.0f} · V {sel_row['Valuation_Score']:.0f} · T {sel_row['Timing_Score']:.0f}",
    )
    m3.metric(
        "현재 PER (5Y 중앙)",
        f"{_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)} ({_fmt_num(sel_row.get('PER_5Y_Median'), suffix='x', decimals=1)})",
        f"할인율 {_fmt_signed_pct(sel_row.get('PER_5Y_Discount_Pct'))}",
    )
    if sel_track == "Financial":
        m4.metric(
            "현재 PBR (5Y 중앙)",
            f"{_fmt_num(sel_row.get('Current_PBR'), suffix='x')} ({_fmt_num(sel_row.get('PBR_5Y_Median'), suffix='x')})",
            f"할인율 {_fmt_signed_pct(sel_row.get('PBR_5Y_Discount_Pct'))}",
        )
    else:
        m4.metric(
            "EV/EBITDA (5Y 중앙)",
            f"{_fmt_num(sel_row.get('Current_EV_EBITDA'), suffix='x', decimals=1)} ({_fmt_num(sel_row.get('EV_EBITDA_5Y_Median'), suffix='x', decimals=1)})",
            f"할인율 {_fmt_signed_pct(sel_row.get('EV_EBITDA_5Y_Discount_Pct'))}",
        )
    m5.metric(
        "200일선 목표 매수가",
        _fmt_num(sel_row.get("Target_SMA200"), prefix="$"),
        f"현재가 대비 {_fmt_signed_pct(sel_row.get('SMA_200_diff_pct'))}",
    )
    m6.metric(
        "볼린저 하단 목표 매수가",
        _fmt_num(sel_row.get("Target_BB40_Lower"), prefix="$"),
        f"밴드 위치(%B) {_fmt_num(sel_row.get('BB40_pct_b'), decimals=2)}",
    )

    # Helper: Build live data-driven situational summaries for Sections ①, ②, ③
    rev_yoy = sel_row.get("Rev_YoY_Pct")
    om_curr = sel_row.get("Oper_Margin_Pct")
    om_diff = sel_row.get("OM_YoY_Diff_Pct")
    nm_curr = sel_row.get("Profit_Margin_Pct")
    sma_diff = sel_row.get("SMA_200_diff_pct")
    bb_pct_b = sel_row.get("BB40_pct_b")

    if sel_track == "Financial":
        cash_metric_str = (
            f"TTM 순이익 <b>{_fmt_num(sel_row.get('TTM_Net_Income_B'), prefix='$', suffix='B')}</b> "
            f"(YoY <b>{_fmt_signed_pct(sel_row.get('NI_YoY_Pct'))}</b>)"
        )
        cash_growing = pd.notna(sel_row.get("NI_YoY_Pct")) and float(sel_row.get("NI_YoY_Pct")) > 0
    else:
        cash_metric_str = (
            f"TTM EBITDA <b>{_fmt_num(sel_row.get('TTM_EBITDA_B'), prefix='$', suffix='B')}</b> · "
            f"FCF <b>{_fmt_num(sel_row.get('TTM_FCF_B'), prefix='$', suffix='B')}</b> "
            f"(FCF YoY <b>{_fmt_signed_pct(sel_row.get('FCF_YoY_Pct'))}</b>)"
        )
        cash_growing = (
            (pd.notna(sel_row.get("FCF_YoY_Pct")) and float(sel_row.get("FCF_YoY_Pct")) > 0)
            or (pd.notna(sel_row.get("EBITDA_YoY_Pct")) and float(sel_row.get("EBITDA_YoY_Pct")) > 0)
        )

    if sel_row.get("Action_Signal") == ACTION_SIGNAL_LABELS["WARNING"] or (
        pd.notna(rev_yoy) and float(rev_yoy) < 0 and pd.notna(om_diff) and float(om_diff) < 0
    ):
        s1_verdict = "⚠️ <b>현재 진단 — 실적 둔화 경계:</b> 매출 성장세와 이익률이 동반 둔화하고 있어 단순 저평가 착시(가치 함정) 여부를 우선 확인해야 합니다."
    elif pd.notna(rev_yoy) and float(rev_yoy) > 0 and (cash_growing or (pd.notna(om_diff) and float(om_diff) >= -1.0)):
        if pd.notna(sma_diff) and float(sma_diff) < 0:
            s1_verdict = "🟢 <b>현재 진단 — 펀더멘털 견조 vs 주가 눌림목:</b> 본업 매출·현금창출력은 성장 중이나 주가는 장기 추세선 아래로 조정받아 괴리(매수 기회 후보)가 발생한 구간입니다."
        else:
            s1_verdict = "✅ <b>현재 진단 — 실적·주가 동행 우상향:</b> 외형 성장과 마진·현금창출력이 뒷받침되며 주가 상승을 정당화하고 있는 우량 성장 국면입니다."
    else:
        s1_verdict = "🟡 <b>현재 진단 — 실적 지표 혼조:</b> 매출 성장률·이익률·현금흐름 중 일부 지표가 둔화 또는 횡보 중이므로 다음 분기 마진 방어력을 점검하세요."

    om_diff_str = f"{float(om_diff):+.1f}%p" if pd.notna(om_diff) else "N/A"
    cash_label_hdr = "순이익" if sel_track == "Financial" else "EBITDA/FCF"
    st.markdown(f"#### ① 실적 3단계 추세 차트 (주가 + 분기 TTM 매출 · 마진율 · {cash_label_hdr})")
    _render_html(
        f"""
        <div class="chart-guide-box">
            <div>
                📌 <b>그래프 의미:</b> 계절성을 제거한 최근 4개 분기 합산(<b>TTM</b>) 기준으로
                <b>1단 외형 성장(매출 막대)</b> → <b>2단 본업 수익성(이익률 선)</b> → <b>3단 실제 현금창출력({cash_label_hdr} 막대)</b>을
                <b>주가(주황 실선·점선)</b>와 겹쳐 기업의 기초체력과 주가 간 괴리를 판별합니다.
            </div>
            <div style="margin-top:4px;">
                🧭 <b>상황별 해석:</b>
                <b>[매수 기회]</b> 매출·이익률·현금흐름이 우상향(또는 견조히 유지)되는데 주가만 하락하면 일시적 외부 노이즈에 의한 저가 매수 기회일 가능성이 높습니다.
                반면 <b>[주의 구간]</b> 주가 하락과 함께 매출 역성장·마진율 연속 하락·FCF 급감이 동시에 나타나면 본업 경쟁력(해자) 훼손에 따른 '가치 함정'을 경계해야 합니다.
            </div>
            <div class="chart-guide-status">
                📊 <b>{selected_ticker} 실측 수치:</b>
                TTM 매출 <b>{_fmt_num(sel_row.get('TTM_Revenue_B'), prefix='$', suffix='B')}</b> (YoY <b>{_fmt_signed_pct(rev_yoy)}</b>) ·
                영업이익률 <b>{_fmt_num(om_curr, suffix='%', decimals=1)}</b> (YoY <b>{om_diff_str}</b>) ·
                순이익률 <b>{_fmt_num(nm_curr, suffix='%', decimals=1)}</b> ·
                {cash_metric_str}<br/>
                {s1_verdict}
            </div>
        </div>
        """
    )
    fig_earnings = build_earnings_trend_chart(
        ticker=selected_ticker,
        ttm_df=sel_hist.get("quarterly_ttm_df", pd.DataFrame()),
        price_df=sel_hist.get("price_df", pd.DataFrame()),
        track=sel_track,
    )
    st.plotly_chart(fig_earnings, width="stretch", key=f"chart_earn_{selected_ticker}")

    # Section ② explanation & live valuation status
    per_disc_5y = sel_row.get("PER_5Y_Discount_Pct")
    if sel_track == "Financial":
        sec_mult_name = "PBR"
        sec_curr_str = _fmt_num(sel_row.get("Current_PBR"), suffix="x")
        sec_5y_str = _fmt_num(sel_row.get("PBR_5Y_Median"), suffix="x")
        sec_disc_5y = sel_row.get("PBR_5Y_Discount_Pct")
    else:
        sec_mult_name = "EV/EBITDA"
        sec_curr_str = _fmt_num(sel_row.get("Current_EV_EBITDA"), suffix="x", decimals=1)
        sec_5y_str = _fmt_num(sel_row.get("EV_EBITDA_5Y_Median"), suffix="x", decimals=1)
        sec_disc_5y = sel_row.get("EV_EBITDA_5Y_Discount_Pct")

    p_d = float(per_disc_5y) if pd.notna(per_disc_5y) else np.nan
    s_d = float(sec_disc_5y) if pd.notna(sec_disc_5y) else np.nan
    if pd.notna(p_d) and pd.notna(s_d) and p_d >= 10.0 and s_d >= 10.0:
        s2_verdict = f"🟢 <b>현재 진단 — 뚜렷한 역사적 저평가:</b> PER과 {sec_mult_name} 모두 5년 장기 중앙값(빨간 파선) 아래로 충분히 내려온 역사적 할인 구간입니다."
    elif (pd.notna(p_d) and p_d > 0) or (pd.notna(s_d) and s_d > 0):
        s2_verdict = f"🔵 <b>현재 진단 — 부분 할인 구간:</b> 최소 1개 핵심 배수가 5년 장기 중앙값 아래에 위치해 밸류에이션 부담이 완화된 상태입니다."
    elif (pd.notna(p_d) and p_d <= -15.0) and (pd.notna(s_d) and s_d <= -15.0):
        s2_verdict = "🟠 <b>현재 진단 — 역사적 프리미엄 구간:</b> 배수 선이 5년 중앙값보다 상당히 위에 있어 성장 기대감이 선반영된 상태이므로 목표 매수가까지 분할 대기가 유리합니다."
    else:
        s2_verdict = "⚪ <b>현재 진단 — 역사적 평균 부근:</b> 5년 중앙값 밴드 인근의 적정 멀티플 구간에서 거래 중입니다."

    st.markdown("#### ② 5년 / 1년 평균 밸류에이션 밴드 차트")
    _render_html(
        f"""
        <div class="chart-guide-box">
            <div>
                📌 <b>그래프 의미:</b> 단순 주가 등락이 아니라 기업 이익·자산 대비 주가 배수인 <b>PER(파란선)</b>과
                <b>{sec_mult_name}(초록선)</b>를 해당 종목의 <b>과거 5년 장기 중앙값(빨간 파선)</b> 및
                <b>최근 1년 중앙값(노란 점선)</b>과 비교해 역사적 저평가·고평가 위치를 진단합니다.
            </div>
            <div style="margin-top:4px;">
                🧭 <b>상황별 해석:</b>
                <b>[저평가 구간]</b> 배수 실선이 <b>빨간 파선(5년 중앙값) 아래</b>에 있을수록 과거 평균 대비 싸게 거래되는 할인 구간입니다(할인율 <b>+</b>).
                특히 일회성 비용으로 PER만 일시 상승했더라도 <b>{sec_mult_name}가 5년 중앙값 아래</b>라면 실질 현금창출력 기준 저평가 상태입니다.
                <b>[고평가 구간]</b> 배수 선이 빨간 파선보다 크게 위에 있으면(할인율 <b>-</b>) 실적 둔화 시 배수 축소(디레이팅) 변동성에 유의해야 합니다.
            </div>
            <div class="chart-guide-status">
                📊 <b>{selected_ticker} 실측 수치:</b>
                현재 PER <b>{_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)}</b>
                (5Y 중앙 <b>{_fmt_num(sel_row.get('PER_5Y_Median'), suffix='x', decimals=1)}</b>, 할인율 <b>{_fmt_signed_pct(per_disc_5y)}</b>) ·
                현재 {sec_mult_name} <b>{sec_curr_str}</b>
                (5Y 중앙 <b>{sec_5y_str}</b>, 할인율 <b>{_fmt_signed_pct(sec_disc_5y)}</b>) ·
                선행 PER <b>{_fmt_num(sel_row.get('Fwd_PER'), suffix='x', decimals=1)}</b> (Fwd PEG <b>{_fmt_num(sel_row.get('Fwd_PEG'), decimals=2)}</b>)<br/>
                {s2_verdict}
            </div>
        </div>
        """
    )
    fig_valuation = build_valuation_band_chart(
        ticker=selected_ticker,
        val_ts_df=sel_hist.get("valuation_ts_df", pd.DataFrame()),
        stock_row=sel_dict,
    )
    st.plotly_chart(fig_valuation, width="stretch", key=f"chart_val_{selected_ticker}")

    # Section ③ explanation & live technical entry status
    below_sma200 = pd.notna(sma_diff) and float(sma_diff) < 0
    near_bb_low = pd.notna(bb_pct_b) and float(bb_pct_b) <= 0.15
    if below_sma200 and near_bb_low:
        s3_verdict = "🟢 <b>현재 진단 — 목표 매수가 도달 (강력 분할매수 구간):</b> 주가가 200일선 아래이면서 볼린저밴드(40,2) 하단권(%B ≤ 0.15)에 진입해 두 가지 목표 매수가 조건을 동시에 충족했습니다."
    elif below_sma200 or (pd.notna(bb_pct_b) and float(bb_pct_b) <= 0.25):
        s3_verdict = "🔵 <b>현재 진단 — 목표 매수가 근접 관찰:</b> 장기 추세 하단(200일선) 또는 중기 과매도 밴드(볼린저 하단) 중 한 곳에 근접/진입해 분할매수 대기권에 들어섰습니다."
    elif pd.notna(bb_pct_b) and float(bb_pct_b) >= 0.85 and pd.notna(sma_diff) and float(sma_diff) > 10.0:
        s3_verdict = "🟠 <b>현재 진단 — 단기 상단 과열권:</b> 주가가 200일선 대비 크게 높고 볼린저밴드 상단 부근(%B ≥ 0.85)에 위치해 추격 매수보다 조정 대기가 바람직합니다."
    else:
        s3_verdict = (
            f"⏳ <b>현재 진단 — 상승 추세 내 목표 매수가 대기:</b> 주가가 200일선 위에서 정상 운행 중이며, "
            f"기계적 목표 매수가(<b>{_fmt_num(sel_row.get('Mechanical_Buy_Trigger'), prefix='$')}</b>) 도달 시까지 가격 알림 설정 후 대기하는 구간입니다."
        )

    st.markdown("#### ③ 목표 매수가 차트 (일봉 캔들 + 파란색 200일선 + 빨간색 볼린저밴드 40,2 하단)")
    _render_html(
        f"""
        <div class="chart-guide-box">
            <div>
                📌 <b>그래프 의미:</b> 장기 평균 회귀 기준선인 <b>200일 이동평균선(파란 실선)</b>과 중기 과매도 극단치를 잡아내는
                <b>볼린저밴드(40일, 2표준편차) 하단선(빨간 실선)</b>을 결합하여, 감정적 추격 매수를 막고 통계적으로 유리한 <b>매수 구간</b>을 제시합니다.
            </div>
            <div style="margin-top:4px;">
                🧭 <b>상황별 해석:</b>
                <b>[강력 분할매수 구간 · 노란 ▲ 마커]</b> 우량 기업의 종가가 <b>파란 200일선 아래</b>로 내려온 상태에서 저가가 <b>빨간 볼린저 하단선에 닿거나 이탈(%B ≤ 0.15)</b>할 때가 장기 조정과 단기 투매가 겹치는 핵심 매수 구간입니다(차트의 <b>▲ 마커</b>로 과거 동일 신호 발생 시 반등 여부를 즉시 검증 가능).
                반대로 캔들이 파란 200일선 훨씬 위·볼린저 상단 점선 부근에 있을 때는 신규 추격 매수를 자제합니다.
            </div>
            <div class="chart-guide-status">
                📊 <b>{selected_ticker} 실측 수치:</b>
                현재가 <b>{_fmt_num(sel_row.get('Close'), prefix='$')}</b> ·
                ① 200일선 목표가 <b>{_fmt_num(sel_row.get('Target_SMA200'), prefix='$')}</b> (현재가 대비 <b>{_fmt_signed_pct(sma_diff)}</b>) ·
                ② 볼린저(40,2) 하단 목표가 <b>{_fmt_num(sel_row.get('Target_BB40_Lower'), prefix='$')}</b> (밴드 위치 %B <b>{_fmt_num(bb_pct_b, decimals=2)}</b>) ·
                동시 충족 목표 매수가 <b>{_fmt_num(sel_row.get('Mechanical_Buy_Trigger'), prefix='$')}</b> (괴리율 <b>{_fmt_signed_pct(sel_row.get('Distance_To_Trigger_Pct'))}</b>)<br/>
                {s3_verdict}
            </div>
        </div>
        """
    )
    fig_tech = build_technical_entry_chart(
        ticker=selected_ticker,
        price_df=sel_hist.get("price_df", pd.DataFrame()),
        lookback_years=int(candle_years),
    )
    st.plotly_chart(fig_tech, width="stretch", key=f"chart_tech_{selected_ticker}_{candle_years}")

    # Compact Short-Term Entry Timing Summary Box ([1-line status bar + 4 mini metric cards])
    sel_short_timing = build_short_term_timing_summary(
        ticker=selected_ticker,
        price_df=sel_hist.get("price_df", pd.DataFrame()),
        stock_row=sel_dict,
        macro_dash=macro_dash,
        force_refresh=bool(hard_refresh_now),
    )
    st_ind = sel_short_timing.get("indicators", {})
    st_earn = sel_short_timing.get("earnings", {})
    bar_tone_map = {
        "BLOCKED": "st-bar-blocked",
        "ORANGE": "st-bar-orange",
        "RED": "st-bar-red",
        "GREEN": "st-bar-green",
        "YELLOW": "st-bar-yellow",
        "NEUTRAL": "st-bar-neutral",
    }
    st_bar_cls = bar_tone_map.get(str(sel_short_timing.get("tone", "NEUTRAL")), "st-bar-neutral")
    if st_earn.get("is_imminent") and st_earn.get("badge_text"):
        dday_html = f'<span class="st-dday-warn">{st_earn["badge_text"]}</span>'
    elif st_earn.get("short_label"):
        dday_html = f'<span class="st-dday-info">📅 다음 실적 발표: {st_earn["short_label"]}</span>'
    else:
        dday_html = ""

    bb20_val_str = f"{_fmt_num(st_ind.get('bb20_pct_b'), decimals=2)} ({st_ind.get('bb20_zone_label', '-')})"
    rsi_val_str = f"{_fmt_num(st_ind.get('rsi14'), decimals=1)} · {st_ind.get('rsi_dir_label', '-')}"
    macd_hist_str = _fmt_num(st_ind.get("macd_hist"), decimals=3)
    macd_val_str = str(st_ind.get("macd_label", "-"))
    vol_val_str = str(st_ind.get("vol_label", "-"))

    _render_html(
        f"""
        <div class="st-timing-wrap">
            <div class="st-timing-head">
                <span>⏱️ 단기 차트 시점 요약 — 오늘 진입 vs 대기 점검</span>
                {dday_html}
            </div>
            <div class="st-timing-bar {st_bar_cls}">
                <div>
                    <span class="st-verdict-badge">{sel_short_timing.get('verdict_badge', '⚪ 중립 · 대기')}</span>
                    <span>{sel_short_timing.get('verdict_message', '')}</span>
                </div>
            </div>
            <div class="st-mini-grid">
                <div class="st-mini-cell">
                    <div class="st-mini-label">단기 볼린저 밴드(20,2) %B</div>
                    <div class="st-mini-val">{bb20_val_str}</div>
                    <div class="st-mini-sub">{st_ind.get('ma_position_label', '-')}</div>
                </div>
                <div class="st-mini-cell">
                    <div class="st-mini-label">종목 RSI(14)</div>
                    <div class="st-mini-val">{rsi_val_str}</div>
                    <div class="st-mini-sub">5일선 {_fmt_num(st_ind.get('sma5'), prefix='$')} · 20일선 {_fmt_num(st_ind.get('sma20'), prefix='$')}</div>
                </div>
                <div class="st-mini-cell">
                    <div class="st-mini-label">MACD(12,26,9) 히스토그램</div>
                    <div class="st-mini-val">{macd_val_str}</div>
                    <div class="st-mini-sub">최근 히스토그램: {macd_hist_str}</div>
                </div>
                <div class="st-mini-cell">
                    <div class="st-mini-label">거래량 (20일 평균 대비)</div>
                    <div class="st-mini-val">{vol_val_str}</div>
                    <div class="st-mini-sub">최근 종가 {_fmt_num(st_ind.get('close'), prefix='$')}</div>
                </div>
            </div>
        </div>
        """
    )

    st.divider()
    news_col, ai_col = st.columns([1.05, 1.35])

    news_items = fetch_ticker_news(selected_ticker, max_items=7)
    with news_col:
        st.markdown(f"#### 📰 {selected_ticker} 최신 뉴스 헤드라인")
        if not news_items:
            st.caption("최근 수집된 뉴스 헤드라인이 없습니다.")
        else:
            for item in news_items:
                title_txt = item["title"].replace("[", "(").replace("]", ")")
                if item.get("url"):
                    st.markdown(f"- **[{title_txt}]({item['url']})**  \n  <span style='font-size:0.82rem;color:var(--text-color);opacity:0.80;'>{item.get('publisher', '')} · {item.get('published_at', '')}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"- **{title_txt}** ({item.get('publisher', '')} · {item.get('published_at', '')})")

    with ai_col:
        st.markdown(f"#### 🤖 {selected_ticker} Gemini AI 심층 정성 분석")
        if gemini_status["configured"]:
            mode_note = "환경변수 고정" if gemini_status["mode"] == "pinned" else "최신 Stable 자동 우선 · 한도/장애 시 자동 폴백"
            st.caption(f"⚡ 활성 우선 모델: `{gemini_status['primary_model']}` ({mode_note})")
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            trigger_deep_ai = st.button(
                f"🤖 Gemini AI 심층 진단 실행 ({selected_ticker})",
                type="primary",
                key=f"deep_ai_run_{selected_ticker}",
                width="stretch",
            )
        with b_col2:
            force_deep_ai = st.button(
                "🔄 캐시 무시 재생성",
                key=f"deep_ai_force_{selected_ticker}",
                width="stretch",
            )

        if trigger_deep_ai or force_deep_ai:
            with st.spinner(f"Gemini AI가 {selected_ticker}의 뉴스·재무·밸류에이션 및 단기 차트 시점을 심층 진단 중입니다..."):
                st.session_state["ai_reports"][selected_ticker] = analyze_stock_with_gemini(
                    sel_row,
                    news_items=news_items,
                    force_refresh=bool(force_deep_ai),
                    macro_context=macro_dash,
                    short_term_timing=sel_short_timing,
                )

        if selected_ticker in st.session_state["ai_reports"]:
            rep_deep = st.session_state["ai_reports"][selected_ticker]
            badge = "24시간 SQLite 캐시" if rep_deep.get("from_cache") else "실시간 생성"
            st.caption(
                f"✅ 분석 모델: `{rep_deep.get('model_used') or 'N/A'}` · `{badge}` · "
                f"생성시각(UTC): `{str(rep_deep.get('generated_at', ''))[:19].replace('T', ' ')}`"
            )
            st.markdown(rep_deep["markdown"])
        else:
            st.info(
                "위 **[🤖 Gemini AI 심층 진단 실행]** 버튼을 클릭하면 최신 뉴스·5년 밸류에이션·단기 차트 수치를 결합해 "
                "① 주가 조정/할인 핵심 원인, ② 일시적 노이즈 vs 본업 해자 훼손 판별, ③ 다음 실적 체크포인트, ④ 단기 차트 기준 최종 매매 시점 의견을 분석합니다."
            )
