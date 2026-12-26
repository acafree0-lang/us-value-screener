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
import watchlist_store as _wl_mod

# Streamlit Cloud hot-deploy guard: reload updated modules if an older version is still cached in sys.modules
if (
    not hasattr(_config_mod, "RSI_PERIOD")
    or not hasattr(_config_mod, "get_github_repo")
    or not hasattr(_config_mod, "normalize_github_repo")
    or getattr(_config_mod, "GEMINI_MODEL_NAME", "") != "gemini-4-neon"
    or "타점" in getattr(_config_mod, "ACTION_SIGNAL_LABELS", {}).get("STRONG_BUY", "")
):
    _config_mod = importlib.reload(_config_mod)
if not hasattr(_wl_mod, "toggle_watchlist_cb") or not hasattr(_wl_mod, "init_watchlist_session"):
    _wl_mod = importlib.reload(_wl_mod)
if (
    getattr(_macro_mod, "MACRO_CACHE_KEY", "") != "macro:official_3tier_v5"
    or not hasattr(_macro_mod, "resolve_tier_header_badges")
):
    _macro_mod = importlib.reload(_macro_mod)
if (
    getattr(_ai_mod, "AI_CACHE_PREFIX", "") != "ai_report:v6:"
    or not hasattr(_ai_mod, "get_ai_report_cache_key")
):
    _ai_mod = importlib.reload(_ai_mod)
if (
    not hasattr(_stock_mod, "build_short_term_timing_summary")
    or not hasattr(_stock_mod, "fetch_consensus_estimates")
    or not hasattr(_stock_mod, "build_financial_statement_tables")
    or not hasattr(_stock_mod, "get_estimate_revision_data")
    or getattr(_stock_mod, "ESTIMATE_REV_CACHE_PREFIX", "") != "estimates:rev_v2:"
):
    _stock_mod = importlib.reload(_stock_mod)
if (
    not hasattr(_scorer_mod, "classify_bento_bucket")
    or not hasattr(_scorer_mod, "build_score_breakdown")
    or not hasattr(_scorer_mod, "generate_rule_based_commentary")
    or "rev_data" not in _scorer_mod.generate_rule_based_commentary.__code__.co_varnames
    or "scale_q" not in _scorer_mod.build_score_breakdown.__code__.co_varnames
    or "타점" in getattr(_scorer_mod, "ACTION_SIGNAL_LABELS", {}).get("STRONG_BUY", "")
):
    _scorer_mod = importlib.reload(_scorer_mod)

from ai_analyst import (
    analyze_stock_with_gemini,
    fetch_ticker_news,
    get_cached_ai_report,
    get_gemini_status_summary,
    reset_unavailable_models,
)
from config import (
    ACTION_SIGNAL_LABELS,
    DEFAULT_CATEGORY_WEIGHTS,
)
from db_cache import clear_all_cache, default_cache
from macro_engine import get_macro_dashboard, resolve_tier_header_badges
from scorer import (
    build_score_breakdown,
    classify_bento_bucket,
    generate_rule_based_commentary,
    score_universe,
)
from stock_engine import (
    build_financial_statement_tables,
    build_short_term_timing_summary,
    build_universe_dataset,
    fetch_consensus_estimates,
    get_estimate_revision_data,
)
from universe import build_universe, parse_custom_tickers
from watchlist_store import (
    get_watchlist_meta,
    init_watchlist_session,
    normalize_watchlist_tickers,
    set_watchlist_session,
    toggle_watchlist_cb,
)

# ---------------------------------------------------------------------------
# Page Configuration & Custom CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="US Mega-Cap Screener",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css');

    html, body, .stApp {
        font-family: "Pretendard Variable", Pretendard, "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
    }

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 2.75rem;
        padding-bottom: 2.5rem;
        max-width: 1520px;
        width: 100%;
    }
    /* Ensure tooltips can escape Streamlit markdown containers cleanly */
    [data-testid="stMarkdownContainer"],
    .element-container {
        overflow: visible !important;
    }

    /* Tabular Numerals for Crisp Vertical Alignment */
    .uv-num,
    .macro-val,
    .bento-count,
    .m-kv-val,
    .pick-score,
    .pick-grid,
    .target-box,
    .st-mini-val,
    .strip-val,
    [data-testid="stMetricValue"],
    [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
    }

    /* Global Typography Hierarchy & Light/Dark Contrast */
    h1 {
        font-size: 1.78rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em;
        color: var(--text-color) !important;
        margin-bottom: 0.15rem !important;
    }
    h3 {
        font-size: 1.10rem !important;
        font-weight: 750 !important;
        color: var(--text-color) !important;
        letter-spacing: -0.01em;
    }
    h4 {
        font-size: 1.00rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: var(--text-color) !important;
        opacity: 0.80 !important;
        font-size: 0.83rem !important;
        line-height: 1.48 !important;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: var(--text-color);
    }
    [data-testid="stSidebar"] h2 {
        font-size: 1.14rem !important;
        font-weight: 800 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stSidebar"] h3 {
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        color: var(--text-color) !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: var(--text-color) !important;
        opacity: 0.85 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.24rem !important;
        font-weight: 750 !important;
    }
    /* Crisp segmented control & pills styling (wrap cleanly on narrow/mobile screens) */
    [data-testid="stButtonGroup"] {
        display: flex !important;
        justify-content: flex-start !important;
        flex-wrap: wrap !important;
        gap: 4px !important;
    }
    [data-testid="stButtonGroup"] button {
        font-weight: 700 !important;
        border-radius: 10px !important;
        white-space: nowrap !important;
        padding-left: 11px !important;
        padding-right: 11px !important;
    }

    /* Global Black Hover Tooltip (.uv-tooltip) */
    .uv-tip {
        position: relative;
        display: inline-flex;
        align-items: center;
        cursor: help;
        outline: none;
        z-index: 1;
    }
    .uv-tip:hover,
    .uv-tip:focus,
    .uv-tip:focus-within {
        z-index: 10001 !important;
    }
    .uv-tip-block {
        display: flex;
        flex-direction: column;
        width: 100%;
        height: 100%;
    }
    .uv-tooltip {
        position: absolute;
        bottom: calc(100% + 9px);
        left: 50%;
        transform: translateX(-50%) translateY(4px);
        background: #111827 !important;
        color: #F9FAFB !important;
        font-size: 12.5px;
        font-weight: 500;
        line-height: 1.45;
        padding: 8px 12px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.20);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.36);
        z-index: 10002 !important;
        width: max-content;
        max-width: 250px;
        white-space: normal;
        text-align: left;
        pointer-events: none;
        opacity: 0;
        visibility: hidden;
        transition: opacity 0.12s ease, visibility 0.12s ease, transform 0.12s ease !important;
    }
    .uv-tooltip b,
    .uv-tooltip strong {
        color: #FFFFFF !important;
    }
    .uv-tooltip::after {
        content: "";
        position: absolute;
        top: 100%;
        left: 50%;
        transform: translateX(-50%);
        border: 5px solid transparent;
        border-top-color: #111827;
    }
    .uv-tip:hover > .uv-tooltip,
    .uv-tip:focus > .uv-tooltip,
    .uv-tip:focus-within > .uv-tooltip {
        opacity: 1;
        visibility: visible;
        transform: translateX(-50%) translateY(0);
    }
    /* Edge-safe Left & Right Tooltip Modifiers */
    .uv-tip-left > .uv-tooltip {
        left: 0;
        right: auto;
        transform: translateY(4px);
    }
    .uv-tip-left > .uv-tooltip::after {
        left: 18px;
        transform: none;
    }
    .uv-tip-left:hover > .uv-tooltip,
    .uv-tip-left:focus > .uv-tooltip,
    .uv-tip-left:focus-within > .uv-tooltip {
        transform: translateY(0);
    }
    .uv-tip-right > .uv-tooltip {
        left: auto;
        right: 0;
        transform: translateY(4px);
    }
    .uv-tip-right > .uv-tooltip::after {
        left: auto;
        right: 18px;
        transform: none;
    }
    .uv-tip-right:hover > .uv-tooltip,
    .uv-tip-right:focus > .uv-tooltip,
    .uv-tip-right:focus-within > .uv-tooltip {
        transform: translateY(0);
    }
    /* Downward Tooltip Modifier (.uv-tip-bottom / .uv-tip-down) for First-Row & Top-Edge Elements */
    .uv-tip-bottom > .uv-tooltip,
    .uv-tip-down > .uv-tooltip {
        bottom: auto;
        top: calc(100% + 9px);
    }
    .uv-tip-bottom > .uv-tooltip::after,
    .uv-tip-down > .uv-tooltip::after {
        top: auto;
        bottom: 100%;
        border-top-color: transparent;
        border-bottom-color: #111827;
    }

    /* st.expander Collapse Overlap Fix & State-Split Overflow (Open = Tooltip Visible, Closed/Collapsing = Clipped) */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] details::details-content,
    [data-testid="stExpander"] summary,
    [data-testid="stExpanderDetails"],
    [data-testid="stExpander"] details > div,
    [data-testid="stExpanderDetails"] > div {
        transition: none !important;
        animation: none !important;
    }
    [data-testid="stExpander"] {
        position: relative;
        z-index: 1;
    }
    [data-testid="stExpander"] details {
        height: auto !important;
        border-radius: 13px !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        background: var(--secondary-background-color);
    }
    [data-testid="stExpander"] summary {
        color: var(--text-color) !important;
        padding: 11px 15px !important;
    }
    [data-testid="stExpander"] summary p {
        color: var(--text-color) !important;
        font-size: 0.92rem !important;
        font-weight: 750 !important;
        line-height: 1.42 !important;
        font-variant-numeric: tabular-nums;
    }
    /* 1) Closed or Mid-Collapse State: strictly hide & clip so inner cards/charts never spill over lower sections */
    [data-testid="stExpander"]:not(:has(details[open])),
    [data-testid="stExpander"]:has([data-testid="stExpanderDetails"][inert]) {
        overflow: hidden !important;
        z-index: 1 !important;
    }
    [data-testid="stExpander"] details:not([open]),
    [data-testid="stExpander"] details:has([data-testid="stExpanderDetails"][inert]) {
        overflow: hidden !important;
    }
    [data-testid="stExpander"] details:not([open])::details-content,
    [data-testid="stExpander"] details:not([open]) [data-testid="stExpanderDetails"],
    [data-testid="stExpander"] details:not([open]) > div,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"][inert] {
        display: none !important;
        overflow: hidden !important;
        height: 0 !important;
        max-height: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        margin: 0 !important;
        pointer-events: none !important;
    }
    /* Clip any inline pixel-height collapse wrapper applied transiently by Streamlit / BaseWeb */
    [data-testid="stExpander"] details[style*="height"],
    [data-testid="stExpander"] details > div[style*="height"],
    [data-testid="stExpander"] [data-testid="stExpanderDetails"][style*="height"],
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] > div[style*="height"] {
        overflow: hidden !important;
    }
    /* 2) Fully Open State: allow .uv-tooltip bubbles to escape top/bottom/left/right boundaries cleanly */
    [data-testid="stExpander"]:has(details[open]:not(:has([data-testid="stExpanderDetails"][inert]))) {
        overflow: visible !important;
    }
    [data-testid="stExpander"]:has(details[open] .uv-tip:hover),
    [data-testid="stExpander"]:has(details[open] .uv-tip:focus-within) {
        z-index: 80 !important;
    }
    [data-testid="stExpander"] details[open]:not([style*="height"]):not(:has([data-testid="stExpanderDetails"][inert])),
    [data-testid="stExpander"] details[open]:not(:has([data-testid="stExpanderDetails"][inert]))::details-content,
    [data-testid="stExpander"] details[open] [data-testid="stExpanderDetails"]:not([inert]):not([style*="height"]) {
        overflow: visible !important;
    }
    [data-testid="stExpander"] details[open] [data-testid="stExpanderDetails"]:not([inert]) {
        padding-top: 16px !important;
    }
    /* Keep Plotly charts grounded in normal stacking order so they never float above sibling headers or tooltips */
    [data-testid="stPlotlyChart"],
    .js-plotly-plot {
        position: relative;
        z-index: 1;
    }

    /* Fintech Surface Card Token (Light & Dark Adaptive) */
    .uv-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 16px 18px;
        color: var(--text-color);
        overflow: visible !important;
        box-sizing: border-box;
        min-width: 0;
        word-break: keep-all;
        overflow-wrap: break-word;
    }
    .uv-card-title {
        font-size: 0.90rem;
        font-weight: 800;
        color: var(--text-color);
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        margin-bottom: 11px;
        word-break: keep-all;
    }
    .uv-card-sub {
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.76;
        white-space: normal;
        word-break: keep-all;
        overflow-wrap: break-word;
        max-width: 100%;
        line-height: 1.42;
    }

    /* Unified Stage Headers & Light/Dark High-Contrast Status Pills (Tier 1 & Tier 2) */
    .tier-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin: 8px 0 8px 0;
        padding: 4px 0 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.26);
    }
    .tier-header-spaced {
        margin-top: 16px;
    }
    .tier-title {
        font-size: 1.12rem;
        font-weight: 800;
        line-height: 1.3;
        color: var(--text-color);
        letter-spacing: -0.015em;
    }
    .tier-badge-group {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: flex-end;
        gap: 6px;
    }
    .tier-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.81rem;
        font-weight: 800;
        line-height: 1.32;
        color: var(--text-color) !important;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
        box-sizing: border-box;
    }
    .tier-pill-green,
    .gate-badge-green {
        background: rgba(16, 185, 129, 0.16);
        border: 1.5px solid #10b981;
        color: var(--text-color) !important;
    }
    .tier-pill-yellow,
    .gate-badge-yellow {
        background: rgba(245, 158, 11, 0.17);
        border: 1.5px solid #f59e0b;
        color: var(--text-color) !important;
    }
    .tier-pill-red,
    .gate-badge-red {
        background: rgba(239, 68, 68, 0.16);
        border: 1.5px solid #ef4444;
        color: var(--text-color) !important;
    }
    .tier-pill-blue {
        background: rgba(59, 130, 246, 0.16);
        border: 1.5px solid #3b82f6;
        color: var(--text-color) !important;
    }
    .tier-pill-orange {
        background: rgba(249, 115, 22, 0.17);
        border: 1.5px solid #f97316;
        color: var(--text-color) !important;
    }
    .tier-pill-purple,
    .tier-pill-turn,
    .gate-badge-turn {
        background: rgba(139, 92, 246, 0.17);
        border: 1.5px solid #8b5cf6;
        color: var(--text-color) !important;
    }
    .group-header {
        font-size: 0.89rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.92;
        margin: 10px 0 6px 0;
    }

    /* Top Header Masthead & Physical Paper File-Folder Navigation Tabs */
    .st-key-masthead_shell {
        position: relative;
        margin: 0 0 18px 0 !important;
        padding: 0 0 0 0 !important;
        border-bottom: 2.5px solid #2563eb !important;
        overflow: visible !important;
        z-index: 20;
    }
    .st-key-masthead_shell [data-testid="stVerticalBlock"],
    .st-key-masthead_shell [data-testid="stHorizontalBlock"] {
        gap: 0 !important;
        overflow: visible !important;
    }
    .st-key-masthead_shell [data-testid="stColumn"] {
        overflow: visible !important;
    }
    .masthead-brand {
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 2px 0 13px 0;
    }
    .masthead-top-row {
        display: flex;
        align-items: center;
        gap: 11px;
        flex-wrap: nowrap;
    }
    .masthead-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 38px;
        height: 38px;
        min-width: 38px;
        border-radius: 11px;
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: #ffffff;
        font-family: "Plus Jakarta Sans", sans-serif;
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
    }
    .masthead-eyebrow {
        font-family: "Plus Jakarta Sans", "Pretendard Variable", sans-serif;
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: #3b82f6;
        line-height: 1.1;
        margin-bottom: 2px;
        white-space: nowrap;
    }
    .masthead-title {
        font-family: "Plus Jakarta Sans", "Pretendard Variable", sans-serif !important;
        font-size: 1.82rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.12 !important;
        color: var(--text-color) !important;
        margin: 0 !important;
        white-space: nowrap;
    }
    .masthead-meta-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin-top: 2px;
    }
    .masthead-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.28);
        line-height: 1.3;
    }
    .masthead-pill b {
        font-weight: 800;
        color: var(--text-color);
    }

    /* Right-side Physical Paper File-Folder Index Tabs */
    .st-key-folder_tabs_rail {
        display: flex !important;
        align-items: flex-end !important;
        justify-content: flex-end !important;
        gap: 7px !important;
        margin: 0 0 -2.5px 0 !important;
        padding: 4px 2px 0 2px !important;
        overflow: visible !important;
        position: relative;
        z-index: 30;
    }
    .st-key-folder_tabs_rail .stElementContainer,
    .st-key-folder_tabs_rail .stButton,
    .st-key-folder_tabs_rail [data-testid="stElementContainer"] {
        margin: 0 !important;
        padding: 0 !important;
        width: auto !important;
        overflow: visible !important;
    }
    .st-key-folder_tabs_rail button {
        position: relative !important;
        font-family: "Pretendard Variable", Pretendard, "Plus Jakarta Sans", sans-serif !important;
        font-size: 0.87rem !important;
        letter-spacing: -0.015em !important;
        white-space: nowrap !important;
        border-radius: 12px 12px 0 0 !important;
        margin: 0 !important;
        transition: transform 0.14s ease, background-color 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease !important;
    }
    .st-key-folder_tabs_rail button p {
        font-size: 0.87rem !important;
        margin: 0 !important;
        line-height: 1.2 !important;
    }
    /* Inactive Recessed Paper Folder Tabs */
    .st-key-folder_tabs_rail button[data-testid="stBaseButton-secondary"],
    .st-key-folder_tabs_rail button[kind="secondary"] {
        min-height: 41px !important;
        padding: 8px 13px 7px 13px !important;
        background: rgba(148, 163, 184, 0.22) !important;
        color: var(--text-color) !important;
        border-left: 1.5px solid rgba(100, 116, 139, 0.48) !important;
        border-right: 1.5px solid rgba(100, 116, 139, 0.48) !important;
        border-bottom: 2.5px solid #2563eb !important;
        border-top: 4px solid #64748b !important;
        box-shadow: inset 0 -4px 8px rgba(0, 0, 0, 0.08) !important;
        font-weight: 600 !important;
        z-index: 2;
    }
    /* Distinct Paper Index Color Stripes per Folder Tab */
    .st-key-ftab_signal button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_signal button[kind="secondary"] {
        border-top-color: #3b82f6 !important;
    }
    .st-key-ftab_detail button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_detail button[kind="secondary"] {
        border-top-color: #10b981 !important;
    }
    .st-key-ftab_compare button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_compare button[kind="secondary"] {
        border-top-color: #8b5cf6 !important;
    }
    .st-key-folder_tabs_rail button[data-testid="stBaseButton-secondary"]:hover,
    .st-key-folder_tabs_rail button[kind="secondary"]:hover {
        background: rgba(148, 163, 184, 0.34) !important;
        border-left-color: #3b82f6 !important;
        border-right-color: #3b82f6 !important;
        transform: translateY(-2px);
    }
    /* Active Front Open Folder Tab (theme-agnostic high contrast + seamless folder opening) */
    .st-key-folder_tabs_rail button[data-testid="stBaseButton-primary"],
    .st-key-folder_tabs_rail button[kind="primary"] {
        min-height: 49px !important;
        padding: 10px 16px 12px 16px !important;
        margin-bottom: -1px !important;
        background: var(--background-color) !important;
        color: var(--text-color) !important;
        border-left: 2.5px solid #2563eb !important;
        border-right: 2.5px solid #2563eb !important;
        border-top: 5px solid #2563eb !important;
        border-bottom: 4px solid var(--background-color) !important;
        box-shadow: 0 4px 0 0 var(--background-color), 0 -4px 12px rgba(37, 99, 235, 0.16) !important;
        font-weight: 800 !important;
        z-index: 40 !important;
        transform: translateY(1px);
    }
    .st-key-folder_tabs_rail button[data-testid="stBaseButton-primary"] p,
    .st-key-folder_tabs_rail button[kind="primary"] p {
        font-weight: 800 !important;
        color: var(--text-color) !important;
    }
    /* Ensure per-tab active accent color mirrors its paper index stripe */
    .st-key-ftab_signal button[data-testid="stBaseButton-primary"],
    .st-key-ftab_signal button[kind="primary"] {
        border-top-color: #3b82f6 !important;
        border-left-color: #3b82f6 !important;
        border-right-color: #3b82f6 !important;
    }
    .st-key-ftab_detail button[data-testid="stBaseButton-primary"],
    .st-key-ftab_detail button[kind="primary"] {
        border-top-color: #10b981 !important;
        border-left-color: #10b981 !important;
        border-right-color: #10b981 !important;
    }
    .st-key-ftab_compare button[data-testid="stBaseButton-primary"],
    .st-key-ftab_compare button[kind="primary"] {
        border-top-color: #8b5cf6 !important;
        border-left-color: #8b5cf6 !important;
        border-right-color: #8b5cf6 !important;
    }

    @media (max-width: 1320px) {
        .masthead-title {
            font-size: 1.56rem !important;
        }
        .st-key-folder_tabs_rail {
            gap: 5px !important;
        }
        .st-key-folder_tabs_rail button[data-testid="stBaseButton-secondary"],
        .st-key-folder_tabs_rail button[kind="secondary"] {
            padding: 8px 10px 7px 10px !important;
            font-size: 0.82rem !important;
        }
        .st-key-folder_tabs_rail button[data-testid="stBaseButton-primary"],
        .st-key-folder_tabs_rail button[kind="primary"] {
            padding: 10px 12px 12px 12px !important;
            font-size: 0.82rem !important;
        }
    }

    @media (max-width: 820px) {
        .masthead-title {
            font-size: 1.56rem !important;
        }
        .st-key-masthead_shell {
            border-bottom: none !important;
        }
        .st-key-folder_tabs_rail {
            justify-content: flex-start !important;
            flex-wrap: wrap !important;
            margin-bottom: 4px !important;
            gap: 6px !important;
        }
        .st-key-folder_tabs_rail button {
            border-radius: 10px !important;
            border-bottom: 2px solid rgba(100, 116, 139, 0.42) !important;
            min-height: 40px !important;
            padding: 7px 13px !important;
        }
        .st-key-folder_tabs_rail button[data-testid="stBaseButton-primary"],
        .st-key-folder_tabs_rail button[kind="primary"] {
            border-bottom: 2.5px solid #2563eb !important;
            min-height: 40px !important;
        }
    }

    /* Top Header Meta (legacy fallback) */
    .app-meta-line {
        font-size: 0.82rem;
        color: var(--text-color);
        opacity: 0.78;
        margin-top: 2px;
    }

    /* Theme-Adaptive Top Strategy Wide Banner */
    .action-banner {
        border-radius: 14px;
        padding: 15px 19px;
        margin: 8px 0 10px 0;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: var(--secondary-background-color);
        color: var(--text-color);
        overflow: visible !important;
    }
    .banner-red { background: rgba(239, 68, 68, 0.11); border-color: rgba(239, 68, 68, 0.42); border-left: 5px solid #ef4444; }
    .banner-purple { background: rgba(139, 92, 246, 0.12); border-color: rgba(139, 92, 246, 0.42); border-left: 5px solid #8b5cf6; }
    .banner-blue { background: rgba(59, 130, 246, 0.11); border-color: rgba(59, 130, 246, 0.42); border-left: 5px solid #3b82f6; }
    .banner-orange { background: rgba(249, 115, 22, 0.12); border-color: rgba(249, 115, 22, 0.42); border-left: 5px solid #f97316; }
    .banner-yellow { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.44); border-left: 5px solid #f59e0b; }
    .banner-green { background: rgba(16, 185, 129, 0.11); border-color: rgba(16, 185, 129, 0.40); border-left: 5px solid #10b981; }
    .banner-title {
        font-size: 1.08rem;
        font-weight: 800;
        color: var(--text-color);
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    .banner-budget {
        font-size: 0.90rem;
        font-weight: 800;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.16);
        padding: 5px 12px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.34);
    }
    .banner-guide {
        font-size: 0.89rem;
        color: var(--text-color);
        opacity: 0.93;
        margin-top: 7px;
        font-weight: 500;
        line-height: 1.48;
    }

    /* Compact 1-Line Macro & Timing Mini Traffic-Light Strip */
    .signal-strip {
        position: relative;
        z-index: 50;
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin: 0 0 10px 0;
        overflow: visible !important;
    }
    .strip-chip {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 4px 8px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--text-color);
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        white-space: nowrap;
        transition: border-color 0.12s ease;
    }
    .strip-chip:hover {
        border-color: rgba(148, 163, 184, 0.70);
    }
    .strip-chip-green { background: rgba(16, 185, 129, 0.11); border-color: rgba(16, 185, 129, 0.36); }
    .strip-chip-yellow { background: rgba(245, 158, 11, 0.13); border-color: rgba(245, 158, 11, 0.42); }
    .strip-chip-red { background: rgba(239, 68, 68, 0.13); border-color: rgba(239, 68, 68, 0.42); }
    .strip-chip-blue { background: rgba(59, 130, 246, 0.13); border-color: rgba(59, 130, 246, 0.42); }
    .strip-chip-orange { background: rgba(249, 115, 22, 0.13); border-color: rgba(249, 115, 22, 0.44); }
    .strip-chip-redblue { background: linear-gradient(135deg, rgba(239, 68, 68, 0.13), rgba(59, 130, 246, 0.13)); border-color: rgba(139, 92, 246, 0.44); }
    .strip-name { opacity: 0.88; }
    .strip-val { font-weight: 800; }

    /* Bento Summary Grid (5-Stage Distribution Tiles + Market Mini Panel) */
    .bento-tiles {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(84px, 1fr));
        gap: 8px;
        overflow: visible !important;
    }
    .bento-tile {
        border-radius: 12px;
        padding: 12px 10px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.08);
        color: var(--text-color);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 112px;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
        transition: transform 0.12s ease, border-color 0.12s ease;
    }
    .bento-tile:hover { transform: translateY(-2px); }
    .bento-green { background: rgba(16, 185, 129, 0.13); border-color: rgba(16, 185, 129, 0.42); }
    .bento-mint { background: rgba(14, 165, 233, 0.12); border-color: rgba(14, 165, 233, 0.40); }
    .bento-gray { background: rgba(148, 163, 184, 0.11); border-color: rgba(148, 163, 184, 0.34); }
    .bento-amber { background: rgba(245, 158, 11, 0.13); border-color: rgba(245, 158, 11, 0.44); }
    .bento-coral { background: rgba(244, 63, 94, 0.13); border-color: rgba(244, 63, 94, 0.42); }
    .bento-top {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.78;
        line-height: 1.3;
        word-break: keep-all;
        overflow-wrap: break-word;
    }
    .bento-name {
        font-size: 0.85rem;
        font-weight: 800;
        color: var(--text-color);
        margin: 6px 0;
        line-height: 1.28;
        word-break: keep-all;
        overflow-wrap: break-word;
    }
    .bento-count {
        font-size: 1.15rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.2;
    }
    .bento-unit {
        font-size: 0.76rem;
        font-weight: 600;
        opacity: 0.78;
        margin-left: 2px;
    }
    .m-kv-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        padding: 6px 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.24);
        font-size: 0.83rem;
        color: var(--text-color);
    }
    .m-kv-row:last-child { border-bottom: none; padding-bottom: 0; }
    .m-kv-label {
        opacity: 0.82;
        font-weight: 600;
        word-break: keep-all;
        min-width: 0;
    }
    .m-kv-val {
        font-weight: 800;
        white-space: nowrap;
        flex-shrink: 0;
        text-align: right;
    }

    /* Theme-Adaptive Macro & Timing Detail Cards */
    .macro-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
        min-height: 132px;
        color: var(--text-color);
        overflow: visible !important;
    }
    .macro-card-red { border-left: 4px solid #ef4444; background: rgba(239, 68, 68, 0.10); border-color: rgba(239, 68, 68, 0.34); }
    .macro-card-yellow { border-left: 4px solid #f59e0b; background: rgba(245, 158, 11, 0.10); border-color: rgba(245, 158, 11, 0.36); }
    .macro-card-green { border-left: 4px solid #10b981; background: rgba(16, 185, 129, 0.09); border-color: rgba(16, 185, 129, 0.32); }
    .macro-card-blue { border-left: 4px solid #3b82f6; background: rgba(59, 130, 246, 0.10); border-color: rgba(59, 130, 246, 0.34); }
    .macro-card-orange { border-left: 4px solid #f97316; background: rgba(249, 115, 22, 0.10); border-color: rgba(249, 115, 22, 0.36); }
    .macro-card-redblue { border-left: 4px solid #ef4444; border-right: 4px solid #3b82f6; background: linear-gradient(135deg, rgba(239, 68, 68, 0.10) 0%, rgba(59, 130, 246, 0.10) 100%); border-color: rgba(139, 92, 246, 0.38); }
    .macro-title {
        font-size: 0.86rem;
        font-weight: 750;
        color: var(--text-color);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    .freq-tag {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 700;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.24);
        border-radius: 5px;
        padding: 1px 6px;
        margin-right: 5px;
    }
    .bottom-pill {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--text-color);
        background: rgba(59, 130, 246, 0.18);
        border: 1px solid rgba(59, 130, 246, 0.45);
        border-radius: 999px;
        padding: 1px 7px;
        margin-left: 4px;
    }
    .lock-pill {
        display: inline-block;
        font-size: 0.77rem;
        font-weight: 700;
        color: var(--text-color);
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.42);
        border-radius: 7px;
        padding: 3px 8px;
        margin-top: 6px;
    }
    .macro-val {
        font-size: 1.24rem;
        font-weight: 800;
        color: var(--text-color);
        margin: 6px 0 3px 0;
    }
    .macro-sub {
        font-size: 0.80rem;
        color: var(--text-color);
        opacity: 0.90;
        line-height: 1.42;
    }
    .macro-sub-muted {
        font-size: 0.76rem;
        color: var(--text-color);
        opacity: 0.76;
        line-height: 1.40;
    }

    /* Badges & Chips */
    .chip-warn {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 650;
        margin: 3px 5px 0 0;
        background: rgba(244, 63, 94, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(244, 63, 94, 0.40);
    }
    .chip-btm {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 650;
        margin: 3px 5px 0 0;
        background: rgba(59, 130, 246, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(59, 130, 246, 0.40);
    }
    .chip-tag {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin: 3px 5px 0 0;
        background: rgba(148, 163, 184, 0.18);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.36);
    }
    .scale-pill {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 7px;
        font-size: 0.77rem;
        font-weight: 700;
        background: rgba(59, 130, 246, 0.15);
        color: var(--text-color);
        border: 1px solid rgba(59, 130, 246, 0.38);
        margin-top: 6px;
    }

    /* Theme-Adaptive Stock Pick Cards & Unified Container Cards */
    .pick-card,
    [class*="st-key-pcard_"] {
        box-sizing: border-box;
        overflow: visible !important;
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 14px;
        padding: 15px 17px;
        margin-bottom: 12px;
        background: var(--secondary-background-color);
        color: var(--text-color);
    }
    .pick-card-buy,
    [class*="st-key-pcard_buy_"] {
        border-top: 4px solid #10b981 !important;
        background: rgba(16, 185, 129, 0.06) !important;
    }
    .pick-card-watch,
    [class*="st-key-pcard_watch_"] {
        border-top: 4px solid #3b82f6 !important;
        background: rgba(59, 130, 246, 0.06) !important;
    }
    [class*="st-key-pcard_fav_"] {
        border-top: 4px solid #f59e0b !important;
        background: rgba(245, 158, 11, 0.055) !important;
    }
    .pick-card-custom,
    [class*="st-key-pcard_custom_"] {
        border-top: 4px solid #8b5cf6 !important;
        background: rgba(139, 92, 246, 0.06) !important;
    }
    [class*="st-key-det_summary_card_"] {
        box-sizing: border-box;
        overflow: visible !important;
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 14px;
        padding: 16px 18px;
        background: var(--secondary-background-color);
        color: var(--text-color);
        height: 100%;
    }

    /* Watchlist Star Toggle Buttons (★ Gold Registered vs ☆ Subtle Unregistered, Light & Dark Safe) */
    [class*="st-key-wlstar_on_"] button,
    [class*="st-key-wlstar_off_"] button {
        min-height: 30px !important;
        height: 30px !important;
        padding: 2px 10px !important;
        border-radius: 999px !important;
        font-size: 0.78rem !important;
        line-height: 1.1 !important;
        white-space: nowrap !important;
        transition: all 0.14s ease !important;
    }
    [class*="st-key-wlstar_on_"] button p,
    [class*="st-key-wlstar_off_"] button p {
        font-size: 0.78rem !important;
        margin: 0 !important;
    }
    [class*="st-key-wlstar_on_"] button {
        background: rgba(245, 158, 11, 0.18) !important;
        border: 1.5px solid #F59E0B !important;
        color: #F59E0B !important;
        font-weight: 800 !important;
        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.16) !important;
    }
    [class*="st-key-wlstar_on_"] button p {
        color: #F59E0B !important;
        font-weight: 800 !important;
    }
    [class*="st-key-wlstar_on_"] button:hover {
        background: rgba(245, 158, 11, 0.28) !important;
        border-color: #d97706 !important;
    }
    [class*="st-key-wlstar_off_"] button {
        background: rgba(148, 163, 184, 0.10) !important;
        border: 1px solid rgba(148, 163, 184, 0.44) !important;
        color: var(--text-color) !important;
        font-weight: 650 !important;
    }
    [class*="st-key-wlstar_off_"] button p {
        color: var(--text-color) !important;
        opacity: 0.88;
    }
    [class*="st-key-wlstar_off_"] button:hover {
        border-color: #F59E0B !important;
        background: rgba(245, 158, 11, 0.12) !important;
        color: #F59E0B !important;
    }

    /* Bento Mini Watchlist Jump Chips */
    [class*="st-key-bento_wl_strip"] button {
        min-height: 27px !important;
        height: 27px !important;
        padding: 1px 9px !important;
        border-radius: 999px !important;
        font-size: 0.74rem !important;
        font-weight: 750 !important;
        background: rgba(245, 158, 11, 0.13) !important;
        border: 1px solid rgba(245, 158, 11, 0.48) !important;
        color: var(--text-color) !important;
    }
    [class*="st-key-bento_wl_strip"] button p {
        font-size: 0.74rem !important;
        font-weight: 750 !important;
    }
    [class*="st-key-bento_wl_strip"] button:hover {
        background: rgba(245, 158, 11, 0.24) !important;
        border-color: #F59E0B !important;
    }

    /* 5-Stage Verdict Mini Pill inside Cards */
    .stage5-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 750;
        margin-left: 6px;
        vertical-align: middle;
        border: 1px solid rgba(148, 163, 184, 0.34);
        background: rgba(148, 163, 184, 0.14);
        color: var(--text-color);
    }
    .stage5-green { background: rgba(16, 185, 129, 0.16); border-color: rgba(16, 185, 129, 0.44); }
    .stage5-blue { background: rgba(59, 130, 246, 0.15); border-color: rgba(59, 130, 246, 0.42); }
    .stage5-gray { background: rgba(148, 163, 184, 0.14); border-color: rgba(148, 163, 184, 0.34); }
    .stage5-amber { background: rgba(245, 158, 11, 0.17); border-color: rgba(245, 158, 11, 0.46); }
    .stage5-red { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.46); }
    .weight-adj-pill {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 750;
        color: var(--text-color);
        background: rgba(139, 92, 246, 0.16);
        border: 1px solid rgba(139, 92, 246, 0.46);
        white-space: nowrap;
    }

    .wl-sync-caption {
        text-align: right;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.76;
        margin: 4px 2px 6px 0;
    }

    /* View 1: Market Environment Zone (Tier 1-2) & STEP 03 Transition Boundary */
    .st-key-market_env_zone {
        box-sizing: border-box;
        overflow: visible !important;
        background: rgba(148, 163, 184, 0.055);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 16px;
        padding: 13px 16px 12px 16px;
        margin-bottom: 6px;
    }
    .env-zone-eyebrow {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: var(--text-color);
        opacity: 0.82;
        margin-bottom: 8px;
    }
    .step3-zone-divider {
        margin: 26px 0 14px 0;
        padding-top: 20px;
        border-top: 1.5px solid rgba(148, 163, 184, 0.26);
    }
    .step3-hero-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        border-left: 5px solid #2563eb;
        border-top: 1px solid rgba(148, 163, 184, 0.24);
        border-right: 1px solid rgba(148, 163, 184, 0.24);
        border-bottom: 1px solid rgba(148, 163, 184, 0.24);
        background: linear-gradient(90deg, rgba(37, 99, 235, 0.11) 0%, rgba(148, 163, 184, 0.04) 100%);
        border-radius: 13px;
        padding: 13px 18px;
        margin-bottom: 10px;
        color: var(--text-color);
    }
    .step3-eyebrow {
        font-family: "Plus Jakarta Sans", "Pretendard Variable", sans-serif;
        font-size: 0.73rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: #3b82f6;
        line-height: 1.2;
    }
    .step3-main-title {
        font-size: 1.22rem;
        font-weight: 850;
        color: var(--text-color);
        letter-spacing: -0.02em;
        margin-top: 2px;
        line-height: 1.25;
    }
    .step3-budget-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 750;
        color: var(--text-color);
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.38);
        font-variant-numeric: tabular-nums;
    }
    .step3-wl-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        padding: 7px 12px;
        margin: 0 0 12px 0;
        border-radius: 11px;
        background: rgba(245, 158, 11, 0.07);
        border: 1px solid rgba(245, 158, 11, 0.28);
        font-size: 0.78rem;
        font-weight: 750;
        color: var(--text-color);
    }

    /* View 2: Detail Control Header Card & Bottom Standalone Gemini AI Card */
    .st-key-detail_top_ctrl_card {
        box-sizing: border-box;
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .st-key-detail_top_ctrl_card button {
        white-space: nowrap !important;
        font-size: 0.85rem !important;
        padding-left: 10px !important;
        padding-right: 10px !important;
    }
    .sb-row:hover,
    .sb-row:focus-within,
    .bd-row:hover,
    .bd-row:focus-within,
    .snap-tile:hover,
    .snap-tile:focus-within,
    .mq-tile:hover,
    .mq-tile:focus-within,
    .rev-kpi-tile:hover,
    .rev-kpi-tile:focus-within,
    .strip-chip:hover {
        position: relative;
        z-index: 200 !important;
    }
    [class*="st-key-standalone_ai_card_"] {
        box-sizing: border-box;
        margin-top: 18px;
        background: var(--secondary-background-color);
        border: 1px solid rgba(59, 130, 246, 0.32);
        border-top: 4px solid #2563eb;
        border-radius: 15px;
        padding: 18px 20px;
        color: var(--text-color);
    }
    .ai-sec-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 8px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    }
    .ai-sec-title {
        font-size: 1.08rem;
        font-weight: 850;
        color: var(--text-color);
        letter-spacing: -0.015em;
    }
    .ai-model-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 750;
        color: var(--text-color);
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.36);
    }
    .ud-sub-head {
        font-size: 0.83rem;
        font-weight: 800;
        color: var(--text-color);
        margin: 12px 0 6px 0;
    }
    .news-card-item {
        padding: 9px 12px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.20);
        background: rgba(148, 163, 184, 0.055);
        margin-bottom: 7px;
        color: var(--text-color);
    }
    .news-card-meta {
        font-size: 0.76rem;
        color: var(--text-color);
        opacity: 0.76;
        margin-top: 3px;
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
    .pick-ticker {
        font-size: 1.22rem;
        font-weight: 800;
        color: var(--text-color);
    }
    .pick-company {
        font-size: 0.91rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.85;
        margin-left: 6px;
    }
    .pick-meta {
        font-size: 0.80rem;
        color: var(--text-color);
        opacity: 0.80;
        margin-top: 3px;
    }
    .pick-score {
        font-size: 1.26rem;
        font-weight: 800;
        color: #3b82f6;
    }
    .pick-score-sub {
        font-size: 0.77rem;
        color: var(--text-color);
        opacity: 0.80;
        font-weight: 600;
    }
    .pick-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 8px;
        margin-top: 11px;
        font-size: 0.85rem;
        color: var(--text-color);
        line-height: 1.45;
    }
    .target-box {
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 10px;
        padding: 9px 12px;
        margin: 10px 0 2px 0;
        font-size: 0.84rem;
        color: var(--text-color);
        line-height: 1.45;
    }

    /* Deep-Dive Chart Guide Box */
    .chart-guide-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-left: 4px solid #3b82f6;
        border-radius: 14px;
        padding: 13px 16px;
        margin: 4px 0 12px 0;
        font-size: 0.85rem;
        line-height: 1.55;
        color: var(--text-color);
        overflow: visible !important;
    }
    .chart-guide-status {
        margin-top: 7px;
        padding-top: 7px;
        border-top: 1px dashed rgba(148, 163, 184, 0.36);
        font-size: 0.84rem;
        color: var(--text-color);
    }

    /* Scoreboard Column Legend Cards (Light & Dark Adaptive) */
    .legend-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 14px;
        padding: 15px 17px;
        margin-bottom: 12px;
        color: var(--text-color);
    }
    .legend-cat {
        font-size: 0.93rem;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 8px;
        padding-bottom: 5px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.26);
    }
    .legend-item {
        font-size: 0.82rem;
        line-height: 1.52;
        color: var(--text-color);
        margin-bottom: 4px;
    }
    .legend-col {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 5px;
        background: rgba(148, 163, 184, 0.22);
        color: var(--text-color);
        margin-right: 6px;
    }

    /* Tab 3 Compact Short-Term Timing Summary Box (Light & Dark Adaptive) */
    .st-timing-wrap {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 14px;
        padding: 16px 18px;
        margin: 12px 0 8px 0;
        color: var(--text-color);
        overflow: visible !important;
    }
    .st-timing-head {
        font-size: 0.94rem;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 9px;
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
        border-radius: 10px;
        padding: 10px 13px;
        border: 1px solid rgba(148, 163, 184, 0.30);
        color: var(--text-color);
        font-size: 0.86rem;
        line-height: 1.45;
    }
    .st-bar-blocked { background: rgba(239, 68, 68, 0.13); border-left: 5px solid #ef4444; border-color: rgba(239, 68, 68, 0.40); }
    .st-bar-orange { background: rgba(249, 115, 22, 0.13); border-left: 5px solid #f97316; border-color: rgba(249, 115, 22, 0.40); }
    .st-bar-red { background: rgba(244, 63, 94, 0.13); border-left: 5px solid #f43f5e; border-color: rgba(244, 63, 94, 0.40); }
    .st-bar-green { background: rgba(16, 185, 129, 0.13); border-left: 5px solid #10b981; border-color: rgba(16, 185, 129, 0.40); }
    .st-bar-yellow { background: rgba(245, 158, 11, 0.13); border-left: 5px solid #f59e0b; border-color: rgba(245, 158, 11, 0.42); }
    .st-bar-neutral { background: rgba(148, 163, 184, 0.12); border-left: 5px solid #64748b; border-color: rgba(148, 163, 184, 0.34); }
    .st-verdict-badge {
        font-weight: 800;
        font-size: 0.90rem;
        color: var(--text-color);
        margin-right: 6px;
    }
    .st-dday-warn {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        background: rgba(245, 158, 11, 0.18);
        color: var(--text-color);
        border: 1px solid rgba(245, 158, 11, 0.50);
    }
    .st-dday-info {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        background: rgba(148, 163, 184, 0.18);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.36);
    }
    .st-mini-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 9px;
        margin-top: 10px;
        overflow: visible !important;
    }
    .st-mini-cell {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 10px;
        padding: 10px 12px;
        color: var(--text-color);
        overflow: visible !important;
    }
    .st-mini-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.85;
        margin-bottom: 3px;
    }
    .st-mini-val {
        font-size: 0.96rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.35;
    }
    .st-mini-sub {
        font-size: 0.77rem;
        color: var(--text-color);
        opacity: 0.80;
        margin-top: 2px;
        line-height: 1.35;
    }

    /* Step B: Stock Detail View (01 -> 02 -> 03 -> 05) Fintech Components */
    .sec-anchor {
        display: block;
        position: relative;
        top: -12px;
        scroll-margin-top: 76px;
        visibility: hidden;
        height: 0;
    }
    .sec-jump-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin: 2px 0 12px 0;
    }
    .sec-jump-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        text-decoration: none !important;
        color: var(--text-color) !important;
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.30);
        transition: border-color 0.12s ease, background 0.12s ease;
    }
    .sec-jump-pill:hover {
        border-color: rgba(59, 130, 246, 0.65);
        background: rgba(59, 130, 246, 0.12);
    }
    .sec-jump-num {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.71rem;
        font-weight: 800;
        opacity: 0.75;
    }
    .step-sec-head {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin: 18px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.24);
    }
    .step-sec-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 1.06rem;
        font-weight: 800;
        color: var(--text-color);
        letter-spacing: -0.015em;
    }
    .step-num-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 28px;
        height: 22px;
        padding: 0 7px;
        border-radius: 7px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.74rem;
        font-weight: 800;
        color: var(--text-color);
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(59, 130, 246, 0.36);
    }
    .det-head-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 12px;
    }
    .det-ticker {
        font-size: 1.48rem;
        font-weight: 850;
        line-height: 1.15;
        color: var(--text-color);
        letter-spacing: -0.025em;
    }
    .det-company {
        font-size: 0.87rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.82;
        margin-top: 2px;
    }
    .det-meta-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        margin-top: 6px;
    }
    .det-tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.15);
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .det-score-big {
        font-size: 1.56rem;
        font-weight: 850;
        color: var(--text-color);
        line-height: 1.1;
        text-align: right;
    }
    .det-score-sub {
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.78;
        text-align: right;
        margin-top: 3px;
    }
    .snap-grid-4 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin: 10px 0 12px 0;
        overflow: visible !important;
    }
    .snap-tile {
        display: block;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 9px 11px;
        color: var(--text-color);
        overflow: visible !important;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
    }
    .snap-lbl {
        display: block;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.76;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .snap-val {
        display: block;
        font-size: 1.04rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.25;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .snap-sub {
        display: block;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.86;
        margin-top: 3px;
        line-height: 1.3;
        word-break: keep-all;
    }
    .txt-pos { color: #10b981 !important; opacity: 1 !important; }
    .txt-neg { color: #f43f5e !important; opacity: 1 !important; }
    .txt-warn { color: #f59e0b !important; opacity: 1 !important; }

    /* 5-Stage Horizontal Position Gauge */
    .pos-gauge-wrap {
        margin: 10px 0 11px 0;
        overflow: visible !important;
    }
    .pos-gauge-lbl {
        font-size: 0.73rem;
        font-weight: 700;
        opacity: 0.76;
        margin-bottom: 5px;
    }
    .pos-gauge-bar {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 4px;
        overflow: visible !important;
    }
    .pg-seg {
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        border-radius: 8px;
        padding: 7px 3px;
        font-size: 0.69rem;
        font-weight: 700;
        line-height: 1.22;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.22);
        opacity: 0.58;
        width: 100%;
        min-width: 0;
        min-height: 40px;
        box-sizing: border-box;
        word-break: keep-all;
    }
    .pg-seg.pg-active {
        opacity: 1;
        font-weight: 850;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.16);
    }
    .pg-seg-red.pg-active { background: rgba(244, 63, 94, 0.22); border-color: #f43f5e; border-width: 1.5px; }
    .pg-seg-orange.pg-active { background: rgba(245, 158, 11, 0.24); border-color: #f59e0b; border-width: 1.5px; }
    .pg-seg-gray.pg-active { background: rgba(100, 116, 139, 0.24); border-color: #94a3b8; border-width: 1.5px; }
    .pg-seg-blue.pg-active { background: rgba(59, 130, 246, 0.22); border-color: #3b82f6; border-width: 1.5px; }
    .pg-seg-green.pg-active { background: rgba(16, 185, 129, 0.24); border-color: #10b981; border-width: 1.5px; }

    /* 0-Second Rule-Based Auto Commentary Box */
    .auto-comm-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.26);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        padding: 10px 13px;
        font-size: 0.83rem;
        line-height: 1.52;
        color: var(--text-color);
    }
    .auto-comm-box.comm-warn {
        background: rgba(244, 63, 94, 0.09);
        border-color: rgba(244, 63, 94, 0.30);
        border-left-color: #f43f5e;
    }
    .auto-comm-tag {
        font-size: 0.72rem;
        font-weight: 800;
        opacity: 0.82;
        margin-bottom: 3px;
    }

    /* Right Panel: Why This Score (3 Cat Bars + 9-Item Breakdown List) */
    .cat-bar-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 6px;
        margin-bottom: 11px;
    }
    .cat-bar-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 10px;
        padding: 7px 8px;
        min-width: 0;
        box-sizing: border-box;
    }
    .cat-bar-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: baseline;
        gap: 2px;
        font-size: 0.70rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 4px;
        word-break: keep-all;
    }
    .bd-track {
        display: block;
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.22);
        overflow: hidden;
    }
    .bd-fill {
        display: block;
        height: 100%;
        border-radius: 999px;
    }
    .bd-fill-q { background: #10b981; }
    .bd-fill-v { background: #3b82f6; }
    .bd-fill-t { background: #8b5cf6; }
    .bd-fill-low { background: #f43f5e; }
    .bd-fill-mid { background: #f59e0b; }
    .bd-fill-hi { background: #10b981; }

    .bd-list {
        display: flex;
        flex-direction: column;
        gap: 5px;
        overflow: visible !important;
    }
    .bd-row {
        display: grid;
        grid-template-columns: minmax(0, 1.10fr) minmax(0, 1.20fr) 74px;
        align-items: center;
        gap: 6px;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
        padding: 6px 9px;
        border-radius: 9px;
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 0.76rem;
        color: var(--text-color);
        transition: border-color 0.12s ease, background 0.12s ease;
    }
    .bd-row:hover {
        border-color: rgba(148, 163, 184, 0.50);
        background: rgba(148, 163, 184, 0.12);
    }
    .bd-name {
        display: block;
        font-weight: 700;
        color: var(--text-color);
        min-width: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .bd-raw {
        display: block;
        font-size: 0.70rem;
        color: var(--text-color);
        opacity: 0.78;
        min-width: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .bd-pts-wrap {
        display: flex;
        flex-direction: column;
        gap: 3px;
        align-items: flex-end;
        width: 74px;
        min-width: 74px;
        box-sizing: border-box;
    }
    .bd-pts-txt {
        display: block;
        font-size: 0.71rem;
        font-weight: 800;
        color: var(--text-color);
        white-space: nowrap;
    }

    /* Section 02: Valuation & Quality Metric Cards */
    .val-hero {
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 11px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.09);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
    }
    .val-hero-good { background: rgba(16, 185, 129, 0.11); border-color: rgba(16, 185, 129, 0.38); }
    .val-hero-bad { background: rgba(244, 63, 94, 0.10); border-color: rgba(244, 63, 94, 0.36); }
    .val-hero-pair {
        font-size: 1.24rem;
        font-weight: 850;
        color: var(--text-color);
        line-height: 1.2;
    }
    .val-hero-lbl {
        font-size: 0.73rem;
        font-weight: 700;
        opacity: 0.78;
        margin-bottom: 2px;
    }
    .val-hero-badge {
        padding: 5px 11px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 800;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.16);
        border: 1px solid rgba(148, 163, 184, 0.34);
    }
    .mq-grid-4 {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
        gap: 8px;
        overflow: visible !important;
    }
    .mq-grid-3 {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
        gap: 8px;
        overflow: visible !important;
    }
    .mq-tile {
        display: block;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
        border-radius: 10px;
        padding: 9px 10px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.07);
        color: var(--text-color);
        overflow: visible !important;
    }
    .mq-tile-good { background: rgba(16, 185, 129, 0.11); border-color: rgba(16, 185, 129, 0.34); }
    .mq-tile-warn { background: rgba(245, 158, 11, 0.11); border-color: rgba(245, 158, 11, 0.34); }
    .mq-tile-bad { background: rgba(244, 63, 94, 0.11); border-color: rgba(244, 63, 94, 0.34); }
    .mq-lbl {
        display: block;
        font-size: 0.71rem;
        font-weight: 700;
        opacity: 0.78;
        margin-bottom: 4px;
        line-height: 1.25;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .mq-val {
        display: block;
        font-size: 0.99rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.25;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .mq-sub-lbl {
        font-size: 0.74rem;
        font-weight: 700;
        opacity: 0.78;
        margin: 10px 0 6px 0;
    }

    /* Section 05: Consensus Target Table */
    .uv-card-clip {
        overflow: hidden !important;
        min-width: 0;
    }
    .cons-table-wrap {
        width: 100%;
        max-width: 100%;
        overflow-x: auto;
        box-sizing: border-box;
        margin-top: 6px;
    }
    .cons-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.74rem;
        color: var(--text-color);
    }
    .cons-table th,
    .cons-table td {
        padding: 6px 4px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
        text-align: right;
        white-space: nowrap;
    }
    .cons-table th:first-child,
    .cons-table td:first-child {
        text-align: left;
        font-weight: 800;
    }
    .cons-table th {
        font-size: 0.71rem;
        font-weight: 700;
        opacity: 0.80;
        background: rgba(148, 163, 184, 0.08);
    }
    .cons-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin-bottom: 8px;
    }
    .cons-pill {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 700;
        color: var(--text-color);
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .cons-pill-cap {
        background: rgba(245, 158, 11, 0.16);
        border-color: rgba(245, 158, 11, 0.44);
    }
    .cons-footnote {
        font-size: 0.74rem;
        color: var(--text-color);
        opacity: 0.74;
        margin-top: 8px;
        line-height: 1.45;
    }
    .cons-bridge-box {
        margin-top: 8px;
        padding: 8px 11px;
        border-radius: 9px;
        font-size: 0.77rem;
        font-weight: 600;
        line-height: 1.45;
        color: var(--text-color);
        background: rgba(245, 158, 11, 0.11);
        border: 1px solid rgba(245, 158, 11, 0.34);
        border-left: 3.5px solid #f59e0b;
        word-break: keep-all;
    }
    .cons-caution-box {
        margin-top: 8px;
        padding: 8px 11px;
        border-radius: 9px;
        font-size: 0.77rem;
        font-weight: 650;
        line-height: 1.45;
        color: var(--text-color);
        background: rgba(244, 63, 94, 0.10);
        border: 1px solid rgba(244, 63, 94, 0.34);
        border-left: 3.5px solid #f43f5e;
        word-break: keep-all;
    }
    .cons-neutral-box {
        margin-top: 8px;
        padding: 8px 11px;
        border-radius: 9px;
        font-size: 0.77rem;
        font-weight: 600;
        line-height: 1.45;
        color: var(--text-color);
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-left: 3.5px solid #3b82f6;
        word-break: keep-all;
    }

    /* Section 05B: Price vs Forward Estimate Revision Divergence Card */
    .rev-verdict-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 10px 13px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #64748b;
        background: rgba(148, 163, 184, 0.09);
        color: var(--text-color);
        margin: 6px 0 10px 0;
        overflow: visible !important;
    }
    .rev-tone-red { background: rgba(244, 63, 94, 0.10); border-color: rgba(244, 63, 94, 0.34); border-left-color: #f43f5e; }
    .rev-tone-green { background: rgba(16, 185, 129, 0.11); border-color: rgba(16, 185, 129, 0.36); border-left-color: #10b981; }
    .rev-tone-orange { background: rgba(245, 158, 11, 0.11); border-color: rgba(245, 158, 11, 0.36); border-left-color: #f59e0b; }
    .rev-tone-blue { background: rgba(59, 130, 246, 0.11); border-color: rgba(59, 130, 246, 0.36); border-left-color: #3b82f6; }
    .rev-tone-yellow { background: rgba(234, 179, 8, 0.11); border-color: rgba(234, 179, 8, 0.36); border-left-color: #eab308; }
    .rev-tone-neutral { background: rgba(148, 163, 184, 0.09); border-color: rgba(148, 163, 184, 0.28); border-left-color: #64748b; }

    .rev-verdict-title {
        font-size: 0.90rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.35;
        word-break: keep-all;
    }
    .rev-lag-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 750;
        color: var(--text-color);
        background: rgba(245, 158, 11, 0.18);
        border: 1px solid rgba(245, 158, 11, 0.45);
        font-variant-numeric: tabular-nums;
    }
    .rev-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px;
        margin: 8px 0 10px 0;
        overflow: visible !important;
    }
    .rev-kpi-tile {
        display: block;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
        padding: 9px 11px;
        border-radius: 10px;
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: var(--text-color);
        overflow: visible !important;
    }
    .rev-kpi-lbl {
        display: block;
        font-size: 0.73rem;
        font-weight: 700;
        color: var(--text-color);
        opacity: 0.80;
        margin-bottom: 3px;
        word-break: keep-all;
    }
    .rev-kpi-val {
        display: block;
        font-size: 1.02rem;
        font-weight: 850;
        color: var(--text-color);
        line-height: 1.3;
        font-variant-numeric: tabular-nums;
    }
    .rev-kpi-sub {
        display: block;
        font-size: 0.73rem;
        font-weight: 650;
        color: var(--text-color);
        opacity: 0.80;
        margin-top: 3px;
        line-height: 1.3;
        font-variant-numeric: tabular-nums;
        word-break: keep-all;
    }

    @media (max-width: 980px) {
        .bento-tiles {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .snap-grid-4,
        .mq-grid-4,
        .rev-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .mq-grid-3,
        .cat-bar-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .pos-gauge-bar {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 0.75rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        .masthead-title,
        .masthead-eyebrow {
            white-space: normal !important;
        }
        .sec-jump-bar {
            gap: 5px;
        }
        .sec-jump-pill {
            font-size: 0.72rem;
            padding: 3px 9px;
        }
        .snap-grid-4,
        .mq-grid-4,
        .mq-grid-3,
        .rev-kpi-grid,
        .cat-bar-grid,
        .pos-gauge-bar {
            grid-template-columns: 1fr;
        }
        .bd-row {
            grid-template-columns: minmax(0, 1fr) 68px;
        }
        .bd-raw {
            display: none;
        }
        .fin-ctrl-bar [data-testid="stButtonGroup"] {
            justify-content: flex-start !important;
            flex-wrap: wrap !important;
        }
    }

    /* Clean Browser PDF / Print Compatibility */
    @media print {
        [data-testid="stSidebar"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        .sec-jump-bar,
        button {
            display: none !important;
        }
        .block-container {
            max-width: 100% !important;
            padding: 0.3cm !important;
        }
        [data-testid="stExpander"] details[open],
        [data-testid="stExpander"] details[open] [data-testid="stExpanderDetails"] {
            overflow: visible !important;
            height: auto !important;
        }
        [data-testid="stExpander"] details:not([open]) [data-testid="stExpanderDetails"] {
            display: none !important;
        }
        .uv-card,
        .action-banner,
        .st-timing-wrap,
        .rev-verdict-bar,
        .chart-guide-box {
            break-inside: avoid !important;
            page-break-inside: avoid !important;
            border: 1px solid #cbd5e1 !important;
            -webkit-print-color-adjust: exact !important;
            print-color-adjust: exact !important;
        }
        .uv-tooltip {
            display: none !important;
        }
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
    schema_ver: str = "step_c_v1",
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Load universe snapshots, 5Y technicals, and 5Y quarterly fundamentals (backed by SQLite TTL cache)."""
    _ = schema_ver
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


def _fmt_max_pts(val: Any, default: float) -> str:
    try:
        v = float(val) if (val is not None and not pd.isna(val)) else float(default)
    except (TypeError, ValueError):
        v = float(default)
    return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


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
        autosize=True,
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
        autosize=True,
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
        autosize=True,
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


def build_consensus_target_chart(consensus_data: dict[str, Any]) -> go.Figure:
    """Build 3-bar Plotly chart: 현재 주가 -> FY1 예상 주가 -> FY2 예상 주가."""
    fig = go.Figure()
    curr_p = consensus_data.get("current_price")
    periods = consensus_data.get("periods") or []
    fy1 = periods[0] if len(periods) > 0 else {}
    fy2 = periods[1] if len(periods) > 1 else {}

    labels: list[str] = ["현재 주가"]
    values: list[float] = [float(curr_p) if curr_p is not None else 0.0]
    texts: list[str] = [f"${float(curr_p):,.2f}" if curr_p is not None else "N/A"]
    colors: list[str] = ["#64748b"]

    for item in (fy1, fy2):
        lbl = str(item.get("label") or item.get("period") or "")
        ip = item.get("implied_price")
        up = item.get("upside_pct")
        if ip is not None and float(ip) > 0:
            labels.append(lbl)
            values.append(float(ip))
            up_str = f"<br>({float(up):+.1f}%)" if up is not None else ""
            texts.append(f"${float(ip):,.2f}{up_str}")
            colors.append("#10b981" if (up is not None and float(up) >= 0) else "#f43f5e")

    if len(values) <= 1:
        fig.add_annotation(text="산출 가능한 컨센서스 예상 주가가 없습니다.", showarrow=False)
        fig.update_layout(height=280, template="plotly_white")
        return fig

    y_max = max(values) * 1.28 if values else 100.0
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            textfont=dict(size=12),
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
        )
    )
    if curr_p is not None and float(curr_p) > 0:
        fig.add_hline(
            y=float(curr_p),
            line_dash="dot",
            line_color="#94a3b8",
            line_width=1.5,
        )
    fig.update_layout(
        autosize=True,
        height=300,
        margin=dict(l=48, r=18, t=26, b=36),
        yaxis=dict(title="주가 ($)", range=[0, y_max], automargin=True, showgrid=True, gridcolor="rgba(148,163,184,0.18)"),
        xaxis=dict(tickfont=dict(size=12)),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_financial_metric_bar_chart(
    ticker: str,
    metric_row: dict[str, Any],
    columns: list[str],
    period_label: str,
) -> go.Figure:
    """Build Light/Dark-adaptive Plotly bar chart for the selected financial statement metric."""
    fig = go.Figure()
    m_name = str(metric_row.get("metric", ""))
    unit = str(metric_row.get("unit", "money"))
    raw_vals = list(metric_row.get("values") or [])

    valid_vals = [float(v) for v in raw_vals if v is not None and pd.notna(v)]
    if not columns or not valid_vals:
        fig.add_annotation(
            text=f"{ticker} · '{m_name}' 데이터가 제공되지 않습니다.",
            showarrow=False,
            font=dict(size=13),
        )
        fig.update_layout(
            height=295,
            margin=dict(l=24, r=24, t=40, b=24),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Auto-scale money unit ($B vs $M)
    if unit == "money":
        max_abs = max(abs(v) for v in valid_vals)
        if max_abs >= 1e9:
            scale = 1e9
            y_title = "금액 ($B)"
            fmt_fn = lambda x: f"${x:,.1f}B" if x >= 0 else f"-${abs(x):,.1f}B"
        else:
            scale = 1e6
            y_title = "금액 ($M)"
            fmt_fn = lambda x: f"${x:,.0f}M" if x >= 0 else f"-${abs(x):,.0f}M"
    elif unit == "pct":
        scale = 1.0
        y_title = "성장률 (%)"
        fmt_fn = lambda x: f"{x:+.1f}%"
    else:
        scale = 1.0
        y_title = "희석 EPS ($)"
        fmt_fn = lambda x: f"${x:,.2f}" if x >= 0 else f"-${abs(x):,.2f}"

    plot_y: list[float | None] = []
    texts: list[str] = []
    colors: list[str] = []

    if "CAPEX" in m_name:
        pos_color = "#f59e0b"
        ttm_color = "#fbbf24"
    elif "현금흐름" in m_name or "성장률" in m_name:
        pos_color = "#10b981"
        ttm_color = "#34d399"
    else:
        pos_color = "#3b82f6"
        ttm_color = "#60a5fa"

    for lbl, v in zip(columns, raw_vals):
        if v is None or pd.isna(v):
            plot_y.append(None)
            texts.append("")
            colors.append("#64748b")
        else:
            sv = float(v) / scale
            plot_y.append(sv)
            texts.append(fmt_fn(sv))
            if sv < 0:
                colors.append("#f43f5e")
            elif lbl == "TTM":
                colors.append(ttm_color)
            else:
                colors.append(pos_color)

    non_null_y = [y for y in plot_y if y is not None]
    y_min = min(0.0, min(non_null_y))
    y_max = max(0.0, max(non_null_y))
    span = max(abs(y_max - y_min), 1e-6)
    pad_top = span * 0.24 if y_max >= 0 else span * 0.08
    pad_bot = span * 0.22 if y_min < 0 else 0.0

    fig.add_trace(
        go.Bar(
            x=columns,
            y=plot_y,
            text=texts,
            textposition="outside",
            textfont=dict(size=11.5),
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate=f"<b>%{{x}}</b><br>{m_name}: %{{text}}<extra></extra>",
        )
    )
    if y_min < 0:
        fig.add_hline(y=0.0, line_color="rgba(148,163,184,0.45)", line_width=1.2)

    fig.update_layout(
        autosize=True,
        title=dict(text=f"<b>{ticker} {m_name}</b>", font=dict(size=13.5), x=0.02, y=0.96),
        height=300,
        margin=dict(l=46, r=14, t=44, b=46),
        yaxis=dict(
            title=y_title,
            range=[y_min - pad_bot, y_max + pad_top],
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        ),
        xaxis=dict(type="category", title=dict(text=period_label, font=dict(size=11)), tickfont=dict(size=11.5)),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_price_vs_estimate_90d_chart(
    ticker: str,
    rev_data: dict[str, Any],
    show_rev_line: bool = False,
) -> go.Figure:
    """Build 90-day normalized comparison chart (0.0% at -90d): daily stock price vs 5-point forward EPS & optional revenue."""
    fig = go.Figure()
    c90 = (rev_data or {}).get("chart_90d") or {}
    price_daily = c90.get("price_daily") or []
    eps_points = c90.get("eps_points") or []

    if not price_daily or not eps_points:
        fig.add_annotation(
            text=f"{ticker} · 최근 90일 주가 vs 추정 EPS 비교 시계열이 충분하지 않습니다.",
            showarrow=False,
            font=dict(size=13),
        )
        fig.update_layout(
            height=305,
            margin=dict(l=36, r=20, t=38, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    p_dates = [p["date"] for p in price_daily]
    p_pcts = [p["cum_pct"] for p in price_daily]
    p_closes = [p["close"] for p in price_daily]

    fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(148, 163, 184, 0.55)", line_width=1.2)

    fig.add_trace(
        go.Scatter(
            x=p_dates,
            y=p_pcts,
            mode="lines",
            name="주가 누적 변화율 (%)",
            line=dict(color="#3b82f6", width=2.4),
            customdata=p_closes,
            hovertemplate="<b>%{x}</b><br>주가 누적 변화: <b>%{y:+.2f}%</b> (종가 $%{customdata:,.2f})<extra></extra>",
        )
    )

    pts_1y = [pt for pt in eps_points if pt.get("eps_1y_cum_pct") is not None]
    if len(pts_1y) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[pt["date"] for pt in pts_1y],
                y=[pt["eps_1y_cum_pct"] for pt in pts_1y],
                mode="lines+markers",
                name="FY2 (내년, +1y) 추정 EPS (%)",
                line=dict(color="#10b981", width=2.8),
                marker=dict(size=8, symbol="circle", line=dict(width=1.2, color="#064e3b")),
                customdata=[[pt.get("tag", ""), pt.get("eps_1y_usd") or 0.0] for pt in pts_1y],
                hovertemplate=(
                    "<b>%{x} (%{customdata[0]})</b><br>"
                    "FY2 추정 EPS 변화: <b>%{y:+.2f}%</b> (컨센서스 $%{customdata[1]:,.2f})<extra></extra>"
                ),
            )
        )

    pts_0y = [pt for pt in eps_points if pt.get("eps_0y_cum_pct") is not None]
    if len(pts_0y) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[pt["date"] for pt in pts_0y],
                y=[pt["eps_0y_cum_pct"] for pt in pts_0y],
                mode="lines+markers",
                name="FY1 (올해, 0y) 추정 EPS (%)",
                line=dict(color="#f59e0b", width=2.1, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
                customdata=[[pt.get("tag", ""), pt.get("eps_0y_usd") or 0.0] for pt in pts_0y],
                hovertemplate=(
                    "<b>%{x} (%{customdata[0]})</b><br>"
                    "FY1 추정 EPS 변화: <b>%{y:+.2f}%</b> (컨센서스 $%{customdata[1]:,.2f})<extra></extra>"
                ),
            )
        )

    if show_rev_line and c90.get("rev_history_ready"):
        rev_series_map = c90.get("rev_series") or {}
        rev_pk = "+1y" if rev_series_map.get("+1y") else ("0y" if rev_series_map.get("0y") else "")
        if rev_pk:
            r_pts = rev_series_map[rev_pk]
            r_lbl = "FY2 (내년) 추정 매출 (%)" if rev_pk == "+1y" else "FY1 (올해) 추정 매출 (%)"
            fig.add_trace(
                go.Scatter(
                    x=[rp["date"] for rp in r_pts],
                    y=[rp["cum_pct"] for rp in r_pts],
                    mode="lines+markers",
                    name=r_lbl,
                    line=dict(color="#8b5cf6", width=2.2, dash="dot"),
                    marker=dict(size=5),
                    customdata=[rp.get("rev_b") or 0.0 for rp in r_pts],
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        + r_lbl
                        + ": <b>%{y:+.2f}%</b> ($%{customdata:,.2f}B, 회계연도 전환 보정)<extra></extra>"
                    ),
                )
            )

    base_dt = c90.get("base_date") or (p_dates[0] if p_dates else "")
    fig.update_layout(
        autosize=True,
        title=dict(
            text=f"<b>{ticker} 최근 90일 주가 vs 추정 EPS 누적 변화율 비교</b> <span style='font-size:11.5px;opacity:0.75;'>(기준일 {base_dt} = 0.0%)</span>",
            font=dict(size=13.5),
            x=0.01,
            y=0.96,
        ),
        height=320,
        margin=dict(l=64, r=18, t=54, b=38),
        yaxis=dict(
            title=dict(text="누적 변화율 (%)", standoff=8),
            ticksuffix="%",
            zeroline=False,
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.12)",
            tickfont=dict(size=11),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _fmt_num_signed(val: Any, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        return f"{float(val):+.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_mcap_smart(mcap_b: Any) -> str:
    if mcap_b is None or pd.isna(mcap_b):
        return "N/A"
    v = float(mcap_b)
    if v >= 1000.0:
        return f"${v/1000.0:.2f}T"
    return f"${v:,.1f}B"


# ---------------------------------------------------------------------------
# Sidebar UI
# ---------------------------------------------------------------------------
if "ai_reports" not in st.session_state:
    st.session_state["ai_reports"] = {}
if "_force_counter" not in st.session_state:
    st.session_state["_force_counter"] = 0

VIEW_OPTIONS: list[str] = ["시그널 보드", "종목 상세", "밸류·마진 비교"]
if "active_view" not in st.session_state or st.session_state["active_view"] not in VIEW_OPTIONS:
    st.session_state["active_view"] = "시그널 보드"
if "nav_view_ctrl" not in st.session_state or st.session_state["nav_view_ctrl"] not in VIEW_OPTIONS:
    st.session_state["nav_view_ctrl"] = st.session_state["active_view"]


def _navigate_to_ticker(sym: str) -> None:
    """1-click callback to open `종목 상세` view focused on `sym`."""
    st.session_state["selected_ticker"] = sym
    st.session_state["deep_dive_ticker_select"] = sym
    st.session_state["active_view"] = "종목 상세"
    st.session_state["nav_view_ctrl"] = "종목 상세"
    if not st.session_state.get("detail_expand_all", False):
        st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _navigate_to_view(view_name: str) -> None:
    if view_name in VIEW_OPTIONS:
        st.session_state["active_view"] = view_name
        st.session_state["nav_view_ctrl"] = view_name


def _on_nav_view_change() -> None:
    picked = st.session_state.get("nav_view_ctrl")
    if picked in VIEW_OPTIONS:
        st.session_state["active_view"] = picked


def _on_detail_ticker_change() -> None:
    picked = st.session_state.get("deep_dive_ticker_select")
    if picked:
        st.session_state["selected_ticker"] = picked
    if not st.session_state.get("detail_expand_all", False):
        st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _toggle_detail_expand_all() -> None:
    st.session_state["detail_expand_all"] = not bool(st.session_state.get("detail_expand_all", False))
    st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _clear_custom_tickers() -> None:
    st.session_state["custom_tickers_raw"] = ""
    st.session_state["_last_watchlist_tuple"] = ()


with st.sidebar:
    st.markdown("## ⚙️ 스크리너 제어판")
    if st.button("🔄 실시간 데이터 강제 새로고침", type="primary", width="stretch"):
        clear_all_cache()
        reset_unavailable_models()
        st.cache_data.clear()
        init_watchlist_session(force_refresh=True)
        st.session_state["ai_reports"] = {}
        st.session_state["_force_counter"] += 1
        st.session_state["_trigger_hard_refresh"] = True
        st.rerun()

    st.divider()
    st.markdown("### ➕ 분석 티커 수동 추가 (유니버스 외)")
    custom_tickers_input = st.text_input(
        "티커 입력 (쉼표 구분, Enter 또는 적용 클릭)",
        key="custom_tickers_raw",
        placeholder="예: NKE, TSM, SNOW, DIS",
        help="기본 45개 유니버스 외 미국 주식을 임시 분석 대상에 추가합니다. 영구 보관은 카드 우측 상단의 ☆ 버튼을 눌러 ⭐ 관심종목에 등록하세요.",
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
# Load Persistent Watchlist + Macro + Stock Universe Data
# ---------------------------------------------------------------------------
hard_refresh_now = st.session_state.get("_trigger_hard_refresh", False)
persistent_watchlist: list[str] = init_watchlist_session(force_refresh=bool(hard_refresh_now))
persistent_wl_set: set[str] = set(persistent_watchlist)
watchlist_sync_meta: dict[str, Any] = get_watchlist_meta()

manual_custom_tickers = parse_custom_tickers(custom_tickers_input)
manual_custom_set = set(manual_custom_tickers)

# Only pass outside-base tickers into `load_core_screener_data` cache key so toggling ☆/★ on base-45 stocks hits 0ms cache!
known_base_set: set[str] = st.session_state.get("_known_base_tickers", set())
extra_wl_for_universe = [t for t in persistent_watchlist if t not in known_base_set]
merged_extra_tickers = sorted(set(manual_custom_tickers) | set(extra_wl_for_universe))
merged_extra_str = ",".join(merged_extra_tickers)

with st.spinner("거시경제 지표·시장 타이밍 및 우량주 데이터를 분석 중입니다..."):
    macro_dash = _macro_mod.get_macro_dashboard(force_refresh=hard_refresh_now)
    if not isinstance(macro_dash, dict) or "macro_status" not in macro_dash:
        _config_mod = importlib.reload(_config_mod)
        _macro_mod = importlib.reload(_macro_mod)
        macro_dash = _macro_mod.get_macro_dashboard(force_refresh=True)
    metrics_df, histories_map = load_core_screener_data(
        custom_tickers_str=merged_extra_str,
        force_flag=st.session_state["_force_counter"],
    )
    if not metrics_df.empty and "Index_Tag" in metrics_df.columns:
        st.session_state["_known_base_tickers"] = set(
            metrics_df.loc[metrics_df["Index_Tag"] != "CUSTOM", "Ticker"].astype(str).tolist()
        )
    scored_df = score_universe(
        metrics_df,
        custom_weights={"quality": w_quality, "valuation": w_valuation, "timing": w_timing},
    )

if hard_refresh_now:
    st.session_state["_trigger_hard_refresh"] = False

user_watchlist = manual_custom_tickers
user_watchlist_set = manual_custom_set

# Auto-focus `종목 상세` selector onto newly typed manual analysis ticker
prev_wl = st.session_state.get("_last_watchlist_tuple", ())
if tuple(user_watchlist) != prev_wl:
    new_added = [t for t in user_watchlist if t not in prev_wl]
    target_focus = new_added[0] if new_added else (user_watchlist[0] if user_watchlist else None)
    if target_focus and target_focus in set(scored_df["Ticker"]):
        st.session_state["deep_dive_ticker_select"] = target_focus
        st.session_state["selected_ticker"] = target_focus
    st.session_state["_last_watchlist_tuple"] = tuple(user_watchlist)

# Ensure selected_ticker always points to a valid ticker in scored_df
valid_ticker_set = set(scored_df["Ticker"].tolist()) if not scored_df.empty else set()
if valid_ticker_set:
    if st.session_state.get("selected_ticker") not in valid_ticker_set:
        st.session_state["selected_ticker"] = str(scored_df["Ticker"].iloc[0])
    if st.session_state.get("deep_dive_ticker_select") not in valid_ticker_set:
        st.session_state["deep_dive_ticker_select"] = st.session_state["selected_ticker"]

# Apply deferred navigation (e.g. DataFrame row click) BEFORE rendering segmented_control
_pending_tkr = st.session_state.pop("_pending_nav_ticker", None)
_pending_vw = st.session_state.pop("_pending_nav_view", None)
if _pending_tkr and _pending_tkr in valid_ticker_set:
    st.session_state["selected_ticker"] = _pending_tkr
    st.session_state["deep_dive_ticker_select"] = _pending_tkr
if _pending_vw in VIEW_OPTIONS:
    st.session_state["active_view"] = _pending_vw
    st.session_state["nav_view_ctrl"] = _pending_vw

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
                origin = "유니버스 외 추가" if r0["Index_Tag"] == "CUSTOM" else f"기본 유니버스({r0['Index_Tag']})"
                matched_lines.append(f"- **{sym}**: {origin} · **{int(r0['Rank'])}위** ({r0['Total_Score']:.1f}점)")
        if matched_lines:
            st.success("🔍 **수동 분석 티커 반영됨**\n" + "\n".join(matched_lines))
        if invalid_syms:
            st.warning(f"⚠️ 시세 미확인 티커: `{', '.join(invalid_syms)}`")

with st.sidebar:
    st.divider()
    cache_stats = default_cache.stats()
    gemini_status = get_gemini_status_summary(cache=default_cache)
    if gemini_status["configured"]:
        gemini_line = f"🤖 Gemini 모델: `{gemini_status['primary_model']}` (고정)"
    else:
        gemini_line = "🤖 Gemini 모델: ⚠️ `GEMINI_API_KEY` 미설정"
    wl_mode_short = "GitHub 동기화" if watchlist_sync_meta.get("sync_mode") == "github" else "로컬 저장"
    st.caption(
        f"📦 유니버스: **{len(scored_df)}개 종목** | ⭐ 관심종목: **{len(persistent_watchlist)}개** ({wl_mode_short})\n\n"
        f"🗄️ SQLite 활성 캐시: **{cache_stats['active_entries']}건** | {gemini_line}\n\n"
        f"🕒 매크로 기준시각(UTC): `{str(macro_dash.get('fetched_at', ''))[:19].replace('T', ' ')}`"
    )


# ---------------------------------------------------------------------------
# HTML / Black Hover Tooltip Helpers (CommonMark-Safe Single-Line Assembly)
# ---------------------------------------------------------------------------
def _compact_html(raw_html: str) -> str:
    """Collapse HTML onto a single line with zero leading indentation so Streamlit never emits <pre><code>."""
    return " ".join(line.strip() for line in raw_html.splitlines() if line.strip())


def _render_html(raw_html: str) -> None:
    st.markdown(_compact_html(raw_html), unsafe_allow_html=True)


def _esc_tip(text: Any) -> str:
    return str(text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _tip_html(
    inner_html: str,
    tip_html: str,
    align: str = "center",
    block: bool = False,
    down: bool = False,
    bottom: bool = False,
) -> str:
    align_cls = "uv-tip-left" if align == "left" else ("uv-tip-right" if align == "right" else "")
    block_cls = "uv-tip-block" if block else ""
    bottom_cls = "uv-tip-bottom" if (down or bottom) else ""
    cls_str = " ".join(c for c in ("uv-tip", align_cls, block_cls, bottom_cls) if c)
    return f'<span class="{cls_str}" tabindex="0">{inner_html}<span class="uv-tooltip">{tip_html}</span></span>'


def _compute_extra_price_stats(df: pd.DataFrame, histories: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Attach 52W drawdown %, unified daily-bar YTD %, and PER 5Y premium % (negative = undervalued) from cached price_df."""
    out = df.copy()
    dd_list: list[float] = []
    ytd_list: list[float] = []
    per_prem_list: list[float] = []

    for _, row in out.iterrows():
        sym = str(row.get("Ticker", ""))
        p_df = (histories.get(sym) or {}).get("price_df", pd.DataFrame())
        dd_52w = np.nan
        daily_ytd = np.nan

        if p_df is not None and not p_df.empty and "Close" in p_df.columns:
            p_tail = p_df.tail(252)
            close_s = pd.to_numeric(p_df["Close"], errors="coerce").dropna()
            curr_c = float(close_s.iloc[-1]) if not close_s.empty else np.nan
            high_col = p_tail["High"] if "High" in p_tail.columns else p_tail["Close"]
            high_52w = pd.to_numeric(high_col, errors="coerce").max()
            if pd.notna(curr_c) and pd.notna(high_52w) and float(high_52w) > 0:
                dd_52w = round((float(curr_c) / float(high_52w) - 1.0) * 100.0, 2)

            if not close_s.empty:
                dt_idx = (
                    pd.to_datetime(p_df.loc[close_s.index, "Date"], errors="coerce")
                    if "Date" in p_df.columns
                    else pd.to_datetime(close_s.index, errors="coerce")
                )
                valid_dt = ~pd.isna(dt_idx)
                if valid_dt.any():
                    c_dated = pd.Series(close_s.to_numpy()[valid_dt], index=pd.DatetimeIndex(dt_idx[valid_dt])).sort_index()
                    last_yr = int(c_dated.index[-1].year)
                    prev_yr = c_dated[c_dated.index.year < last_yr]
                    if not prev_yr.empty:
                        base_c = float(prev_yr.iloc[-1])
                        if pd.notna(base_c) and base_c > 0 and pd.notna(curr_c):
                            daily_ytd = round((float(curr_c) / base_c - 1.0) * 100.0, 2)

        if pd.isna(daily_ytd):
            fallback_ytd = pd.to_numeric(row.get("YTD_Return_Pct"), errors="coerce")
            if pd.isna(fallback_ytd):
                fallback_ytd = pd.to_numeric(row.get("Perf_YTD_Pct"), errors="coerce")
            if pd.notna(fallback_ytd):
                daily_ytd = round(float(fallback_ytd), 2)

        dd_list.append(dd_52w)
        ytd_list.append(daily_ytd)

        # Convention for Value/Margin Comparison table: negative = historically cheaper than 5Y median
        curr_pe = pd.to_numeric(row.get("Current_PER"), errors="coerce")
        med_pe = pd.to_numeric(row.get("PER_5Y_Median"), errors="coerce")
        if pd.notna(curr_pe) and pd.notna(med_pe) and float(curr_pe) > 0 and float(med_pe) > 0:
            per_prem_list.append(round((float(curr_pe) / float(med_pe) - 1.0) * 100.0, 1))
        else:
            disc = pd.to_numeric(row.get("PER_5Y_Discount_Pct"), errors="coerce")
            per_prem_list.append(round(-float(disc), 1) if pd.notna(disc) else np.nan)

    out["High_52W_DD_Pct"] = dd_list
    out["Display_YTD_Pct"] = ytd_list
    out["YTD_Return_Pct"] = ytd_list
    out["Perf_YTD_Pct"] = ytd_list
    out["PER_5Y_Gap_Pct"] = per_prem_list
    if "High_52W_Drawdown_Pct" not in out.columns:
        out["High_52W_Drawdown_Pct"] = dd_list
    if "Bento_Bucket" not in out.columns:
        out["Bento_Bucket"] = [classify_bento_bucket(r) for _, r in out.iterrows()]
    return out


scored_df = _compute_extra_price_stats(scored_df, histories_map)

# ---------------------------------------------------------------------------
# Header Masthead & Physical Paper File-Folder Navigation Tabs
# ---------------------------------------------------------------------------
macro_ts_str = str(macro_dash.get("fetched_at", ""))[:19].replace("T", " ")
active_view = st.session_state.get("active_view", "시그널 보드")
if active_view not in VIEW_OPTIONS:
    active_view = "시그널 보드"
    st.session_state["active_view"] = active_view

FOLDER_TAB_DEFS: list[tuple[str, str, str]] = [
    ("시그널 보드", "01  시그널 보드", "ftab_signal"),
    ("종목 상세", "02  종목 상세", "ftab_detail"),
    ("밸류·마진 비교", "03  밸류·마진 비교", "ftab_compare"),
]

with st.container(key="masthead_shell"):
    hdr_col, nav_col = st.columns([1.45, 1.15], vertical_alignment="bottom")
    with hdr_col:
        _render_html(
            f"""
            <div class="masthead-brand">
                <div class="masthead-top-row">
                    <div class="masthead-mark">US</div>
                    <div>
                        <div class="masthead-eyebrow">US Equity Quality &amp; Value Terminal</div>
                        <div class="masthead-title">US Mega-Cap Screener</div>
                    </div>
                </div>
                <div class="masthead-meta-row">
                    <span class="masthead-pill">S&amp;P 500 · Nasdaq-100 상위 <b class="uv-num">{len(scored_df)}</b>종목</span>
                    <span class="masthead-pill">매크로 기준 <b class="uv-num">{macro_ts_str}</b> UTC</span>
                </div>
            </div>
            """
        )
    with nav_col:
        with st.container(key="folder_tabs_rail", horizontal=True, horizontal_alignment="right", vertical_alignment="bottom", gap="small"):
            for vw_name, vw_label, vw_key in FOLDER_TAB_DEFS:
                st.button(
                    vw_label,
                    key=vw_key,
                    type="primary" if active_view == vw_name else "secondary",
                    on_click=_navigate_to_view,
                    args=(vw_name,),
                    width="content",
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
t_cards = tactical_details.get("cards", tactical_details)

banner_color_map = {
    "RED": "banner-red",
    "PURPLE": "banner-purple",
    "BLUE": "banner-blue",
    "ORANGE": "banner-orange",
    "YELLOW": "banner-yellow",
    "GREEN": "banner-green",
}
banner_cls = banner_color_map.get(str(tactical_details.get("action_color", "GREEN")), "banner-green")

TRIGGER_RULE_TIPS: dict[str, str] = {
    "BOTTOM_SCOUT": "<b>발동 조건</b><br/>1단계 Macro 위험(RED) + 매크로 바닥 전환 + (VIX 35 이상 하락 전환 또는 S&amp;P 500 -20% 하락) → 과매도 반등 소액 분할(비중 30~50%)",
    "LOCK_DEFENSE": "<b>발동 조건</b><br/>1단계 그룹 A(채권·신용) 위험 1개 이상 또는 그룹 B 위험 2개 이상 발생 시 신규 매수 중단",
    "OVERHEATED_CAUTION": "<b>발동 조건</b><br/>1단계 비위험 상태에서 S&amp;P 500 RSI(14) 75 이상 또는 (VIX 15 미만 &amp; SKEW 150 이상 경보) 시 매수 보류",
    "NORMAL_HOLD": "<b>발동 조건</b><br/>안정(비중 100%) / 주의(비중 50%) 구간에서 VIX·낙폭 분할매수 및 과열·SKEW 경보 기준 미도달 상태",
}
if tactical_action.startswith("BUY_STEP_"):
    _stage_tip = "<b>발동 조건</b><br/>Macro 안정(VIX 20+ 또는 S&amp;P -10%, 비중 100%) / 주의(VIX 25+ 또는 S&amp;P -10%, 비중 50%) 진입 시 분할매수 단계 가동"
else:
    _stage_tip = TRIGGER_RULE_TIPS.get(tactical_action, "1·2단계 거시경제 및 시장 타이밍 종합 규칙")

_badge_text = tactical_details.get("action_badge", "🟢 정상 구간 — 기존 보유 및 적립 유지")
_strategy_badge_html = _tip_html(
    f'🧭 오늘의 투자 전략: {_esc_tip(_badge_text)} ⓘ',
    _stage_tip,
    align="left",
    down=True,
)
_budget_tip = (
    f"<b>권장 매수 예산</b><br/>평시 대비 <b>{int(round(position_scale * 100))}%</b> 규모로 분할 접근을 권장합니다. "
    "주의 구간은 50% 축소, 위험·과열 구간은 0% 보류됩니다."
)
_budget_pill_html = _tip_html(
    f'💰 권장 매수 금액: <span class="uv-num" style="margin-left:4px;">{_esc_tip(scale_label)}</span>',
    _budget_tip,
    align="right",
    down=True,
)
sub_tags_html = "".join(f'<span class="chip-tag">🏷️ {_esc_tip(t)}</span>' for t in sub_tags)

INDICATOR_THRESHOLDS_TIP: dict[str, str] = {
    "hy_spread": "안정 &lt;4.0% · 주의 4.0~5.0% · 위험 ≥5.0%",
    "move": "안정 &lt;100 · 주의 100~130 · 위험 ≥130",
    "term_premium_10y": "안정 &lt;0.5% · 주의 0.5~1.0%(또는 21일 +0.30%p) · 위험 ≥1.0%",
    "nfci": "안정 &lt;0.0 · 주의 0.0~+0.5 · 위험 ≥+0.5",
    "sahm": "안정 &lt;0.30%p · 주의 0.30~0.50%p · 위험 ≥0.50%p",
    "inflation_cross": "안정 CPI&lt;3% &amp; PPI≤CPI · 위험 CPI≥3.5% &amp; PPI 상승",
    "vix": "정상 &lt;20 · 분할매수 1단(20+) / 2단(25+) / 3단(30+) / 4단(40+)",
    "sp500_drawdown": "정상 &gt;-5% · 초입 -5~-10% · 조정 -10~-20% · 약세 ≤-20%",
    "sp500_rsi14": "과매도 ≤30 · 중립 30~70 · 주의 70~75 · 과열 ≥75",
    "skew": "VIX&lt;15일 때만 작동: 주의 140~150 · 경보 ≥150",
}
_STRIP_SHORT_NAMES: dict[str, str] = {
    "hy_spread": "HY Spread",
    "move": "MOVE",
    "term_premium_10y": "10Y Term P.",
    "nfci": "NFCI",
    "sahm": "Sahm Rule",
    "inflation_cross": "PPI/CPI",
    "vix": "VIX",
    "sp500_drawdown": "S&P 낙폭",
    "sp500_rsi14": "S&P RSI",
    "skew": "SKEW",
}
_tone_dot_map = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴", "BLUE": "🔵", "ORANGE": "🟠", "RED_BLUE": "🔴"}
_strip_cls_map = {
    "GREEN": "strip-chip-green",
    "YELLOW": "strip-chip-yellow",
    "RED": "strip-chip-red",
    "BLUE": "strip-chip-blue",
    "ORANGE": "strip-chip-orange",
    "RED_BLUE": "strip-chip-redblue",
}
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
    lock_html = '<div class="lock-pill">🔒 거시경제 위험으로 신규 매수 중단 중</div>' if lock_override else ""
    cooldown_html = (
        f'<div class="macro-sub" style="font-weight:700; margin-top:3px;">⏱️ {_esc_tip(card["cooldown_note"])}</div>'
        if card.get("cooldown_note")
        else ""
    )
    btm_note_html = (
        f'<div class="macro-sub" style="font-weight:700; margin-top:3px;">🔵 {_esc_tip(card["bottom_note"])}</div>'
        if card.get("is_bottom_signal") and card.get("bottom_note") and card.get("group") in ("A", "B")
        else ""
    )
    _render_html(
        f"""
        <div class="macro-card {cls}">
            <div class="macro-title">
                <span><span class="freq-tag">{_esc_tip(card['frequency'])}</span>{_esc_tip(card['name'])}</span>
                <span>{_esc_tip(card['status_label'])}{btm_html}</span>
            </div>
            <div class="macro-val">{_esc_tip(card['display_value'])}</div>
            <div class="macro-sub-muted"><b>{_esc_tip(card['delta_text'])}</b> · 기준일 {_esc_tip(card['as_of'])} · {_esc_tip(card['source'])}</div>
            <div class="macro-sub" style="margin-top:4px;">{_esc_tip(card['interpretation'])}</div>
            {btm_note_html}
            {cooldown_html}
            {lock_html}
        </div>
        """
    )


def _render_macro_environment_zone() -> None:
    """Render Tier 1-2 Macro & Market Timing Zone exclusively inside `01 시그널 보드`."""
    with st.container(key="market_env_zone"):
        _render_html(
            '<div class="env-zone-eyebrow">'
            '<span>🛡️ STEP 01–02 · 거시경제 &amp; 시장 타이밍 환경 진단</span>'
            '<span>공식 FRED · 표준 시장 지수 실시간 반영</span>'
            '</div>'
        )
        _render_html(
            f"""
            <div class="action-banner {banner_cls}">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
                    <div class="banner-title">{_strategy_badge_html}</div>
                    <div class="banner-budget">{_budget_pill_html}</div>
                </div>
                <div class="banner-guide">
                    📌 <b>한 줄 지침:</b> {_esc_tip(tactical_details.get('one_line_guide', ''))}
                </div>
                {f'<div style="margin-top:7px;">{sub_tags_html}</div>' if sub_tags_html else ''}
            </div>
            """
        )

        ordered_strip_keys = (
            "hy_spread",
            "move",
            "term_premium_10y",
            "nfci",
            "sahm",
            "inflation_cross",
            "vix",
            "sp500_drawdown",
            "sp500_rsi14",
            "skew",
        )
        strip_items: list[str] = []
        _present_strip = [(k, macro_details[k] if k in macro_details else t_cards.get(k)) for k in ordered_strip_keys]
        _present_strip = [(k, c) for k, c in _present_strip if isinstance(c, dict)]

        for idx, (ik, ic) in enumerate(_present_strip):
            tone = str(ic.get("display_tone", ic.get("risk_level", "GREEN")))
            s_cls = _strip_cls_map.get(tone, "strip-chip-green")
            dot = _tone_dot_map.get(tone, "🟢")
            short_nm = _STRIP_SHORT_NAMES.get(ik, str(ic.get("name", ik)))
            short_val = str(ic.get("display_value", "-"))
            if ik == "inflation_cross" and ic.get("cpi_yoy") is not None:
                short_val = f"CPI {ic['cpi_yoy']:+.1f}%"
            tip_body = (
                f"<b>{_esc_tip(ic.get('name', short_nm))}</b> ({_esc_tip(ic.get('frequency', ''))})<br/>"
                f"현재: <b>{_esc_tip(ic.get('display_value', '-'))}</b> ({_esc_tip(ic.get('delta_text', ''))})<br/>"
                f"기준일: {_esc_tip(ic.get('as_of', '-'))}<br/>"
                f"임계치: {INDICATOR_THRESHOLDS_TIP.get(ik, '-')}<br/>"
                f"{_esc_tip(ic.get('interpretation', ''))}"
            )
            edge_align = "left" if idx <= 1 else ("right" if idx >= len(_present_strip) - 2 else "center")
            chip_inner = (
                f'<span class="strip-chip {s_cls}"><span>{dot}</span>'
                f'<span class="strip-name">{_esc_tip(short_nm)}</span>'
                f'<span class="strip-val">{_esc_tip(short_val)}</span></span>'
            )
            strip_items.append(_tip_html(chip_inner, tip_body, align=edge_align, down=False))

        _render_html(f'<div class="signal-strip">{"".join(strip_items)}</div>')

        auto_expand_macro = bool((macro_status in ("RED", "YELLOW")) or is_overheated)
        header_badges = resolve_tier_header_badges(macro_dash)
        tier_pill_cls_map = {
            "GREEN": "tier-pill-green",
            "YELLOW": "tier-pill-yellow",
            "RED": "tier-pill-red",
            "BLUE": "tier-pill-blue",
            "ORANGE": "tier-pill-orange",
            "PURPLE": "tier-pill-purple",
        }
        t1_pill_cls = tier_pill_cls_map.get(header_badges["tier1_badge_tone"], "tier-pill-green")
        t2_pill_cls = tier_pill_cls_map.get(header_badges["tier2_badge_tone"], "tier-pill-green")
        t1_badge_txt = header_badges["tier1_header_badge"]
        t2_badge_txt = header_badges["tier2_header_badge"]
        t1_tip_txt = {
            "GREEN": "<b>1단계 거시경제 안정</b><br/>채권·신용(그룹 A) 및 금융·고용·물가(그룹 B) 경보 없음 — 권장 매수 비중 100%",
            "YELLOW": "<b>1단계 거시경제 주의</b><br/>그룹 A 주의 1개+ 또는 그룹 B 위험 1개 / 주의 2개+ — 권장 매수 비중 50% 축소",
            "RED": "<b>1단계 거시경제 위험</b><br/>그룹 A 위험 1개+ 또는 그룹 B 위험 2개+ — 신규 매수 중단(현금 방어 우선)",
        }.get(header_badges["tier1_badge_tone"], "1단계 거시경제 종합 상태")
        t1_pill_html = _tip_html(
            f'<span class="tier-pill {t1_pill_cls}">{_esc_tip(t1_badge_txt)}</span>',
            t1_tip_txt,
            align="right",
            bottom=True,
        )
        turn_badge_html = (
            _tip_html(
                f'<span class="tier-pill tier-pill-turn">{_esc_tip(header_badges["tier1_turn_badge"])}</span>',
                "<b>매크로 바닥 전환 신호</b><br/>그룹 B 중 2개 이상(또는 그룹 B 1개+ &amp; 그룹 A 2개+) 고점 통과·완화 반전 감지",
                align="right",
                bottom=True,
            )
            if header_badges.get("tier1_turn_badge")
            else ""
        )
        t2_pill_html = _tip_html(
            f'<span class="tier-pill {t2_pill_cls}">{_esc_tip(t2_badge_txt)}</span>',
            f"<b>2단계 시장 타이밍 종합</b><br/>최상단 '오늘의 투자 전략' 5순위 의사결정 트리와 1:1 동기화된 현재 타이밍 상태입니다.<br/>현재 권장 매수 금액: <b>{_esc_tip(scale_label)}</b>",
            align="right",
            bottom=True,
        )

        with st.expander("📊 1·2단계 거시경제 & 시장 타이밍 상세 지표 보기", expanded=auto_expand_macro):
            _render_html(
                f"""
                <div class="tier-header">
                    <div class="tier-title">🛡️ 1단계: 거시경제 점검</div>
                    <div class="tier-badge-group">{t1_pill_html}{turn_badge_html}</div>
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

            _render_html(
                f"""
                <div class="tier-header tier-header-spaced">
                    <div class="tier-title">🎯 2단계: 시장 타이밍</div>
                    <div class="tier-badge-group">{t2_pill_html}</div>
                </div>
                """
            )
            t_cols = st.columns(4)
            for idx, key in enumerate(("vix", "sp500_drawdown", "sp500_rsi14", "skew")):
                if key in t_cards:
                    with t_cols[idx]:
                        _render_indicator_card(
                            t_cards[key],
                            lock_override=(key == "vix" and is_buy_locked),
                        )


_STAGE5_BADGE_MAP: dict[str, tuple[str, str, str]] = {
    "STRONG_BUY": ("🟢 강력 분할매수", "stage5-green", "펀더멘털 55/80점+ &amp; 목표 매수가(200일선 아래·볼린저 하단) 도달"),
    "QUALITY_WATCH": ("🔵 목표가 대기", "stage5-blue", "펀더멘털 55/80점+ 우량·저평가 구간 (목표 매수가 도달 대기)"),
    "NEUTRAL_HOLD": ("⚪ 중립 · 보유", "stage5-gray", "적정 밸류에이션 밴드에서 순항 중인 보유·관망 구간"),
    "OVERVALUED_HOT": ("🟠 고평가 · 과열 주의", "stage5-amber", "5년 중앙값 대비 할증(≤-15% 할인) 또는 단기 과열(BB%B ≥ 0.85) 구간"),
    "EARNINGS_WARNING": ("⚠️ 실적 하향 주의", "stage5-red", "매출 역성장·마진 하락·선행 EPS 하향 동반으로 매수 추천 제외"),
}


def _render_stock_recommendation_card(row: pd.Series, card_kind: str, key_prefix: str) -> None:
    """Render an actionable pick, Top 5, persistent watchlist, or custom card with section-prefixed unique widget keys."""
    section_prefix = str(key_prefix)
    sym = str(row["Ticker"])
    track = str(row["Track"])
    is_starred = sym in persistent_wl_set

    if track == "Financial":
        sec_val_text = (
            f"PBR {_fmt_num(row.get('Current_PBR'), suffix='x')} "
            f"(5Y 중앙 {_fmt_num(row.get('PBR_5Y_Median'), suffix='x')}, 할인율 {_fmt_signed_pct(row.get('PBR_5Y_Discount_Pct'))})"
        )
        sec_tip = "금융주는 부채 구조 특성상 EV/EBITDA 대신 자기자본 대비 주가 배수(PBR)를 5년 중앙값과 비교합니다."
    else:
        sec_val_text = (
            f"EV/EBITDA {_fmt_num(row.get('Current_EV_EBITDA'), suffix='x')} "
            f"(5Y 중앙 {_fmt_num(row.get('EV_EBITDA_5Y_Median'), suffix='x')}, 할인율 {_fmt_signed_pct(row.get('EV_EBITDA_5Y_Discount_Pct'))})"
        )
        sec_tip = "기업가치(EV) 대비 현금영업이익(EBITDA) 배수로, 일회성 순이익 왜곡 없이 실제 현금창출력을 5년 중앙값과 비교합니다."

    bucket_code = str(row.get("Bento_Bucket") or classify_bento_bucket(row))
    st5_lbl, st5_cls, st5_tip = _STAGE5_BADGE_MAP.get(bucket_code, _STAGE5_BADGE_MAP["NEUTRAL_HOLD"])
    stage5_pill_html = _tip_html(
        f'<span class="stage5-pill {st5_cls}">{_esc_tip(st5_lbl)}</span>',
        f"<b>5단계 판정</b><br/>{st5_tip}",
        align="left",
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
        macro_alloc_html = f'<div class="scale-pill">💰 권장 매수 금액: {_esc_tip(scale_label)}</div>'
    elif is_overheated:
        macro_alloc_html = '<div class="lock-pill" style="background:rgba(249,115,22,0.16);border-color:rgba(249,115,22,0.46);">🟠 단기 과열 주의 — 추격 매수 자제 (목표 매수가 도달 시에만 검토)</div>'
    else:
        macro_alloc_html = f'<div class="scale-pill" style="background:rgba(148,163,184,0.16);border-color:rgba(148,163,184,0.36);">💰 목표 매수가 도달 시 권장 매수 금액: {_esc_tip(scale_label)}</div>'

    per_label_tip = _tip_html(
        "<b>5년 평균 PER 비교</b>",
        "양수(+) 할인율은 5년 중앙값보다 저렴함을, 음수(-)는 평소보다 비싼 프리미엄 구간임을 뜻합니다.",
        align="left",
    )
    sec_label_tip = _tip_html("<b>보조 가치지표</b>", sec_tip, align="right")

    with st.container(key=f"pcard_{card_kind}_{section_prefix}_{sym}"):
        hdr_left_col, hdr_right_col = st.columns([1.62, 0.98], vertical_alignment="top")
        with hdr_left_col:
            _render_html(
                f"""
                <div>
                    <div>
                        <span class="pick-ticker">{_esc_tip(sym)}</span>
                        <span class="pick-company">{_esc_tip(row.get('Company', ''))}</span>
                        {stage5_pill_html}
                    </div>
                    <div class="pick-meta">
                        {_esc_tip(row.get('Sector', ''))} · {track_kr} · 지수: <b>{_esc_tip(row.get('Index_Tag', ''))}</b> · <b>{_esc_tip(rank_badge)}</b>
                    </div>
                    {macro_alloc_html}
                </div>
                """
            )
        with hdr_right_col:
            star_state_tag = "on" if is_starred else "off"
            with st.container(
                key=f"wlstar_{star_state_tag}_{section_prefix}_{sym}",
                horizontal=True,
                horizontal_alignment="right",
            ):
                st.button(
                    "★ 관심" if is_starred else "☆ 관심",
                    key=f"wl_btn_{section_prefix}_{sym}",
                    on_click=toggle_watchlist_cb,
                    args=(sym,),
                    help="관심종목 해제 (클릭 시 목록에서 제거)" if is_starred else "관심종목 추가 (PC·모바일 영구 동기화)",
                    width="content",
                )
            q_max_card = _fmt_max_pts(row.get("Quality_Max"), 40.0)
            v_max_card = _fmt_max_pts(row.get("Valuation_Max"), 40.0)
            t_max_card = _fmt_max_pts(row.get("Timing_Max"), 20.0)
            card_w_badge = (
                '<div><span class="weight-adj-pill">⚖️ 가중치 환산 적용 중</span></div>'
                if bool(row.get("Is_Custom_Weights", False))
                else ""
            )
            _render_html(
                f"""
                <div class="pick-score-box" style="margin-top:4px;">
                    <div class="pick-score">{row['Total_Score']:.1f}점</div>
                    {card_w_badge}
                    <div class="pick-score-sub uv-num">
                        우량 {row['Quality_Score']:.1f}/{q_max_card} · 저평가 {row['Valuation_Score']:.1f}/{v_max_card} · 매수가 근접 {row['Timing_Score']:.1f}/{t_max_card}
                    </div>
                </div>
                """
            )

        _render_html(
            f"""
            <div class="pick-grid">
                <div>💰 <b>현재 주가:</b> {_fmt_num(row.get('Close'), prefix='$')} (YTD {_fmt_signed_pct(row.get('Display_YTD_Pct', row.get('Perf_YTD_Pct')))})</div>
                <div>📉 <b>현재 위치:</b> 200일선 대비 {_fmt_signed_pct(row.get('SMA_200_diff_pct'))} | 밴드 위치(%B) {_fmt_num(row.get('BB40_pct_b'), decimals=2)}</div>
                <div>📊 {per_label_tip}: 현재 {_fmt_num(row.get('Current_PER'), suffix='배')} (5Y {_fmt_num(row.get('PER_5Y_Median'), suffix='배')}, 할인율 <b>{_fmt_signed_pct(row.get('PER_5Y_Discount_Pct'))}</b>)</div>
                <div>🏢 {sec_label_tip}: {_esc_tip(sec_val_text)}</div>
            </div>
            <div class="target-box" style="margin-bottom:8px;">
                🎯 <b>목표 매수가:</b>
                ① 200일선 <b>{_fmt_num(row.get('Target_SMA200'), prefix='$')}</b> &nbsp;|&nbsp;
                ② 볼린저(40,2) 하단 <b>{_fmt_num(row.get('Target_BB40_Lower'), prefix='$')}</b>
                &nbsp;(동시 충족가: <b>{_fmt_num(row.get('Mechanical_Buy_Trigger'), prefix='$')}</b>, 현재가 대비 {_fmt_signed_pct(row.get('Distance_To_Trigger_Pct'))})
            </div>
            """
        )

        btn_detail_col, btn_ai_col = st.columns([1.0, 1.35])
        with btn_detail_col:
            st.button(
                "종목 상세 보기 →",
                key=f"detail_btn_{section_prefix}_{sym}",
                on_click=_navigate_to_ticker,
                args=(sym,),
                width="stretch",
            )
        with btn_ai_col:
            run_ai = st.button(
                f"🤖 {sym} AI 하락 원인 & 리스크 진단",
                key=f"ai_btn_{section_prefix}_{sym}",
                width="stretch",
            )
        if run_ai:
            with st.spinner(f"Gemini AI가 {sym} 최신 뉴스와 단기·장기 지표 및 추정치 괴리를 분석 중입니다..."):
                card_p_df = histories_map.get(sym, {}).get("price_df", pd.DataFrame())
                card_rev_data = get_estimate_revision_data(
                    ticker=sym,
                    price_df=card_p_df,
                    stock_row=row,
                )
                card_short_timing = build_short_term_timing_summary(
                    ticker=sym,
                    price_df=card_p_df,
                    stock_row=row,
                    macro_dash=macro_dash,
                    rev_data=card_rev_data,
                )
                st.session_state["ai_reports"][sym] = analyze_stock_with_gemini(
                    row,
                    macro_context=macro_dash,
                    short_term_timing=card_short_timing,
                    estimate_revision=card_rev_data,
                )

        if sym in st.session_state["ai_reports"]:
            rep = st.session_state["ai_reports"][sym]
            cache_tag = "24h 캐시" if rep.get("from_cache") else "신규 생성"
            with st.expander(f"📄 {sym} Gemini AI 정성 진단 리포트 ({rep.get('model_used') or 'N/A'} · {cache_tag})", expanded=True):
                st.markdown(rep["markdown"])


# ===========================================================================
# VIEW 1: 시그널 보드 (Tier 1-2 Market Environment Zone + STEP 03 Stock Picks)
# ===========================================================================
if active_view == "시그널 보드":
    _render_macro_environment_zone()

    strong_buys_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["STRONG_BUY"]].copy()
    watchlist_df = (
        scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]]
        .sort_values(by=["Fundamental_Score", "Total_Score"], ascending=[False, False])
        .copy()
    )
    warnings_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WARNING"]].copy()

    if is_buy_locked:
        step3_budget_badge = "🔒 신규 매수 중단 · 권장 예산 0%"
    elif is_overheated:
        step3_budget_badge = "🟠 단기 과열 경계 · 추격 매수 자제"
    else:
        step3_budget_badge = f"💰 목표 매수가 도달 시 권장 예산: {_esc_tip(scale_label)}"

    _render_html(
        f"""
        <div class="step3-zone-divider">
            <div class="step3-hero-header">
                <div>
                    <div class="step3-eyebrow">STEP 03 · QUALITY &amp; VALUE STOCK SELECTION</div>
                    <div class="step3-main-title">STEP 03 · 우량 저평가 종목 추천</div>
                    <div class="uv-card-sub" style="margin-top:3px;">
                        분석 대상 총 <b class="uv-num">{len(scored_df)}</b>종목 · 강력 분할매수 <b class="uv-num">{len(strong_buys_df)}</b>종목 · 상시 저평가 우량 Top 5 · 관심종목 <b class="uv-num">{len(persistent_watchlist)}</b>종목
                    </div>
                </div>
                <div class="step3-budget-pill">{step3_budget_badge}</div>
            </div>
        </div>
        """
    )

    if persistent_watchlist:
        with st.container(key="bento_wl_strip", horizontal=True, vertical_alignment="center"):
            _render_html(
                f'<span style="font-size:0.78rem;font-weight:800;color:var(--text-color);margin-right:4px;">'
                f'⭐ 내 관심종목 바로가기 ({len(persistent_watchlist)}) :</span>'
            )
            for w_sym in persistent_watchlist:
                if w_sym in valid_ticker_set:
                    st.button(
                        f"★ {w_sym}",
                        key=f"bento_wl_jump_{w_sym}",
                        on_click=_navigate_to_ticker,
                        args=(w_sym,),
                        help=f"{w_sym} 종목 상세 화면으로 바로 이동",
                        width="content",
                    )

    if is_buy_locked:
        st.error("🔴 신규 매수 중단 — 거시경제 위험 경보가 켜져 있어 관심종목 관찰만 권장합니다 (권장 매수 금액: 신규 매수 보류 0%).")
    elif is_overheated:
        st.warning("🟠 단기 과열 주의 — 성급한 추격 매수를 자제하고 목표 매수가까지 기다리세요.")
    elif is_active_buy_mode:
        st.info(
            f"🔵 **{_esc_tip(tactical_details.get('action_badge', ''))}** — 아래 추천 및 관심 Top 5 종목 매수 시 **권장 매수 금액({scale_label})** 기준을 적용하세요."
        )

    if user_watchlist:
        user_cards_df = scored_df[
            scored_df["Ticker"].isin(user_watchlist_set) & scored_df["Close"].notna()
        ].copy()
        order_map = {sym: i for i, sym in enumerate(user_watchlist)}
        user_cards_df["_wl_order"] = user_cards_df["Ticker"].map(order_map)
        user_cards_df = user_cards_df.sort_values("_wl_order")

        _render_html(f'<div class="tier-header"><div class="tier-title">🔍 수동 추가 분석 종목 ({len(user_cards_df)}종목)</div></div>')
        st.caption("사이드바에 직접 입력하신 분석 종목입니다. 우측 상단의 ☆ 버튼을 누르면 아래 ⭐ 관심종목에 영구 저장됩니다.")
        if user_cards_df.empty:
            st.warning("입력하신 티커의 시세 데이터를 찾을 수 없습니다. 미국 상장 티커 심볼(예: AVGO, NKE, BRK-B)을 확인해 주세요.")
        else:
            u_cols = st.columns(2)
            for idx, (_, u_row) in enumerate(user_cards_df.iterrows()):
                with u_cols[idx % 2]:
                    _render_stock_recommendation_card(u_row, card_kind="custom", key_prefix="custom")

    _render_html(f'<div class="tier-header"><div class="tier-title">🟢 강력 분할매수 — 목표 매수가 도달 ({len(strong_buys_df)}종목)</div></div>')
    st.caption("선정 기준: 실적 하향 경고 없음 + 기본 기업가치(우량도+저평가) 55점/80점 이상 + 200일선 아래이면서 볼린저밴드(40,2) 하단(%B ≤ 0.15) 도달")

    if strong_buys_df.empty:
        st.info(
            "현재 목표 매수가(200일선 아래 & 볼린저밴드 하단 부근)까지 충분히 조정받은 종목이 없습니다. "
            "아래 **상시 저평가 우량주 Top 5**의 목표 매수가에 가격 알림을 설정해 두세요."
        )
    else:
        sb_cols = st.columns(2)
        for idx, (_, sb_row) in enumerate(strong_buys_df.iterrows()):
            with sb_cols[idx % 2]:
                _render_stock_recommendation_card(sb_row, card_kind="buy", key_prefix="buy")

    _render_html('<div class="tier-header" style="margin-top:20px;"><div class="tier-title">👀 상시 저평가 우량주 Top 5 — 목표 매수가 대기</div></div>')
    st.caption("선정 기준: 아직 목표 매수가에 도달하지 않은 우량 종목 중 **(우량도 + 역사적 저평가 점수)** 합계 최상위 5개 종목과 목표 매수가입니다.")

    if watchlist_df.empty:
        st.warning("표시할 예비 관심종목이 없습니다.")
    else:
        wl_cols = st.columns(2)
        for idx, (_, wl_row) in enumerate(watchlist_df.iterrows()):
            with wl_cols[idx % 2]:
                _render_stock_recommendation_card(wl_row, card_kind="watch", key_prefix="top5")

    # -----------------------------------------------------------------------
    # Dedicated Persistent Watchlist Section (⭐ 관심종목 — Duplicates Allowed)
    # -----------------------------------------------------------------------
    fav_cards_df = scored_df[
        scored_df["Ticker"].isin(persistent_wl_set) & scored_df["Close"].notna()
    ].copy()
    if not fav_cards_df.empty:
        fav_order_map = {sym: idx for idx, sym in enumerate(persistent_watchlist)}
        fav_cards_df["_fav_order"] = fav_cards_df["Ticker"].map(fav_order_map)
        fav_cards_df = fav_cards_df.sort_values("_fav_order")

    _render_html(
        f'<div class="tier-header" style="margin-top:22px;">'
        f'<div class="tier-title">⭐ 관심종목 ({len(persistent_watchlist)}종목)</div>'
        f'</div>'
    )
    st.caption("카드 우측 상단의 ☆/★ 버튼이나 아래 빠른 편집기에서 등록한 관심종목입니다 (강력 분할매수·Top 5 포함 종목도 이곳에 함께 표시됩니다).")

    if not persistent_watchlist:
        _render_html(
            '<div class="uv-card" style="margin-bottom:8px;">'
            '<div class="auto-comm-box">종목 카드 우측 상단의 ☆ 버튼을 누르거나 아래 선택기에서 관심종목을 추가해 보세요.</div>'
            '</div>'
        )

    all_editor_opts: list[str] = list(
        dict.fromkeys([*scored_df["Ticker"].astype(str).tolist(), *persistent_watchlist])
    )
    editor_label_map: dict[str, str] = {
        str(r["Ticker"]): f"{r['Ticker']} — {r.get('Company', r['Ticker'])} (#{int(r['Rank'])}위 · {float(r['Total_Score']):.1f}점)"
        for _, r in scored_df.iterrows()
    }
    if "wl_quick_editor_ms" not in st.session_state:
        st.session_state["wl_quick_editor_ms"] = [t for t in persistent_watchlist if t in set(all_editor_opts)]

    def _on_wl_quick_editor_change() -> None:
        picked_list = st.session_state.get("wl_quick_editor_ms", [])
        set_watchlist_session(picked_list)

    def _on_wl_direct_add() -> None:
        raw_add = str(st.session_state.get("wl_direct_add_input", "") or "").strip()
        add_syms = normalize_watchlist_tickers(raw_add)
        if add_syms:
            merged_wl = list(dict.fromkeys([*st.session_state.get("watchlist", []), *add_syms]))
            set_watchlist_session(merged_wl)
            st.session_state.pop("wl_quick_editor_ms", None)
        st.session_state["wl_direct_add_input"] = ""

    with st.expander("➕ 관심종목 빠른 추가 · 편집", expanded=(len(persistent_watchlist) == 0)):
        st.multiselect(
            "분석 유니버스 종목 검색 및 다중 선택 (선택·해제 즉시 동기화)",
            options=all_editor_opts,
            key="wl_quick_editor_ms",
            on_change=_on_wl_quick_editor_change,
            format_func=lambda t: editor_label_map.get(t, f"{t} (유니버스 외 추가 종목)"),
            placeholder="티커 또는 기업명 검색 (예: NVDA, MSFT, AVGO, JPM...)",
        )
        da_col1, da_col2 = st.columns([2.6, 0.9], vertical_alignment="bottom")
        with da_col1:
            st.text_input(
                "유니버스 외 미국 티커 직접 추가 (쉼표 구분)",
                key="wl_direct_add_input",
                placeholder="예: NKE, TSM, BRK-B",
            )
        with da_col2:
            st.button("⭐ 관심종목 추가", key="wl_direct_add_btn", on_click=_on_wl_direct_add, width="stretch")

    if persistent_watchlist:
        missing_fav = [t for t in persistent_watchlist if t not in set(fav_cards_df["Ticker"].tolist())]
        if missing_fav:
            st.warning(f"⚠️ 시세를 불러오지 못한 관심종목 티커: `{', '.join(missing_fav)}`")
        if not fav_cards_df.empty:
            fav_cols = st.columns(2)
            for idx, (_, fav_row) in enumerate(fav_cards_df.iterrows()):
                with fav_cols[idx % 2]:
                    _render_stock_recommendation_card(fav_row, card_kind="fav", key_prefix="watch")

    _render_html(
        f'<div class="wl-sync-caption">{_esc_tip(watchlist_sync_meta.get("status_caption", ""))}</div>'
    )

    if not warnings_df.empty:
        with st.expander(f"⚠️ 실적 하향 주의 종목 ({len(warnings_df)}개 — 밸류에이션 무관 추천 제외)", expanded=False):
            st.dataframe(
                warnings_df[
                    ["Ticker", "Company", "Sector", "Total_Score", "Rev_YoY_Pct", "OM_YoY_Diff_Pct", "EPS_Next_Y_Pct", "Warning_Reason"]
                ],
                column_config={
                    "Ticker": st.column_config.TextColumn("티커", help="미국 증시 종목 코드"),
                    "Company": st.column_config.TextColumn("기업명", help="종목 회사명"),
                    "Sector": st.column_config.TextColumn("섹터", help="산업 섹터"),
                    "Total_Score": st.column_config.NumberColumn("종합 점수", format="%.1f", help="100점 만점 종합 점수"),
                    "Rev_YoY_Pct": st.column_config.NumberColumn("매출 YoY(%)", format="%+.1f%%", help="최근 12개월 매출액 전년 동기 대비 증감률"),
                    "OM_YoY_Diff_Pct": st.column_config.NumberColumn("영업이익률 변화(%p)", format="%+.1f%%p", help="전년 동기 대비 영업이익률 변화폭"),
                    "EPS_Next_Y_Pct": st.column_config.NumberColumn("내년 EPS 성장(%)", format="%+.1f%%", help="컨센서스 내년 주당순이익 성장률"),
                    "Warning_Reason": st.column_config.TextColumn("경고 사유", help="실적 하향 주의 분류 근거"),
                },
                width="stretch",
                hide_index=True,
            )


# ===========================================================================
# VIEW 3: 밸류·마진 비교 (종합 점수 보드 | 섹터별 밸류·마진 비교 전환)
# ===========================================================================
elif active_view == "밸류·마진 비교":
    top_ctrl1, top_ctrl_wl, top_ctrl2 = st.columns([1.85, 1.05, 1.0], vertical_alignment="center")
    with top_ctrl1:
        board_mode = st.segmented_control(
            "보기 모드",
            options=["종합 점수 보드", "섹터별 밸류·마진 비교"],
            default="섹터별 밸류·마진 비교",
            key="board_mode_switch",
            required=True,
            label_visibility="collapsed",
        )
    if not board_mode:
        board_mode = "섹터별 밸류·마진 비교"
    with top_ctrl_wl:
        only_watchlist_mode = st.toggle(
            f"⭐ 관심종목만 보기 ({len(persistent_watchlist)})",
            value=False,
            key="vm_only_watchlist_toggle",
            help="활성화하면 등록된 ★ 관심종목만 필터링하여 비교합니다.",
        )

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.2, 1.3, 2.1, 1.2])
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
        idx_filter_opts = ["전체"]
        if persistent_watchlist:
            idx_filter_opts.append("★ 관심종목")
        if user_watchlist:
            idx_filter_opts.append("🔍 수동 분석 티커")
        idx_filter_opts.extend(["BOTH", "SP500", "NDX100", "CUSTOM"])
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
    if only_watchlist_mode or sel_index == "★ 관심종목":
        filtered_df = filtered_df[filtered_df["Ticker"].isin(persistent_wl_set)]
    elif sel_index == "🔍 수동 분석 티커":
        filtered_df = filtered_df[filtered_df["Ticker"].isin(user_watchlist_set)]
    elif sel_index != "전체":
        filtered_df = filtered_df[filtered_df["Index_Tag"] == sel_index]
    if sel_track != "전체":
        filtered_df = filtered_df[filtered_df["Track"] == sel_track]

    if only_watchlist_mode and not persistent_watchlist:
        st.info("현재 등록된 ⭐ 관심종목이 없습니다. `01 시그널 보드` 또는 `02 종목 상세`에서 ☆ 버튼을 눌러 관심종목을 추가해 보세요.")

    csv_bytes = filtered_df.drop(columns=["Score_Details", "Score_Breakdown"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
    with top_ctrl2:
        st.download_button(
            label=f"📥 CSV 다운로드 ({len(filtered_df)}종목)",
            data=csv_bytes,
            file_name="us_value_screener_scoreboard.csv",
            mime="text/csv",
            width="stretch",
        )

    def _handle_board_row_selection(ev: Any, source_df: pd.DataFrame, mode_tag: str) -> None:
        sel_rows = []
        try:
            sel_rows = list(ev.selection.rows or [])
        except Exception:
            sel_rows = []
        if sel_rows:
            r_idx = sel_rows[0]
            if 0 <= r_idx < len(source_df):
                picked_sym = str(source_df.iloc[r_idx]["Ticker"])
                sel_token = (mode_tag, picked_sym)
                if st.session_state.get("_last_board_sel") != sel_token:
                    st.session_state["_last_board_sel"] = sel_token
                    st.session_state["_pending_nav_ticker"] = picked_sym
                    st.session_state["_pending_nav_view"] = "종목 상세"
                    st.rerun()
                else:
                    st.button(
                        f"📈 {picked_sym} 종목 상세 열기 →",
                        key=f"shortcut_open_{mode_tag}_{picked_sym}",
                        type="primary",
                        on_click=_navigate_to_ticker,
                        args=(picked_sym,),
                    )
        else:
            last_tok = st.session_state.get("_last_board_sel")
            if isinstance(last_tok, tuple) and last_tok[0] == mode_tag:
                st.session_state.pop("_last_board_sel", None)

    if board_mode == "섹터별 밸류·마진 비교":
        st.caption(
            "마진·괴리율 셀 건전성 색상 (Gross ≥ 40% · Op ≥ 20% · Profit ≥ 10% · 5Y PER 괴리율 음수 = 역사적 저평가, 순수 금융주는 ROE·Profit 기준 적용)"
        )
        vm_df = filtered_df.copy().reset_index(drop=True)
        vm_display = pd.DataFrame(
            {
                "종목": vm_df["Ticker"].astype(str).map(
                    lambda t: f"★ {t}" if t in persistent_wl_set else t
                ),
                "섹터/트랙": vm_df.apply(
                    lambda r: f"{r['Sector']} ({'금융' if r['Track'] == 'Financial' else '일반'})",
                    axis=1,
                ),
                "현재가": vm_df["Close"],
                "시가총액": vm_df["Market_Cap_B"],
                "52주 고점 대비(%)": vm_df["High_52W_DD_Pct"],
                "YTD(%)": vm_df["Display_YTD_Pct"],
                "PER": vm_df["Current_PER"],
                "Forward PER": vm_df["Fwd_PER"],
                "5Y PER 괴리율(%)": vm_df["PER_5Y_Gap_Pct"],
                "EV/EBITDA": vm_df["Current_EV_EBITDA"],
                "P/FCF": vm_df["Current_PFCF"],
                "Gross Margin(%)": vm_df["Gross_Margin_Pct"],
                "Operating Margin(%)": vm_df["Oper_Margin_Pct"],
                "Profit Margin(%)": vm_df["Profit_Margin_Pct"],
            }
        )
        meta_tracks = vm_df["Track"].tolist()
        meta_roes = pd.to_numeric(vm_df["ROE_Pct"], errors="coerce").tolist()

        def _style_vm_row(row_vals: pd.Series) -> list[str]:
            styles = [""] * len(row_vals)
            cols = list(row_vals.index)
            pos = row_vals.name
            is_fin = (meta_tracks[pos] == "Financial") if isinstance(pos, int) and 0 <= pos < len(meta_tracks) else False
            roe_v = meta_roes[pos] if isinstance(pos, int) and 0 <= pos < len(meta_roes) else np.nan

            emerald = "background-color: rgba(16, 185, 129, 0.20); font-weight: 700;"
            coral = "background-color: rgba(244, 63, 94, 0.18); font-weight: 600;"

            # 5Y PER 괴리율(%): negative = cheaper than 5Y median (emerald), >= +15% premium (coral)
            if "5Y PER 괴리율(%)" in cols:
                v = pd.to_numeric(row_vals["5Y PER 괴리율(%)"], errors="coerce")
                i = cols.index("5Y PER 괴리율(%)")
                if pd.notna(v):
                    if float(v) < 0.0:
                        styles[i] = emerald
                    elif float(v) >= 15.0:
                        styles[i] = coral

            if not is_fin:
                for col_nm, good_thr, bad_thr in (
                    ("Gross Margin(%)", 40.0, 20.0),
                    ("Operating Margin(%)", 20.0, 10.0),
                    ("Profit Margin(%)", 10.0, 5.0),
                ):
                    if col_nm in cols:
                        v = pd.to_numeric(row_vals[col_nm], errors="coerce")
                        i = cols.index(col_nm)
                        if pd.notna(v):
                            if float(v) >= good_thr:
                                styles[i] = emerald
                            elif float(v) < bad_thr:
                                styles[i] = coral
            else:
                if "Profit Margin(%)" in cols:
                    v = pd.to_numeric(row_vals["Profit Margin(%)"], errors="coerce")
                    i = cols.index("Profit Margin(%)")
                    if pd.notna(v):
                        if float(v) >= 15.0 or (float(v) >= 10.0 and pd.notna(roe_v) and float(roe_v) >= 12.0):
                            styles[i] = emerald
                        elif float(v) < 10.0 or (pd.notna(roe_v) and float(roe_v) < 8.0):
                            styles[i] = coral
            return styles

        vm_styled = vm_display.style.apply(_style_vm_row, axis=1)
        vm_col_cfg = {
            "종목": st.column_config.TextColumn("종목", help="미국 증시 티커 심볼 (행 클릭 시 종목 상세 이동)"),
            "섹터/트랙": st.column_config.TextColumn("섹터/트랙", help="산업 섹터 및 평가 트랙(일반기업 / 순수 금융주)"),
            "현재가": st.column_config.NumberColumn("현재가", format="$%.2f", help="최근 일봉 종가 (USD)"),
            "시가총액": st.column_config.NumberColumn("시가총액", format="$%.1fB", help="시가총액 (십억 달러, B 단위)"),
            "52주 고점 대비(%)": st.column_config.NumberColumn("52주 고점 대비(%)", format="%+.1f%%", help="최근 252거래일 최고가 대비 현재 주가 등락률"),
            "YTD(%)": st.column_config.NumberColumn("YTD(%)", format="%+.1f%%", help="올해 연초 대비 수익률"),
            "PER": st.column_config.NumberColumn("PER", format="%.1fx", help="최근 12개월(TTM) 실적 기준 주가수익비율"),
            "Forward PER": st.column_config.NumberColumn("Forward PER", format="%.1fx", help="향후 12개월 예상 실적 기준 선행 주가수익비율"),
            "5Y PER 괴리율(%)": st.column_config.NumberColumn("5Y PER 괴리율(%)", format="%+.1f%%", help="음수(-) = 5년 중앙값 대비 저평가(할인), 양수(+) = 고평가(할증)"),
            "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1fx", help="기업가치(EV) 대비 현금영업이익(EBITDA) 배수 (일반기업 핵심 지표)"),
            "P/FCF": st.column_config.NumberColumn("P/FCF", format="%.1fx", help="시가총액 대비 잉여현금흐름(FCF) 배수"),
            "Gross Margin(%)": st.column_config.NumberColumn("Gross Margin(%)", format="%.1f%%", help="매출총이익률 (일반기업 건전성 기준 ≥ 40%)"),
            "Operating Margin(%)": st.column_config.NumberColumn("Operating Margin(%)", format="%.1f%%", help="영업이익률 (일반기업 건전성 기준 ≥ 20%)"),
            "Profit Margin(%)": st.column_config.NumberColumn("Profit Margin(%)", format="%.1f%%", help="순이익률 (일반기업 기준 ≥ 10%, 금융주는 ROE·Profit 기준 적용)"),
        }
        vm_ev = st.dataframe(
            vm_styled,
            column_config=vm_col_cfg,
            width="stretch",
            height=560,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="vm_heatmap_df",
        )
        _handle_board_row_selection(vm_ev, vm_df, "vm")
    else:
        st.caption("행을 클릭하면 해당 종목의 `종목 상세` 화면으로 이동합니다. 열 제목에 마우스를 올리면 상세 설명이 표시됩니다.")
        sb_src_df = filtered_df.copy().reset_index(drop=True)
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
        view_df = sb_src_df[[c for c in board_cols if c in sb_src_df.columns]].copy()
        if "Ticker" in view_df.columns:
            view_df["Ticker"] = view_df["Ticker"].astype(str).map(
                lambda t: f"★ {t}" if t in persistent_wl_set else t
            )
        if "Action_Signal" in view_df.columns:
            view_df["Action_Signal"] = view_df["Action_Signal"].map(_display_signal)

        def _style_signal(val: Any) -> str:
            s = str(val)
            if "강력 분할매수" in s:
                return "background-color: rgba(16, 185, 129, 0.22); font-weight: 700;"
            if "Top 5" in s:
                return "background-color: rgba(59, 130, 246, 0.20); font-weight: 700;"
            if "주의" in s:
                return "background-color: rgba(244, 63, 94, 0.20); font-weight: 700;"
            return ""

        def _style_total_score(val: Any) -> str:
            if pd.isna(val):
                return ""
            v = float(val)
            if v >= 80:
                return "background-color: rgba(16, 185, 129, 0.24); font-weight: 700;"
            if v >= 65:
                return "background-color: rgba(16, 185, 129, 0.12); font-weight: 600;"
            if v < 45:
                return "background-color: rgba(244, 63, 94, 0.18); font-weight: 600;"
            return ""

        def _style_discount(val: Any) -> str:
            if pd.isna(val):
                return ""
            v = float(val)
            if v >= 15:
                return "background-color: rgba(16, 185, 129, 0.20); font-weight: 700;"
            if v <= -15:
                return "background-color: rgba(244, 63, 94, 0.18); font-weight: 600;"
            return ""

        def _style_sma_diff(val: Any) -> str:
            if pd.isna(val):
                return ""
            return "background-color: rgba(59, 130, 246, 0.16); font-weight: 600;" if float(val) < 0 else ""

        styled_board = (
            view_df.style.map(_style_signal, subset=["Action_Signal"])
            .map(_style_total_score, subset=["Total_Score"])
            .map(_style_discount, subset=[c for c in ["PER_5Y_Discount_Pct", "EV_EBITDA_5Y_Discount_Pct"] if c in view_df.columns])
            .map(_style_sma_diff, subset=["SMA_200_diff_pct"])
        )
        _sb_q_max = _fmt_max_pts(scored_df["Quality_Max"].iloc[0] if (not scored_df.empty and "Quality_Max" in scored_df.columns) else 40.0, 40.0)
        _sb_v_max = _fmt_max_pts(scored_df["Valuation_Max"].iloc[0] if (not scored_df.empty and "Valuation_Max" in scored_df.columns) else 40.0, 40.0)
        _sb_t_max = _fmt_max_pts(scored_df["Timing_Max"].iloc[0] if (not scored_df.empty and "Timing_Max" in scored_df.columns) else 20.0, 20.0)
        sb_col_cfg = {
            "Rank": st.column_config.NumberColumn("순위", format="%d", help="전체 유니버스 내 종합 점수 순위"),
            "Ticker": st.column_config.TextColumn("티커", help="미국 증시 종목 코드 (행 클릭 시 상세 이동)"),
            "Company": st.column_config.TextColumn("기업명", help="회사명"),
            "Index_Tag": st.column_config.TextColumn("지수", help="소속 지수 (BOTH/SP500/NDX100/CUSTOM)"),
            "Sector": st.column_config.TextColumn("섹터", help="산업 섹터"),
            "Track": st.column_config.TextColumn("트랙", help="평가 방식 (Standard 일반기업 / Financial 금융주)"),
            "Action_Signal": st.column_config.TextColumn("투자 신호", help="현재 투자 분류 시그널"),
            "Total_Score": st.column_config.NumberColumn("총점", format="%.1f", help="100점 만점 종합 점수 (우량도 + 저평가 + 매수가근접 합계)"),
            "Quality_Score": st.column_config.NumberColumn(f"우량({_sb_q_max})", format="%.1f", help=f"우량도 및 실적 추세 환산 점수 ({_sb_q_max}점 만점)"),
            "Valuation_Score": st.column_config.NumberColumn(f"저평가({_sb_v_max})", format="%.1f", help=f"역사적 밸류에이션 할인 환산 점수 ({_sb_v_max}점 만점)"),
            "Timing_Score": st.column_config.NumberColumn(f"매수가근접({_sb_t_max})", format="%.1f", help=f"목표 매수가(200일선·볼린저 하단) 근접도 환산 점수 ({_sb_t_max}점 만점)"),
            "Close": st.column_config.NumberColumn("현재가", format="$%.2f", help="최근 종가 (USD)"),
            "Target_SMA200": st.column_config.NumberColumn("200일선", format="$%.2f", help="200일 이동평균선 목표 매수가"),
            "Target_BB40_Lower": st.column_config.NumberColumn("BB(40,2)하단", format="$%.2f", help="볼린저밴드(40,2) 하단 목표 매수가"),
            "SMA_200_diff_pct": st.column_config.NumberColumn("200일선 이격", format="%+.1f%%", help="200일선 대비 현재가 이격률 (음수 = 200일선 하회)"),
            "BB40_pct_b": st.column_config.NumberColumn("%B(40,2)", format="%.2f", help="볼린저밴드(40,2) 내 주가 위치 (0 이하 하단 이탈)"),
            "Current_PER": st.column_config.NumberColumn("PER", format="%.1fx", help="현재 TTM 주가수익비율"),
            "PER_5Y_Median": st.column_config.NumberColumn("5Y PER 중앙", format="%.1fx", help="최근 5년 PER 중앙값"),
            "PER_5Y_Discount_Pct": st.column_config.NumberColumn("5Y PER 할인(%)", format="%+.1f%%", help="5년 중앙값 대비 할인율 (양수 + = 저평가, 음수 - = 할증)"),
            "Current_EV_EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1fx", help="현재 기업가치 대비 EBITDA 배수"),
            "EV_EBITDA_5Y_Median": st.column_config.NumberColumn("5Y EV/EBITDA", format="%.1fx", help="최근 5년 EV/EBITDA 중앙값"),
            "EV_EBITDA_5Y_Discount_Pct": st.column_config.NumberColumn("5Y EV 할인(%)", format="%+.1f%%", help="5년 중앙값 대비 EV/EBITDA 할인율 (양수 + = 저평가)"),
            "Current_PBR": st.column_config.NumberColumn("PBR", format="%.2fx", help="현재 주가순자산비율 (금융주 핵심 지표)"),
            "PBR_5Y_Median": st.column_config.NumberColumn("5Y PBR 중앙", format="%.2fx", help="최근 5년 PBR 중앙값"),
            "Fwd_PER": st.column_config.NumberColumn("Fwd PER", format="%.1fx", help="향후 12개월 예상 실적 기준 선행 PER"),
            "Fwd_PEG": st.column_config.NumberColumn("Fwd PEG", format="%.2f", help="선행 PER / 예상 이익성장률 (1.5 이하 저평가)"),
            "ROE_Pct": st.column_config.NumberColumn("ROE(%)", format="%.1f%%", help="자기자본이익률"),
            "ROIC_Pct": st.column_config.NumberColumn("ROIC(%)", format="%.1f%%", help="투하자본이익률"),
            "Oper_Margin_Pct": st.column_config.NumberColumn("영업이익률(%)", format="%.1f%%", help="매출 대비 영업이익 비율"),
            "Rev_YoY_Pct": st.column_config.NumberColumn("매출 YoY(%)", format="%+.1f%%", help="TTM 매출액 전년 동기 대비 성장률"),
        }
        sb_ev = st.dataframe(
            styled_board,
            column_config=sb_col_cfg,
            width="stretch",
            height=560,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="score_board_df",
        )
        _handle_board_row_selection(sb_ev, sb_src_df, "sb")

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
                ("Total_Score", "종합 점수 (100점 만점 = 우량도 + 저평가 + 목표 매수가 근접도)"),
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
                ("PER_5Y_Discount_Pct", "종합 점수 보드의 할인율 (양수 +는 평소보다 저렴, 밸류·마진 비교 표의 '5Y PER 괴리율(%)'에서는 음수 -가 저평가)"),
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

    with st.expander("ℹ️ 칼럼 및 지표 해석 가이드", expanded=False):
        leg_cols = st.columns(2)
        for idx, (cat_title, col_items) in enumerate(SCOREBOARD_COLUMN_GUIDE):
            items_html = "".join(
                f'<div class="legend-item"><span class="legend-col">{col}</span>{desc}</div>'
                for col, desc in col_items
            )
            with leg_cols[idx % 2]:
                _render_html(
                    f'<div class="legend-card"><div class="legend-cat">{cat_title} ({len(col_items)}개)</div>{items_html}</div>'
                )


# ===========================================================================
# VIEW 2: 종목 상세 (01~06 접이식 섹션 + 하단 독립 Gemini AI 심층 진단)
# ===========================================================================
else:
    base_ticker_options = scored_df["Ticker"].tolist()
    pinned_order = list(dict.fromkeys([*persistent_watchlist, *user_watchlist]))
    pinned_first = [t for t in pinned_order if t in set(base_ticker_options)]
    remaining_opts = [t for t in base_ticker_options if t not in set(pinned_first)]
    ticker_options = pinned_first + remaining_opts

    if st.session_state.get("deep_dive_ticker_select") not in set(ticker_options):
        fallback_t = st.session_state.get("selected_ticker")
        st.session_state["deep_dive_ticker_select"] = fallback_t if fallback_t in set(ticker_options) else ticker_options[0]

    option_labels = {
        r["Ticker"]: (
            f"{'★ ' if r['Ticker'] in persistent_wl_set else ('🔍 ' if r['Ticker'] in user_watchlist_set else '')}"
            f"{r['Ticker']} — {r['Company']} ({int(r['Rank'])}위 · {r['Total_Score']:.1f}점 | {_display_signal(r['Action_Signal'])})"
        )
        for _, r in scored_df.iterrows()
    }

    is_expand_all = bool(st.session_state.get("detail_expand_all", False))
    exp_nonce = int(st.session_state.get("_detail_exp_nonce", 0))
    zw_suffix = "\u200b" * (exp_nonce % 3)

    with st.container(key="detail_top_ctrl_card"):
        back_col, sel_col1, exp_btn_col = st.columns([1.05, 2.35, 1.25], vertical_alignment="bottom")
        with back_col:
            st.button("← 시그널 보드", on_click=_navigate_to_view, args=("시그널 보드",), width="stretch")
        with sel_col1:
            selected_ticker = st.selectbox(
                "종목 상세 분석 대상 선택",
                options=ticker_options,
                key="deep_dive_ticker_select",
                on_change=_on_detail_ticker_change,
                format_func=lambda t: option_labels.get(t, t),
            )
            st.session_state["selected_ticker"] = selected_ticker
        with exp_btn_col:
            st.button(
                "📁 기본 보기" if is_expand_all else "📂 모두 펼치기",
                key="detail_expand_all_btn",
                on_click=_toggle_detail_expand_all,
                help="01~06 상세 분석 섹션을 한 번에 모두 펼치거나 기본 보기(01 종합 판단만 펼침)로 전환합니다.",
                width="stretch",
            )

    # -----------------------------------------------------------------------
    # Up-Front Data Preloading (Ensures Cross-Section & AI Consistency Even While Collapsed)
    # -----------------------------------------------------------------------
    sel_row = scored_df[scored_df["Ticker"] == selected_ticker].iloc[0]
    sel_dict = sel_row.to_dict()
    sel_hist = histories_map.get(selected_ticker, {})
    sel_track = str(sel_row["Track"])
    is_fin_sel = sel_track == "Financial"
    track_kr = "순수 금융 트랙" if is_fin_sel else "일반 기업 트랙"
    active_bucket = str(sel_row.get("Bento_Bucket") or classify_bento_bucket(sel_row))
    st5_lbl_sel, st5_cls_sel, _ = _STAGE5_BADGE_MAP.get(active_bucket, _STAGE5_BADGE_MAP["NEUTRAL_HOLD"])
    sel_q_max = float(sel_row.get("Quality_Max", 40.0) if pd.notna(sel_row.get("Quality_Max")) else 40.0)
    sel_v_max = float(sel_row.get("Valuation_Max", 40.0) if pd.notna(sel_row.get("Valuation_Max")) else 40.0)
    sel_t_max = float(sel_row.get("Timing_Max", 20.0) if pd.notna(sel_row.get("Timing_Max")) else 20.0)
    sel_q_max_s = _fmt_max_pts(sel_q_max, 40.0)
    sel_v_max_s = _fmt_max_pts(sel_v_max, 40.0)
    sel_t_max_s = _fmt_max_pts(sel_t_max, 20.0)
    sel_is_custom_w = bool(sel_row.get("Is_Custom_Weights", False))

    sel_rev_data = get_estimate_revision_data(
        ticker=selected_ticker,
        price_df=sel_hist.get("price_df", pd.DataFrame()),
        stock_row=sel_dict,
        force_refresh=bool(hard_refresh_now),
    )
    sel_short_timing = build_short_term_timing_summary(
        ticker=selected_ticker,
        price_df=sel_hist.get("price_df", pd.DataFrame()),
        stock_row=sel_dict,
        macro_dash=macro_dash,
        force_refresh=bool(hard_refresh_now),
        rev_data=sel_rev_data,
    )
    cons_data = sel_rev_data.get("consensus_target") or fetch_consensus_estimates(
        ticker=selected_ticker,
        stock_row=sel_dict,
        force_refresh=bool(hard_refresh_now),
    )
    fin_tables = build_financial_statement_tables(
        ttm_df=sel_hist.get("quarterly_ttm_df", pd.DataFrame()),
        stock_row=sel_dict,
    )
    news_items = fetch_ticker_news(selected_ticker, max_items=7, force_refresh=bool(hard_refresh_now))

    # Pre-hydrate 24h SQLite cached AI report (read-only lookup, zero automatic Gemini call)
    if selected_ticker not in st.session_state["ai_reports"] and not hard_refresh_now:
        cached_ai_rep = get_cached_ai_report(selected_ticker, cache=default_cache)
        if isinstance(cached_ai_rep, dict) and cached_ai_rep.get("markdown"):
            st.session_state["ai_reports"][selected_ticker] = cached_ai_rep

    # Build 1-line summary titles for Expanders 01 ~ 06
    ytd_v = sel_row.get("YTD_Return_Pct")
    if pd.isna(ytd_v):
        ytd_v = sel_row.get("Display_YTD_Pct")

    exp1_title = (
        f"01 종합 판단  ｜  종합 {float(sel_row['Total_Score']):.1f}점 (#{int(sel_row['Rank'])}위) · "
        f"{st5_lbl_sel} · 현재가 {_fmt_num(sel_row.get('Close'), prefix='$')} (YTD {_fmt_signed_pct(ytd_v)}){zw_suffix}"
    )
    if is_fin_sel:
        exp2_title = (
            f"02 가치·퀄리티  ｜  PBR {_fmt_num(sel_row.get('Current_PBR'), suffix='x', decimals=2)} "
            f"(5Y 할인율 {_fmt_signed_pct(sel_row.get('PBR_5Y_Discount_Pct'))}) · "
            f"PER {_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)} · "
            f"우량도 {float(sel_row['Quality_Score']):.1f}/{sel_q_max_s}점{zw_suffix}"
        )
        exp4_title = (
            f"04 재무제표  ｜  매출 YoY {_fmt_signed_pct(sel_row.get('Rev_YoY_Pct'))} · "
            f"ROE {_fmt_num(sel_row.get('ROE_Pct'), suffix='%', decimals=1)} · "
            f"TTM 순이익 {_fmt_num(sel_row.get('TTM_Net_Income_B'), prefix='$', suffix='B')} "
            f"(YoY {_fmt_signed_pct(sel_row.get('NI_YoY_Pct'))}){zw_suffix}"
        )
    else:
        exp2_title = (
            f"02 가치·퀄리티  ｜  현재 PER {_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)} "
            f"(5Y 할인율 {_fmt_signed_pct(sel_row.get('PER_5Y_Discount_Pct'))}) · "
            f"우량도 {float(sel_row['Quality_Score']):.1f}/{sel_q_max_s}점{zw_suffix}"
        )
        exp4_title = (
            f"04 재무제표  ｜  매출 YoY {_fmt_signed_pct(sel_row.get('Rev_YoY_Pct'))} · "
            f"영업이익률 {_fmt_num(sel_row.get('Oper_Margin_Pct'), suffix='%', decimals=1)} · "
            f"TTM FCF {_fmt_num(sel_row.get('TTM_FCF_B'), prefix='$', suffix='B')} "
            f"(YoY {_fmt_signed_pct(sel_row.get('FCF_YoY_Pct'))}){zw_suffix}"
        )

    exp3_title = (
        f"03 차트·단기시점  ｜  200일선 {_fmt_signed_pct(sel_row.get('SMA_200_diff_pct'))} · "
        f"볼린저 %B {_fmt_num(sel_row.get('BB40_pct_b'), decimals=2)} · "
        f"{sel_short_timing.get('verdict_badge', '⚪ 중립 · 대기')}{zw_suffix}"
    )

    if st.session_state.get("rev_window_ctrl") not in ("30일 기준", "90일 기준"):
        st.session_state["rev_window_ctrl"] = "30일 기준"
    active_rev_win_pre = st.session_state.get("rev_window_ctrl", "30일 기준")
    v30_obj = sel_rev_data.get("verdict_30d") or {}
    v90_obj = sel_rev_data.get("verdict_90d") or {}
    active_v_pre = v90_obj if active_rev_win_pre == "90일 기준" else v30_obj

    _fy_periods = cons_data.get("periods") or []
    _best_fy = next((p for p in reversed(_fy_periods) if p.get("implied_price") is not None), None)
    if _best_fy and cons_data.get("can_estimate_price"):
        _fy_up = f" ({_fmt_signed_pct(_best_fy.get('upside_pct'))})" if _best_fy.get("upside_pct") is not None else ""
        _target_1line = f"{_best_fy.get('label', 'FY2')} 예상주가 ${_best_fy['implied_price']:,.2f}{_fy_up}"
    else:
        _target_1line = "예상주가 산출 보류"
    _rev_1line = str(active_v_pre.get("label") or v30_obj.get("label") or "컨센서스 점검")
    exp5_title = f"05 미래 실적·전망  ｜  {_target_1line} · {_rev_1line}{zw_suffix}"

    if news_items:
        _hl0 = str(news_items[0].get("title", "")).strip()
        _hl_short = (_hl0[:44] + "…") if len(_hl0) > 44 else _hl0
        exp6_title = f"06 최신 뉴스  ｜  수집 {len(news_items)}건 · 최근: {_hl_short}{zw_suffix}"
    else:
        exp6_title = f"06 최신 뉴스  ｜  수집 0건 · 최근 수집된 뉴스 헤드라인 없음{zw_suffix}"

    # -----------------------------------------------------------------------
    # [01 종합 판단] (Default: Expanded)
    # -----------------------------------------------------------------------
    with st.expander(exp1_title, expanded=True):
        j_left, j_right = st.columns([1.15, 1.0], gap="medium")

        with j_left:
            dd_52w = sel_row.get("High_52W_Drawdown_Pct")
            if pd.isna(dd_52w):
                dd_52w = sel_row.get("High_52W_DD_Pct")
            high_52w = sel_row.get("High_52W")
            vs_sp = sel_row.get("VS_SP500_1Y_Pct")
            ret_1y = sel_row.get("Return_1Y_Pct")
            sp_1y = sel_row.get("SP500_Return_1Y_Pct")

            ytd_cls = "txt-pos" if (pd.notna(ytd_v) and float(ytd_v) >= 0) else ("txt-neg" if pd.notna(ytd_v) else "")
            dd_cls = "txt-neg" if (pd.notna(dd_52w) and float(dd_52w) <= -10.0) else ("txt-pos" if (pd.notna(dd_52w) and float(dd_52w) >= -3.0) else "")
            vs_cls = "txt-pos" if (pd.notna(vs_sp) and float(vs_sp) >= 0) else ("txt-neg" if pd.notna(vs_sp) else "")

            tile_price = _tip_html(
                f'<span class="snap-tile"><span class="snap-lbl">현재가 (YTD)</span>'
                f'<span class="snap-val uv-num">{_fmt_num(sel_row.get("Close"), prefix="$")}</span>'
                f'<span class="snap-sub uv-num {ytd_cls}">YTD {_fmt_signed_pct(ytd_v)}</span></span>',
                "최근 일봉 종가와 연초 대비 수익률(YTD)입니다.",
                align="left",
                block=True,
                bottom=True,
            )
            tile_mcap = _tip_html(
                f'<span class="snap-tile"><span class="snap-lbl">시가총액</span>'
                f'<span class="snap-val uv-num">{_fmt_mcap_smart(sel_row.get("Market_Cap_B"))}</span>'
                f'<span class="snap-sub">{_esc_tip(sel_row.get("Index_Tag", "-"))} · #{int(sel_row["Rank"])}위</span></span>',
                "현재 시가총액과 소속 지수(S&amp;P 500/Nasdaq-100) 및 스크리너 내 종합 순위입니다.",
                align="center",
                block=True,
                bottom=True,
            )
            tile_52w = _tip_html(
                f'<span class="snap-tile"><span class="snap-lbl">52주 고점</span>'
                f'<span class="snap-val uv-num">{_fmt_num(high_52w, prefix="$")}</span>'
                f'<span class="snap-sub uv-num {dd_cls}">고점 대비 {_fmt_signed_pct(dd_52w)}</span></span>',
                "최근 252거래일 최고가 대비 현재 주가의 낙폭(%)입니다.",
                align="center",
                block=True,
            )
            vs_sub_txt = f"종목 {_fmt_signed_pct(ret_1y)} vs 시장 {_fmt_signed_pct(sp_1y)}" if pd.notna(vs_sp) else "데이터 집계 중"
            tile_vs = _tip_html(
                f'<span class="snap-tile"><span class="snap-lbl">VS S&amp;P 500 (1Y)</span>'
                f'<span class="snap-val uv-num {vs_cls}">{_fmt_num_signed(vs_sp, suffix="%p")}</span>'
                f'<span class="snap-sub uv-num">{_esc_tip(vs_sub_txt)}</span></span>',
                "최근 1년 종목 수익률에서 S&amp;P 500 수익률을 뺀 상대 초과수익률(%p)입니다.",
                align="right",
                block=True,
            )

            gauge_defs = [
                ("EARNINGS_WARNING", "실적하향주의", "pg-seg-red", "매출 역성장·마진 하락·선행 EPS 하향이 동반된 추천 제외 구간", "left"),
                ("OVERVALUED_HOT", "고평가·과열", "pg-seg-orange", "5년 중앙값 대비 할증(≤-15% 할인) 또는 단기 과열(BB%B ≥ 0.85) 구간", "center"),
                ("NEUTRAL_HOLD", "중립·보유", "pg-seg-gray", "적정 밸류에이션 밴드에서 순항 중인 보유·관망 구간", "center"),
                ("QUALITY_WATCH", "목표가 대기", "pg-seg-blue", "펀더멘털 55/80점 이상 우수·저평가이나 목표 매수가 미도달 구간", "center"),
                ("STRONG_BUY", "강력 분할매수", "pg-seg-green", "펀더멘털 55/80점 이상 &amp; 200일선 하회 &amp; BB(40,2) %B ≤ 0.15 도달", "right"),
            ]
            gauge_segs_html = ""
            for g_key, g_lbl, g_cls, g_tip, g_align in gauge_defs:
                act_cls = "pg-active" if active_bucket == g_key else ""
                seg_inner = f'<span class="pg-seg {g_cls} {act_cls}">{g_lbl}</span>'
                gauge_segs_html += _tip_html(seg_inner, f"<b>{g_lbl}</b><br/>{g_tip}", align=g_align, block=True)

            if is_buy_locked:
                det_alloc_pill = '<div class="lock-pill">🔒 1·2단계 거시 경보 — 권장 매수 금액: 신규 매수 보류 (0%)</div>'
            elif is_overheated:
                det_alloc_pill = '<div class="lock-pill" style="background:rgba(249,115,22,0.16);border-color:rgba(249,115,22,0.46);">🟠 시장 단기 과열 주의 — 목표 매수가 도달 전 추격 매수 자제</div>'
            else:
                det_alloc_pill = f'<div class="scale-pill" style="background:rgba(148,163,184,0.14);border-color:rgba(148,163,184,0.34);">💰 1·2단계 기준 목표 매수가 도달 시 권장 예산: {_esc_tip(scale_label)}</div>'

            auto_comment = generate_rule_based_commentary(sel_row, rev_data=sel_rev_data)
            comm_cls = "auto-comm-box comm-warn" if bool(sel_row.get("Is_Earnings_Warning", False)) else "auto-comm-box"
            sel_is_starred = selected_ticker in persistent_wl_set
            det_star_state = "on" if sel_is_starred else "off"

            sel_top5_tag = (
                '<span class="det-tag">👀 상시 저평가 우량 Top 5 선정</span>'
                if sel_row.get("Action_Signal") == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]
                else ""
            )
            det_weight_pill_html = (
                '<div style="text-align:right;margin-top:3px;"><span class="weight-adj-pill">⚖️ 가중치 환산 적용 중</span></div>'
                if sel_is_custom_w
                else ""
            )

            with st.container(key=f"det_summary_card_{selected_ticker}"):
                dh_info_col, dh_right_col = st.columns([1.32, 1.08], vertical_alignment="top")
                with dh_info_col:
                    _render_html(
                        f"""
                        <div>
                            <div class="det-ticker">{_esc_tip(selected_ticker)}</div>
                            <div class="det-company">{_esc_tip(sel_row.get('Company', selected_ticker))}</div>
                            <div class="det-meta-badges">
                                <span class="det-tag">{_esc_tip(sel_row.get('Sector', 'Unknown'))}</span>
                                <span class="det-tag">{track_kr}</span>
                                <span class="stage5-pill {st5_cls_sel}" style="margin-left:0;">{_esc_tip(st5_lbl_sel)}</span>
                                {sel_top5_tag}
                            </div>
                            {det_alloc_pill}
                        </div>
                        """
                    )
                with dh_right_col:
                    with st.container(
                        key=f"wlstar_{det_star_state}_detail_{selected_ticker}",
                        horizontal=True,
                        horizontal_alignment="right",
                    ):
                        st.button(
                            "★ 관심종목" if sel_is_starred else "☆ 관심종목 추가",
                            key=f"wl_btn_detail_{selected_ticker}",
                            on_click=toggle_watchlist_cb,
                            args=(selected_ticker,),
                            help="관심종목 해제" if sel_is_starred else "관심종목에 추가 (PC·모바일 영구 동기화)",
                            width="content",
                        )
                    _render_html(
                        f"""
                        <div style="margin-top:5px;">
                            <div class="det-score-big uv-num">{float(sel_row['Total_Score']):.1f} <span style="font-size:0.88rem;opacity:0.70;">/ 100점</span></div>
                            {det_weight_pill_html}
                            <div class="det-score-sub uv-num">종합 #{int(sel_row['Rank'])}위 · Q {float(sel_row['Quality_Score']):.1f}/{sel_q_max_s} · V {float(sel_row['Valuation_Score']):.1f}/{sel_v_max_s} · T {float(sel_row['Timing_Score']):.1f}/{sel_t_max_s}</div>
                        </div>
                        """
                    )

                _render_html(
                    f"""
                    <div class="snap-grid-4">{tile_price}{tile_mcap}{tile_52w}{tile_vs}</div>
                    <div class="pos-gauge-wrap">
                        <div class="pos-gauge-lbl">5단계 투자 위치 게이지</div>
                        <div class="pos-gauge-bar">{gauge_segs_html}</div>
                    </div>
                    <div class="{comm_cls}">
                        <div class="auto-comm-tag">💡 핵심 요약</div>
                        <div>{_esc_tip(auto_comment)}</div>
                    </div>
                    """
                )

        with j_right:
            q_val = float(sel_row["Quality_Score"])
            v_val = float(sel_row["Valuation_Score"])
            t_val = float(sel_row["Timing_Score"])

            bd_items = sel_row.get("Score_Breakdown")
            if not isinstance(bd_items, list) or len(bd_items) == 0:
                s_det = sel_row.get("Score_Details") if isinstance(sel_row.get("Score_Details"), dict) else {}
                bd_items = build_score_breakdown(
                    row=sel_row,
                    fin_track=is_fin_sel,
                    q_parts=s_det.get("quality", {}),
                    v_parts=s_det.get("valuation", {}),
                    t_parts=s_det.get("timing", {}),
                )

            bd_rows_html = ""
            for bd_idx, item in enumerate(bd_items):
                sc = float(item.get("score", 0.0))
                mx = float(item.get("max_score", 10.0))
                pct = max(0.0, min(100.0, (sc / mx * 100.0) if mx > 0.0 else 0.0))
                f_cls = "bd-fill-hi" if pct >= 70.0 else ("bd-fill-mid" if pct >= 40.0 else "bd-fill-low")
                mx_lbl = _fmt_max_pts(mx, 10.0)
                row_inner = (
                    f'<span class="bd-row">'
                    f'<span class="bd-name">{_esc_tip(item.get("label", ""))}</span>'
                    f'<span class="bd-raw uv-num">{_esc_tip(item.get("raw_text", ""))}</span>'
                    f'<span class="bd-pts-wrap">'
                    f'<span class="bd-pts-txt uv-num">{sc:.1f} / {mx_lbl}점</span>'
                    f'<span class="bd-track"><span class="bd-fill {f_cls}" style="display:block;width:{pct:.1f}%;"></span></span>'
                    f'</span>'
                    f'</span>'
                )
                tip_body = f"<b>[{_esc_tip(item.get('category_label', ''))}] {_esc_tip(item.get('label', ''))}</b><br/>{_esc_tip(item.get('rule_tip', ''))}"
                bd_rows_html += _tip_html(row_inner, tip_body, align="right", block=True, bottom=(bd_idx == 0))

            why_sub_html = (
                '<span class="weight-adj-pill">⚖️ 가중치 환산 적용 중</span>'
                if sel_is_custom_w
                else '<span class="uv-card-sub">각 줄 호버 시 채점 기준 표시</span>'
            )
            q_bar_w = min(100.0, (q_val / sel_q_max * 100.0) if sel_q_max > 0 else 0.0)
            v_bar_w = min(100.0, (v_val / sel_v_max * 100.0) if sel_v_max > 0 else 0.0)
            t_bar_w = min(100.0, (t_val / sel_t_max * 100.0) if sel_t_max > 0 else 0.0)

            _render_html(
                f"""
                <div class="uv-card" style="height:100%;">
                    <div class="uv-card-title">
                        <span>왜 이 점수인가 (세부 기여도 분해)</span>
                        {why_sub_html}
                    </div>
                    <div class="cat-bar-grid">
                        <div class="cat-bar-card">
                            <div class="cat-bar-top"><span>우량도</span><span class="uv-num">{q_val:.1f}/{sel_q_max_s}</span></div>
                            <div class="bd-track"><div class="bd-fill bd-fill-q" style="width:{q_bar_w:.1f}%;"></div></div>
                        </div>
                        <div class="cat-bar-card">
                            <div class="cat-bar-top"><span>저평가도</span><span class="uv-num">{v_val:.1f}/{sel_v_max_s}</span></div>
                            <div class="bd-track"><div class="bd-fill bd-fill-v" style="width:{v_bar_w:.1f}%;"></div></div>
                        </div>
                        <div class="cat-bar-card">
                            <div class="cat-bar-top"><span>목표가 근접도</span><span class="uv-num">{t_val:.1f}/{sel_t_max_s}</span></div>
                            <div class="bd-track"><div class="bd-fill bd-fill-t" style="width:{t_bar_w:.1f}%;"></div></div>
                        </div>
                    </div>
                    <div class="bd-list">{bd_rows_html}</div>
                </div>
                """
            )

    # -----------------------------------------------------------------------
    # [02 가치 · 퀄리티] (Default: Collapsed)
    # -----------------------------------------------------------------------
    with st.expander(exp2_title, expanded=is_expand_all):
        def _mq_tile(
            label: str,
            val_str: str,
            tip_txt: str,
            tone: str = "",
            align: str = "center",
            bottom: bool = False,
        ) -> str:
            t_cls = f"mq-tile-{tone}" if tone in ("good", "warn", "bad") else ""
            inner = (
                f'<span class="mq-tile {t_cls}">'
                f'<span class="mq-lbl">{_esc_tip(label)}</span>'
                f'<span class="mq-val uv-num">{_esc_tip(val_str)}</span>'
                f'</span>'
            )
            return _tip_html(inner, tip_txt, align=align, block=True, bottom=bottom)

        vq_left, vq_right = st.columns(2, gap="medium")

        with vq_left:
            per_curr_v = sel_row.get("Current_PER")
            fwd_pe_v = sel_row.get("Fwd_PER")
            per_5y_v = sel_row.get("PER_5Y_Median")
            per_disc_v = sel_row.get("PER_5Y_Discount_Pct")
            pbr_curr_v = sel_row.get("Current_PBR")
            pbr_5y_v = sel_row.get("PBR_5Y_Median")
            pbr_disc_v = sel_row.get("PBR_5Y_Discount_Pct")
            ev_curr_v = sel_row.get("Current_EV_EBITDA")
            ev_5y_v = sel_row.get("EV_EBITDA_5Y_Median")
            ev_disc_v = sel_row.get("EV_EBITDA_5Y_Discount_Pct")
            pfcf_v = sel_row.get("Current_PFCF")
            peg_v = sel_row.get("Fwd_PEG")

            if is_fin_sel:
                hero_cls = "val-hero-good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) >= 5.0) else ("val-hero-bad" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) <= -10.0) else "")
                hero_top_lbl = "금융주 핵심 · 현재 PBR vs 5년 중앙값 PBR"
                hero_pair = f"{_fmt_num(pbr_curr_v, suffix='x')} vs {_fmt_num(pbr_5y_v, suffix='x')}"
                hero_badge_txt = f"5Y PBR 할인율 {_fmt_signed_pct(pbr_disc_v)}"
                val_tiles = [
                    _mq_tile("현재 PBR", _fmt_num(pbr_curr_v, suffix="x"), "현재 주가순자산비율(금융주 핵심 멀티플)", "good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) > 0) else "", "left", bottom=True),
                    _mq_tile("5Y 중앙값 PBR", _fmt_num(pbr_5y_v, suffix="x"), "최근 5년 PBR 중앙값 기준선", "", "center", bottom=True),
                    _mq_tile("1Y 중앙값 PBR", _fmt_num(sel_row.get("PBR_1Y_Median"), suffix="x"), "최근 1년 PBR 중앙값 기준선", "", "center", bottom=True),
                    _mq_tile("5Y PBR 할인율", _fmt_signed_pct(pbr_disc_v), "양수(+)는 5년 평균보다 저렴한 할인 구간", "good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) >= 5) else ("bad" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) <= -10) else ""), "right", bottom=True),
                    _mq_tile("Trailing PER", _fmt_num(per_curr_v, suffix="x", decimals=1), "최근 12개월(TTM) 실적 기준 PER", "", "left"),
                    _mq_tile("Forward PER", _fmt_num(fwd_pe_v, suffix="x", decimals=1), "향후 12개월 예상 실적 기준 선행 PER", "good" if (pd.notna(fwd_pe_v) and pd.notna(per_curr_v) and float(fwd_pe_v) < float(per_curr_v)) else "", "center"),
                    _mq_tile("5Y 중앙값 PER", _fmt_num(per_5y_v, suffix="x", decimals=1), "최근 5년 PER 중앙값 (예상 주가 기준 멀티플)", "", "center"),
                    _mq_tile("배당수익률", _fmt_num(sel_row.get("Dividend_Pct"), suffix="%", decimals=2), "현재 주가 대비 연간 예상 배당수익률", "good" if (pd.notna(sel_row.get("Dividend_Pct")) and float(sel_row.get("Dividend_Pct")) >= 2.0) else "", "right"),
                ]
            else:
                hero_cls = "val-hero-good" if (pd.notna(per_disc_v) and float(per_disc_v) >= 5.0) else ("val-hero-bad" if (pd.notna(per_disc_v) and float(per_disc_v) <= -15.0) else "")
                hero_top_lbl = "현재 Forward PER vs 5년 중앙값 PER"
                hero_pair = f"{_fmt_num(fwd_pe_v, suffix='x', decimals=1)} vs {_fmt_num(per_5y_v, suffix='x', decimals=1)}"
                hero_badge_txt = f"5Y PER 할인율 {_fmt_signed_pct(per_disc_v)}"
                val_tiles = [
                    _mq_tile("Trailing PER", _fmt_num(per_curr_v, suffix="x", decimals=1), "최근 12개월(TTM) 순이익 기준 PER", "", "left", bottom=True),
                    _mq_tile("Forward PER", _fmt_num(fwd_pe_v, suffix="x", decimals=1), "향후 12개월 예상 이익 기준 선행 PER", "good" if (pd.notna(fwd_pe_v) and pd.notna(per_5y_v) and float(fwd_pe_v) < float(per_5y_v)) else "", "center", bottom=True),
                    _mq_tile("5Y 중앙값 PER", _fmt_num(per_5y_v, suffix="x", decimals=1), "최근 5년 TTM PER 중앙값 (장기 적정 배수 기준)", "", "center", bottom=True),
                    _mq_tile("1Y 중앙값 PER", _fmt_num(sel_row.get("PER_1Y_Median"), suffix="x", decimals=1), "최근 1년 TTM PER 중앙값", "", "right", bottom=True),
                    _mq_tile("EV/EBITDA", _fmt_num(ev_curr_v, suffix="x", decimals=1), "기업가치(EV) 대비 현금영업이익(EBITDA) 배수", "good" if (pd.notna(ev_disc_v) and float(ev_disc_v) >= 5) else ("bad" if (pd.notna(ev_disc_v) and float(ev_disc_v) <= -15) else ""), "left"),
                    _mq_tile("5Y EV/EBITDA 중앙", _fmt_num(ev_5y_v, suffix="x", decimals=1), "최근 5년 EV/EBITDA 중앙값", "", "center"),
                    _mq_tile("P/FCF", _fmt_num(pfcf_v, suffix="x", decimals=1), "시가총액 대비 잉여현금흐름(FCF) 배수", "good" if (pd.notna(pfcf_v) and 0 < float(pfcf_v) <= 22.0) else "", "center"),
                    _mq_tile("PEG", _fmt_num(peg_v, decimals=2), "선행 PER / 향후 5년 EPS 성장률 (1.5 이하 우수)", "good" if (pd.notna(peg_v) and 0 < float(peg_v) <= 1.5) else ("bad" if (pd.notna(peg_v) and float(peg_v) > 2.8) else ""), "right"),
                ]

            _render_html(
                f"""
                <div class="uv-card" style="height:100%;">
                    <div class="uv-card-title">
                        <span>밸류에이션 (역사적 할인 여부)</span>
                        <span class="uv-card-sub">{'금융 PBR 중심' if is_fin_sel else 'PER · EV/EBITDA · FCF'}</span>
                    </div>
                    <div class="val-hero {hero_cls}">
                        <div>
                            <div class="val-hero-lbl">{hero_top_lbl}</div>
                            <div class="val-hero-pair uv-num">{hero_pair}</div>
                        </div>
                        <div class="val-hero-badge uv-num">{hero_badge_txt}</div>
                    </div>
                    <div class="mq-grid-4">{''.join(val_tiles)}</div>
                </div>
                """
            )

        with vq_right:
            roe_v = sel_row.get("ROE_Pct")
            roic_v = sel_row.get("ROIC_Pct")
            roa_v = sel_row.get("ROA_Pct")
            gm_v = sel_row.get("Gross_Margin_Pct")
            om_v = sel_row.get("Oper_Margin_Pct")
            pm_v = sel_row.get("Profit_Margin_Pct")
            de_v = sel_row.get("Debt_Eq")
            cr_v = sel_row.get("Curr_Ratio")
            sh3_v = sel_row.get("Shares_3Y_Change_Pct")

            prof_tiles = [
                _mq_tile("ROE", _fmt_num(roe_v, suffix="%", decimals=1), "자기자본이익률 (일반 ≥15%, 금융 ≥12% 우수)", "good" if (pd.notna(roe_v) and float(roe_v) >= (12.0 if is_fin_sel else 15.0)) else ("bad" if (pd.notna(roe_v) and float(roe_v) < 8.0) else ""), "left", bottom=True),
                _mq_tile("ROIC", _fmt_num(roic_v, suffix="%", decimals=1), "투하자본이익률 (≥12% 우수 해자 기업)", "good" if (pd.notna(roic_v) and float(roic_v) >= 12.0) else "", "center", bottom=True),
                _mq_tile("ROA", _fmt_num(roa_v, suffix="%", decimals=2), "총자산이익률 (금융주 ≥1.0% 우량)", "good" if (pd.notna(roa_v) and float(roa_v) >= (1.0 if is_fin_sel else 8.0)) else "", "right", bottom=True),
                _mq_tile("Gross Margin", _fmt_num(gm_v, suffix="%", decimals=1), "매출총이익률 (일반기업 ≥40% 고마진)", "good" if (not is_fin_sel and pd.notna(gm_v) and float(gm_v) >= 40.0) else "", "left"),
                _mq_tile("Operating Margin", _fmt_num(om_v, suffix="%", decimals=1), "영업이익률 (일반기업 ≥20% 우수)", "good" if (not is_fin_sel and pd.notna(om_v) and float(om_v) >= 20.0) else ("bad" if (not is_fin_sel and pd.notna(om_v) and float(om_v) < 10.0) else ""), "center"),
                _mq_tile("Profit Margin", _fmt_num(pm_v, suffix="%", decimals=1), "순이익률 (일반 ≥10%, 금융 ≥15% 우수)", "good" if (pd.notna(pm_v) and float(pm_v) >= (15.0 if is_fin_sel else 10.0)) else ("bad" if (pd.notna(pm_v) and float(pm_v) < 5.0) else ""), "right"),
            ]
            health_tiles = [
                _mq_tile(
                    "Debt / Equity",
                    _fmt_num(de_v, suffix="x", decimals=2),
                    "총부채/자기자본 비율 (일반기업 ≤1.0x 양호, 금융주는 레버리지 특성상 참고용)",
                    "" if is_fin_sel else ("good" if (pd.notna(de_v) and float(de_v) <= 1.0) else ("warn" if (pd.notna(de_v) and float(de_v) <= 1.8) else ("bad" if pd.notna(de_v) else ""))),
                    "left",
                ),
                _mq_tile(
                    "Current Ratio",
                    _fmt_num(cr_v, suffix="x", decimals=2),
                    "유동비율 = 유동자산 / 유동부채 (≥1.2x 단기 유동성 양호)",
                    "" if is_fin_sel else ("good" if (pd.notna(cr_v) and float(cr_v) >= 1.2) else ("warn" if (pd.notna(cr_v) and float(cr_v) < 0.9) else "")),
                    "center",
                ),
                _mq_tile(
                    "3Y 발행주식수 변화",
                    _fmt_signed_pct(sh3_v, decimals=1),
                    "최근 3년간 희석 발행주식수 순변화율 (음수 - = 자사주 소각으로 주당 가치 상승)",
                    "good" if (pd.notna(sh3_v) and float(sh3_v) < 0.0) else ("bad" if (pd.notna(sh3_v) and float(sh3_v) > 3.0) else ""),
                    "right",
                ),
            ]

            _render_html(
                f"""
                <div class="uv-card" style="height:100%;">
                    <div class="uv-card-title">
                        <span>퀄리티 · 재무건전성</span>
                        <span class="uv-card-sub">수익성(6) · 재무 체력(3)</span>
                    </div>
                    <div class="mq-sub-lbl" style="margin-top:0;">수익성 지표</div>
                    <div class="mq-grid-3">{''.join(prof_tiles)}</div>
                    <div class="mq-sub-lbl">재무건전성 · 주주환원</div>
                    <div class="mq-grid-3">{''.join(health_tiles)}</div>
                </div>
                """
            )

    # -----------------------------------------------------------------------
    # [03 핵심 차트 3종 & 단기 차트 시점 요약] (Default: Collapsed)
    # -----------------------------------------------------------------------
    with st.expander(exp3_title, expanded=is_expand_all):
        c_hdr_col, c_yr_col = st.columns([3.4, 1.0], vertical_alignment="center")
        with c_hdr_col:
            st.caption("실적 3단계 추세 · 5년/1년 밸류에이션 밴드 · 목표 매수가(200일선·볼린저 40,2 하단) 및 단기 진입 타이밍 점검")
        with c_yr_col:
            candle_years = st.selectbox(
                "목표 매수가 차트 기간",
                options=[2, 3, 5, 1],
                index=1,
                format_func=lambda y: f"최근 {y}년 일봉",
                label_visibility="collapsed",
            )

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
        st.plotly_chart(fig_earnings, width="stretch", config={"responsive": True}, key=f"chart_earn_{selected_ticker}")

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
        st.plotly_chart(fig_valuation, width="stretch", config={"responsive": True}, key=f"chart_val_{selected_ticker}")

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
        st.plotly_chart(fig_tech, width="stretch", config={"responsive": True}, key=f"chart_tech_{selected_ticker}_{candle_years}")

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

        _bb20_lbl = _tip_html(
            "단기 볼린저 밴드(20,2) %B ⓘ",
            "20일 기준 단기 변동성 밴드 내 주가 위치입니다. 0.0 이하 과매도, 0.95 이상 단기 과열을 뜻합니다.",
            align="left",
        )
        _rsi_lbl = _tip_html(
            "종목 RSI(14) ⓘ",
            "개별 종목의 14일 상대강도지수입니다. 35 이하 과매도권, 70 이상 단기 과열권으로 해석합니다.",
            align="center",
        )
        _macd_lbl = _tip_html(
            "MACD(12,26,9) 히스토그램 ⓘ",
            "단기·장기 지수이동평균 간 차이의 추세 가속도입니다. 음수 축소는 하락 둔화, 음수 확대는 하락 가속 신호입니다.",
            align="center",
        )
        _vol_lbl = _tip_html(
            "거래량 (20일 평균 대비) ⓘ",
            "최근 20거래일 평균 거래량 대비 배수입니다. 1.5x 이상 음봉은 강한 매도 압력, 양봉은 매수 유입을 뜻합니다.",
            align="right",
        )
        _render_html(
            f"""
            <div class="st-timing-wrap">
                <div class="st-timing-head">
                    <span>⏱️ 단기 차트 시점 요약 — 오늘 진입 vs 대기 점검</span>
                    {dday_html}
                </div>
                <div class="st-timing-bar {st_bar_cls}">
                    <div>
                        <span class="st-verdict-badge">{_esc_tip(sel_short_timing.get('verdict_badge', '⚪ 중립 · 대기'))}</span>
                        <span>{_esc_tip(sel_short_timing.get('verdict_message', ''))}</span>
                    </div>
                </div>
                <div class="st-mini-grid">
                    <div class="st-mini-cell">
                        <div class="st-mini-label">{_bb20_lbl}</div>
                        <div class="st-mini-val">{_esc_tip(bb20_val_str)}</div>
                        <div class="st-mini-sub">{_esc_tip(st_ind.get('ma_position_label', '-'))}</div>
                    </div>
                    <div class="st-mini-cell">
                        <div class="st-mini-label">{_rsi_lbl}</div>
                        <div class="st-mini-val">{_esc_tip(rsi_val_str)}</div>
                        <div class="st-mini-sub">5일선 {_fmt_num(st_ind.get('sma5'), prefix='$')} · 20일선 {_fmt_num(st_ind.get('sma20'), prefix='$')}</div>
                    </div>
                    <div class="st-mini-cell">
                        <div class="st-mini-label">{_macd_lbl}</div>
                        <div class="st-mini-val">{_esc_tip(macd_val_str)}</div>
                        <div class="st-mini-sub">최근 히스토그램: {_esc_tip(macd_hist_str)}</div>
                    </div>
                    <div class="st-mini-cell">
                        <div class="st-mini-label">{_vol_lbl}</div>
                        <div class="st-mini-val">{_esc_tip(vol_val_str)}</div>
                        <div class="st-mini-sub">최근 종가 {_fmt_num(st_ind.get('close'), prefix='$')}</div>
                    </div>
                </div>
            </div>
            """
        )

    # -----------------------------------------------------------------------
    # [04 재무제표 — 표 항목 클릭 연동 차트] (Default: Collapsed)
    # -----------------------------------------------------------------------
    with st.expander(exp4_title, expanded=is_expand_all):
        fin_p_col, fin_s_col, _fin_spacer = st.columns([1.45, 1.45, 1.1], vertical_alignment="center")
        with fin_p_col:
            fin_period_label = st.segmented_control(
                "재무제표 기간",
                options=["연간 (5Y+TTM)", "분기별"],
                default="연간 (5Y+TTM)",
                key="fin_period_ctrl",
                required=True,
                label_visibility="collapsed",
            ) or "연간 (5Y+TTM)"
        with fin_s_col:
            fin_stmt_label = st.segmented_control(
                "재무제표 구분",
                options=["손익계산서", "현금흐름표"],
                default="손익계산서",
                key="fin_stmt_ctrl",
                required=True,
                label_visibility="collapsed",
            ) or "손익계산서"
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        period_key = "annual" if "연간" in fin_period_label else "quarterly"
        stmt_key = "income" if "손익" in fin_stmt_label else "cashflow"
        stmt_bundle = fin_tables.get(period_key, {}).get(stmt_key, {})
        fin_disp_df = stmt_bundle.get("display_df", pd.DataFrame())
        fin_rows_meta = list(stmt_bundle.get("rows") or [])
        fin_cols_list = list(stmt_bundle.get("columns") or [])
        metric_names = [str(r["metric"]) for r in fin_rows_meta]

        if not fin_tables.get("available") or fin_disp_df.empty or not metric_names:
            _render_html(
                '<div class="uv-card"><div class="auto-comm-box">해당 종목의 재무제표 시계열 데이터를 불러오지 못했습니다. 사이드바 새로고침을 시도해 주세요.</div></div>'
            )
        else:
            fin_ctx_token = (selected_ticker, period_key, stmt_key)
            if st.session_state.get("_fin_ctx_token") != fin_ctx_token:
                st.session_state["_fin_ctx_token"] = fin_ctx_token
                st.session_state["_fin_last_row_sel"] = None

            pills_key = f"fin_pills_{selected_ticker}_{period_key}_{stmt_key}"
            if st.session_state.get("fin_selected_metric") not in metric_names:
                st.session_state["fin_selected_metric"] = metric_names[0]
            if st.session_state.get(pills_key) not in metric_names:
                st.session_state[pills_key] = st.session_state["fin_selected_metric"]

            def _on_fin_pill_change() -> None:
                picked_p = st.session_state.get(pills_key)
                if picked_p in metric_names:
                    st.session_state["fin_selected_metric"] = picked_p
                    st.session_state["_fin_df_nonce"] = int(st.session_state.get("_fin_df_nonce", 0)) + 1
                    st.session_state["_fin_last_row_sel"] = None

            df_nonce = int(st.session_state.get("_fin_df_nonce", 0))
            df_key = f"fin_tbl_{selected_ticker}_{period_key}_{stmt_key}_{df_nonce}"
            active_metric_pre = str(st.session_state["fin_selected_metric"])

            fin_left, fin_right = st.columns([0.62, 0.38], gap="medium")
            with fin_left:
                def _style_fin_row(row_vals: pd.Series) -> list[str]:
                    if str(row_vals.get("항목", "")) == active_metric_pre:
                        return ["background-color: rgba(59, 130, 246, 0.14); font-weight: 700;"] * len(row_vals)
                    return [""] * len(row_vals)

                fin_styled = fin_disp_df.style.apply(_style_fin_row, axis=1)
                fin_col_cfg = {
                    "항목": st.column_config.TextColumn("항목", width="medium", help="행 클릭 시 우측 막대 차트가 해당 항목 추세로 전환됩니다."),
                }
                for c_lbl in fin_cols_list:
                    fin_col_cfg[c_lbl] = st.column_config.TextColumn(c_lbl, help="단위: $B(십억달러) / $M(백만달러) / %(전년비 성장률) / $(희석 EPS)")

                fin_tbl_height = max(150, min(330, 42 + 35 * len(fin_disp_df)))
                fin_ev = st.dataframe(
                    fin_styled,
                    column_config=fin_col_cfg,
                    width="stretch",
                    height=fin_tbl_height,
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key=df_key,
                )
                st.caption(
                    f"💡 왼쪽 표 맨 앞 체크박스(행 선택)를 클릭하거나, 오른쪽 알약 칩을 누르면 차트가 바뀝니다. &nbsp;·&nbsp; 출처: `{fin_tables.get('source', 'N/A')}`"
                    + (" &nbsp;·&nbsp; *순수 금융주는 Gross Profit/EBITDA 생략*" if is_fin_sel and stmt_key == "income" else "")
                )

            clicked_rows: list[int] = []
            try:
                clicked_rows = list(fin_ev.selection.rows or [])
            except Exception:
                clicked_rows = []
            if clicked_rows:
                r_idx = int(clicked_rows[0])
                row_sig = (df_key, r_idx)
                if 0 <= r_idx < len(metric_names) and st.session_state.get("_fin_last_row_sel") != row_sig:
                    picked_from_row = metric_names[r_idx]
                    st.session_state["_fin_last_row_sel"] = row_sig
                    st.session_state["fin_selected_metric"] = picked_from_row
                    st.session_state[pills_key] = picked_from_row

            with fin_right:
                chosen_metric = st.pills(
                    "차트 항목 빠른 선택",
                    options=metric_names,
                    key=pills_key,
                    required=True,
                    wrap=True,
                    on_change=_on_fin_pill_change,
                    label_visibility="collapsed",
                ) or st.session_state["fin_selected_metric"]
                st.session_state["fin_selected_metric"] = chosen_metric

                target_meta = next((r for r in fin_rows_meta if r["metric"] == chosen_metric), fin_rows_meta[0])
                fig_fin_bar = build_financial_metric_bar_chart(
                    ticker=selected_ticker,
                    metric_row=target_meta,
                    columns=fin_cols_list,
                    period_label=f"{fin_period_label} · {fin_stmt_label}",
                )
                st.plotly_chart(
                    fig_fin_bar,
                    width="stretch",
                    config={"responsive": True},
                    key=f"chart_fin_{selected_ticker}_{period_key}_{stmt_key}_{chosen_metric}",
                )

    # -----------------------------------------------------------------------
    # [05 미래 실적·전망] (Default: Collapsed)
    # -----------------------------------------------------------------------
    with st.expander(exp5_title, expanded=is_expand_all):
        c_base_m = cons_data.get("base_multiple")
        c_raw_m = cons_data.get("raw_per_5y_median")
        c_capped = bool(cons_data.get("is_capped_at_45", False))
        c_fx_conv = bool(cons_data.get("fx_converted", False))
        c_src_ccy = str(cons_data.get("source_currency") or "USD")
        c_adr_scale = float(cons_data.get("adr_scale_applied") or 1.0)

        pills_html = ""
        if c_base_m is not None:
            if c_capped:
                pills_html += f'<span class="cons-pill cons-pill-cap uv-num">기준 멀티플: {c_base_m:.1f}x (원본 5Y 중앙 {c_raw_m:.1f}x → 45배 상한 캡 적용)</span>'
            else:
                pills_html += f'<span class="cons-pill uv-num">기준 멀티플: {c_base_m:.1f}x (5Y 중앙값 PER)</span>'
        if c_fx_conv:
            pills_html += f'<span class="cons-pill uv-num">{c_src_ccy} → USD 환산 적용</span>'
        if c_adr_scale != 1.0:
            pills_html += f'<span class="cons-pill uv-num">ADR 주당 비율 보정(×{c_adr_scale:g})</span>'

        upside_candidates = [
            float(p["upside_pct"])
            for p in (cons_data.get("periods") or [])
            if p.get("upside_pct") is not None and pd.notna(p.get("upside_pct"))
        ]
        max_upside_pct = max(upside_candidates) if upside_candidates else None
        is_rev_red = (str(v30_obj.get("tone", "")) == "RED") or (str(active_v_pre.get("tone", "")) == "RED")
        is_rev_ahead = (str(v30_obj.get("code", "")) == "PRICE_AHEAD_OF_EST") or (
            str(active_v_pre.get("code", "")) == "PRICE_AHEAD_OF_EST"
        )
        has_lag_warn = bool(sel_rev_data.get("lag_warning", False))
        raw_dp5 = sel_rev_data.get("delta_p_5d_pct")
        dp5_num = float(raw_dp5) if (raw_dp5 is not None and pd.notna(raw_dp5)) else None

        horizon_notice_html = ""
        if is_rev_red:
            horizon_notice_html = (
                '<div class="cons-caution-box">'
                "※ 최근 이익 추정치 하향 구간이므로 컨센서스 기반 예상 주가가 추가 조정될 수 있습니다."
                "</div>"
            )
        elif has_lag_warn and dp5_num is not None and dp5_num <= -8.0:
            horizon_notice_html = (
                '<div class="cons-bridge-box">'
                f"※ 최근 5거래일 주가 급락({dp5_num:+.1f}%) 직후로 최신 악재가 아직 애널리스트 추정치에 반영되지 않았을 시차(3~10일) 가능성이 있습니다."
                "</div>"
            )
        elif has_lag_warn and dp5_num is not None and dp5_num >= 8.0:
            horizon_notice_html = (
                '<div class="cons-neutral-box">'
                f"※ 최근 5거래일 주가 급변동({dp5_num:+.1f}%) 구간입니다 — 직전 뉴스·가이던스 이슈의 컨센서스 반영 시차를 함께 확인하세요."
                "</div>"
            )
        elif max_upside_pct is not None and max_upside_pct >= 10.0 and is_rev_ahead:
            horizon_notice_html = (
                '<div class="cons-bridge-box">'
                "※ 5년 중앙값 멀티플 대비 장기 여력은 남아 있으나, 최근 단기 주가가 추정치 상향 없이 빠르게 반등한 구간입니다."
                "</div>"
            )

        if cons_data.get("can_estimate_price"):
            cons_left, cons_right = st.columns([1.48, 1.0], gap="medium")
            with cons_left:
                tbody_html = ""
                for p_row in cons_data.get("periods", []):
                    rev_txt = f"${p_row['revenue_b']:,.2f}B" if p_row.get("revenue_b") is not None else "N/A"
                    rg_v = p_row.get("rev_growth_pct")
                    rg_txt = _fmt_signed_pct(rg_v) if rg_v is not None else "N/A"
                    rg_cls = "txt-pos" if (rg_v is not None and float(rg_v) >= 0) else ("txt-neg" if rg_v is not None else "")
                    eps_txt = f"${p_row['eps_usd']:,.2f}" if p_row.get("eps_usd") is not None else "N/A"
                    eg_v = p_row.get("eps_growth_pct")
                    eg_txt = _fmt_signed_pct(eg_v) if eg_v is not None else "N/A"
                    eg_cls = "txt-pos" if (eg_v is not None and float(eg_v) >= 0) else ("txt-neg" if eg_v is not None else "")
                    ip_txt = f"${p_row['implied_price']:,.2f}" if p_row.get("implied_price") is not None else "산출 생략"
                    up_v = p_row.get("upside_pct")
                    up_cls = "txt-pos" if (up_v is not None and float(up_v) >= 0) else ("txt-neg" if up_v is not None else "")
                    up_txt = _fmt_signed_pct(up_v) if up_v is not None else "N/A"
                    tbody_html += (
                        f"<tr>"
                        f"<td>{_esc_tip(p_row.get('label', ''))}</td>"
                        f"<td class='uv-num'><b>{rev_txt}</b><br/><span class='{rg_cls}' style='font-size:0.70rem;opacity:0.86;'>({rg_txt})</span></td>"
                        f"<td class='uv-num'><b>{eps_txt}</b><br/><span class='{eg_cls}' style='font-size:0.70rem;opacity:0.86;'>({eg_txt})</span></td>"
                        f"<td class='uv-num'><b>{ip_txt}</b></td>"
                        f"<td class='uv-num {up_cls}'><b>{up_txt}</b></td>"
                        f"</tr>"
                    )
                _render_html(
                    f"""
                    <div class="uv-card uv-card-clip" style="height:100%;">
                        <div class="uv-card-title">
                            <span>컨센서스 기반 예상 주가 ({_esc_tip(selected_ticker)})</span>
                            <span class="uv-card-sub">현재가 {_fmt_num(cons_data.get('current_price'), prefix='$')}</span>
                        </div>
                        <div class="cons-meta-row">{pills_html}</div>
                        <div class="cons-table-wrap">
                            <table class="cons-table">
                                <thead>
                                    <tr>
                                        <th>구분</th>
                                        <th>예상 매출 (성장률)</th>
                                        <th>예상 EPS (성장률)</th>
                                        <th>예상 주가</th>
                                        <th>기대 상승률</th>
                                    </tr>
                                </thead>
                                <tbody>{tbody_html}</tbody>
                            </table>
                        </div>
                        {horizon_notice_html}
                        <div class="cons-footnote">※ 과거 5년 중앙값 멀티플 회귀 및 애널리스트 컨센서스 EPS 달성을 가정한 단순 참고치입니다.</div>
                    </div>
                    """
                )
            with cons_right:
                fig_cons = build_consensus_target_chart(cons_data)
                st.plotly_chart(fig_cons, width="stretch", config={"responsive": True}, key=f"chart_cons_{selected_ticker}")
        else:
            skip_txt = cons_data.get("skip_reason") or "컨센서스 EPS 추정치 미제공(또는 적자 전망)으로 예상 주가 산출 생략"
            _render_html(
                f"""
                <div class="uv-card">
                    <div class="uv-card-title">
                        <span>컨센서스 기반 예상 주가 ({_esc_tip(selected_ticker)})</span>
                        <span class="uv-card-sub">산출 보류</span>
                    </div>
                    <div class="auto-comm-box">{_esc_tip(skip_txt)}</div>
                    {horizon_notice_html}
                    <div class="cons-footnote">※ 과거 5년 중앙값 멀티플 회귀 및 애널리스트 컨센서스 EPS 달성을 가정한 단순 참고치입니다.</div>
                </div>
                """
            )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        rev_hdr_col, rev_tog_col = st.columns([2.8, 1.1], vertical_alignment="center")
        with rev_hdr_col:
            _render_html(
                '<div class="uv-card-title" style="margin-bottom:2px;">'
                '<span>📉 주가 급등락 vs 미래 실적(추정 EPS·매출) 변동 괴리 진단</span>'
                '<span class="uv-card-sub">달력 일수 기준 주가 · 컨센서스 EPS 7분류 정합성 판정</span>'
                '</div>'
            )
        with rev_tog_col:
            rev_win_choice = st.segmented_control(
                "괴리 판정 기간",
                options=["30일 기준", "90일 기준"],
                key="rev_window_ctrl",
                required=True,
                label_visibility="collapsed",
            ) or "30일 기준"

        if not sel_rev_data.get("available"):
            rev_skip_msg = sel_rev_data.get("skip_reason") or "컨센서스 추정치 이력 미제공으로 괴리율 산출을 생략합니다."
            _render_html(
                f'<div class="uv-card"><div class="auto-comm-box">{_esc_tip(rev_skip_msg)}</div></div>'
            )
        else:
            is_90_mode = rev_win_choice == "90일 기준"
            win_days_num = 90 if is_90_mode else 30
            active_v = v90_obj if is_90_mode else v30_obj
            v_tone = str(active_v.get("tone", "NEUTRAL")).upper()
            tone_cls_map = {
                "RED": "rev-tone-red",
                "GREEN": "rev-tone-green",
                "ORANGE": "rev-tone-orange",
                "BLUE": "rev-tone-blue",
                "YELLOW": "rev-tone-yellow",
                "NEUTRAL": "rev-tone-neutral",
            }
            v_bar_cls = tone_cls_map.get(v_tone, "rev-tone-neutral")

            verdict_tip_html = _tip_html(
                f'<span class="rev-verdict-title">{_esc_tip(active_v.get("label", ""))} ⓘ</span>',
                f"<b>[{win_days_num}일 괴리 판정 기준]</b><br/>{active_v.get('rule_tip', '')}",
                align="left",
                bottom=True,
            )

            dp5_val = sel_rev_data.get("delta_p_5d_pct")
            if has_lag_warn and dp5_val is not None:
                lag_pill_html = _tip_html(
                    f'<span class="rev-lag-pill">⚡ 최근 5거래일 주가 {float(dp5_val):+.1f}% 급변동 · 반영 시차 주의</span>',
                    "최근 5거래일 주가 등락폭이 ±8% 이상일 때는 증권사 애널리스트의 실적 추정치 수정이 수일~2주 뒤늦게 반영될 수 있으므로 시차를 감안해 해석하세요.",
                    align="right",
                    bottom=True,
                )
            else:
                lag_pill_html = ""

            dp_win = active_v.get("delta_price_pct")
            de_win_pct = active_v.get("delta_eps_pct")
            de_win_disp = str(active_v.get("delta_eps_display", "N/A"))
            dp_cls = "txt-pos" if (dp_win is not None and float(dp_win) > 0) else ("txt-neg" if (dp_win is not None and float(dp_win) < 0) else "")
            de_cls = (
                "txt-pos"
                if (de_win_pct is not None and float(de_win_pct) > 0) or ("흑자전환" in de_win_disp)
                else ("txt-neg" if (de_win_pct is not None and float(de_win_pct) < 0) or ("적자전환" in de_win_disp) else "")
            )

            p_lbl = str(sel_rev_data.get("primary_period_label") or "FY2 (내년)")
            p_eps_now = sel_rev_data.get("primary_eps_current")
            rev_sum = sel_rev_data.get("revisions_summary") or {}
            imp_pe = sel_rev_data.get("implied_fwd_pe")

            kpi_1 = _tip_html(
                f'<span class="rev-kpi-tile">'
                f'<span class="rev-kpi-lbl">최근 {win_days_num}일 주가 변화율</span>'
                f'<span class="rev-kpi-val {dp_cls}">{_fmt_signed_pct(dp_win)}</span>'
                f'<span class="rev-kpi-sub">현재가 {_fmt_num(sel_rev_data.get("current_price"), prefix="$")} ({_esc_tip(sel_rev_data.get("t0_date") or "-")})</span>'
                f'</span>',
                f"달력 {win_days_num}일 전(당일 또는 직전 거래일 종가) 대비 현재 종가 변화율입니다.",
                align="left",
                block=True,
            )
            kpi_2 = _tip_html(
                f'<span class="rev-kpi-tile">'
                f'<span class="rev-kpi-lbl">최근 {win_days_num}일 {_esc_tip(p_lbl)} EPS 수정</span>'
                f'<span class="rev-kpi-val {de_cls}">{_esc_tip(de_win_disp)}</span>'
                f'<span class="rev-kpi-sub">현재 컨센서스 EPS {_fmt_num(p_eps_now, prefix="$")}</span>'
                f'</span>',
                f"달력 {win_days_num}일 전 컨센서스 대비 현재 {_esc_tip(p_lbl)} 추정 EPS 변화율입니다 (분모 절대값 기준, 적자·부호 전환 시 별도 표기).",
                align="center",
                block=True,
            )
            kpi_3 = _tip_html(
                f'<span class="rev-kpi-tile">'
                f'<span class="rev-kpi-lbl">최근 30일 애널리스트 EPS 수정</span>'
                f'<span class="rev-kpi-val">상향 {int(rev_sum.get("up30", 0))} · 하향 {int(rev_sum.get("down30", 0))}</span>'
                f'<span class="rev-kpi-sub">총 {int(rev_sum.get("tot30", 0))}건 · 하향 비중 {_esc_tip(rev_sum.get("down_ratio_pct_str", "0%"))}</span>'
                f'</span>',
                "최근 30일 동안 애널리스트들이 해당 연도 EPS 추정치를 상향/하향 조정한 건수와 하향 비율입니다 (3건 이상 &amp; 하향 70% 이상 시 경계).",
                align="center",
                block=True,
            )
            pe_vs_5y_sub = f"5Y 중앙값 PER {_fmt_num(c_raw_m, suffix='x', decimals=1)}" if c_raw_m is not None else "선행 이익 대비 배수"
            kpi_4 = _tip_html(
                f'<span class="rev-kpi-tile">'
                f'<span class="rev-kpi-lbl">내재 선행 PER ({_esc_tip(p_lbl)})</span>'
                f'<span class="rev-kpi-val">{_fmt_num(imp_pe, suffix="x", decimals=1)}</span>'
                f'<span class="rev-kpi-sub">{_esc_tip(pe_vs_5y_sub)}</span>'
                f'</span>',
                f"현재 주가를 {_esc_tip(p_lbl)} 컨센서스 EPS로 나눈 내재 선행 주가수익비율입니다.",
                align="right",
                block=True,
            )

            _render_html(
                f"""
                <div class="uv-card">
                    <div class="rev-verdict-bar {v_bar_cls}">
                        <div>{verdict_tip_html}</div>
                        <div>{lag_pill_html}</div>
                    </div>
                    <div class="rev-kpi-grid">{kpi_1}{kpi_2}{kpi_3}{kpi_4}</div>
                </div>
                """
            )

            c90_info = sel_rev_data.get("chart_90d") or {}
            if c90_info.get("rev_history_ready"):
                show_rev_curve = st.toggle(
                    "📊 일일 누적 추정 매출 변화율(%) 선 함께 보기 (회계연도 전환 자동 보정)",
                    value=True,
                    key=f"show_rev_curve_{selected_ticker}",
                )
            else:
                show_rev_curve = False
                acc_days = int(c90_info.get("rev_trading_days") or 0)
                st.caption(
                    f"📊 추정 매출 변화율 추세선: 일일 컨센서스 스냅샷 누적 중 (현재 **{acc_days}/14 거래일** — 14거래일 이상 누적 시 차트에 자동 활성화)"
                )

            fig_rev_90d = build_price_vs_estimate_90d_chart(
                ticker=selected_ticker,
                rev_data=sel_rev_data,
                show_rev_line=bool(show_rev_curve),
            )
            st.plotly_chart(
                fig_rev_90d,
                width="stretch",
                config={"responsive": True},
                key=f"chart_rev90_{selected_ticker}_{int(bool(show_rev_curve))}",
            )

            rows_4 = sel_rev_data.get("consensus_rows_4") or []
            if rows_4:
                tbl_records: list[dict[str, Any]] = []
                for r4 in rows_4:
                    rev_b_v = r4.get("revenue_b")
                    eps_u_v = r4.get("eps_usd")
                    eps_l_v = r4.get("eps_low_usd")
                    eps_h_v = r4.get("eps_high_usd")
                    eps_range_str = f"${eps_l_v:,.2f} ~ ${eps_h_v:,.2f}" if (eps_l_v is not None and eps_h_v is not None) else "-"
                    tbl_records.append(
                        {
                            "구분": r4.get("label", ""),
                            "예상 매출": f"${rev_b_v:,.2f}B" if rev_b_v is not None else "-",
                            "매출 성장률": _fmt_signed_pct(r4.get("rev_growth_pct")) if r4.get("rev_growth_pct") is not None else "-",
                            "예상 EPS": f"${eps_u_v:,.2f}" if eps_u_v is not None else "-",
                            "EPS 추정 범위": eps_range_str,
                            "EPS 성장률": _fmt_signed_pct(r4.get("eps_growth_pct")) if r4.get("eps_growth_pct") is not None else "-",
                            "30일 EPS 수정": r4.get("eps_rev_30d_display") if r4.get("eps_rev_30d_display") not in (None, "N/A") else "-",
                            "90일 EPS 수정": r4.get("eps_rev_90d_display") if r4.get("eps_rev_90d_display") not in (None, "N/A") else "-",
                            "30일 상향/하향": f"▲{int(r4.get('up30', 0))} / ▼{int(r4.get('down30', 0))}",
                            "애널리스트 수": f"{int(r4['analysts'])}명" if r4.get("analysts") is not None else "-",
                        }
                    )
                cons_4_df = pd.DataFrame(tbl_records)
                st.dataframe(
                    cons_4_df,
                    column_config={
                        "구분": st.column_config.TextColumn("구분", help="이번 분기(0q) · 다음 분기(+1q) · FY1(올해, 0y) · FY2(내년, +1y) 기간 구분 (상단 예상 주가 표와 동일 데이터 원천)"),
                        "예상 매출": st.column_config.TextColumn("예상 매출", help="애널리스트 평균 예상 매출액 (십억 달러, USD 환산 기준)"),
                        "매출 성장률": st.column_config.TextColumn("매출 성장률", help="전년 동기/동연도 대비 예상 매출 성장률 (%)"),
                        "예상 EPS": st.column_config.TextColumn("예상 EPS", help="애널리스트 평균 예상 주당순이익 (USD 기준)"),
                        "EPS 추정 범위": st.column_config.TextColumn("EPS 추정 범위", help="최저(Low) ~ 최고(High) 애널리스트 EPS 추정치 분포"),
                        "EPS 성장률": st.column_config.TextColumn("EPS 성장률", help="전년 동기/동연도 대비 예상 EPS 성장률 (%)"),
                        "30일 EPS 수정": st.column_config.TextColumn("30일 EPS 수정", help="30일 전 컨센서스 대비 현재 예상 EPS 변화율"),
                        "90일 EPS 수정": st.column_config.TextColumn("90일 EPS 수정", help="90일 전 컨센서스 대비 현재 예상 EPS 변화율"),
                        "30일 상향/하향": st.column_config.TextColumn("30일 상향/하향", help="최근 30일 내 EPS 추정치 상향(▲) 및 하향(▼) 조정 애널리스트 건수"),
                        "애널리스트 수": st.column_config.TextColumn("애널리스트 수", help="컨센서스 집계에 참여한 증권사 애널리스트 수"),
                    },
                    width="stretch",
                    hide_index=True,
                )

            ud_items = sel_rev_data.get("upgrades_downgrades") or []
            _render_html(
                f'<div class="ud-sub-head">🏦 최근 30일 증권사 투자의견 · 목표주가 변동 ({len(ud_items)}건)</div>'
            )
            if not ud_items:
                st.caption("최근 30일 이내 집계된 주요 증권사 투자의견·목표주가 변경 내역이 없습니다.")
            else:
                act_kr_map = {
                    "up": "⬆️ 상향",
                    "down": "⬇️ 하향",
                    "main": "➡️ 유지",
                    "init": "🆕 신규 커버",
                    "reit": "🔁 재확인",
                }
                ud_rows = []
                for u in ud_items:
                    raw_act = str(u.get("action") or "").lower().strip()
                    act_disp = act_kr_map.get(raw_act, u.get("action") or "-")
                    fg = u.get("from_grade") or ""
                    tg = u.get("to_grade") or "-"
                    grade_disp = f"{fg} → {tg}" if fg and fg != tg else tg
                    cpt = u.get("current_pt")
                    ppt = u.get("prior_pt")
                    if cpt and ppt and cpt != ppt:
                        pt_disp = f"${ppt:,.0f} → ${cpt:,.0f}"
                    elif cpt:
                        pt_disp = f"${cpt:,.0f}"
                    else:
                        pt_disp = "-"
                    ud_rows.append(
                        {
                            "일자": u.get("date", "-"),
                            "증권사": u.get("firm", "-"),
                            "액션": act_disp,
                            "투자의견": grade_disp,
                            "목표주가": pt_disp,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(ud_rows),
                    column_config={
                        "일자": st.column_config.TextColumn("일자", help="투자의견 또는 목표주가 발표일 (UTC 기준 최근 30일)"),
                        "증권사": st.column_config.TextColumn("증권사", help="리포트를 발간한 글로벌 증권사/리서치 기관"),
                        "액션": st.column_config.TextColumn("액션", help="투자의견 상향/하향/유지/신규 커버 구분"),
                        "투자의견": st.column_config.TextColumn("투자의견", help="직전 등급 → 변경 후 투자의견 등급"),
                        "목표주가": st.column_config.TextColumn("목표주가", help="직전 목표주가 → 현재 제시 목표주가 ($)"),
                    },
                    width="stretch",
                    hide_index=True,
                )

    # -----------------------------------------------------------------------
    # [06 최신 뉴스] (Default: Collapsed)
    # -----------------------------------------------------------------------
    with st.expander(exp6_title, expanded=is_expand_all):
        if not news_items:
            st.caption("최근 수집된 뉴스 헤드라인이 없습니다.")
        else:
            for item in news_items:
                title_txt = _esc_tip(item.get("title", ""))
                pub_txt = _esc_tip(item.get("publisher", ""))
                dt_txt = _esc_tip(item.get("published_at", ""))
                sum_raw = str(item.get("summary") or "").strip()
                sum_txt = _esc_tip((sum_raw[:200] + "…") if len(sum_raw) > 200 else sum_raw)
                link_url = str(item.get("url") or "").strip()
                hl_html = (
                    f'<a href="{_esc_tip(link_url)}" target="_blank" rel="noopener noreferrer" '
                    f'style="color:var(--text-color);font-weight:750;text-decoration:underline;text-underline-offset:3px;">{title_txt}</a>'
                    if link_url
                    else f'<span style="font-weight:750;">{title_txt}</span>'
                )
                sum_div = f'<div style="font-size:0.81rem;opacity:0.88;margin-top:4px;line-height:1.45;">{sum_txt}</div>' if sum_txt else ""
                _render_html(
                    f'<div class="news-card-item">'
                    f'<div>{hl_html}</div>'
                    f'<div class="news-card-meta">{pub_txt} · {dt_txt}</div>'
                    f'{sum_div}'
                    f'</div>'
                )

    # -----------------------------------------------------------------------
    # [Standalone Bottom Section: 🤖 Gemini AI 심층 진단]
    # -----------------------------------------------------------------------
    has_cached_or_session_ai = selected_ticker in st.session_state["ai_reports"]
    model_pill_txt = (
        f"⚡ 모델: {gemini_status['primary_model']} (고정)"
        if gemini_status.get("configured")
        else "⚠️ GEMINI_API_KEY 미설정"
    )

    with st.container(key=f"standalone_ai_card_{selected_ticker}"):
        _render_html(
            f"""
            <div class="ai-sec-head">
                <div class="ai-sec-title">🤖 {_esc_tip(selected_ticker)} Gemini AI 심층 진단</div>
                <span class="ai-model-pill">{_esc_tip(model_pill_txt)}</span>
            </div>
            """
        )

        if has_cached_or_session_ai:
            rep_deep = st.session_state["ai_reports"][selected_ticker]
            badge = "24시간 SQLite 캐시" if rep_deep.get("from_cache") else "실시간 생성"
            meta_col, regen_col = st.columns([2.6, 0.9], vertical_alignment="center")
            with meta_col:
                st.caption(
                    f"✅ 분석 모델: `{rep_deep.get('model_used') or 'N/A'}` · `{badge}` · "
                    f"생성시각(UTC): `{str(rep_deep.get('generated_at', ''))[:19].replace('T', ' ')}`"
                )
            with regen_col:
                force_deep_ai = st.button(
                    "🔄 AI 진단 재생성",
                    key=f"deep_ai_force_{selected_ticker}",
                    width="stretch",
                    help="24시간 SQLite 캐시를 무시하고 최신 뉴스·지표·추정치 괴리로 AI 리포트를 다시 생성합니다.",
                )
            if force_deep_ai:
                with st.spinner(f"Gemini AI가 {selected_ticker}의 뉴스·재무·밸류에이션·30/90일 추정치 괴리 및 단기 시점을 재진단 중입니다..."):
                    st.session_state["ai_reports"][selected_ticker] = analyze_stock_with_gemini(
                        sel_row,
                        news_items=news_items,
                        force_refresh=True,
                        macro_context=macro_dash,
                        short_term_timing=sel_short_timing,
                        estimate_revision=sel_rev_data,
                    )
                    rep_deep = st.session_state["ai_reports"][selected_ticker]
            st.markdown(rep_deep["markdown"])
        else:
            st.caption(
                "1·2단계 거시 전략 · 3단계 5년 밸류에이션 · 단기 차트 수치 · 30/90일 컨센서스 괴리 · 최신 뉴스를 통합해 "
                "**① 조정/할인 원인 · ② 일시적 노이즈 vs 해자 훼손 판별 · ③ 주가 vs 추정 실적 정합성 · ④ 다음 실적 체크포인트 · ⑤ 단기 차트 최종 매매 시점 의견**을 분석합니다."
            )
            run_col, _ai_sp = st.columns([1.85, 1.15])
            with run_col:
                trigger_deep_ai = st.button(
                    f"🤖 Gemini AI 심층 진단 실행 ({selected_ticker})",
                    type="primary",
                    key=f"deep_ai_run_{selected_ticker}",
                    width="stretch",
                )
            if trigger_deep_ai:
                with st.spinner(f"Gemini AI가 {selected_ticker}의 뉴스·재무·밸류에이션·30/90일 추정치 괴리 및 단기 시점을 심층 진단 중입니다..."):
                    st.session_state["ai_reports"][selected_ticker] = analyze_stock_with_gemini(
                        sel_row,
                        news_items=news_items,
                        force_refresh=False,
                        macro_context=macro_dash,
                        short_term_timing=sel_short_timing,
                        estimate_revision=sel_rev_data,
                    )
                    st.rerun()
