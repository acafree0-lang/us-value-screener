"""Global Fintech UI CSS tokens and CommonMark-safe HTML / black hover tooltip helpers."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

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
    .pick-score,
    .pick-grid,
    .pick-metric-grid,
    .target-box,
    .major-step-sub,
    .major-step-right-pill,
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

    /* MultiSelect Multi-Tag Natural Line Wrap & Zero Left-Edge Clipping (BaseWeb + Streamlit 1.6x+) */
    [data-testid="stMultiSelect"] > div,
    [data-testid="stMultiSelect"] > div > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        height: auto !important;
        max-height: none !important;
    }
    [data-testid="stMultiSelectTagsContainer"],
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div:first-child {
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        overflow-x: hidden !important;
        overflow-y: visible !important;
        height: auto !important;
        max-height: none !important;
        mask-image: none !important;
        -webkit-mask-image: none !important;
        row-gap: 2px !important;
    }
    [data-testid="stMultiSelectTagsContainer"] > span > span,
    [data-testid="stMultiSelect"] [data-baseweb="tag"] {
        flex: 0 0 auto !important;
        max-width: calc(100% - 6px) !important;
    }

    /* Elevate hovered Streamlit element container so tooltips never hide behind sibling banners/cards */
    [data-testid="stElementContainer"]:has(.uv-tip:hover),
    [data-testid="stElementContainer"]:has(.uv-tip:focus-within),
    .element-container:has(.uv-tip:hover),
    .element-container:has(.uv-tip:focus-within) {
        position: relative;
        z-index: 999 !important;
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

    /* Level-1 (22px/800) Unified Major Step Header: STEP 01-02 & STEP 03 */
    .major-step-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px 16px;
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-left: 4px solid #2563EB;
        background: linear-gradient(90deg, rgba(37, 99, 235, 0.08) 0%, rgba(241, 245, 249, 0.80) 100%);
        background: light-dark(
            linear-gradient(90deg, rgba(37, 99, 235, 0.08) 0%, rgba(241, 245, 249, 0.86) 100%),
            linear-gradient(90deg, rgba(37, 99, 235, 0.16) 0%, rgba(30, 41, 59, 0.62) 100%)
        );
        border-radius: 13px;
        padding: 14px 18px;
        margin: 0 0 12px 0;
        color: var(--text-color);
        box-sizing: border-box;
    }
    .major-step-main {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }
    .major-step-title-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
    }
    .major-step-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 3px 10px;
        border-radius: 999px;
        font-family: "Plus Jakarta Sans", "Pretendard Variable", sans-serif;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 0.04em;
        line-height: 1.25;
        white-space: nowrap;
        background: #DBEAFE;
        background: light-dark(#DBEAFE, rgba(37, 99, 235, 0.28));
        color: #1D4ED8;
        color: light-dark(#1D4ED8, #93C5FD);
        border: 1px solid #93C5FD;
        border: 1px solid light-dark(#93C5FD, rgba(96, 165, 250, 0.45));
    }
    .major-step-title {
        font-size: 22px !important;
        font-weight: 800 !important;
        line-height: 1.28 !important;
        letter-spacing: -0.02em;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC) !important;
        margin: 0 !important;
        word-break: keep-all;
    }
    .major-step-sub {
        font-size: 13.5px;
        font-weight: 600;
        line-height: 1.45;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        margin-top: 2px;
        word-break: keep-all;
    }
    .major-step-right-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 13px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 700;
        line-height: 1.35;
        white-space: nowrap;
        background: rgba(37, 99, 235, 0.10);
        background: light-dark(rgba(37, 99, 235, 0.10), rgba(59, 130, 246, 0.20));
        border: 1px solid rgba(37, 99, 235, 0.30);
        border: 1px solid light-dark(rgba(37, 99, 235, 0.30), rgba(96, 165, 250, 0.42));
        color: #1E3A8A;
        color: light-dark(#1E3A8A, #DBEAFE);
    }

    /* Level-2 (17px/700) Unified STEP 03 Subsection Headers */
    .step3-sub-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin: 18px 0 8px 0;
        padding: 4px 0 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
    }
    .step3-sub-title {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        font-size: 17px !important;
        font-weight: 700 !important;
        line-height: 1.35 !important;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC) !important;
        letter-spacing: -0.015em;
        margin: 0 !important;
    }

    /* Level-3 (15px/700) Stage Headers inside Macro & Timing Expander (Tier 1 & Tier 2) */
    .tier-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin: 4px 0 8px 0;
        padding: 4px 0 8px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.26);
    }
    .tier-header-spaced {
        margin-top: 16px;
    }
    .tier-title {
        font-size: 15px !important;
        font-weight: 700 !important;
        line-height: 1.35 !important;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC) !important;
        letter-spacing: -0.01em;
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
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.81rem;
        font-weight: 800;
        line-height: 1.32;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
        box-sizing: border-box;
    }

    /* Okabe-Ito Colorblind-Safe 3-Shape Symbol System:
       - .uv-sym-buy  (● 10x10 filled circle, border-radius: 50%): cobalt | sky | purple | gold
       - .uv-sym-hold (○ 10x10 hollow ring, border-radius: 50%, transparent + 2.2px border): slate
       - .uv-sym-sell (■ 10x10 angular square, border-radius: 2px): orange | burgundy
    */
    .uv-sym,
    .uv-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        min-width: 10px;
        flex-shrink: 0;
        vertical-align: middle;
        box-sizing: border-box;
    }
    .uv-sym-sm,
    .uv-dot-sm {
        width: 8.5px;
        height: 8.5px;
        min-width: 8.5px;
    }
    .uv-sym-lg,
    .uv-dot-lg {
        width: 11.5px;
        height: 11.5px;
        min-width: 11.5px;
    }
    .uv-sym-buy {
        border-radius: 50% !important;
    }
    .uv-sym-hold {
        border-radius: 50% !important;
        background: transparent !important;
        background-color: transparent !important;
        border-style: solid !important;
        border-width: 2.2px !important;
        box-shadow: none !important;
    }
    .uv-sym-sell {
        border-radius: 2px !important;
    }
    .uv-dot-inline {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        vertical-align: middle;
    }
    /* COBALT BLUE (● Buy / Macro Stable / Normal / Rebound / Pullback Oversold) */
    .uv-sym-cobalt,
    .uv-dot-green {
        background-color: #0055D4;
        background-color: light-dark(#0055D4, #3B82F6);
        border: 1.5px solid #1E3A8A;
        border: 1.5px solid light-dark(#1E3A8A, #93C5FD);
        box-shadow: 0 0 0 2px rgba(0, 85, 212, 0.18);
        box-shadow: 0 0 0 2px light-dark(rgba(0, 85, 212, 0.18), rgba(59, 130, 246, 0.26));
    }
    /* SKY CYAN (● 1st Buy Pullback / Split-Buy Step 1-4 / Peak-Passed / Estimate Up) */
    .uv-sym-sky,
    .uv-dot-blue {
        background-color: #0284C7;
        background-color: light-dark(#0284C7, #38BDF8);
        border: 1.5px solid #075985;
        border: 1.5px solid light-dark(#075985, #BAE6FD);
        box-shadow: 0 0 0 2px rgba(2, 132, 199, 0.18);
        box-shadow: 0 0 0 2px light-dark(rgba(2, 132, 199, 0.18), rgba(56, 189, 248, 0.26));
    }
    /* VIOLET PURPLE (● Bottom Scout) */
    .uv-sym-purple,
    .uv-dot-purple {
        background-color: #6D28D9;
        background-color: light-dark(#6D28D9, #A78BFA);
        border: 1.5px solid #4C1D95;
        border: 1.5px solid light-dark(#4C1D95, #DDD6FE);
        box-shadow: 0 0 0 2px rgba(109, 40, 217, 0.18);
        box-shadow: 0 0 0 2px light-dark(rgba(109, 40, 217, 0.18), rgba(167, 139, 250, 0.26));
    }
    /* HIGH-LUMINANCE LEMON GOLD (● Mild/Strict Caution / Base Building / Idiosyncratic Crash Check) */
    .uv-sym-gold,
    .uv-dot-yellow {
        background-color: #FACC15;
        background-color: light-dark(#FACC15, #FDE047);
        border: 1.5px solid #713F12;
        border: 1.5px solid light-dark(#713F12, #FEF08A);
        box-shadow: 0 0 0 2px rgba(202, 138, 4, 0.22);
        box-shadow: 0 0 0 2px light-dark(rgba(202, 138, 4, 0.22), rgba(253, 224, 71, 0.28));
    }
    /* SLATE RING (○ Hold 0% / Target Price Wait / Neutral / Panic-Sell Block) */
    .uv-sym-slate,
    .uv-dot-neutral {
        border-color: #475569 !important;
        border-color: light-dark(#475569, #CBD5E1) !important;
    }
    /* AMBER ORANGE SQUARE (■ Minor Trim 5-10% / Split Trim 10-20% / Overvalued·Overheated / SKEW) */
    .uv-sym-orange,
    .uv-dot-orange {
        background-color: #EA580C;
        background-color: light-dark(#EA580C, #FB923C);
        border: 1.5px solid #7C2D12;
        border: 1.5px solid light-dark(#7C2D12, #FFEDD5);
        box-shadow: 0 0 0 2px rgba(234, 88, 12, 0.20);
        box-shadow: 0 0 0 2px light-dark(rgba(234, 88, 12, 0.20), rgba(251, 146, 60, 0.26));
    }
    /* DEEP BURGUNDY / CRIMSON SQUARE (■ Fundamental Exit 50%+ / Value Trap / Early Defense / Macro Lock 0%) */
    .uv-sym-burgundy,
    .uv-dot-red {
        background-color: #881337;
        background-color: light-dark(#881337, #F43F5E);
        border: 1.5px solid #4C0519;
        border: 1.5px solid light-dark(#4C0519, #FFE4E6);
        box-shadow: 0 0 0 2px rgba(136, 19, 55, 0.22);
        box-shadow: 0 0 0 2px light-dark(rgba(136, 19, 55, 0.22), rgba(244, 63, 94, 0.28));
    }

    /* Unified High-Contrast Colorblind-Safe Status Pill Badges */
    .uv-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 800;
        line-height: 1.3;
        white-space: nowrap;
        box-sizing: border-box;
        vertical-align: middle;
    }
    .uv-pill-sm {
        padding: 2px 8px;
        font-size: 0.74rem;
        gap: 5px;
    }
    .uv-pill-lg {
        padding: 4px 12px;
        font-size: 0.90rem;
        gap: 7px;
    }
    .uv-pill-cobalt,
    .uv-pill-green,
    .tier-pill-cobalt,
    .tier-pill-green,
    .stage5-cobalt,
    .stage5-green {
        background: #DBEAFE !important;
        background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.20)) !important;
        border: 1.5px solid #0055D4 !important;
        border: 1.5px solid light-dark(#0055D4, #3B82F6) !important;
        color: #1E3A8A !important;
        color: light-dark(#1E3A8A, #DBEAFE) !important;
    }
    .uv-pill-sky,
    .uv-pill-blue,
    .tier-pill-sky,
    .tier-pill-blue,
    .stage5-sky,
    .stage5-blue,
    .bottom-pill {
        background: #E0F2FE !important;
        background: light-dark(#E0F2FE, rgba(56, 189, 248, 0.20)) !important;
        border: 1.5px solid #0284C7 !important;
        border: 1.5px solid light-dark(#0284C7, #38BDF8) !important;
        color: #0C4A6E !important;
        color: light-dark(#0C4A6E, #E0F2FE) !important;
    }
    .uv-pill-purple,
    .tier-pill-purple,
    .tier-pill-turn {
        background: #EDE9FE !important;
        background: light-dark(#EDE9FE, rgba(167, 139, 250, 0.22)) !important;
        border: 1.5px solid #6D28D9 !important;
        border: 1.5px solid light-dark(#6D28D9, #A78BFA) !important;
        color: #4C1D95 !important;
        color: light-dark(#4C1D95, #EDE9FE) !important;
    }
    .uv-pill-gold,
    .uv-pill-yellow,
    .tier-pill-gold,
    .tier-pill-yellow {
        background: #FEF9C3 !important;
        background: light-dark(#FEF9C3, rgba(250, 204, 21, 0.20)) !important;
        border: 1.5px solid #CA8A04 !important;
        border: 1.5px solid light-dark(#CA8A04, #FDE047) !important;
        color: #713F12 !important;
        color: light-dark(#713F12, #FEF9C3) !important;
    }
    .uv-pill-slate,
    .uv-pill-neutral,
    .tier-pill-slate,
    .stage5-slate,
    .stage5-gray {
        background: #F1F5F9 !important;
        background: light-dark(#F1F5F9, rgba(148, 163, 184, 0.16)) !important;
        border: 1.5px solid #64748B !important;
        border: 1.5px solid light-dark(#64748B, #94A3B8) !important;
        color: #334155 !important;
        color: light-dark(#334155, #E2E8F0) !important;
    }
    .uv-pill-orange,
    .tier-pill-orange,
    .stage5-amber,
    .stage5-orange {
        background: #FFEDD5 !important;
        background: light-dark(#FFEDD5, rgba(251, 146, 60, 0.22)) !important;
        border: 1.5px solid #EA580C !important;
        border: 1.5px solid light-dark(#EA580C, #FB923C) !important;
        color: #9A3412 !important;
        color: light-dark(#9A3412, #FFEDD5) !important;
    }
    .uv-pill-burgundy,
    .uv-pill-red,
    .tier-pill-burgundy,
    .tier-pill-red,
    .stage5-burgundy,
    .stage5-red {
        background: #FFE4E6 !important;
        background: light-dark(#FFE4E6, rgba(244, 63, 94, 0.22)) !important;
        border: 1.5px solid #881337 !important;
        border: 1.5px solid light-dark(#881337, #F43F5E) !important;
        color: #881337 !important;
        color: light-dark(#881337, #FFE4E6) !important;
    }

    /* Sidebar Top Zero-PIN Family Profile Switcher (본인 / BG / SM) */
    .st-key-sidebar_profile_box {
        box-sizing: border-box;
        background: rgba(148, 163, 184, 0.09);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 10px 12px 12px 12px;
        margin-bottom: 10px;
    }
    .profile-switcher-lbl {
        font-size: 0.78rem;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 4px;
    }
    .profile-active-tag {
        font-size: 0.70rem;
        font-weight: 750;
        padding: 1px 7px;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.14);
        border: 1px solid rgba(37, 99, 235, 0.38);
        color: light-dark(#1E40AF, #93C5FD);
    }
    .st-key-sidebar_profile_box [data-testid="stHorizontalBlock"] {
        gap: 5px !important;
    }
    .st-key-sidebar_profile_box button {
        min-height: 33px !important;
        height: 33px !important;
        padding: 2px 6px !important;
        border-radius: 9px !important;
        font-size: 0.81rem !important;
        font-weight: 750 !important;
        white-space: nowrap !important;
    }
    .st-key-sidebar_profile_box button p {
        font-size: 0.81rem !important;
        font-weight: 750 !important;
        margin: 0 !important;
    }
    .st-key-sidebar_profile_box button[data-testid="stBaseButton-primary"],
    .st-key-sidebar_profile_box button[kind="primary"] {
        background: #2563EB !important;
        border: 1.5px solid #1D4ED8 !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
    }
    .st-key-sidebar_profile_box button[data-testid="stBaseButton-primary"] p,
    .st-key-sidebar_profile_box button[kind="primary"] p {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }
    .profile-switcher-cap {
        font-size: 0.72rem;
        color: var(--text-color);
        opacity: 0.76;
        line-height: 1.38;
        margin-top: 6px;
        word-break: keep-all;
    }
    /* Level-4 (13px/600) Group A / Group B Labels */
    .group-header {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #334155;
        color: light-dark(#334155, #CBD5E1) !important;
        opacity: 1 !important;
        margin: 10px 0 6px 0;
        line-height: 1.45;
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
    /* Distinct Colorblind-Safe Paper Index Stripes per Folder Tab */
    .st-key-ftab_signal button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_signal button[kind="secondary"] {
        border-top-color: #0055D4 !important;
    }
    .st-key-ftab_detail button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_detail button[kind="secondary"] {
        border-top-color: #0284C7 !important;
    }
    .st-key-ftab_compare button[data-testid="stBaseButton-secondary"],
    .st-key-ftab_compare button[kind="secondary"] {
        border-top-color: #6D28D9 !important;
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
    /* Ensure per-tab active accent color mirrors its colorblind-safe paper index stripe */
    .st-key-ftab_signal button[data-testid="stBaseButton-primary"],
    .st-key-ftab_signal button[kind="primary"] {
        border-top-color: #0055D4 !important;
        border-left-color: #0055D4 !important;
        border-right-color: #0055D4 !important;
    }
    .st-key-ftab_detail button[data-testid="stBaseButton-primary"],
    .st-key-ftab_detail button[kind="primary"] {
        border-top-color: #0284C7 !important;
        border-left-color: #0284C7 !important;
        border-right-color: #0284C7 !important;
    }
    .st-key-ftab_compare button[data-testid="stBaseButton-primary"],
    .st-key-ftab_compare button[kind="primary"] {
        border-top-color: #6D28D9 !important;
        border-left-color: #6D28D9 !important;
        border-right-color: #6D28D9 !important;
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

    /* Theme-Adaptive Top Strategy Wide Banner (Narrative Briefing Layout) */
    .action-banner {
        border-radius: 14px;
        padding: 16px 20px;
        margin: 10px 0 12px 0;
        border: 1px solid rgba(148, 163, 184, 0.30);
        background: var(--secondary-background-color);
        color: var(--text-color);
        overflow: visible !important;
    }
    .banner-red,
    .banner-burgundy { background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.14)); border-color: light-dark(#881337, #F43F5E); border-left: 5px solid light-dark(#881337, #F43F5E); }
    .banner-purple { background: light-dark(#F5F3FF, rgba(167, 139, 250, 0.15)); border-color: light-dark(#6D28D9, #A78BFA); border-left: 5px solid light-dark(#6D28D9, #A78BFA); }
    .banner-blue,
    .banner-sky { background: light-dark(#F0F9FF, rgba(56, 189, 248, 0.14)); border-color: light-dark(#0284C7, #38BDF8); border-left: 5px solid light-dark(#0284C7, #38BDF8); }
    .banner-orange { background: light-dark(#FFF7ED, rgba(234, 88, 12, 0.15)); border-color: light-dark(#EA580C, #FB923C); border-left: 5px solid light-dark(#EA580C, #FB923C); }
    .banner-yellow,
    .banner-gold { background: light-dark(#FEFCE8, rgba(250, 204, 21, 0.14)); border-color: light-dark(#CA8A04, #FACC15); border-left: 5px solid light-dark(#CA8A04, #FACC15); }
    .banner-green,
    .banner-cobalt { background: light-dark(#F8FAFC, rgba(59, 130, 246, 0.12)); border-color: light-dark(#0055D4, #3B82F6); border-left: 5px solid light-dark(#0055D4, #3B82F6); }
    .banner-header-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px 14px;
    }
    .banner-badges-wrap {
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
    }
    /* Level-2 (17px/700) Strategy Banner Heading */
    .banner-heading {
        font-size: 17px !important;
        font-weight: 700 !important;
        line-height: 1.35 !important;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC) !important;
        white-space: nowrap;
        letter-spacing: -0.015em;
    }
    .banner-divider {
        border: 0;
        border-top: 1px solid rgba(100, 116, 139, 0.26);
        border-top-color: light-dark(rgba(100, 116, 139, 0.26), rgba(148, 163, 184, 0.24));
        margin: 12px 0 12px 0;
    }
    .banner-sec-lbl {
        display: block;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        margin-bottom: 3px;
    }
    /* Level-4 (14px / line-height 1.65) Narrative Briefing Prose */
    .banner-brief-text {
        font-size: 14px !important;
        font-weight: 500;
        line-height: 1.65 !important;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0) !important;
        margin: 0;
        word-break: keep-all;
    }
    .banner-brief-text b,
    .banner-brief-text strong {
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #FFFFFF);
    }
    .banner-guidance-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px 26px;
        margin-top: 11px;
        padding-top: 11px;
        border-top: 1px dashed rgba(100, 116, 139, 0.24);
        border-top-color: light-dark(rgba(100, 116, 139, 0.24), rgba(148, 163, 184, 0.22));
    }
    .banner-guidance-item {
        min-width: 0;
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
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        color: var(--text-color);
        background: var(--secondary-background-color);
        border: 1.5px solid rgba(148, 163, 184, 0.36);
        white-space: nowrap;
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    .strip-chip:hover {
        transform: translateY(-1px);
    }
    .strip-chip-green,
    .strip-chip-cobalt {
        background: #F8FAFC;
        background: light-dark(#F8FAFC, rgba(59, 130, 246, 0.16));
        border-color: #0055D4;
        border-color: light-dark(#0055D4, #3B82F6);
        color: #1E3A8A;
        color: light-dark(#1E3A8A, #DBEAFE);
    }
    .strip-chip-yellow,
    .strip-chip-gold {
        background: #FEFCE8;
        background: light-dark(#FEFCE8, rgba(250, 204, 21, 0.18));
        border-color: #CA8A04;
        border-color: light-dark(#CA8A04, #FDE047);
        color: #713F12;
        color: light-dark(#713F12, #FEF9C3);
    }
    .strip-chip-red,
    .strip-chip-burgundy {
        background: #FFF1F2;
        background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.20));
        border-color: #881337;
        border-color: light-dark(#881337, #F43F5E);
        color: #881337;
        color: light-dark(#881337, #FFE4E6);
    }
    .strip-chip-blue,
    .strip-chip-sky {
        background: #E0F2FE;
        background: light-dark(#E0F2FE, rgba(56, 189, 248, 0.18));
        border-color: #0284C7;
        border-color: light-dark(#0284C7, #38BDF8);
        color: #0C4A6E;
        color: light-dark(#0C4A6E, #E0F2FE);
    }
    .strip-chip-orange {
        background: #FFEDD5;
        background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.20));
        border-color: #EA580C;
        border-color: light-dark(#EA580C, #FB923C);
        color: #9A3412;
        color: light-dark(#9A3412, #FFEDD5);
    }
    .strip-chip-redblue {
        background: linear-gradient(135deg, light-dark(#FFF1F2, rgba(244, 63, 94, 0.20)), light-dark(#E0F2FE, rgba(56, 189, 248, 0.20)));
        border-color: #6D28D9;
        color: light-dark(#4C1D95, #EDE9FE);
    }
    .strip-name { opacity: 0.94; }
    .strip-val { font-weight: 850; }

    /* Theme-Adaptive Macro & Timing Detail Cards (High-Contrast Slate Text) */
    .macro-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
        min-height: 132px;
        width: 100%;
        box-sizing: border-box;
        color: var(--text-color);
        overflow: visible !important;
    }
    .macro-card:hover,
    .macro-card:focus-within {
        position: relative;
        z-index: 200 !important;
    }
    .macro-card-red,
    .macro-card-burgundy {
        border-left: 4px solid #881337;
        border-left-color: light-dark(#881337, #F43F5E);
        background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.12));
        border-color: light-dark(rgba(136, 19, 55, 0.42), rgba(244, 63, 94, 0.45));
    }
    .macro-card-yellow,
    .macro-card-gold {
        border-left: 4px solid #CA8A04;
        border-left-color: light-dark(#CA8A04, #FACC15);
        background: light-dark(#FEFCE8, rgba(250, 204, 21, 0.11));
        border-color: light-dark(rgba(202, 138, 4, 0.44), rgba(250, 204, 21, 0.42));
    }
    .macro-card-green,
    .macro-card-cobalt {
        border-left: 4px solid #0055D4;
        border-left-color: light-dark(#0055D4, #3B82F6);
        background: light-dark(#F8FAFC, rgba(59, 130, 246, 0.09));
        border-color: light-dark(rgba(0, 85, 212, 0.32), rgba(59, 130, 246, 0.36));
    }
    .macro-card-blue,
    .macro-card-sky {
        border-left: 4px solid #0284C7;
        border-left-color: light-dark(#0284C7, #38BDF8);
        background: light-dark(#F0F9FF, rgba(56, 189, 248, 0.11));
        border-color: light-dark(rgba(2, 132, 199, 0.38), rgba(56, 189, 248, 0.40));
    }
    .macro-card-orange {
        border-left: 4px solid #EA580C;
        border-left-color: light-dark(#EA580C, #FB923C);
        background: light-dark(#FFF7ED, rgba(234, 88, 12, 0.13));
        border-color: light-dark(rgba(234, 88, 12, 0.44), rgba(251, 146, 60, 0.44));
    }
    .macro-card-redblue {
        border-left: 4px solid light-dark(#881337, #F43F5E);
        border-right: 4px solid light-dark(#0284C7, #38BDF8);
        background: linear-gradient(135deg, light-dark(#FFF1F2, rgba(244, 63, 94, 0.12)) 0%, light-dark(#F0F9FF, rgba(56, 189, 248, 0.12)) 100%);
        border-color: #6D28D9;
    }
    .macro-title {
        font-size: 14px;
        font-weight: 700;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 6px;
        flex-wrap: wrap;
        word-break: keep-all;
    }
    .freq-tag {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 700;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0);
        background: rgba(148, 163, 184, 0.26);
        border-radius: 5px;
        padding: 1px 6px;
        margin-right: 5px;
    }
    .bottom-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 0.72rem;
        font-weight: 800;
        border-radius: 999px;
        padding: 2px 8px;
        margin-left: 5px;
        vertical-align: middle;
    }
    .lock-pill {
        display: inline-block;
        font-size: 0.77rem;
        font-weight: 700;
        color: #1E293B;
        color: light-dark(#1E293B, #F8FAFC);
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.42);
        border-radius: 7px;
        padding: 3px 8px;
        margin-top: 6px;
    }
    .macro-val {
        font-size: 1.24rem;
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #FFFFFF);
        margin: 6px 0 3px 0;
    }
    .macro-sub {
        font-size: 14px;
        font-weight: 500;
        color: #1E293B !important;
        color: light-dark(#1E293B, #E2E8F0) !important;
        opacity: 1 !important;
        line-height: 1.65;
        word-break: keep-all;
    }
    .macro-sub-muted {
        font-size: 13px;
        font-weight: 600;
        color: #334155 !important;
        color: light-dark(#334155, #CBD5E1) !important;
        opacity: 1 !important;
        line-height: 1.45;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .macro-sub-muted b {
        font-weight: 700;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
    }

    /* Badges & Chips */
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
    [class*="st-key-pcard_buy_"] {
        border-top: 4px solid #0055D4 !important;
        background: light-dark(rgba(0, 85, 212, 0.045), rgba(59, 130, 246, 0.07)) !important;
    }
    [class*="st-key-pcard_watch_"] {
        border-top: 4px solid #475569 !important;
        background: light-dark(rgba(241, 245, 249, 0.65), rgba(148, 163, 184, 0.06)) !important;
    }
    [class*="st-key-pcard_fav_"] {
        border-top: 4px solid #f59e0b !important;
        background: rgba(245, 158, 11, 0.055) !important;
    }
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
        border-color: #B45309 !important;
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
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 800;
        margin-left: 6px;
        vertical-align: middle;
        white-space: nowrap;
        box-sizing: border-box;
    }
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

    /* View 1: Market Environment Zone (STEP 01-02) & STEP 03 Transition Boundary (>= 36px separation) */
    .st-key-market_env_zone {
        box-sizing: border-box;
        overflow: visible !important;
        background: transparent;
        border: none;
        padding: 0;
        margin-bottom: 16px !important;
    }
    /* Level-2 (17px/700) Macro & Timing Detail Expander Summary Bar */
    .st-key-market_env_zone [data-testid="stExpander"] summary {
        padding: 12px 16px !important;
    }
    .st-key-market_env_zone [data-testid="stExpander"] summary p,
    .st-key-market_env_zone [data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] p {
        font-size: 17px !important;
        font-weight: 700 !important;
        line-height: 1.38 !important;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC) !important;
        letter-spacing: -0.015em;
    }
    .step3-zone-divider {
        height: 14px;
        margin: 0;
        padding: 0;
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
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 1.08rem;
        font-weight: 850;
        color: var(--text-color);
        letter-spacing: -0.015em;
    }

    /* View 3: Bold Filter Widget Titles & High-Contrast Table Guide Bar */
    .st-key-vm_filter_bar [data-testid="stWidgetLabel"],
    .st-key-vm_filter_bar [data-testid="stWidgetLabel"] p,
    .st-key-vm_filter_bar label p {
        font-size: 13.5px !important;
        font-weight: 700 !important;
        color: #1E293B !important;
        color: light-dark(#1E293B, #F1F5F9) !important;
        opacity: 1 !important;
        letter-spacing: -0.01em;
    }
    .vm-table-guide {
        font-size: 13px;
        font-weight: 600;
        line-height: 1.5;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0);
        background: #F8FAFC;
        background: light-dark(#F8FAFC, rgba(148, 163, 184, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-left: 3.5px solid #2563EB;
        border-radius: 9px;
        padding: 7px 12px;
        margin: 4px 0 8px 0;
        word-break: keep-all;
    }
    .vm-table-guide b {
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #FFFFFF);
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
    /* STEP 03 Stock Card Header, Dedicated Badge Row, 2x2 Metric Grid & Light-Blue Target Box */
    .pick-header-left {
        display: flex;
        flex-direction: column;
        min-width: 0;
    }
    .pick-title-line {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 7px;
        line-height: 1.25;
    }
    .pick-badge-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin-top: 6px;
    }
    .pick-score-box {
        text-align: right;
        margin-left: auto;
        max-width: 100%;
    }
    .pick-ticker {
        font-size: 1.24rem;
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        letter-spacing: -0.02em;
    }
    .pick-company {
        font-size: 0.90rem;
        font-weight: 600;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
    }
    .pick-meta {
        font-size: 12.5px;
        font-weight: 600;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        margin-top: 6px;
        line-height: 1.42;
        word-break: keep-all;
    }
    .pick-meta-seg {
        white-space: nowrap;
    }
    .pick-score {
        font-size: 1.28rem;
        font-weight: 800;
        color: #2563EB;
        color: light-dark(#2563EB, #60A5FA);
        line-height: 1.18;
    }
    .pick-score-sub {
        font-size: 12px;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        font-weight: 600;
        line-height: 1.42;
        margin-top: 2px;
    }
    .pick-metric-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin-top: 11px;
        align-items: stretch;
        overflow: visible !important;
    }
    .pick-metric-cell {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 78px;
        background: rgba(148, 163, 184, 0.08);
        background: light-dark(rgba(248, 250, 252, 0.92), rgba(148, 163, 184, 0.08));
        border: 1px solid rgba(148, 163, 184, 0.28);
        border: 1px solid light-dark(rgba(148, 163, 184, 0.30), rgba(148, 163, 184, 0.22));
        border-radius: 10px;
        padding: 9px 12px;
        min-width: 0;
        box-sizing: border-box;
        overflow: visible !important;
    }
    .pick-metric-cell:hover,
    .pick-metric-cell:focus-within {
        position: relative;
        z-index: 200 !important;
    }
    .pick-m-lbl {
        display: block;
        font-size: 12.5px;
        font-weight: 700;
        color: #475569;
        color: light-dark(#475569, #94A3B8);
        line-height: 1.28;
        margin-bottom: 3px;
    }
    .pick-m-val {
        display: block;
        font-size: 15px;
        font-weight: 800;
        line-height: 1.32;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        white-space: nowrap;
    }
    .pick-m-sub {
        display: block;
        font-size: 12px;
        font-weight: 600;
        line-height: 1.38;
        margin-top: 2px;
        letter-spacing: -0.012em;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        word-break: keep-all;
    }
    .nw-tok {
        white-space: nowrap;
    }
    .target-box {
        background: rgba(219, 234, 254, 0.55);
        background: light-dark(rgba(219, 234, 254, 0.58), rgba(37, 99, 235, 0.14));
        border: 1px solid rgba(59, 130, 246, 0.36);
        border: 1px solid light-dark(rgba(59, 130, 246, 0.38), rgba(96, 165, 250, 0.34));
        border-left: 3.5px solid #2563EB;
        border-radius: 10px;
        padding: 9px 13px;
        margin: 10px 0 10px 0;
        font-size: 13.5px;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0);
        line-height: 1.55;
        word-break: keep-all;
    }
    .target-box b {
        color: #0F172A;
        color: light-dark(#0F172A, #FFFFFF);
        font-weight: 800;
    }
    .target-box-lbl {
        font-weight: 800;
        color: #1D4ED8;
        color: light-dark(#1D4ED8, #93C5FD);
        margin-right: 6px;
        white-space: nowrap;
    }
    .target-item-nw {
        white-space: nowrap;
    }
    /* Watchlist-Only Compact Personal Memo Box (.uv-memo-box) & Popover Trigger Buttons */
    .uv-memo-box {
        display: flex;
        align-items: baseline;
        gap: 8px;
        background: rgba(241, 245, 249, 0.90);
        background: light-dark(rgba(241, 245, 249, 0.92), rgba(30, 41, 59, 0.66));
        border: 1px solid rgba(100, 116, 139, 0.30);
        border: 1px solid light-dark(rgba(100, 116, 139, 0.32), rgba(148, 163, 184, 0.28));
        border-left: 3.5px solid #0055D4;
        border-left-color: light-dark(#0055D4, #3B82F6);
        border-radius: 9px;
        padding: 7px 11px;
        margin: 0 0 10px 0;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0);
        box-sizing: border-box;
        min-width: 0;
    }
    .uv-memo-lbl {
        display: inline-flex;
        align-items: center;
        flex-shrink: 0;
        font-family: "Plus Jakarta Sans", "Pretendard Variable", sans-serif;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        line-height: 1.3;
        padding: 1px 7px;
        border-radius: 999px;
        background: #DBEAFE;
        background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.22));
        border: 1px solid rgba(37, 99, 235, 0.34);
        color: #1E3A8A;
        color: light-dark(#1E3A8A, #93C5FD);
        white-space: nowrap;
    }
    .uv-memo-body {
        font-size: 0.81rem;
        font-weight: 600;
        line-height: 1.42;
        color: #1E293B;
        color: light-dark(#1E293B, #E2E8F0);
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        word-break: keep-all;
        overflow-wrap: anywhere;
        min-width: 0;
    }
    [class*="st-key-wlmemo_detail_"] button {
        min-height: 30px !important;
        height: 30px !important;
        padding: 2px 10px !important;
        border-radius: 999px !important;
        font-size: 0.78rem !important;
        font-weight: 750 !important;
        line-height: 1.1 !important;
        white-space: nowrap !important;
        background: rgba(59, 130, 246, 0.11) !important;
        border: 1px solid rgba(37, 99, 235, 0.40) !important;
        color: light-dark(#1E3A8A, #93C5FD) !important;
    }
    [class*="st-key-wlmemo_detail_"] button p {
        font-size: 0.78rem !important;
        font-weight: 750 !important;
        margin: 0 !important;
    }

    /* Balanced Action Buttons at Bottom of Stock Cards */
    [class*="st-key-pcard_actions_"] button,
    [class*="st-key-pcard_"] [data-testid="stHorizontalBlock"]:last-of-type button {
        min-height: 38px;
        font-size: 13.5px !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        white-space: nowrap !important;
    }
    [class*="st-key-pcard_actions_"] button p,
    [class*="st-key-pcard_"] [data-testid="stHorizontalBlock"]:last-of-type button p {
        font-size: 13.5px !important;
        font-weight: 700 !important;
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
    .st-bar-blocked { background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.15)); border-left: 5px solid light-dark(#881337, #F43F5E); border-color: light-dark(#881337, #F43F5E); }
    .st-bar-orange { background: light-dark(#FFF7ED, rgba(234, 88, 12, 0.16)); border-left: 5px solid light-dark(#EA580C, #FB923C); border-color: light-dark(#EA580C, #FB923C); }
    .st-bar-red,
    .st-bar-burgundy { background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.15)); border-left: 5px solid light-dark(#881337, #F43F5E); border-color: light-dark(#881337, #F43F5E); }
    .st-bar-green,
    .st-bar-cobalt { background: light-dark(#EFF6FF, rgba(59, 130, 246, 0.15)); border-left: 5px solid light-dark(#0055D4, #3B82F6); border-color: light-dark(#0055D4, #3B82F6); }
    .st-bar-sky { background: light-dark(#F0F9FF, rgba(56, 189, 248, 0.15)); border-left: 5px solid light-dark(#0284C7, #38BDF8); border-color: light-dark(#0284C7, #38BDF8); }
    .st-bar-yellow,
    .st-bar-gold { background: light-dark(#FEFCE8, rgba(250, 204, 21, 0.16)); border-left: 5px solid light-dark(#CA8A04, #FACC15); border-color: light-dark(#CA8A04, #FACC15); }
    .st-bar-neutral,
    .st-bar-slate { background: light-dark(#F1F5F9, rgba(148, 163, 184, 0.14)); border-left: 5px solid #64748B; border-color: #94A3B8; }
    .st-two-way-ref {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 6px 16px;
        margin-top: 9px;
        padding: 8px 12px;
        border-radius: 9px;
        background: light-dark(#F8FAFC, rgba(148, 163, 184, 0.08));
        border: 1px solid rgba(148, 163, 184, 0.28);
        font-size: 0.81rem;
        font-weight: 650;
        line-height: 1.45;
        color: var(--text-color);
        word-break: keep-all;
        font-variant-numeric: tabular-nums;
    }
    .st-ref-trim {
        color: #9A3412;
        color: light-dark(#9A3412, #FDBA74);
        font-weight: 800;
    }
    .st-ref-def {
        color: #1E3A8A;
        color: light-dark(#1E3A8A, #93C5FD);
        font-weight: 800;
    }
    .st-verdict-badge {
        display: inline-flex;
        align-items: center;
        font-weight: 800;
        font-size: 0.88rem;
        margin-right: 8px;
        vertical-align: middle;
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

    /* Stock Detail View (01 ~ 06) Fintech Components */
    .det-title-row {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 8px;
    }
    .det-ticker {
        font-size: 1.48rem;
        font-weight: 850;
        line-height: 1.15;
        color: var(--text-color);
        letter-spacing: -0.025em;
    }
    .det-company {
        font-size: 0.90rem;
        font-weight: 600;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
    }
    .det-meta-badges {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin-top: 7px;
    }
    .det-tag {
        display: inline-flex;
        align-items: center;
        white-space: nowrap;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        background: rgba(148, 163, 184, 0.15);
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .det-budget-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 11px;
        border-radius: 8px;
        font-size: 12.5px;
        font-weight: 700;
        line-height: 1.42;
        margin-top: 8px;
        color: #1E3A8A;
        color: light-dark(#1E3A8A, #DBEAFE);
        background: rgba(59, 130, 246, 0.11);
        border: 1px solid rgba(59, 130, 246, 0.34);
        word-break: keep-all;
        font-variant-numeric: tabular-nums;
    }
    .det-budget-lock {
        color: #881337;
        color: light-dark(#881337, #FFE4E6);
        background: light-dark(#FFE4E6, rgba(244, 63, 94, 0.18));
        border-color: light-dark(#881337, #F43F5E);
    }
    .det-budget-warn {
        color: #9A3412;
        color: light-dark(#9A3412, #FFEDD5);
        background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.18));
        border-color: light-dark(#EA580C, #FB923C);
    }
    .det-sell-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 7px;
        margin-top: 7px;
        font-size: 12.2px;
        font-weight: 650;
        line-height: 1.42;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        word-break: keep-all;
    }
    .det-score-big {
        font-size: 1.56rem;
        font-weight: 850;
        color: var(--text-color);
        line-height: 1.1;
        text-align: right;
    }
    .det-score-sub {
        font-size: 12px;
        font-weight: 600;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        opacity: 1;
        text-align: right;
        margin-top: 4px;
        line-height: 1.42;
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
    /* Colorblind-Safe Up/Discount (Cobalt Blue) vs Down/Premium (Vermilion/Amber Orange) */
    .txt-pos { color: #0055D4 !important; color: light-dark(#0055D4, #60A5FA) !important; opacity: 1 !important; }
    .txt-neg { color: #C2410C !important; color: light-dark(#C2410C, #FB923C) !important; opacity: 1 !important; }
    .txt-warn { color: #EA580C !important; color: light-dark(#EA580C, #FB923C) !important; opacity: 1 !important; }

    /* 6-Stage Horizontal Position Gauge (Colorblind-Safe) */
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
        grid-template-columns: repeat(6, minmax(0, 1fr));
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
        font-size: 0.68rem;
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
    .pg-seg-red.pg-active,
    .pg-seg-burgundy.pg-active { background: light-dark(#FFE4E6, rgba(244, 63, 94, 0.24)); border-color: light-dark(#881337, #F43F5E); border-width: 1.5px; }
    .pg-seg-orange.pg-active { background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.24)); border-color: light-dark(#EA580C, #FB923C); border-width: 1.5px; }
    .pg-seg-gray.pg-active,
    .pg-seg-slate.pg-active { background: light-dark(#F1F5F9, rgba(148, 163, 184, 0.24)); border-color: light-dark(#475569, #CBD5E1); border-width: 1.5px; }
    .pg-seg-sky.pg-active,
    .pg-seg-blue.pg-active { background: light-dark(#E0F2FE, rgba(56, 189, 248, 0.24)); border-color: light-dark(#0284C7, #38BDF8); border-width: 1.5px; }
    .pg-seg-cobalt.pg-active,
    .pg-seg-green.pg-active { background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.24)); border-color: light-dark(#0055D4, #3B82F6); border-width: 1.5px; }

    /* 0-Second Rule-Based Auto Commentary Box */
    .auto-comm-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.26);
        border-left: 4px solid #0055D4;
        border-radius: 10px;
        padding: 10px 13px;
        font-size: 0.83rem;
        line-height: 1.52;
        color: var(--text-color);
    }
    .auto-comm-box.comm-warn {
        background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.11));
        border-color: light-dark(rgba(136, 19, 55, 0.36), rgba(244, 63, 94, 0.36));
        border-left-color: light-dark(#881337, #F43F5E);
    }
    .auto-comm-tag {
        font-size: 0.72rem;
        font-weight: 800;
        opacity: 0.82;
        margin-bottom: 3px;
    }

    /* Right Panel: Why This Score (3 Uniform-Height 2-Row Cat Cards + Non-Truncating 9-Item Breakdown List) */
    .cat-bar-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 7px;
        margin-bottom: 11px;
        align-items: stretch;
    }
    .cat-bar-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 58px;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 9px 10px;
        min-width: 0;
        overflow: hidden;
        box-sizing: border-box;
    }
    .cat-bar-top-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 6px;
        min-width: 0;
    }
    .cat-bar-lbl {
        display: block;
        font-size: 12px;
        font-weight: 700;
        color: #334155;
        color: light-dark(#334155, #CBD5E1);
        white-space: nowrap;
        line-height: 1.3;
    }
    .cat-bar-val-row {
        display: block;
        width: 100%;
        margin-top: 7px;
    }
    .cat-bar-pts {
        font-size: 13px;
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }
    .bd-track {
        display: block;
        width: 100%;
        height: 6px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.24);
        overflow: hidden;
    }
    .bd-fill {
        display: block;
        height: 100%;
        border-radius: 999px;
    }
    .bd-fill-q,
    .bd-fill-hi { background: #0055D4; background: light-dark(#0055D4, #3B82F6); }
    .bd-fill-v,
    .bd-fill-mid { background: #0284C7; background: light-dark(#0284C7, #38BDF8); }
    .bd-fill-gold { background: #EAB308; background: light-dark(#EAB308, #FACC15); }
    .bd-fill-t { background: #6D28D9; background: light-dark(#6D28D9, #A78BFA); }
    .bd-fill-low { background: #EA580C; background: light-dark(#EA580C, #FB923C); }

    .bd-list {
        display: flex;
        flex-direction: column;
        gap: 5px;
        overflow: visible !important;
    }
    .bd-row {
        display: grid;
        grid-template-columns: minmax(136px, max-content) minmax(0, 1fr) 72px;
        align-items: center;
        gap: 8px;
        width: 100%;
        min-width: 0;
        box-sizing: border-box;
        padding: 6px 10px;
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
        overflow: visible !important;
        text-overflow: clip !important;
    }
    .bd-raw {
        display: block;
        font-size: 0.70rem;
        color: var(--text-color);
        opacity: 0.82;
        min-width: 0;
        text-align: right;
        white-space: normal;
        word-break: keep-all;
        line-height: 1.3;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    .bd-pts-wrap {
        display: flex;
        flex-direction: column;
        gap: 3px;
        align-items: flex-end;
        width: 72px;
        min-width: 72px;
        box-sizing: border-box;
    }
    .bd-pts-txt {
        display: block;
        font-size: 0.71rem;
        font-weight: 800;
        color: var(--text-color);
        white-space: nowrap;
    }

    /* Section 02: Valuation & Quality Metric Cards (Colorblind-Safe Cobalt Blue vs Amber/Burgundy) */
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
    .val-hero-good { background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.14)); border-color: light-dark(rgba(0, 85, 212, 0.42), rgba(59, 130, 246, 0.45)); }
    .val-hero-warn { background: light-dark(#FEF9C3, rgba(250, 204, 21, 0.14)); border-color: light-dark(rgba(202, 138, 4, 0.45), rgba(250, 204, 21, 0.45)); }
    .val-hero-bad { background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.16)); border-color: light-dark(rgba(234, 88, 12, 0.45), rgba(251, 146, 60, 0.45)); }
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
    .mq-tile-good { background: light-dark(rgba(219, 234, 254, 0.65), rgba(59, 130, 246, 0.14)); border-color: light-dark(rgba(0, 85, 212, 0.36), rgba(59, 130, 246, 0.40)); }
    .mq-tile-warn { background: light-dark(rgba(254, 249, 195, 0.72), rgba(250, 204, 21, 0.14)); border-color: light-dark(rgba(202, 138, 4, 0.40), rgba(250, 204, 21, 0.40)); }
    .mq-tile-bad { background: light-dark(rgba(255, 237, 213, 0.72), rgba(234, 88, 12, 0.16)); border-color: light-dark(rgba(234, 88, 12, 0.42), rgba(251, 146, 60, 0.42)); }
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
    .rev-tone-red,
    .rev-tone-burgundy { background: light-dark(#FFF1F2, rgba(244, 63, 94, 0.15)); border-color: light-dark(#881337, #F43F5E); border-left-color: light-dark(#881337, #F43F5E); }
    .rev-tone-green,
    .rev-tone-cobalt { background: light-dark(#EFF6FF, rgba(59, 130, 246, 0.15)); border-color: light-dark(#0055D4, #3B82F6); border-left-color: light-dark(#0055D4, #3B82F6); }
    .rev-tone-orange { background: light-dark(#FFF7ED, rgba(234, 88, 12, 0.16)); border-color: light-dark(#EA580C, #FB923C); border-left-color: light-dark(#EA580C, #FB923C); }
    .rev-tone-blue,
    .rev-tone-sky { background: light-dark(#F0F9FF, rgba(56, 189, 248, 0.15)); border-color: light-dark(#0284C7, #38BDF8); border-left-color: light-dark(#0284C7, #38BDF8); }
    .rev-tone-yellow,
    .rev-tone-gold { background: light-dark(#FEFCE8, rgba(250, 204, 21, 0.16)); border-color: light-dark(#CA8A04, #FACC15); border-left-color: light-dark(#CA8A04, #FACC15); }
    .rev-tone-neutral,
    .rev-tone-slate { background: light-dark(#F1F5F9, rgba(148, 163, 184, 0.13)); border-color: #94A3B8; border-left-color: #64748B; }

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
        .banner-guidance-grid {
            grid-template-columns: 1fr;
        }
        .snap-grid-4,
        .mq-grid-4,
        .rev-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .mq-grid-3 {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .pos-gauge-bar {
            grid-template-columns: repeat(3, minmax(0, 1fr));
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
        .snap-grid-4,
        .pick-metric-grid,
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
    }

    /* Clean Browser PDF / Print Compatibility */
    @media print {
        [data-testid="stSidebar"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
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
        .macro-card,
        .uv-memo-box,
        [class*="st-key-pcard_"],
        [class*="st-key-det_summary_card_"],
        [class*="st-key-standalone_ai_card_"],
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


# ---------------------------------------------------------------------------
# HTML / Black Hover Tooltip Helpers (CommonMark-Safe Single-Line Assembly)
# ---------------------------------------------------------------------------
def _compact_html(raw_html: str) -> str:
    """Collapse HTML onto a single line with zero leading indentation so Streamlit never emits <pre><code>."""
    return " ".join(line.strip() for line in raw_html.splitlines() if line.strip())


def _render_html(raw_html: str) -> None:
    st.markdown(_compact_html(raw_html), unsafe_allow_html=True)


def _esc_tip(text: Any) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("~", "&#126;")
    )


def escape_memo_html(memo_text: Any) -> str:
    """Escape personal watchlist memo text (`html.escape` + `$` -> `&#36;`) to prevent LaTeX math & HTML breakage."""
    cleaned = str(memo_text or "").strip()
    if not cleaned:
        return ""
    return html.escape(cleaned).replace("$", "&#36;").replace("~", "&#126;")


def render_memo_box_html(memo_text: Any, extra_style: str = "") -> str:
    """Build compact 1~2 line `.uv-memo-box` HTML when `memo_text` is non-empty, else return empty string."""
    safe_body = escape_memo_html(memo_text)
    if not safe_body:
        return ""
    style_attr = f' style="{extra_style.strip()}"' if extra_style and extra_style.strip() else ""
    return (
        f'<div class="uv-memo-box"{style_attr}>'
        f'<span class="uv-memo-lbl">Memo</span>'
        f'<span class="uv-memo-body">{safe_body}</span>'
        f'</div>'
    )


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
    safe_tip = str(tip_html or "").replace("~", "&#126;")
    tag = "div" if block else "span"
    return f'<{tag} class="{cls_str}" tabindex="0">{inner_html}<{tag} class="uv-tooltip">{safe_tip}</{tag}></{tag}>'


_TONE_NORMALIZATION_MAP: dict[str, str] = {
    "COBALT": "cobalt",
    "GREEN": "cobalt",
    "GOOD": "cobalt",
    "SKY": "sky",
    "CYAN": "sky",
    "BLUE": "sky",
    "PURPLE": "purple",
    "VIOLET": "purple",
    "TURN": "purple",
    "GOLD": "gold",
    "YELLOW": "gold",
    "WARN": "gold",
    "SLATE": "slate",
    "HOLD": "slate",
    "WAIT": "slate",
    "NEUTRAL": "slate",
    "GRAY": "slate",
    "GREY": "slate",
    "ORANGE": "orange",
    "AMBER": "orange",
    "SELL_MINOR": "orange",
    "SELL_TRIM": "orange",
    "BURGUNDY": "burgundy",
    "CRIMSON": "burgundy",
    "RED": "burgundy",
    "BAD": "burgundy",
    "BLOCKED": "burgundy",
    "RED_BLUE": "burgundy",
    "SELL_EXIT": "burgundy",
}

_TONE_DEFAULT_SHAPE_MAP: dict[str, str] = {
    "cobalt": "buy",
    "sky": "buy",
    "purple": "buy",
    "gold": "buy",
    "slate": "hold",
    "orange": "sell",
    "burgundy": "sell",
}

_UNICODE_SYMBOL_BY_SHAPE: dict[str, str] = {
    "buy": "●",
    "hold": "○",
    "sell": "■",
}

_LEADING_STATUS_EMOJI_PREFIXES: tuple[tuple[str, str], ...] = (
    ("🩵", "sky"),
    ("🟧", "orange"),
    ("🟥", "burgundy"),
    ("🟢", "cobalt"),
    ("🟡", "gold"),
    ("🟠", "orange"),
    ("🔴", "burgundy"),
    ("🔵", "cobalt"),
    ("🟣", "purple"),
    ("⚪", "slate"),
    ("⛔", "burgundy"),
    ("⚠️", "burgundy"),
    ("⚠", "burgundy"),
    ("✅", "cobalt"),
    ("⏳", "slate"),
    ("👀", "slate"),
    ("🌟", "purple"),
    ("●", "cobalt"),
    ("○", "slate"),
    ("■", "orange"),
)


def normalize_dot_tone(tone: Any, default: str = "slate") -> str:
    """Normalize arbitrary status/risk tone code to Okabe-Ito `cobalt|sky|purple|gold|slate|orange|burgundy`."""
    key = str(tone or "").strip().upper()
    return _TONE_NORMALIZATION_MAP.get(key, _TONE_NORMALIZATION_MAP.get(str(default).upper(), "slate"))


def resolve_symbol_shape(tone: Any, shape: str | None = None) -> str:
    """Resolve geometric shape class (`buy` -> ●, `hold` -> ○, `sell` -> ■) for a normalized tone."""
    if shape:
        sh = str(shape).strip().lower()
        if sh in ("buy", "hold", "sell"):
            return sh
    norm_t = normalize_dot_tone(tone, default="slate")
    return _TONE_DEFAULT_SHAPE_MAP.get(norm_t, "hold")


def get_unicode_shape_char(tone: Any, shape: str | None = None) -> str:
    """Return geometric Unicode character (`●`, `○`, or `■`) corresponding to `(tone, shape)`."""
    return _UNICODE_SYMBOL_BY_SHAPE[resolve_symbol_shape(tone, shape=shape)]


def strip_leading_status_emoji(text: Any) -> tuple[str, str | None]:
    """Strip a leading status emoji/symbol from `text` and return `(clean_text, inferred_tone)`."""
    s = str(text or "").strip()
    for emoji_prefix, inferred_tone in _LEADING_STATUS_EMOJI_PREFIXES:
        if s.startswith(emoji_prefix):
            return s[len(emoji_prefix) :].lstrip(), inferred_tone
    return s, None


def to_colorblind_safe_text(text: Any) -> str:
    """Replace any traffic-light `🟢`/`🔴`/`⛔`/`⚠️`/`🟠`/`👀` in plain-text widget labels with colorblind-safe circle/square emojis."""
    s = str(text or "")
    if not s:
        return s
    # Distinguish sky-cyan 1st-buy / split-buy / upward revision `🔵` when appropriate while eliminating `🟢` and `🔴`
    s = s.replace("🟢", "🔵").replace("✅", "🔵")
    s = s.replace("🔴", "🟥").replace("⛔", "🟥").replace("⚠️", "🟥").replace("⚠", "🟥")
    s = s.replace("🟠", "🟧")
    s = s.replace("👀", "⚪")
    return s


def render_symbol_html(tone: Any = "COBALT", size: str = "md", shape: str | None = None) -> str:
    """Render an Okabe-Ito colorblind-safe 3-shape CSS symbol (`.uv-sym-buy` ● | `.uv-sym-hold` ○ | `.uv-sym-sell` ■)."""
    norm_t = normalize_dot_tone(tone, default="slate")
    sh = resolve_symbol_shape(norm_t, shape=shape)
    sz_cls = " uv-sym-sm" if size == "sm" else (" uv-sym-lg" if size == "lg" else "")
    return f'<span class="uv-sym uv-sym-{sh} uv-sym-{norm_t}{sz_cls}" aria-hidden="true"></span>'


def render_dot_html(tone: Any = "COBALT", size: str = "md", shape: str | None = None) -> str:
    """Backward-compatible wrapper delegating to `render_symbol_html` (`.uv-sym-buy` / `.uv-sym-hold` / `.uv-sym-sell`)."""
    return render_symbol_html(tone=tone, size=size, shape=shape)


def render_status_badge_html(
    label: Any,
    tone: Any = None,
    pill: bool = True,
    size: str = "md",
    extra_cls: str = "",
    shape: str | None = None,
) -> str:
    """Render a colorblind-safe 3-shape CSS symbol + high-contrast status badge with OS emoji stripped."""
    clean_lbl, inferred_tone = strip_leading_status_emoji(label)
    norm_t = normalize_dot_tone(tone, default=(inferred_tone or "slate"))
    dot_sz = "sm" if size == "sm" else ("lg" if size == "lg" else "md")
    sym_el = render_symbol_html(norm_t, size=dot_sz, shape=shape)
    esc_lbl = _esc_tip(clean_lbl)
    ext = f" {extra_cls.strip()}" if extra_cls and extra_cls.strip() else ""
    if pill:
        pill_sz = " uv-pill-sm" if size == "sm" else (" uv-pill-lg" if size == "lg" else "")
        return f'<span class="uv-status-pill uv-pill-{norm_t}{pill_sz}{ext}">{sym_el}<span>{esc_lbl}</span></span>'
    return f'<span class="uv-dot-inline{ext}">{sym_el}<span>{esc_lbl}</span></span>'


def format_inline_bold_html(text: Any) -> str:
    """HTML-escape `text` and convert Markdown `**bold**` spans into `<b>bold</b>`."""
    escaped = _esc_tip(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)


def build_major_step_header_html(
    step_badge: str,
    title_ko: str,
    subtitle_ko: str = "",
    right_badge_html: str = "",
) -> str:
    """Build 1:1 unified Level-1 major section header HTML (`STEP 01-02` & `STEP 03`, 22px/800)."""
    clean_step = str(step_badge or "").strip().strip("[]").strip()
    sub_txt = str(subtitle_ko or "").strip()
    sub_div = f'<div class="major-step-sub">{_esc_tip(sub_txt)}</div>' if sub_txt else ""
    rb_str = str(right_badge_html or "").strip()
    if rb_str:
        right_div = rb_str if "major-step-right-pill" in rb_str else f'<div class="major-step-right-pill">{rb_str}</div>'
    else:
        right_div = ""
    return _compact_html(
        f"""
        <div class="major-step-header">
            <div class="major-step-main">
                <div class="major-step-title-row">
                    <span class="major-step-badge">{_esc_tip(clean_step)}</span>
                    <span class="major-step-title">{_esc_tip(title_ko)}</span>
                </div>
                {sub_div}
            </div>
            {right_div}
        </div>
        """
    )


def render_major_step_header(
    step_badge: str,
    title_ko: str,
    subtitle_ko: str = "",
    right_badge_html: str = "",
) -> None:
    """Render 1:1 unified Level-1 major section header (`STEP 01-02` & `STEP 03`)."""
    st.markdown(
        build_major_step_header_html(
            step_badge=step_badge,
            title_ko=title_ko,
            subtitle_ko=subtitle_ko,
            right_badge_html=right_badge_html,
        ),
        unsafe_allow_html=True,
    )


def build_step3_sub_header_html(
    title_ko: str,
    dot_tone: str | None = "BLUE",
    extra_left_html: str = "",
    right_badge_html: str = "",
) -> str:
    """Build unified Level-2 (`17px`, `font-weight: 700`) STEP 03 subsection header HTML."""
    lead_dot = render_dot_html(dot_tone, size="md") if dot_tone else ""
    extra_left = f" {extra_left_html.strip()}" if extra_left_html and extra_left_html.strip() else ""
    right_div = f"<div>{right_badge_html.strip()}</div>" if right_badge_html and right_badge_html.strip() else ""
    return _compact_html(
        f"""
        <div class="step3-sub-header">
            <div class="step3-sub-title">
                {lead_dot}<span>{_esc_tip(title_ko)}</span>{extra_left}
            </div>
            {right_div}
        </div>
        """
    )


def render_step3_sub_header(
    title_ko: str,
    dot_tone: str | None = "BLUE",
    extra_left_html: str = "",
    right_badge_html: str = "",
) -> None:
    """Render unified Level-2 (`17px`, `font-weight: 700`) STEP 03 subsection header."""
    st.markdown(
        build_step3_sub_header_html(
            title_ko=title_ko,
            dot_tone=dot_tone,
            extra_left_html=extra_left_html,
            right_badge_html=right_badge_html,
        ),
        unsafe_allow_html=True,
    )

