"""Global Fintech UI CSS tokens and CommonMark-safe HTML / black hover tooltip helpers."""

from __future__ import annotations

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

    /* High-Contrast Flat Circular Status Dots (.uv-dot, strictly border-radius: 50%) */
    .uv-dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        min-width: 9px;
        border-radius: 50% !important;
        flex-shrink: 0;
        vertical-align: middle;
        box-sizing: border-box;
    }
    .uv-dot-sm {
        width: 8px;
        height: 8px;
        min-width: 8px;
    }
    .uv-dot-lg {
        width: 11px;
        height: 11px;
        min-width: 11px;
    }
    .uv-dot-inline {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        vertical-align: middle;
    }
    /* GREEN: Cool Deep Emerald (zero yellow tint) */
    .uv-dot-green {
        background-color: #059669;
        background-color: light-dark(#059669, #10B981);
        box-shadow: 0 0 0 2.5px rgba(5, 150, 105, 0.22);
        box-shadow: 0 0 0 2.5px light-dark(rgba(5, 150, 105, 0.22), rgba(16, 185, 129, 0.28));
    }
    /* YELLOW: Deep Amber (#D97706 fill + 1.5px solid #92400E border in Light mode for crisp contrast on #FEF3C7) */
    .uv-dot-yellow {
        background-color: #D97706;
        background-color: light-dark(#D97706, #FBBF24);
        border: 1.5px solid #92400E;
        border: 1.5px solid light-dark(#92400E, #D97706);
        box-shadow: 0 0 0 2.5px rgba(217, 119, 6, 0.24);
        box-shadow: 0 0 0 2.5px light-dark(rgba(217, 119, 6, 0.24), rgba(251, 191, 36, 0.30));
    }
    /* ORANGE: Deep Orange / Coral (clearly separated from Amber) */
    .uv-dot-orange {
        background-color: #EA580C;
        background-color: light-dark(#EA580C, #F97316);
        box-shadow: 0 0 0 2.5px rgba(234, 88, 12, 0.24);
        box-shadow: 0 0 0 2.5px light-dark(rgba(234, 88, 12, 0.24), rgba(249, 115, 22, 0.28));
    }
    /* RED: Crimson Red */
    .uv-dot-red {
        background-color: #DC2626;
        background-color: light-dark(#DC2626, #EF4444);
        box-shadow: 0 0 0 2.5px rgba(220, 38, 38, 0.24);
        box-shadow: 0 0 0 2.5px light-dark(rgba(220, 38, 38, 0.24), rgba(239, 68, 68, 0.28));
    }
    /* BLUE: Split-Buy / Peak-Passed */
    .uv-dot-blue {
        background-color: #2563EB;
        background-color: light-dark(#2563EB, #3B82F6);
        box-shadow: 0 0 0 2.5px rgba(37, 99, 235, 0.22);
        box-shadow: 0 0 0 2.5px light-dark(rgba(37, 99, 235, 0.22), rgba(59, 130, 246, 0.28));
    }
    /* PURPLE: Bottom Scout */
    .uv-dot-purple {
        background-color: #7C3AED;
        background-color: light-dark(#7C3AED, #8B5CF6);
        box-shadow: 0 0 0 2.5px rgba(124, 58, 237, 0.22);
        box-shadow: 0 0 0 2.5px light-dark(rgba(124, 58, 237, 0.22), rgba(139, 92, 246, 0.28));
    }
    /* NEUTRAL: Neutral / Hold */
    .uv-dot-neutral {
        background-color: #64748B;
        background-color: light-dark(#64748B, #94A3B8);
        box-shadow: 0 0 0 2.5px rgba(100, 116, 139, 0.20);
        box-shadow: 0 0 0 2.5px light-dark(rgba(100, 116, 139, 0.20), rgba(148, 163, 184, 0.24));
    }

    /* Unified High-Contrast Status Pill Badges */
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
        font-size: 0.94rem;
        gap: 7px;
    }
    .uv-pill-green,
    .tier-pill-green,
    .stage5-green {
        background: #D1FAE5 !important;
        background: light-dark(#D1FAE5, rgba(16, 185, 129, 0.18)) !important;
        border: 1.5px solid #10B981 !important;
        color: #065F46 !important;
        color: light-dark(#065F46, #6EE7B7) !important;
    }
    .uv-pill-yellow,
    .tier-pill-yellow {
        background: #FEF3C7 !important;
        background: light-dark(#FEF3C7, rgba(245, 158, 11, 0.22)) !important;
        border: 1.5px solid #F59E0B !important;
        color: #92400E !important;
        color: light-dark(#92400E, #FDE68A) !important;
    }
    .uv-pill-orange,
    .tier-pill-orange,
    .stage5-amber,
    .stage5-orange {
        background: #FFEDD5 !important;
        background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.22)) !important;
        border: 1.5px solid #F97316 !important;
        color: #9A3412 !important;
        color: light-dark(#9A3412, #FDBA74) !important;
    }
    .uv-pill-red,
    .tier-pill-red,
    .stage5-red {
        background: #FEE2E2 !important;
        background: light-dark(#FEE2E2, rgba(220, 38, 38, 0.22)) !important;
        border: 1.5px solid #EF4444 !important;
        color: #991B1B !important;
        color: light-dark(#991B1B, #FCA5A5) !important;
    }
    .uv-pill-blue,
    .tier-pill-blue,
    .stage5-blue,
    .bottom-pill {
        background: #DBEAFE !important;
        background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.20)) !important;
        border: 1.5px solid #3B82F6 !important;
        color: #1E40AF !important;
        color: light-dark(#1E40AF, #93C5FD) !important;
    }
    .uv-pill-purple,
    .tier-pill-purple,
    .tier-pill-turn {
        background: #EDE9FE !important;
        background: light-dark(#EDE9FE, rgba(139, 92, 246, 0.22)) !important;
        border: 1.5px solid #8B5CF6 !important;
        color: #5B21B6 !important;
        color: light-dark(#5B21B6, #C4B5FD) !important;
    }
    .uv-pill-neutral,
    .stage5-gray {
        background: #F1F5F9 !important;
        background: light-dark(#F1F5F9, rgba(148, 163, 184, 0.18)) !important;
        border: 1.5px solid #94A3B8 !important;
        border: 1.5px solid light-dark(#94A3B8, #64748B) !important;
        color: #334155 !important;
        color: light-dark(#334155, #E2E8F0) !important;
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
    .banner-red { background: light-dark(rgba(254, 226, 226, 0.65), rgba(220, 38, 38, 0.16)); border-color: #EF4444; border-left: 5px solid #EF4444; }
    .banner-purple { background: light-dark(rgba(237, 233, 254, 0.70), rgba(139, 92, 246, 0.16)); border-color: #8B5CF6; border-left: 5px solid #8B5CF6; }
    .banner-blue { background: light-dark(rgba(219, 234, 254, 0.65), rgba(59, 130, 246, 0.15)); border-color: #3B82F6; border-left: 5px solid #3B82F6; }
    .banner-orange { background: light-dark(rgba(255, 237, 213, 0.75), rgba(234, 88, 12, 0.16)); border-color: #F97316; border-left: 5px solid #F97316; }
    .banner-yellow { background: light-dark(rgba(254, 243, 199, 0.75), rgba(245, 158, 11, 0.16)); border-color: #F59E0B; border-left: 5px solid #F59E0B; }
    .banner-green { background: light-dark(rgba(209, 250, 229, 0.65), rgba(16, 185, 129, 0.14)); border-color: #10B981; border-left: 5px solid #10B981; }
    .banner-header-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 10px;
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
    .strip-chip-green {
        background: #D1FAE5;
        background: light-dark(#D1FAE5, rgba(16, 185, 129, 0.18));
        border-color: #10B981;
        color: #065F46;
        color: light-dark(#065F46, #6EE7B7);
    }
    .strip-chip-yellow {
        background: #FEF3C7;
        background: light-dark(#FEF3C7, rgba(245, 158, 11, 0.22));
        border-color: #F59E0B;
        color: #92400E;
        color: light-dark(#92400E, #FDE68A);
    }
    .strip-chip-red {
        background: #FEE2E2;
        background: light-dark(#FEE2E2, rgba(220, 38, 38, 0.22));
        border-color: #EF4444;
        color: #991B1B;
        color: light-dark(#991B1B, #FCA5A5);
    }
    .strip-chip-blue {
        background: #DBEAFE;
        background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.20));
        border-color: #3B82F6;
        color: #1E40AF;
        color: light-dark(#1E40AF, #93C5FD);
    }
    .strip-chip-orange {
        background: #FFEDD5;
        background: light-dark(#FFEDD5, rgba(234, 88, 12, 0.22));
        border-color: #F97316;
        color: #9A3412;
        color: light-dark(#9A3412, #FDBA74);
    }
    .strip-chip-redblue {
        background: linear-gradient(135deg, light-dark(#FEE2E2, rgba(220, 38, 38, 0.22)), light-dark(#DBEAFE, rgba(59, 130, 246, 0.22)));
        border-color: #8B5CF6;
        color: light-dark(#5B21B6, #C4B5FD);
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
    .macro-card-red { border-left: 4px solid #EF4444; background: light-dark(rgba(254, 226, 226, 0.45), rgba(220, 38, 38, 0.12)); border-color: #EF4444; }
    .macro-card-yellow { border-left: 4px solid #F59E0B; background: light-dark(rgba(254, 243, 199, 0.52), rgba(245, 158, 11, 0.13)); border-color: #F59E0B; }
    .macro-card-green { border-left: 4px solid #10B981; background: light-dark(rgba(209, 250, 229, 0.42), rgba(16, 185, 129, 0.11)); border-color: #10B981; }
    .macro-card-blue { border-left: 4px solid #3B82F6; background: light-dark(rgba(219, 234, 254, 0.48), rgba(59, 130, 246, 0.12)); border-color: #3B82F6; }
    .macro-card-orange { border-left: 4px solid #F97316; background: light-dark(rgba(255, 237, 213, 0.55), rgba(234, 88, 12, 0.13)); border-color: #F97316; }
    .macro-card-redblue { border-left: 4px solid #EF4444; border-right: 4px solid #3B82F6; background: linear-gradient(135deg, light-dark(rgba(254, 226, 226, 0.45), rgba(220, 38, 38, 0.12)) 0%, light-dark(rgba(219, 234, 254, 0.45), rgba(59, 130, 246, 0.12)) 100%); border-color: #8B5CF6; }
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
        border-top: 4px solid #10b981 !important;
        background: rgba(16, 185, 129, 0.06) !important;
    }
    [class*="st-key-pcard_watch_"] {
        border-top: 4px solid #3b82f6 !important;
        background: rgba(59, 130, 246, 0.06) !important;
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
        justify-content: flex-start;
        background: rgba(148, 163, 184, 0.08);
        background: light-dark(rgba(248, 250, 252, 0.88), rgba(148, 163, 184, 0.08));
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
        line-height: 1.3;
        margin-bottom: 3px;
    }
    .pick-m-val {
        display: block;
        font-size: 15px;
        font-weight: 800;
        line-height: 1.35;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        white-space: nowrap;
    }
    .pick-m-sub {
        display: block;
        font-size: 12.5px;
        font-weight: 600;
        line-height: 1.42;
        margin-top: 2px;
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
    /* Balanced Action Buttons at Bottom of Stock Cards */
    [class*="st-key-pcard_"] [data-testid="stHorizontalBlock"]:last-of-type button {
        min-height: 38px;
        font-size: 13.5px !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        white-space: nowrap !important;
    }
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
    .st-bar-blocked { background: light-dark(rgba(254, 226, 226, 0.55), rgba(220, 38, 38, 0.15)); border-left: 5px solid #EF4444; border-color: #EF4444; }
    .st-bar-orange { background: light-dark(rgba(255, 237, 213, 0.65), rgba(234, 88, 12, 0.16)); border-left: 5px solid #F97316; border-color: #F97316; }
    .st-bar-red { background: light-dark(rgba(254, 226, 226, 0.55), rgba(220, 38, 38, 0.15)); border-left: 5px solid #EF4444; border-color: #EF4444; }
    .st-bar-green { background: light-dark(rgba(209, 250, 229, 0.52), rgba(16, 185, 129, 0.15)); border-left: 5px solid #10B981; border-color: #10B981; }
    .st-bar-yellow { background: light-dark(rgba(254, 243, 199, 0.62), rgba(245, 158, 11, 0.16)); border-left: 5px solid #F59E0B; border-color: #F59E0B; }
    .st-bar-neutral { background: light-dark(rgba(241, 245, 249, 0.75), rgba(148, 163, 184, 0.13)); border-left: 5px solid #64748B; border-color: #94A3B8; }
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
        color: #991B1B;
        color: light-dark(#991B1B, #FCA5A5);
        background: rgba(239, 68, 68, 0.12);
        border-color: rgba(239, 68, 68, 0.40);
    }
    .det-budget-warn {
        color: #9A3412;
        color: light-dark(#9A3412, #FDBA74);
        background: rgba(249, 115, 22, 0.13);
        border-color: rgba(249, 115, 22, 0.42);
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
    .txt-pos { color: #059669 !important; color: light-dark(#059669, #10b981) !important; opacity: 1 !important; }
    .txt-neg { color: #dc2626 !important; color: light-dark(#dc2626, #f43f5e) !important; opacity: 1 !important; }
    .txt-warn { color: #B45309 !important; color: light-dark(#B45309, #FBBF24) !important; opacity: 1 !important; }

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

    /* Right Panel: Why This Score (3 Equal-Height 2-Row Cat Cards + 9-Item Breakdown List) */
    .cat-bar-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 6px;
        margin-bottom: 11px;
        align-items: stretch;
    }
    .cat-bar-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 10px;
        padding: 8px 9px;
        min-width: 0;
        overflow: hidden;
        box-sizing: border-box;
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
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 4px 6px;
        margin-top: 5px;
    }
    .cat-bar-pts {
        font-size: 13px;
        font-weight: 800;
        color: #0F172A;
        color: light-dark(#0F172A, #F8FAFC);
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }
    .cat-bar-val-row .bd-track {
        flex: 1 1 24px;
        min-width: 24px;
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
        grid-template-columns: minmax(118px, max-content) minmax(0, 1fr) 70px;
        align-items: center;
        gap: 8px;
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
        width: 70px;
        min-width: 70px;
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
    .val-hero-warn { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.42); }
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
    .rev-tone-red { background: light-dark(rgba(254, 226, 226, 0.52), rgba(220, 38, 38, 0.14)); border-color: #EF4444; border-left-color: #EF4444; }
    .rev-tone-green { background: light-dark(rgba(209, 250, 229, 0.50), rgba(16, 185, 129, 0.14)); border-color: #10B981; border-left-color: #10B981; }
    .rev-tone-orange { background: light-dark(rgba(255, 237, 213, 0.60), rgba(234, 88, 12, 0.15)); border-color: #F97316; border-left-color: #F97316; }
    .rev-tone-blue { background: light-dark(rgba(219, 234, 254, 0.55), rgba(59, 130, 246, 0.14)); border-color: #3B82F6; border-left-color: #3B82F6; }
    .rev-tone-yellow { background: light-dark(rgba(254, 243, 199, 0.60), rgba(245, 158, 11, 0.16)); border-color: #F59E0B; border-left-color: #F59E0B; }
    .rev-tone-neutral { background: light-dark(rgba(241, 245, 249, 0.70), rgba(148, 163, 184, 0.12)); border-color: #94A3B8; border-left-color: #64748B; }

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
    "GREEN": "green",
    "GOOD": "green",
    "YELLOW": "yellow",
    "WARN": "yellow",
    "ORANGE": "orange",
    "AMBER": "orange",
    "RED": "red",
    "BAD": "red",
    "BLOCKED": "red",
    "RED_BLUE": "red",
    "BLUE": "blue",
    "PURPLE": "purple",
    "TURN": "purple",
    "NEUTRAL": "neutral",
    "GRAY": "neutral",
    "GREY": "neutral",
}

_LEADING_STATUS_EMOJI_PREFIXES: tuple[tuple[str, str], ...] = (
    ("🟢", "green"),
    ("🟡", "yellow"),
    ("🟠", "orange"),
    ("🔴", "red"),
    ("🔵", "blue"),
    ("🟣", "purple"),
    ("⚪", "neutral"),
    ("⛔", "red"),
    ("⚠️", "red"),
    ("⚠", "red"),
    ("✅", "green"),
    ("⏳", "neutral"),
)


def normalize_dot_tone(tone: Any, default: str = "neutral") -> str:
    """Normalize arbitrary status/risk tone code to one of `green|yellow|orange|red|blue|purple|neutral`."""
    key = str(tone or "").strip().upper()
    return _TONE_NORMALIZATION_MAP.get(key, default)


def strip_leading_status_emoji(text: Any) -> tuple[str, str | None]:
    """Strip a leading 3D status emoji from `text` and return `(clean_text, inferred_dot_tone)`."""
    s = str(text or "").strip()
    for emoji_prefix, inferred_tone in _LEADING_STATUS_EMOJI_PREFIXES:
        if s.startswith(emoji_prefix):
            return s[len(emoji_prefix) :].lstrip(), inferred_tone
    return s, None


def render_dot_html(tone: Any = "GREEN", size: str = "md") -> str:
    """Render a high-contrast flat circular CSS dot (`.uv-dot`, `border-radius: 50%`)."""
    norm_t = normalize_dot_tone(tone, default="neutral")
    sz_cls = " uv-dot-sm" if size == "sm" else (" uv-dot-lg" if size == "lg" else "")
    return f'<span class="uv-dot uv-dot-{norm_t}{sz_cls}" aria-hidden="true"></span>'


def render_status_badge_html(
    label: Any,
    tone: Any = None,
    pill: bool = True,
    size: str = "md",
    extra_cls: str = "",
) -> str:
    """Render a flat circular CSS dot + high-contrast status badge (or inline dot+label) with OS emoji stripped."""
    clean_lbl, inferred_tone = strip_leading_status_emoji(label)
    norm_t = normalize_dot_tone(tone, default=(inferred_tone or "neutral"))
    dot_sz = "sm" if size == "sm" else ("lg" if size == "lg" else "md")
    dot_el = render_dot_html(norm_t, size=dot_sz)
    esc_lbl = _esc_tip(clean_lbl)
    ext = f" {extra_cls.strip()}" if extra_cls and extra_cls.strip() else ""
    if pill:
        pill_sz = " uv-pill-sm" if size == "sm" else (" uv-pill-lg" if size == "lg" else "")
        return f'<span class="uv-status-pill uv-pill-{norm_t}{pill_sz}{ext}">{dot_el}<span>{esc_lbl}</span></span>'
    return f'<span class="uv-dot-inline{ext}">{dot_el}<span>{esc_lbl}</span></span>'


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

