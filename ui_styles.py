"""Global Fintech UI CSS tokens and CommonMark-safe HTML / black hover tooltip helpers."""

from __future__ import annotations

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
    .tier-pill-green {
        background: rgba(16, 185, 129, 0.16);
        border: 1.5px solid #10b981;
        color: var(--text-color) !important;
    }
    .tier-pill-yellow {
        background: rgba(245, 158, 11, 0.17);
        border: 1.5px solid #f59e0b;
        color: var(--text-color) !important;
    }
    .tier-pill-red {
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
    .tier-pill-turn {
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

    /* Stock Detail View (01 ~ 06) Fintech Components */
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

