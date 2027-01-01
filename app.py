"""Streamlit main dashboard for US Mega-Cap Quality & Value Screener."""

from __future__ import annotations

import importlib
import inspect
import os
import sys
import types
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Dependency-Ordered Conditional Hot-Reload Guard (Streamlit Cloud git-pull safe)
# ---------------------------------------------------------------------------
# Reloads loaded local modules in strict 5-tier topological order ONLY when:
#   1) any tracked local `.py` file's `os.path.getmtime` changed on disk (e.g. `git pull`), OR
#   2) a warm Python process already had local modules cached in `sys.modules` prior to the
#      initial mtime snapshot registration (one-time upgrade transition from older commits).
# Normal UI clicks/reruns perform 0 `importlib.reload()` calls.
HOT_RELOAD_DEPENDENCY_ORDER: tuple[str, ...] = (
    "config",           # 1) Root configuration & constants (MUST reload first)
    "db_cache",         # 2) Cache & UI styles
    "ui_styles",
    "universe",         # 3) Universe & Watchlist store
    "watchlist_store",
    "macro_engine",     # 4) Macro & Stock data engines
    "stock_engine",
    "scorer",           # 5) Scorer, Charts & AI analyst (`scorer` before `ai_analyst`)
    "charts",
    "ai_analyst",
)
_HOT_RELOAD_STATE_MOD_KEY: str = "_us_value_screener_hot_reload_state"


def sync_project_modules_on_change(
    base_dir: Path | None = None,
    mtime_getter: Any = None,
) -> list[str]:
    """Reload `sys.modules` project modules in strict dependency order only when `.py` mtimes change."""
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent
    get_mtime = mtime_getter if callable(mtime_getter) else os.path.getmtime

    current_mtimes: dict[str, float] = {}
    for mod_name in (*HOT_RELOAD_DEPENDENCY_ORDER, "app"):
        fpath = root / f"{mod_name}.py"
        try:
            current_mtimes[mod_name] = float(get_mtime(fpath))
        except OSError:
            current_mtimes[mod_name] = -1.0

    state_mod = sys.modules.get(_HOT_RELOAD_STATE_MOD_KEY)
    prev_mtimes: dict[str, float] | None = (
        getattr(state_mod, "mtimes", None) if isinstance(state_mod, types.ModuleType) else None
    )

    preloaded = [m for m in HOT_RELOAD_DEPENDENCY_ORDER if isinstance(sys.modules.get(m), types.ModuleType)]
    if prev_mtimes is None:
        # Cold start (`preloaded == []`) -> 0 reloads; warm process upgrade (`preloaded != []`) -> 1 ordered sync
        needs_reload = len(preloaded) > 0
    else:
        needs_reload = any(current_mtimes.get(k) != prev_mtimes.get(k) for k in current_mtimes)

    reloaded: list[str] = []
    if needs_reload:
        for mod_name in HOT_RELOAD_DEPENDENCY_ORDER:
            mod_obj = sys.modules.get(mod_name)
            if isinstance(mod_obj, types.ModuleType):
                importlib.reload(mod_obj)
                reloaded.append(mod_name)

    if not isinstance(state_mod, types.ModuleType):
        state_mod = types.ModuleType(_HOT_RELOAD_STATE_MOD_KEY)
        sys.modules[_HOT_RELOAD_STATE_MOD_KEY] = state_mod
    state_mod.mtimes = dict(current_mtimes)  # type: ignore[attr-defined]
    return reloaded


sync_project_modules_on_change()

from config import (
    ACTION_SIGNAL_LABELS,
    DEFAULT_CATEGORY_WEIGHTS,
    MAX_WATCHLIST_MEMO_LEN,
    TARGET_UNIVERSE_SIZE,
    VALUATION_BASELINE_CAP_FIN_PBR,
    VALUATION_BASELINE_CAP_FIN_PER,
    VALUATION_BASELINE_CAP_STD_EV_EBITDA,
    VALUATION_BASELINE_CAP_STD_PER,
    get_family_profiles,
    normalize_ticker,
    resolve_profile,
    sanitize_profile_id,
)
from db_cache import clear_all_cache, clear_daily_caches, default_cache
from ui_styles import (
    CUSTOM_CSS,
    _compact_html,
    _esc_tip,
    _render_html,
    _tip_html,
    build_major_step_header_html,
    build_step3_sub_header_html,
    escape_memo_html,
    format_inline_bold_html,
    render_dot_html,
    render_major_step_header,
    render_memo_box_html,
    render_status_badge_html,
    render_step3_sub_header,
    render_symbol_html,
    strip_leading_status_emoji,
    to_colorblind_safe_text,
)
from universe import build_universe, parse_custom_tickers
from watchlist_store import (
    get_watchlist_memos,
    get_watchlist_meta,
    init_watchlist_session,
    normalize_watchlist_tickers,
    set_watchlist_memo_session,
    set_watchlist_session,
    toggle_watchlist_cb,
)
from macro_engine import build_strategy_briefing, get_macro_dashboard, resolve_tier_header_badges
from stock_engine import (
    build_financial_statement_tables,
    build_short_term_timing_summary,
    build_universe_dataset,
    compute_conservative_1y_target,
    fetch_consensus_estimates,
    get_estimate_revision_data,
)
from scorer import (
    build_score_breakdown,
    classify_bento_bucket,
    detect_sector_concentration,
    evaluate_stock_sell_signal,
    evaluate_valuation_regime,
    generate_rule_based_commentary,
    score_universe,
    select_top_watchlist_stocks,
)
from charts import (
    build_consensus_target_chart,
    build_earnings_trend_chart,
    build_financial_metric_bar_chart,
    build_price_vs_estimate_90d_chart,
    build_technical_entry_chart,
    build_valuation_band_chart,
)
from ai_analyst import (
    analyze_stock_with_gemini,
    fetch_ticker_news,
    get_cached_ai_report,
    get_gemini_status_summary,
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

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session-Cached Core Data Pipeline Loader
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def load_core_screener_data(
    custom_tickers_str: str,
    force_flag: int,
    full_force: bool = False,
    schema_ver: str = "phase4_70_v1",
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Load 70-stock Method-B universe snapshots, 5Y technicals, and 5Y quarterly fundamentals (backed by SQLite TTL cache)."""
    _ = (force_flag, schema_ver)
    do_full = bool(full_force)
    prog_bar = st.progress(
        0.03,
        text=f"S&P 500 · Nasdaq-100 핵심 {TARGET_UNIVERSE_SIZE}종목 유니버스 구성 중...",
    )
    try:
        def _on_prog(frac: float, msg: str) -> None:
            prog_bar.progress(max(0.0, min(1.0, float(frac))), text=msg)

        _, universe_df = build_universe(
            custom_tickers=custom_tickers_str,
            target_size=TARGET_UNIVERSE_SIZE,
            force_refresh=do_full,
        )
        metrics_df, histories = build_universe_dataset(
            universe_df=universe_df,
            force_refresh=do_full,
            max_workers=4,
            progress_callback=_on_prog,
        )
    finally:
        prog_bar.empty()
    return metrics_df, histories


VIEW3_ACTION_SIGNAL_MAP: dict[str, str] = {
    ACTION_SIGNAL_LABELS["STRONG_BUY"]: "🔵 강력 분할매수 — 핵심 매수 구간",
    ACTION_SIGNAL_LABELS["FIRST_BUY"]: "🩵 1차 분할매수 — 우량 주도주 눌림목",
    ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]: "⚪ 저평가 우량 Top 5 — 목표 매수가 대기",
    ACTION_SIGNAL_LABELS["HOLD"]: "⚪ 중립 · 보유",
    ACTION_SIGNAL_LABELS["WARNING"]: "🟥 실적 하향 주의",
}
ACTION_SIGNAL_DISPLAY: dict[str, str] = dict(VIEW3_ACTION_SIGNAL_MAP)

VIEW3_SELL_SIGNAL_MAP: dict[str, str] = {
    "HOLD_KEEP_0": "⚪ 보유 유지 (0%)",
    "SELL_MINOR_5_10": "🟧 소폭 익절 (5~10%)",
    "SELL_TRIM_10_20": "🟧 분할 익절 (10~20%)",
    "SELL_FUNDAMENTAL_EXIT": "🟥 실적 훼손 (50%+)",
}


def _display_signal(sig: Any) -> str:
    s = str(sig or "")
    if s in VIEW3_ACTION_SIGNAL_MAP:
        return VIEW3_ACTION_SIGNAL_MAP[s]
    if s in VIEW3_ACTION_SIGNAL_MAP.values():
        return s
    return to_colorblind_safe_text(s)


def _display_sell_signal(code_or_label: Any) -> str:
    s = str(code_or_label or "").strip()
    if s in VIEW3_SELL_SIGNAL_MAP:
        return VIEW3_SELL_SIGNAL_MAP[s]
    if "실적 훼손" in s:
        return VIEW3_SELL_SIGNAL_MAP["SELL_FUNDAMENTAL_EXIT"]
    if "분할 익절" in s:
        return VIEW3_SELL_SIGNAL_MAP["SELL_TRIM_10_20"]
    if "소폭 익절" in s:
        return VIEW3_SELL_SIGNAL_MAP["SELL_MINOR_5_10"]
    return VIEW3_SELL_SIGNAL_MAP["HOLD_KEEP_0"]


_MS_WRAP_KW: dict[str, Any] = (
    {"wrap": True} if "wrap" in inspect.signature(st.multiselect).parameters else {}
)


def apply_view3_filters(
    df: pd.DataFrame,
    selected_sectors: list[str] | None = None,
    selected_signals: list[str] | None = None,
    only_watchlist: bool = False,
    selected_index: str = "전체",
    selected_track: str = "전체",
    persistent_wl: set[str] | None = None,
    manual_wl: set[str] | None = None,
) -> pd.DataFrame:
    """Filter View 3 comparison DataFrame; empty `selected_sectors` / `selected_signals` means include ALL."""
    out = df.copy()
    if selected_sectors:
        out = out[out["Sector"].isin(selected_sectors)]
    if selected_signals:
        sig_map = globals().get("VIEW3_ACTION_SIGNAL_MAP") or {}
        if sig_map:
            norm_targets = {sig_map.get(str(s), str(s)) for s in selected_signals}
            mapped_col = out["Action_Signal"].map(lambda x: sig_map.get(str(x), str(x)))
            out = out[out["Action_Signal"].isin(selected_signals) | mapped_col.isin(norm_targets)]
        else:
            out = out[out["Action_Signal"].isin(selected_signals)]
    if only_watchlist or selected_index == "★ 관심종목":
        out = out[out["Ticker"].isin(persistent_wl or set())]
    elif selected_index == "🔍 수동 분석 티커":
        out = out[out["Ticker"].isin(manual_wl or set())]
    elif selected_index != "전체":
        out = out[out["Index_Tag"] == selected_index]
    if selected_track != "전체":
        out = out[out["Track"] == selected_track]
    return out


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
if not st.session_state.get("_expired_cache_purged"):
    try:
        default_cache.clear_expired()
    except Exception:
        pass
    st.session_state["_expired_cache_purged"] = True

if "ai_reports" not in st.session_state:
    st.session_state["ai_reports"] = {}
if "_force_counter" not in st.session_state:
    st.session_state["_force_counter"] = 0

VIEW_OPTIONS: list[str] = ["시그널 보드", "종목 상세", "밸류·마진 비교"]
if "active_view" not in st.session_state or st.session_state["active_view"] not in VIEW_OPTIONS:
    st.session_state["active_view"] = "시그널 보드"


def resolve_default_detail_ticker(
    scored_df: pd.DataFrame,
    watchlist_tickers: Iterable[str] | None = None,
) -> str:
    """Resolve default ticker for `02 종목 상세` before any manual user selection.

    Priority:
      1) First valid ticker in active profile's `⭐ 관심종목` (`watchlist_tickers` registration order)
      2) Highest `Total_Score` among `STRONG_BUY` (or highest `Total_Score` among `FIRST_BUY` if none)
      3) Highest `Total_Score` across the entire universe
    """
    if scored_df is None or scored_df.empty or "Ticker" not in scored_df.columns:
        return ""

    if "Close" in scored_df.columns:
        valid_df = scored_df[scored_df["Close"].notna()].copy()
        if valid_df.empty:
            valid_df = scored_df.copy()
    else:
        valid_df = scored_df.copy()

    if valid_df.empty:
        return ""

    valid_set = set(valid_df["Ticker"].astype(str).tolist())

    # 1순위: Active profile's `⭐ 관심종목` in registration order
    for raw_sym in (watchlist_tickers or []):
        if raw_sym is None:
            continue
        raw_s = str(raw_sym).strip()
        if raw_s in valid_set:
            return raw_s
        norm_s = normalize_ticker(raw_s)
        if norm_s and norm_s in valid_set:
            return norm_s

    if "Total_Score" in valid_df.columns:
        ranked_df = valid_df.copy()
        ranked_df["_score_sort"] = pd.to_numeric(ranked_df["Total_Score"], errors="coerce").fillna(-1e9)
        sort_cols = ["_score_sort"]
        sort_asc = [False]
        if "Rank" in ranked_df.columns:
            ranked_df["_rank_sort"] = pd.to_numeric(ranked_df["Rank"], errors="coerce").fillna(1e9)
            sort_cols.append("_rank_sort")
            sort_asc.append(True)
        ranked_df = ranked_df.sort_values(by=sort_cols, ascending=sort_asc, kind="mergesort")
    else:
        ranked_df = valid_df

    # 2순위: `STRONG_BUY` #1 by Total_Score -> fallback `FIRST_BUY` #1 by Total_Score
    sb_label = ACTION_SIGNAL_LABELS["STRONG_BUY"]
    fb_label = ACTION_SIGNAL_LABELS["FIRST_BUY"]
    if "Action_Signal" in ranked_df.columns:
        sig_s = ranked_df["Action_Signal"].astype(str)
        sb_sub = ranked_df[sig_s.isin({sb_label, "STRONG_BUY"})]
        if not sb_sub.empty:
            return str(sb_sub.iloc[0]["Ticker"])
        fb_sub = ranked_df[sig_s.isin({fb_label, "FIRST_BUY"})]
        if not fb_sub.empty:
            return str(fb_sub.iloc[0]["Ticker"])
    elif "Bento_Bucket" in ranked_df.columns:
        b_s = ranked_df["Bento_Bucket"].astype(str)
        sb_sub = ranked_df[b_s == "STRONG_BUY"]
        if not sb_sub.empty:
            return str(sb_sub.iloc[0]["Ticker"])
        fb_sub = ranked_df[b_s == "FIRST_BUY"]
        if not fb_sub.empty:
            return str(fb_sub.iloc[0]["Ticker"])

    # 3순위: Overall universe #1 by Total_Score
    return str(ranked_df.iloc[0]["Ticker"])


def _navigate_to_ticker(sym: str) -> None:
    """1-click callback to open `종목 상세` view focused on `sym`."""
    st.session_state["selected_ticker"] = sym
    st.session_state["deep_dive_ticker_select"] = sym
    st.session_state["_detail_ticker_manual"] = True
    st.session_state["active_view"] = "종목 상세"
    if not st.session_state.get("detail_expand_all", False):
        st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _navigate_to_view(view_name: str) -> None:
    if view_name in VIEW_OPTIONS:
        st.session_state["active_view"] = view_name


def _on_detail_ticker_change() -> None:
    picked = st.session_state.get("deep_dive_ticker_select")
    if picked:
        st.session_state["selected_ticker"] = picked
        st.session_state["_detail_ticker_manual"] = True
    if not st.session_state.get("detail_expand_all", False):
        st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _on_detail_watchlist_toggle(sym: str, uid: str) -> None:
    """Keep `02 종목 상세` focused on `sym` when toggling its star directly inside the detail summary card."""
    st.session_state["selected_ticker"] = sym
    st.session_state["deep_dive_ticker_select"] = sym
    st.session_state["_detail_ticker_manual"] = True
    toggle_watchlist_cb(sym, uid)


def _toggle_detail_expand_all() -> None:
    st.session_state["detail_expand_all"] = not bool(st.session_state.get("detail_expand_all", False))
    st.session_state["_detail_exp_nonce"] = int(st.session_state.get("_detail_exp_nonce", 0)) + 1


def _clear_custom_tickers() -> None:
    st.session_state["custom_tickers_raw"] = ""
    st.session_state["_last_watchlist_tuple"] = ()


# ---------------------------------------------------------------------------
# Zero-PIN Family Profile Resolution (`본인 / BG / SM`) & `?user=` URL Sync
# ---------------------------------------------------------------------------
family_profiles: list[tuple[str, str]] = get_family_profiles()
profile_label_map: dict[str, str] = dict(family_profiles)

try:
    _qp_raw_obj = st.query_params.get("user", "")
    if isinstance(_qp_raw_obj, (list, tuple)):
        _qp_raw_obj = _qp_raw_obj[0] if _qp_raw_obj else ""
    raw_qp_user = str(_qp_raw_obj or "").strip()
except Exception:
    raw_qp_user = ""

if "active_profile_id" not in st.session_state:
    init_uid, _ = resolve_profile(raw_qp_user, family_profiles)
    st.session_state["active_profile_id"] = init_uid
    st.session_state["_synced_qp_user"] = init_uid
    if raw_qp_user and raw_qp_user != init_uid:
        try:
            st.query_params["user"] = init_uid
        except Exception:
            pass
elif raw_qp_user and sanitize_profile_id(raw_qp_user, fallback="") != st.session_state.get("_synced_qp_user"):
    # Sync if URL `?user=` was edited directly in the browser address bar
    ext_uid, _ = resolve_profile(raw_qp_user, family_profiles)
    st.session_state["active_profile_id"] = ext_uid
    st.session_state["_synced_qp_user"] = ext_uid
    if raw_qp_user != ext_uid:
        try:
            st.query_params["user"] = ext_uid
        except Exception:
            pass

active_profile_id: str = resolve_profile(st.session_state.get("active_profile_id"), family_profiles)[0]
st.session_state["active_profile_id"] = active_profile_id
active_profile_label: str = profile_label_map.get(active_profile_id, "본인")


def _on_switch_profile(target_uid: str) -> None:
    """One-click zero-PIN profile switch callback updating `?user=` query param and profile watchlist immediately."""
    uid, _ = resolve_profile(target_uid, family_profiles)
    st.session_state["active_profile_id"] = uid
    st.session_state["_synced_qp_user"] = uid
    try:
        st.query_params["user"] = uid
    except Exception:
        pass
    init_watchlist_session(force_refresh=False, user_id=uid)


with st.sidebar:
    with st.container(key="sidebar_profile_box"):
        _render_html(
            f'<div class="profile-switcher-lbl">'
            f'<span>👤 사용자 프로필</span>'
            f'<span class="profile-active-tag">{_esc_tip(active_profile_label)}</span>'
            f'</div>'
        )
        p_cols = st.columns(max(1, len(family_profiles)), gap="small")
        for p_idx, (p_uid, p_lbl) in enumerate(family_profiles):
            with p_cols[p_idx]:
                st.button(
                    p_lbl,
                    key=f"prof_switch_btn_{p_uid}",
                    type="primary" if p_uid == active_profile_id else "secondary",
                    on_click=_on_switch_profile,
                    args=(p_uid,),
                    width="stretch",
                )
        _render_html(
            '<div class="profile-switcher-cap">'
            '주소창 URL을 홈 화면에 추가하면 현재 프로필로 바로 열립니다'
            '</div>'
        )

    st.markdown("## ⚙️ 스크리너 제어판")
    full_cache_reset = st.checkbox(
        "재무제표(7일)·AI 진단(24시간) 캐시까지 전체 초기화",
        value=False,
        key="full_cache_reset_chk",
        help="기본값(해제)일 때는 주가·거시지표·컨센서스·뉴스(12시간 캐시)와 원격 관심종목만 빠르게 갱신합니다. 체크 시 7일 SEC 재무제표와 24시간 Gemini AI 진단 캐시까지 모두 초기화합니다.",
    )
    if st.button("🔄 실시간 데이터 강제 새로고침", type="primary", width="stretch"):
        if full_cache_reset:
            clear_all_cache()
            st.session_state["ai_reports"] = {}
            st.session_state["_trigger_full_force"] = True
        else:
            clear_daily_caches()
            st.session_state["_trigger_full_force"] = False
        st.cache_data.clear()
        st.session_state["_force_counter"] += 1
        st.session_state["_trigger_hard_refresh"] = True
        st.rerun()

    st.divider()
    st.markdown("### ➕ 분석 티커 수동 추가 (유니버스 외)")
    custom_tickers_input = st.text_input(
        "티커 입력 (쉼표 구분, Enter 또는 적용 클릭)",
        key="custom_tickers_raw",
        placeholder="예: NKE, TSM, SNOW, DIS",
        help=f"기본 {TARGET_UNIVERSE_SIZE}개 유니버스 외 미국 주식을 임시 분석 대상에 추가합니다. 영구 보관은 카드 우측 상단의 ☆ 버튼을 눌러 ⭐ 관심종목에 등록하세요.",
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
# Load Persistent Watchlist (Per Active Profile) + Macro + Stock Universe Data
# ---------------------------------------------------------------------------
hard_refresh_now = bool(st.session_state.get("_trigger_hard_refresh", False))
full_force_now = bool(st.session_state.get("_trigger_full_force", False))
persistent_watchlist: list[str] = init_watchlist_session(
    force_refresh=hard_refresh_now,
    user_id=active_profile_id,
)
persistent_wl_set: set[str] = set(persistent_watchlist)
persistent_wl_memos: dict[str, str] = get_watchlist_memos(user_id=active_profile_id)
watchlist_sync_meta: dict[str, Any] = get_watchlist_meta(user_id=active_profile_id)

manual_custom_tickers = parse_custom_tickers(custom_tickers_input)
manual_custom_set = set(manual_custom_tickers)

# Only pass outside-base tickers into `load_core_screener_data` cache key so toggling ☆/★ on base-45 stocks hits 0ms cache!
known_base_set: set[str] = st.session_state.get("_known_base_tickers", set())
extra_wl_for_universe = [t for t in persistent_watchlist if t not in known_base_set]
merged_extra_tickers = sorted(set(manual_custom_tickers) | set(extra_wl_for_universe))
merged_extra_str = ",".join(merged_extra_tickers)

with st.spinner("거시경제 지표·시장 타이밍 및 우량주 데이터를 분석 중입니다..."):
    macro_dash = get_macro_dashboard(force_refresh=hard_refresh_now)
    if not isinstance(macro_dash, dict) or "macro_status" not in macro_dash:
        macro_dash = get_macro_dashboard(force_refresh=True)
    metrics_df, histories_map = load_core_screener_data(
        custom_tickers_str=merged_extra_str,
        force_flag=st.session_state["_force_counter"],
        full_force=full_force_now,
    )
    if not metrics_df.empty and "Index_Tag" in metrics_df.columns:
        st.session_state["_known_base_tickers"] = set(
            metrics_df.loc[metrics_df["Index_Tag"] != "CUSTOM", "Ticker"].astype(str).tolist()
        )
    scored_df = score_universe(
        metrics_df,
        custom_weights={"quality": w_quality, "valuation": w_valuation, "timing": w_timing},
        macro_dash=macro_dash,
    )

if hard_refresh_now:
    st.session_state["_trigger_hard_refresh"] = False
    st.session_state["_trigger_full_force"] = False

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
        st.session_state["_detail_ticker_manual"] = True
    st.session_state["_last_watchlist_tuple"] = tuple(user_watchlist)

# Apply deferred navigation (e.g. DataFrame row click) BEFORE resolving default detail ticker
valid_ticker_set = set(scored_df["Ticker"].tolist()) if not scored_df.empty else set()
_pending_tkr = st.session_state.pop("_pending_nav_ticker", None)
_pending_vw = st.session_state.pop("_pending_nav_view", None)
if _pending_tkr and _pending_tkr in valid_ticker_set:
    st.session_state["selected_ticker"] = _pending_tkr
    st.session_state["deep_dive_ticker_select"] = _pending_tkr
    st.session_state["_detail_ticker_manual"] = True
if _pending_vw in VIEW_OPTIONS:
    st.session_state["active_view"] = _pending_vw

# Resolve default `02 종목 상세` ticker dynamically when user has not manually chosen a ticker yet
if valid_ticker_set:
    default_detail_tkr = resolve_default_detail_ticker(scored_df, persistent_watchlist)
    is_manual_detail_tkr = bool(st.session_state.get("_detail_ticker_manual", False))
    if (not is_manual_detail_tkr) or (st.session_state.get("selected_ticker") not in valid_ticker_set):
        if st.session_state.get("selected_ticker") not in valid_ticker_set:
            st.session_state["_detail_ticker_manual"] = False
        chosen_default = default_detail_tkr if default_detail_tkr in valid_ticker_set else str(scored_df["Ticker"].iloc[0])
        st.session_state["selected_ticker"] = chosen_default
        st.session_state["deep_dive_ticker_select"] = chosen_default
    elif st.session_state.get("deep_dive_ticker_select") not in valid_ticker_set:
        st.session_state["deep_dive_ticker_select"] = st.session_state["selected_ticker"]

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
        gemini_line = "🤖 Gemini 모델: ⚪ `GEMINI_API_KEY` 미설정"
    wl_mode_short = "GitHub 동기화" if watchlist_sync_meta.get("sync_mode") == "github" else "로컬 저장"
    st.caption(
        f"📦 유니버스: **{len(scored_df)}개 종목** | ⭐ 관심종목({active_profile_label}): **{len(persistent_watchlist)}개** ({wl_mode_short})\n\n"
        f"🗄️ SQLite 활성 캐시: **{cache_stats['active_entries']}건** | {gemini_line}\n\n"
        f"🕒 매크로 기준시각(UTC): `{str(macro_dash.get('fetched_at', ''))[:19].replace('T', ' ')}`"
    )


def _compute_extra_price_stats(df: pd.DataFrame, histories: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Fast vectorized fallback ensuring `Display_YTD_Pct`, `High_52W_DD_Pct`, and `PER_5Y_Gap_Pct` exist without per-rerun 5Y loops."""
    _ = histories
    if df.empty:
        return df
    required = {"High_52W_DD_Pct", "Display_YTD_Pct", "PER_5Y_Gap_Pct", "Bento_Bucket"}
    if required.issubset(df.columns):
        return df

    out = df.copy()
    if "High_52W_DD_Pct" not in out.columns:
        out["High_52W_DD_Pct"] = pd.to_numeric(out.get("High_52W_Drawdown_Pct", np.nan), errors="coerce")
    if "Display_YTD_Pct" not in out.columns:
        ytd_s = pd.to_numeric(out.get("YTD_Return_Pct", np.nan), errors="coerce")
        if ytd_s.isna().all():
            ytd_s = pd.to_numeric(out.get("Perf_YTD_Pct", np.nan), errors="coerce")
        out["Display_YTD_Pct"] = ytd_s
    if "PER_5Y_Gap_Pct" not in out.columns:
        curr_pe = pd.to_numeric(out.get("Current_PER", np.nan), errors="coerce")
        med_pe = pd.to_numeric(out.get("PER_5Y_Median", np.nan), errors="coerce")
        valid_pe = (curr_pe > 0) & (med_pe > 0)
        disc_s = pd.to_numeric(out.get("PER_5Y_Discount_Pct", np.nan), errors="coerce")
        out["PER_5Y_Gap_Pct"] = np.where(
            valid_pe,
            ((curr_pe / med_pe - 1.0) * 100.0).round(1),
            (-disc_s).round(1),
        )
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
                    <span class="masthead-pill">S&amp;P 500 · Nasdaq-100 핵심 <b class="uv-num">{len(scored_df)}</b>종목</span>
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
macro_caution_tier = str(
    macro_dash.get("macro_caution_tier") or tactical_details.get("macro_caution_tier") or "NONE"
).upper()
bottom_scout_mode = str(
    macro_dash.get("bottom_scout_mode") or tactical_details.get("bottom_scout_mode") or "NONE"
).upper()
overheated_submode = str(
    macro_dash.get("overheated_submode") or tactical_details.get("overheated_submode") or "NONE"
).upper()
position_scale = float(macro_dash.get("position_scale", 1.0))
scale_pct_int = int(round(position_scale * 100))
_fallback_scale_lbl = "신규 매수 보류 (0%)" if scale_pct_int <= 0 else f"평소 예산의 {scale_pct_int}%"
scale_label = str(tactical_details.get("position_scale_label") or _fallback_scale_lbl)
active_warnings = macro_dash.get("active_warnings", [])
active_bottom_signals = macro_dash.get("active_bottom_signals", [])
sub_tags = tactical_details.get("sub_tags", [])
is_buy_locked = tactical_action == "LOCK_DEFENSE"
is_overheated = tactical_action == "OVERHEATED_CAUTION"
is_overheated_lock = is_overheated and (position_scale <= 0.0 or overheated_submode == "RSI_LOCK")
is_skew_partial = is_overheated and (not is_overheated_lock)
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
    "BOTTOM_SCOUT": (
        "<b>발동 조건</b><br/>1단계 Macro 위험(RED) 상태에서 ① 선행 정찰(60%): S&amp;P 500 -18.5% 이하 &amp; "
        "(VIX 35+ 피크아웃 또는 그룹 A 일간 채권·신용 고점 통과) / ② 확인 진입(100%): 매크로 바닥 전환 + (S&amp;P 500 -18.5% 이하 또는 VIX 35+ 피크아웃)"
    ),
    "LOCK_DEFENSE": (
        "<b>발동 조건</b><br/>High Yield Spread·MOVE 위험(RED) 또는 그룹 B 위험 2개 이상 발생 시 신규 매수 중단(0%) "
        "(단, Term Premium ≥1.0% 단독 발생 시에는 복합 주의 60%로 완화 · 낙폭 -12% 이하에서는 뒷북 패닉 매도 차단)"
    ),
    "OVERHEATED_CAUTION": (
        "<b>발동 조건</b><br/>1단계 비위험 상태에서 ① S&amp;P 500 RSI(14) 75 이상 시 전면 매수 보류(0%) / "
        "② RSI 75 미만 &amp; (VIX 15 미만 &amp; SKEW 150 이상 단독) 시 목표 매수가 도달 소외 우량주에 한해 40% 선별 허용"
    ),
    "NORMAL_HOLD": (
        "<b>발동 조건</b><br/>안정(100%) · 경미 주의(85%) · 복합 주의(60%) 구간에서 VIX·낙폭 분할매수 및 과열·SKEW 경보 미도달 평시 상태"
    ),
}
if tactical_action.startswith("BUY_STEP_"):
    _stage_tip = (
        "<b>발동 조건</b><br/>1단계 비위험 상태에서 VIX 20+ 또는 S&amp;P -10% 도달 시 분할매수 1~4단계 가속 가동 "
        "(안정·경미 주의 100/120/140/160%, 복합 주의는 0.75배인 75/90/105/120% · 100% 초과분은 대기 현금 내 가속 투입)"
    )
else:
    _stage_tip = TRIGGER_RULE_TIPS.get(tactical_action, "1·2단계 거시경제 및 시장 타이밍 종합 규칙")

def _resolve_banner_two_way_badges(m_dash: dict[str, Any]) -> tuple[str, str]:
    """Build `(buy_stance_badge_html, market_sell_stance_badge_html)` for the top `🧭 오늘의 투자 전략` banner."""
    m_stat = str(m_dash.get("macro_status", "GREEN")).upper()
    t_act = str(m_dash.get("tactical_action", "NORMAL_HOLD")).upper()
    td = m_dash.get("tactical_details") or {}
    c_tier = str(m_dash.get("macro_caution_tier") or td.get("macro_caution_tier") or "NONE").upper()
    bs_mode = str(m_dash.get("bottom_scout_mode") or td.get("bottom_scout_mode") or "NONE").upper()
    oh_sub = str(m_dash.get("overheated_submode") or td.get("overheated_submode") or "NONE").upper()
    p_scale = float(m_dash.get("position_scale", 1.0) or 0.0)
    pct_i = int(round(p_scale * 100))

    if t_act == "BOTTOM_SCOUT":
        sub_ko = "전환 확인" if bs_mode == "CONFIRMED" else "선행 정찰"
        buy_lbl, buy_tone, buy_shape = f"대바닥 {sub_ko} — 권장 매수 {pct_i}%", "PURPLE", "buy"
    elif t_act == "LOCK_DEFENSE":
        buy_lbl, buy_tone, buy_shape = "매수 위험 — 신규 매수 중단 0%", "BURGUNDY", "sell"
    elif t_act.startswith("BUY_STEP_"):
        stg = td.get("vix_buy_stage") or t_act.replace("BUY_STEP_", "")
        buy_lbl, buy_tone, buy_shape = f"조정 분할매수 {stg}단계 — 권장 매수 {pct_i}%", "SKY", "buy"
    elif t_act == "OVERHEATED_CAUTION":
        if oh_sub == "RSI_LOCK" or pct_i <= 0:
            buy_lbl, buy_tone, buy_shape = "단기 과열 주의(RSI 75+) — 추격 매수 보류 0%", "ORANGE", "sell"
        else:
            buy_lbl, buy_tone, buy_shape = f"옵션 SKEW 경계 — 목표가 종목만 {pct_i}%", "ORANGE", "sell"
    else:
        if m_stat == "YELLOW":
            c_ko = "경미 주의" if c_tier == "MILD" else "복합 주의"
            buy_lbl, buy_tone, buy_shape = f"{c_ko} 모드 — 권장 매수 {pct_i}%", "GOLD", "buy"
        else:
            buy_lbl, buy_tone, buy_shape = f"정상 순항 모드 — 권장 매수 {pct_i}%", "COBALT", "buy"

    sell_mode = str(m_dash.get("market_sell_mode") or td.get("market_sell_mode") or "HOLD_0").upper()
    sell_map: dict[str, tuple[str, str, str, str]] = {
        "HOLD_0": (
            "우량주 보유 유지 (0% 매도)",
            "SLATE",
            "hold",
            "<b>시장 보유·매도 기조: 보유 유지 (0%)</b><br/>평시·조정 매집 구간에서는 지수 일괄 매도를 자제하고 저평가 우량주 보유를 유지합니다 (개별 과열·실적 훼손 종목만 종목 신호에 따라 예외 대응).",
        ),
        "TRIM_MINOR_5_10": (
            "과열주만 5~10% 소폭 익절",
            "ORANGE",
            "sell",
            "<b>시장 보유·매도 기조: 선별 소폭 익절 (5~10%)</b><br/>추세 과열·옵션 SKEW 경계 구간입니다. 저평가 우량주는 보유하고 고밸류·단기 급등 종목만 5~10% 이내 소폭 익절해 대기 현금을 충전합니다.",
        ),
        "TRIM_OVERHEAT_10_15": (
            "급등·고밸류 10~15% 분할 익절",
            "ORANGE",
            "sell",
            "<b>시장 보유·매도 기조: 단기 과열 익절 (10~15%)</b><br/>S&amp;P 500 RSI(14) 75 이상 극단 과열 구간입니다. 급등·고밸류 종목을 10~15% 분할 익절해 조정 대비 현금 버퍼를 확보합니다.",
        ),
        "DEFENSE_EARLY_10_15": (
            "초입 방어 10~15% 축소",
            "BURGUNDY",
            "sell",
            "<b>시장 보유·매도 기조: 하락 초입 선제 방어 (10~15%)</b><br/>1단계 매수 위험 진입 초입(S&amp;P 500 52주 낙폭 &gt; -12% &amp; 50일선 하회) 구간입니다. 추세 이탈·고밸류 종목을 10~15% 선제 축소합니다.",
        ),
        "PANIC_SELL_BLOCK_0": (
            "투매권 패닉매도 금지 (0%)",
            "SLATE",
            "hold",
            "<b>시장 보유·매도 기조: 바닥 손절 차단 (0% 매도)</b><br/>S&amp;P 500 52주 낙폭 -12% 이하 깊은 하락 구간입니다. 뒷북 패닉 손절을 차단(0% 매도)하고 바닥 전환을 대기합니다 (실적 훼손 종목만 반등 시 교체 검토).",
        ),
    }
    s_lbl, s_tone, s_shape, s_tip = sell_map.get(sell_mode, sell_map["HOLD_0"])

    buy_pill = render_status_badge_html(buy_lbl, tone=buy_tone, pill=True, size="lg", shape=buy_shape)
    sell_pill = render_status_badge_html(s_lbl, tone=s_tone, pill=True, size="lg", shape=s_shape)
    buy_tip_html = _tip_html(
        f'{buy_pill} <span style="font-size:0.84rem;opacity:0.75;margin-left:2px;">ⓘ</span>',
        _stage_tip,
        align="left",
        down=True,
    )
    sell_tip_html = _tip_html(
        f'{sell_pill} <span style="font-size:0.84rem;opacity:0.75;margin-left:2px;">ⓘ</span>',
        s_tip,
        align="right",
        down=True,
    )
    return buy_tip_html, sell_tip_html


_buy_stance_html, _sell_stance_html = _resolve_banner_two_way_badges(macro_dash)
_strategy_badge_html = (
    '<span class="banner-heading">🧭 오늘의 투자 전략</span>'
    f'<span class="banner-badges-wrap">{_buy_stance_html}{_sell_stance_html}</span>'
)
strategy_briefing: dict[str, str] = (
    macro_dash.get("strategy_briefing")
    if isinstance(macro_dash.get("strategy_briefing"), dict)
    and macro_dash["strategy_briefing"].get("situation_summary")
    else build_strategy_briefing(macro_dash)
)

INDICATOR_THRESHOLDS_TIP: dict[str, str] = {
    "hy_spread": "안정 &lt;4.50% · 주의 4.50~5.50%(또는 5.50~7.50% &amp; 20일선 하회 진정) · 위험 ≥5.50%&amp;20일선 상회 또는 ≥7.50% · 바닥전환 60일고점≥6.0% 후 -0.5%p &amp; &lt;20일선",
    "move": "안정 &lt;100 · 주의 100~130 · 위험 ≥130",
    "term_premium_10y": "안정 &lt;0.50% · 주의 0.50~1.00%(또는 21일 +0.30%p, +0.40%p 급등주의) · 위험 ≥1.00% (단독 시 복합 주의 60%)",
    "nfci": "안정 &lt;-0.10 · 주의 -0.10~+0.20 · 위험 ≥+0.20 · 바닥전환 26주고점≥+0.15 후 -0.05p &amp; &lt;4주선",
    "sahm": "안정 &lt;0.30%p · 주의 0.30~0.50%p · 위험 ≥0.50%p",
    "inflation_cross": "안정 CPI&lt;3% &amp; PPI≤CPI · 위험 CPI≥3.5% &amp; PPI 상승",
    "vix": "정상 &lt;20 · 분할매수 1단(20+) / 2단(25+) / 3단(30+) / 4단(40+) — 단계별 100~160% 가속",
    "sp500_drawdown": "정상 &gt;-5% · 초입 -5~-10% · 조정 -10~-20% · 약세 ≤-20% (패닉손절 차단 ≤-12%, 대바닥 정찰 ≤-18.5%)",
    "sp500_rsi14": "과매도 ≤30 · 중립 30~70 · 주의 70~75 · 과열 ≥75 (0% 보류 · 고밸류 10~15% 익절)",
    "skew": "VIX&lt;15일 때만 작동: 주의 140~150 · 경보 ≥150 (단독 시 목표가 종목만 40%)",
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


def _build_indicator_card_html(
    card: dict[str, Any],
    lock_override: bool = False,
    tip_align: str = "center",
) -> str:
    """Build single macro/timing detail card HTML with source symbol moved into `.uv-tooltip`."""
    tone = str(card.get("display_tone", card.get("risk_level", "GREEN")))
    cls = tone_css_map.get(tone, "macro-card-green")
    status_pill_html = render_status_badge_html(card.get("status_label", ""), tone=tone, pill=True, size="sm")
    btm_html = (
        f'<span class="bottom-pill">{render_dot_html("BLUE", size="sm")}<span>고점 통과 · 하락 전환</span></span>'
        if card.get("is_bottom_signal") and card.get("group") in ("A", "B")
        else ""
    )
    lock_html = '<div class="lock-pill">🔒 거시경제 위험으로 신규 매수 중단 중</div>' if lock_override else ""
    cooldown_html = (
        f'<div class="macro-sub" style="font-weight:700; margin-top:4px;">⏱️ {_esc_tip(card["cooldown_note"])}</div>'
        if card.get("cooldown_note")
        else ""
    )
    btm_note_html = (
        f'<div class="macro-sub" style="font-weight:700; margin-top:4px;"><span class="uv-dot-inline">{render_dot_html("BLUE", size="sm")}<span>{_esc_tip(card["bottom_note"])}</span></span></div>'
        if card.get("is_bottom_signal") and card.get("bottom_note") and card.get("group") in ("A", "B")
        else ""
    )
    cid = str(card.get("id", ""))
    thresh_tip = INDICATOR_THRESHOLDS_TIP.get(cid, "")
    thresh_line = f"임계치: {thresh_tip}<br/>" if thresh_tip else ""
    bridge_note = str(card.get("bridge_tooltip_note") or "").strip()
    bridge_line = f"<br/>{_esc_tip(bridge_note)}" if bridge_note else ""
    tip_body = (
        f"<b>{_esc_tip(card.get('name', ''))}</b> ({_esc_tip(card.get('frequency', ''))})<br/>"
        f"{thresh_line}"
        f"원천 심볼: <b>{_esc_tip(card.get('source', '-'))}</b>"
        f"{bridge_line}"
    )
    card_inner = _compact_html(
        f"""
        <div class="macro-card {cls}">
            <div class="macro-title">
                <span><span class="freq-tag">{_esc_tip(card.get('frequency', ''))}</span>{_esc_tip(card.get('name', ''))}</span>
                <span>{status_pill_html}{btm_html}</span>
            </div>
            <div class="macro-val">{_esc_tip(card.get('display_value', '-'))}</div>
            <div class="macro-sub-muted"><b>{_esc_tip(card.get('delta_text', ''))}</b> · 기준일 {_esc_tip(card.get('as_of', '-'))}</div>
            <div class="macro-sub" style="margin-top:5px;">{_esc_tip(card.get('interpretation', ''))}</div>
            {btm_note_html}
            {cooldown_html}
            {lock_html}
        </div>
        """
    )
    return _tip_html(card_inner, tip_body, align=tip_align, block=True)


def _render_indicator_card(
    card: dict[str, Any],
    lock_override: bool = False,
    tip_align: str = "center",
) -> None:
    _render_html(_build_indicator_card_html(card, lock_override=lock_override, tip_align=tip_align))


def _render_macro_environment_zone() -> None:
    """Render Tier 1-2 Macro & Market Timing Zone exclusively inside `01 시그널 보드`."""
    with st.container(key="market_env_zone"):
        render_major_step_header(
            step_badge="STEP 01-02",
            title_ko="거시경제 & 시장 타이밍 환경 진단",
            subtitle_ko="",
            right_badge_html="공식 FRED · 표준 시장 지수 반영",
        )
        _render_html(
            f"""
            <div class="action-banner {banner_cls}">
                <div class="banner-header-row">{_strategy_badge_html}</div>
                <hr class="banner-divider" />
                <div>
                    <span class="banner-sec-lbl">오늘의 시장 진단</span>
                    <p class="banner-brief-text">{format_inline_bold_html(strategy_briefing.get('situation_summary', ''))}</p>
                </div>
                <div class="banner-guidance-grid">
                    <div class="banner-guidance-item">
                        <span class="banner-sec-lbl">매수 전략</span>
                        <p class="banner-brief-text">{format_inline_bold_html(strategy_briefing.get('buy_guidance', ''))}</p>
                    </div>
                    <div class="banner-guidance-item">
                        <span class="banner-sec-lbl">보유·매도 전략</span>
                        <p class="banner-brief-text">{format_inline_bold_html(strategy_briefing.get('sell_hold_guidance', ''))}</p>
                    </div>
                </div>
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
            dot_html = render_dot_html(tone, size="sm")
            short_nm = _STRIP_SHORT_NAMES.get(ik, str(ic.get("name", ik)))
            short_val = str(ic.get("display_value", "-"))
            if ik == "inflation_cross" and ic.get("cpi_yoy") is not None:
                short_val = f"CPI {ic['cpi_yoy']:+.1f}%"
            ic_bridge_note = str(ic.get("bridge_tooltip_note") or "").strip()
            ic_bridge_line = f"<br/>{_esc_tip(ic_bridge_note)}" if ic_bridge_note else ""
            tip_body = (
                f"<b>{_esc_tip(ic.get('name', short_nm))}</b> ({_esc_tip(ic.get('frequency', ''))})<br/>"
                f"현재: <b>{_esc_tip(ic.get('display_value', '-'))}</b> ({_esc_tip(ic.get('delta_text', ''))})<br/>"
                f"기준일: {_esc_tip(ic.get('as_of', '-'))} · 원천: {_esc_tip(ic.get('source', '-'))}<br/>"
                f"임계치: {INDICATOR_THRESHOLDS_TIP.get(ik, '-')}<br/>"
                f"{_esc_tip(ic.get('interpretation', ''))}"
                f"{ic_bridge_line}"
            )
            edge_align = "left" if idx <= 1 else ("right" if idx >= len(_present_strip) - 2 else "center")
            chip_inner = (
                f'<span class="strip-chip {s_cls}">{dot_html}'
                f'<span class="strip-name">{_esc_tip(short_nm)}</span>'
                f'<span class="strip-val">{_esc_tip(short_val)}</span></span>'
            )
            strip_items.append(_tip_html(chip_inner, tip_body, align=edge_align, down=False))

        _render_html(f'<div class="signal-strip">{"".join(strip_items)}</div>')

        auto_expand_macro = bool((macro_status in ("RED", "YELLOW")) or is_overheated)
        header_badges = resolve_tier_header_badges(macro_dash)
        tier_pill_cls_map = {
            "GREEN": "tier-pill-cobalt",
            "COBALT": "tier-pill-cobalt",
            "YELLOW": "tier-pill-gold",
            "GOLD": "tier-pill-gold",
            "RED": "tier-pill-burgundy",
            "BURGUNDY": "tier-pill-burgundy",
            "BLUE": "tier-pill-sky",
            "SKY": "tier-pill-sky",
            "ORANGE": "tier-pill-orange",
            "PURPLE": "tier-pill-purple",
            "SLATE": "tier-pill-slate",
            "NEUTRAL": "tier-pill-slate",
        }
        t1_tone_eff = header_badges["tier1_badge_tone"]
        t2_clean_txt, _ = strip_leading_status_emoji(header_badges["tier2_header_badge"])
        t2_is_neutral_timing = ("타이밍 중립" in t2_clean_txt) or (tactical_action == "NORMAL_HOLD")
        t2_tone_eff = "SLATE" if t2_is_neutral_timing else header_badges["tier2_badge_tone"]
        t1_pill_cls = tier_pill_cls_map.get(t1_tone_eff, "tier-pill-cobalt")
        t2_pill_cls = tier_pill_cls_map.get(t2_tone_eff, "tier-pill-slate")
        t1_clean_txt, _ = strip_leading_status_emoji(header_badges["tier1_header_badge"])
        if header_badges["tier1_badge_tone"] == "GREEN":
            t1_tip_txt = "<b>1단계 거시경제 안정</b><br/>채권·신용(그룹 A) 및 금융·고용·물가(그룹 B) 6개 지표 모두 안정 — 권장 기본 매수 비중 100%"
        elif header_badges["tier1_badge_tone"] == "YELLOW":
            if macro_caution_tier == "MILD":
                t1_tip_txt = "<b>1단계 거시경제 경미 주의</b><br/>단일 지표 주의 또는 그룹 B 완만한 주의(그룹 A 안정) — 권장 기본 매수 비중 85%"
            else:
                t1_tip_txt = "<b>1단계 거시경제 복합 주의</b><br/>Term Premium ≥1.0% 단독 위험, 그룹 B 위험 1개, 그룹 A 주의 2개+, 또는 그룹 A·B 동시 주의 — 권장 기본 매수 비중 60%"
        else:
            t1_tip_txt = "<b>1단계 거시경제 위험</b><br/>High Yield Spread·MOVE 위험 또는 그룹 B 위험 2개+ — 신규 매수 중단(대바닥 신호 시 60~100% 선별 개방)"
        t1_pill_html = _tip_html(
            f'<span class="tier-pill {t1_pill_cls}">{render_dot_html(t1_tone_eff)}<span>{_esc_tip(t1_clean_txt)}</span></span>',
            t1_tip_txt,
            align="right",
            bottom=True,
        )
        _raw_turn_lbl = str(header_badges.get("tier1_turn_badge") or "")
        _clean_turn_lbl = strip_leading_status_emoji(_raw_turn_lbl)[0].replace("🌟", "").strip()
        if "선행 바닥 정찰" in _clean_turn_lbl:
            _turn_tip_txt = "<b>선행 바닥 정찰</b><br/>S&amp;P 500 -18.5% 이하 투매 + (VIX 35+ 피크아웃 또는 그룹 A 일간 채권·신용 고점 통과) — 평소 예산의 60% 선행 개방"
        else:
            _turn_tip_txt = "<b>매크로 바닥 전환 신호</b><br/>그룹 B 중 2개 이상(또는 그룹 B 1개+ &amp; 그룹 A 2개+) 고점 통과·완화 반전 감지"
        turn_badge_html = (
            _tip_html(
                f'<span class="tier-pill tier-pill-turn">{render_dot_html("PURPLE", size="sm")}<span>{_esc_tip(_clean_turn_lbl)}</span></span>',
                _turn_tip_txt,
                align="right",
                bottom=True,
            )
            if _clean_turn_lbl
            else ""
        )
        t2_pill_html = _tip_html(
            f'<span class="tier-pill {t2_pill_cls}">{render_dot_html(t2_tone_eff)}<span>{_esc_tip(t2_clean_txt)}</span></span>',
            f"<b>2단계 시장 타이밍 종합</b><br/>최상단 '오늘의 투자 전략' 5순위 의사결정 트리와 1:1 동기화된 현재 타이밍 상태입니다.<br/>현재 권장 매수 금액: <b>{_esc_tip(scale_label)}</b>",
            align="right",
            bottom=True,
        )

        with st.expander("📊 1·2단계 거시경제 & 시장 타이밍 상세 지표 보기", expanded=auto_expand_macro):
            _render_html(
                f"""
                <div class="tier-header">
                    <div class="tier-title">1단계: 거시경제 점검</div>
                    <div class="tier-badge-group">{t1_pill_html}{turn_badge_html}</div>
                </div>
                """
            )
            _render_html('<div class="group-header">그룹 A — 채권 · 신용 위험 (High Yield Spread · MOVE · 10년물 Term Premium)</div>')
            ga_cols = st.columns(3)
            for idx, key in enumerate(("hy_spread", "move", "term_premium_10y")):
                if key in macro_details:
                    c_align = "left" if idx == 0 else ("right" if idx == 2 else "center")
                    with ga_cols[idx]:
                        _render_indicator_card(macro_details[key], tip_align=c_align)

            _render_html('<div class="group-header">그룹 B — 금융 여건 · 고용 · 물가 추세 (NFCI · Sahm Rule · PPI vs CPI)</div>')
            gb_cols = st.columns(3)
            for idx, key in enumerate(("nfci", "sahm", "inflation_cross")):
                if key in macro_details:
                    c_align = "left" if idx == 0 else ("right" if idx == 2 else "center")
                    with gb_cols[idx]:
                        _render_indicator_card(macro_details[key], tip_align=c_align)

            _render_html(
                f"""
                <div class="tier-header tier-header-spaced">
                    <div class="tier-title">2단계: 시장 타이밍</div>
                    <div class="tier-badge-group">{t2_pill_html}</div>
                </div>
                """
            )
            t_cols = st.columns(4)
            for idx, key in enumerate(("vix", "sp500_drawdown", "sp500_rsi14", "skew")):
                if key in t_cards:
                    c_align = "left" if idx == 0 else ("right" if idx == 3 else "center")
                    with t_cols[idx]:
                        _render_indicator_card(
                            t_cards[key],
                            lock_override=(key == "vix" and is_buy_locked),
                            tip_align=c_align,
                        )


_STAGE5_BADGE_MAP: dict[str, tuple[str, str, str, str]] = {
    "STRONG_BUY": ("🔵 강력 분할매수", "stage5-cobalt", "COBALT", "펀더멘털 55/80점+ &amp; 핵심 매수 구간(200일선 하회·BB하단 %B≤0.20 또는 깊은 조정 후 단기 반등 확인) 도달"),
    "FIRST_BUY": ("🩵 1차 분할매수 · 눌림목", "stage5-sky", "SKY", "펀더멘털 60/80점+ 초우량 주도주 눌림목(200일선 -3~+4% 지지 또는 단기 BB(20,2) %B≤0.20) — 권장 예산 절반 1차 진입"),
    "QUALITY_WATCH": ("⚪ 목표가 대기", "stage5-slate", "SLATE", "펀더멘털 55/80점+ 우량·저평가 구간 (목표 매수가 도달 대기)"),
    "NEUTRAL_HOLD": ("⚪ 중립 · 보유", "stage5-slate", "SLATE", "적정 밸류에이션 밴드에서 순항 중인 보유·관망 구간"),
    "OVERVALUED_HOT": ("🟧 고평가 · 과열 주의", "stage5-orange", "ORANGE", "5년 중앙값 대비 할증(≤-15% 할인), 평가상한 초과 고멀티플, 또는 단기 과열(BB%B ≥ 0.85) 구간"),
    "EARNINGS_WARNING": ("🟥 실적 하향 주의", "stage5-burgundy", "BURGUNDY", "매출 역성장·마진 하락·선행 EPS 하향 동반으로 매수 추천 제외"),
}


_IDIOSYNCRATIC_SHOCK_TIP_TEXT = (
    "지수 대비 개별 종목만 단기 급락했습니다. 애널리스트 실적 추정치 하향 반영까지 "
    "3~10일 시차가 있을 수 있으니 최신 뉴스와 AI 심층 진단을 먼저 확인하세요."
)
_SECTOR_CONC_TIP_TEXT = (
    "동일 섹터 비중이 높습니다. 계좌 내 단일 테마 쏠림을 주의하고 필요 시 우측 섹터 분산 보기를 활용하세요."
)


def _render_stage5_pill_html(st5_lbl: str, st5_cls: str, st5_tone: str, margin_zero: bool = False) -> str:
    clean_lbl, _ = strip_leading_status_emoji(st5_lbl)
    style_attr = ' style="margin-left:0;"' if margin_zero else ""
    return f'<span class="stage5-pill {st5_cls}"{style_attr}>{render_dot_html(st5_tone, size="sm")}<span>{_esc_tip(clean_lbl)}</span></span>'


def _render_idiosyncratic_shock_badge_html(
    row: pd.Series | dict[str, Any],
    align: str = "left",
    down: bool = False,
) -> str:
    """Render high-contrast amber circular-dot pill badge when isolated stock crash is detected."""
    if not bool(row.get("Idiosyncratic_Shock", False)):
        return ""
    shock_sum = str(row.get("Idiosyncratic_Shock_Summary") or "").strip()
    tip_body = (
        f"<b>{_esc_tip(shock_sum)}</b><br/>{_IDIOSYNCRATIC_SHOCK_TIP_TEXT}"
        if shock_sum
        else _IDIOSYNCRATIC_SHOCK_TIP_TEXT
    )
    pill_html = render_status_badge_html("단독 급락 · 악재 확인 우선", tone="YELLOW", pill=True, size="sm")
    return _tip_html(pill_html, tip_body, align=align, down=down)


def _render_valuation_regime_banner_html(row: pd.Series | dict[str, Any]) -> str:
    """Render 1-line Valuation_Regime badge & rationale for DERATING_CAUTION or RERATING_GROWTH stocks."""
    regime = str(row.get("Valuation_Regime") or "").strip().upper()
    reason = str(row.get("Valuation_Regime_Reason") or "").strip()
    lbl = str(row.get("Valuation_Regime_Label") or "").strip()
    if not regime:
        reg_eval = evaluate_valuation_regime(row)
        regime = str(reg_eval.get("regime", "NORMAL")).upper()
        reason = str(reg_eval.get("reason", "")).strip()
        lbl = str(reg_eval.get("label", "")).strip()
    if regime not in ("DERATING_CAUTION", "RERATING_GROWTH"):
        return ""
    if not lbl:
        lbl = "성장 둔화 · 멀티플 재조정 주의" if regime == "DERATING_CAUTION" else "이익 고성장 · 멀티플 재평가"
    tone = "YELLOW" if regime == "DERATING_CAUTION" else "BLUE"
    box_cls = "cons-bridge-box" if regime == "DERATING_CAUTION" else "cons-neutral-box"
    pill_html = render_status_badge_html(lbl, tone=tone, pill=True, size="sm")
    reason_html = f'<div style="margin-top:4px;">{_esc_tip(reason)}</div>' if reason else ""
    return f'<div class="{box_cls}" style="margin:0 0 10px 0;"><div>{pill_html}</div>{reason_html}</div>'


def _render_sector_conc_badge_html(conc_info: dict[str, Any], align: str = "right") -> str:
    """Render auxiliary sector concentration pill badge with black hover tooltip when >=3 cards share a Sector."""
    if not isinstance(conc_info, dict) or not conc_info.get("is_concentrated"):
        return ""
    pill_html = render_status_badge_html(conc_info.get("badge_text", ""), tone="YELLOW", pill=True, size="sm")
    return _tip_html(pill_html, _SECTOR_CONC_TIP_TEXT, align=align)


_CARD_INDEX_LABEL_MAP: dict[str, str] = {
    "BOTH": "S&P 500·NDX100",
    "SP500": "S&P 500",
    "NDX100": "Nasdaq-100",
    "CUSTOM": "수동 추가",
}


def _format_valuation_discount_status(
    curr_mult: Any,
    raw_disc_pct: Any,
    baseline_cap: float,
) -> tuple[str, str, bool]:
    """Return `(status_text, css_class, exceeded_cap)` replacing optical discounts when `curr_mult > baseline_cap`."""
    c_num = pd.to_numeric(pd.Series([curr_mult]), errors="coerce").iloc[0]
    cap_f = float(baseline_cap)
    if pd.notna(c_num) and float(c_num) > cap_f:
        cap_str = f"{cap_f:g}x"
        return f"평가상한({cap_str}) 초과 고밸류", "txt-warn", True

    d_num = pd.to_numeric(pd.Series([raw_disc_pct]), errors="coerce").iloc[0]
    d_cls = (
        "txt-pos"
        if (pd.notna(d_num) and float(d_num) >= 10.0)
        else ("txt-neg" if (pd.notna(d_num) and float(d_num) <= -15.0) else "")
    )
    return f"할인 {_fmt_signed_pct(raw_disc_pct)}", d_cls, False


_SELL_BADGE_UI_SPEC: dict[str, tuple[str, str, str]] = {
    "HOLD_KEEP_0": ("보유 유지 0%", "SLATE", "hold"),
    "SELL_MINOR_5_10": ("소폭 익절 5~10%", "ORANGE", "sell"),
    "SELL_TRIM_10_20": ("분할 익절 10~20%", "ORANGE", "sell"),
    "SELL_FUNDAMENTAL_EXIT": ("실적 훼손 50%+", "BURGUNDY", "sell"),
}


def _render_sell_signal_badge_html(
    row: pd.Series | dict[str, Any],
    macro_ctx: dict[str, Any] | None = None,
    rev_ctx: dict[str, Any] | None = None,
    align: str = "left",
    down: bool = False,
) -> str:
    """Render colorblind-safe 4-stage individual stock hold/sell verdict pill badge (`○` / `■`) with rationale tooltip."""
    if isinstance(rev_ctx, dict) or not row.get("Sell_Signal_Code"):
        sv = evaluate_stock_sell_signal(row, macro_dash=macro_ctx, rev_data=rev_ctx)
        s_code = sv["Sell_Signal_Code"]
        s_lbl = sv["Sell_Signal_Label"]
        s_pct = sv["Sell_Pct_Guide"]
        s_rsn = sv["Sell_Reason"]
    else:
        s_code = str(row.get("Sell_Signal_Code") or "HOLD_KEEP_0").strip().upper()
        s_lbl = str(row.get("Sell_Signal_Label") or "보유 유지 · 0% 매도")
        s_pct = str(row.get("Sell_Pct_Guide") or "0% 매도 · 보유 유지")
        s_rsn = str(row.get("Sell_Reason") or "실적 훼손 및 단기 과열 익절 기준 미해당")

    short_lbl, ui_tone, ui_shape = _SELL_BADGE_UI_SPEC.get(s_code, _SELL_BADGE_UI_SPEC["HOLD_KEEP_0"])
    pill_html = render_status_badge_html(short_lbl, tone=ui_tone, pill=True, size="sm", shape=ui_shape)
    tip_body = f"<b>보유·매도 4단계 판정 ({_esc_tip(s_lbl)} · {_esc_tip(s_pct)})</b><br/>{_esc_tip(s_rsn)}"
    return _tip_html(pill_html, tip_body, align=align, down=down)


def _build_stock_card_metrics_html(
    row: pd.Series | dict[str, Any],
    extra_badge_html: str = "",
) -> tuple[str, str]:
    """Return `(header_left_html, metrics_and_target_html)` for a STEP 03 stock card."""
    sym = str(row["Ticker"])
    track = str(row.get("Track", "Standard"))
    is_fin = track == "Financial"

    bucket_code = str(row.get("Bento_Bucket") or classify_bento_bucket(row))
    st5_lbl, st5_cls, st5_tone, st5_tip = _STAGE5_BADGE_MAP.get(bucket_code, _STAGE5_BADGE_MAP["NEUTRAL_HOLD"])
    stage5_pill_html = _tip_html(
        _render_stage5_pill_html(st5_lbl, st5_cls, st5_tone, margin_zero=True),
        f"<b>종목 매수·위치 판정</b><br/>{st5_tip}",
        align="left",
    )
    idio_pill_html = _render_idiosyncratic_shock_badge_html(row, align="left")

    raw_idx = str(row.get("Index_Tag", "") or "").strip()
    idx_disp = _CARD_INDEX_LABEL_MAP.get(raw_idx, raw_idx or "-")
    sector_disp = str(row.get("Sector", "") or "-")
    rank_val = row.get("Rank")
    rank_seg = (
        f' · <span class="pick-meta-seg" style="white-space: nowrap;">전체 {int(rank_val)}위</span>'
        if (rank_val is not None and pd.notna(rank_val))
        else ""
    )

    header_left_html = _compact_html(
        f"""
        <div class="pick-header-left">
            <div class="pick-title-line">
                <span class="pick-ticker">{_esc_tip(sym)}</span>
                <span class="pick-company">{_esc_tip(row.get('Company', ''))}</span>
            </div>
            <div class="pick-badge-row">{stage5_pill_html}{idio_pill_html}{extra_badge_html}</div>
            <div class="pick-meta">
                <span class="pick-meta-seg" style="white-space: nowrap;">{_esc_tip(sector_disp)}</span> · <span class="pick-meta-seg" style="white-space: nowrap;">{_esc_tip(idx_disp)}</span>{rank_seg}
            </div>
        </div>
        """
    )

    ytd_raw = row.get("Display_YTD_Pct", row.get("Perf_YTD_Pct"))
    if pd.isna(ytd_raw):
        ytd_raw = row.get("YTD_Return_Pct")
    ytd_cls = "txt-pos" if (pd.notna(ytd_raw) and float(ytd_raw) >= 0) else ("txt-neg" if pd.notna(ytd_raw) else "")

    if is_fin:
        pri_lbl_html = _tip_html(
            "5년 중앙 PBR",
            "금융주는 자본 적정성 특성상 자기자본 대비 주가 배수(PBR)를 5년 중앙값(평가 기준 상한 3.5x)과 비교합니다.",
            align="left",
        )
        pri_curr_txt = _fmt_num(row.get("Current_PBR"), suffix="x")
        pri_med_txt = _fmt_num(row.get("PBR_5Y_Median"), suffix="x")
        pri_disc_txt, pri_disc_cls, _ = _format_valuation_discount_status(
            row.get("Current_PBR"),
            row.get("PBR_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_FIN_PBR,
        )
        sec_lbl_html = _tip_html(
            "보조 가치지표",
            "최근 12개월 순이익 대비 주가 배수(PER)를 과거 5년 중앙값(평가 기준 상한 25x)과 비교한 보조 밸류에이션 지표입니다.",
            align="right",
        )
        sec_curr_txt = f"PER {_fmt_num(row.get('Current_PER'), suffix='x')}"
        sec_med_txt = _fmt_num(row.get("PER_5Y_Median"), suffix="x")
        sec_disc_txt, sec_disc_cls, _ = _format_valuation_discount_status(
            row.get("Current_PER"),
            row.get("PER_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_FIN_PER,
        )
    else:
        pri_lbl_html = _tip_html(
            "5년 중앙 PER",
            "양수(+) 할인율은 최근 5년 중앙 PER(평가 기준 상한 45x)보다 저렴함을, 상한 초과 시 고밸류 구간임을 뜻합니다.",
            align="left",
        )
        pri_curr_txt = _fmt_num(row.get("Current_PER"), suffix="x")
        pri_med_txt = _fmt_num(row.get("PER_5Y_Median"), suffix="x")
        pri_disc_txt, pri_disc_cls, _ = _format_valuation_discount_status(
            row.get("Current_PER"),
            row.get("PER_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_STD_PER,
        )
        sec_lbl_html = _tip_html(
            "보조 가치지표",
            "기업가치 대비 현금영업이익 배수(EV/EBITDA)를 5년 중앙값(평가 기준 상한 35x)과 비교합니다.",
            align="right",
        )
        sec_curr_txt = f"EV/EBITDA {_fmt_num(row.get('Current_EV_EBITDA'), suffix='x')}"
        sec_med_txt = _fmt_num(row.get("EV_EBITDA_5Y_Median"), suffix="x")
        sec_disc_txt, sec_disc_cls, _ = _format_valuation_discount_status(
            row.get("Current_EV_EBITDA"),
            row.get("EV_EBITDA_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_STD_EV_EBITDA,
        )

    metrics_and_target_html = _compact_html(
        f"""
        <div class="pick-metric-grid">
            <div class="pick-metric-cell">
                <div>
                    <span class="pick-m-lbl">현재 주가</span>
                    <span class="pick-m-val">{_fmt_num(row.get('Close'), prefix='$')}</span>
                </div>
                <span class="pick-m-sub {ytd_cls}">YTD {_fmt_signed_pct(ytd_raw)}</span>
            </div>
            <div class="pick-metric-cell">
                <div>
                    <span class="pick-m-lbl">차트 위치</span>
                    <span class="pick-m-val">200일선 {_fmt_signed_pct(row.get('SMA_200_diff_pct'))}</span>
                </div>
                <span class="pick-m-sub">볼린저(%B) {_fmt_num(row.get('BB40_pct_b'), decimals=2)}</span>
            </div>
            <div class="pick-metric-cell">
                <div>
                    <span class="pick-m-lbl">{pri_lbl_html}</span>
                    <span class="pick-m-val">{pri_curr_txt}</span>
                </div>
                <span class="pick-m-sub"><span class="nw-tok">5Y 중앙 {pri_med_txt} ·</span> <b class="{pri_disc_cls} nw-tok">{_esc_tip(pri_disc_txt)}</b></span>
            </div>
            <div class="pick-metric-cell">
                <div>
                    <span class="pick-m-lbl">{sec_lbl_html}</span>
                    <span class="pick-m-val">{sec_curr_txt}</span>
                </div>
                <span class="pick-m-sub"><span class="nw-tok">5Y 중앙 {sec_med_txt} ·</span> <b class="{sec_disc_cls} nw-tok">{_esc_tip(sec_disc_txt)}</b></span>
            </div>
        </div>
        <div class="target-box">
            <span class="target-box-lbl">목표 매수가</span>
            <span class="target-item-nw">① 200일선 <b>{_fmt_num(row.get('Target_SMA200'), prefix='$')}</b></span> &nbsp;|&nbsp;
            <span class="target-item-nw">② 볼린저(40,2) 하단 <b>{_fmt_num(row.get('Target_BB40_Lower'), prefix='$')}</b></span> &nbsp;·&nbsp;
            <span class="target-item-nw">동시 충족가 <b>{_fmt_num(row.get('Mechanical_Buy_Trigger'), prefix='$')}</b></span>
            <span class="target-item-nw">(현재가 대비 {_fmt_signed_pct(row.get('Distance_To_Trigger_Pct'))})</span>
        </div>
        """
    )
    return header_left_html, metrics_and_target_html


def _render_watchlist_memo_popover(
    ticker: str,
    current_memo: str,
    key_scope: str,
    profile_id: str,
    stretch: bool = False,
) -> None:
    """Render compact `📝 Memo` `st.popover` (max 120 chars, explicit Save/Clear buttons, zero keystroke API calls)."""
    sym = normalize_ticker(ticker)
    uid = sanitize_profile_id(profile_id, fallback="default")
    in_key = f"wl_memo_input_{uid}_{key_scope}_{sym}"
    sync_key = f"_wl_memo_synced_{uid}_{key_scope}_{sym}"

    if in_key not in st.session_state or st.session_state.get(sync_key) != current_memo:
        st.session_state[in_key] = current_memo
        st.session_state[sync_key] = current_memo

    def _sync_all_memo_scopes(new_val: str) -> None:
        for sc in ("fav", "detail"):
            st.session_state[f"wl_memo_input_{uid}_{sc}_{sym}"] = new_val
            st.session_state[f"_wl_memo_synced_{uid}_{sc}_{sym}"] = new_val

    def _on_save_memo() -> None:
        draft = st.session_state.get(in_key, "")
        updated_map = set_watchlist_memo_session(sym, draft, user_id=uid)
        _sync_all_memo_scopes(updated_map.get(sym, ""))

    def _on_clear_memo() -> None:
        set_watchlist_memo_session(sym, "", user_id=uid)
        _sync_all_memo_scopes("")

    pop_kw: dict[str, Any] = {"width": "stretch"} if stretch else {}
    with st.popover("📝 Memo", **pop_kw):
        st.text_input(
            f"{sym} 관심종목 메모 (최대 {MAX_WATCHLIST_MEMO_LEN}자)",
            key=in_key,
            max_chars=MAX_WATCHLIST_MEMO_LEN,
            placeholder="예: 평단 $138 보유 · $185 10% 익절 계획",
        )
        sv_col, clr_col = st.columns(2, gap="small")
        with sv_col:
            st.button(
                "저장",
                key=f"wl_memo_save_{uid}_{key_scope}_{sym}",
                type="primary",
                on_click=_on_save_memo,
                width="stretch",
            )
        with clr_col:
            st.button(
                "지우기",
                key=f"wl_memo_clear_{uid}_{key_scope}_{sym}",
                type="secondary",
                on_click=_on_clear_memo,
                width="stretch",
            )


def _render_stock_recommendation_card(row: pd.Series, card_kind: str, key_prefix: str) -> None:
    """Render an actionable pick, Top 5, persistent watchlist, or custom card with section-prefixed unique widget keys."""
    section_prefix = str(key_prefix)
    sym = str(row["Ticker"])
    is_starred = sym in persistent_wl_set
    is_fav_tile = card_kind == "fav" and is_starred
    fav_memo_txt = persistent_wl_memos.get(sym, "") if is_fav_tile else ""
    extra_card_badge = ""
    if card_kind == "fav":
        extra_card_badge = _render_sell_signal_badge_html(row, macro_ctx=macro_dash, align="left")
    elif str(row.get("Action_Signal", "")) == ACTION_SIGNAL_LABELS["FIRST_BUY"]:
        extra_card_badge = _tip_html(
            render_status_badge_html("권장 예산 절반(50%) 1차 진입", tone="SKY", pill=True, size="sm", shape="buy"),
            "<b>1차 분할매수 · 눌림목</b><br/>200일선 지지(-3~+4%) 또는 단기 과매도(BB20 %B≤0.20) 구간이므로 권장 예산의 절반 규모로 1차 진입 후 추가 조정 시 비중을 확대합니다.",
            align="left",
        )
    header_left_html, metrics_and_target_html = _build_stock_card_metrics_html(
        row,
        extra_badge_html=extra_card_badge,
    )

    with st.container(key=f"pcard_{card_kind}_{section_prefix}_{sym}"):
        hdr_left_col, hdr_right_col = st.columns([1.26, 1.24], gap="small", vertical_alignment="top")
        with hdr_left_col:
            _render_html(header_left_html)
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
                    args=(sym, active_profile_id),
                    help=f"[{active_profile_label}] 관심종목 해제 (클릭 시 목록에서 제거)" if is_starred else f"[{active_profile_label}] 관심종목 추가 (PC·모바일 영구 동기화)",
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
                        <span class="pick-meta-seg">우량 {row['Quality_Score']:.1f}/{q_max_card}</span> · <span class="pick-meta-seg">저평가 {row['Valuation_Score']:.1f}/{v_max_card}</span> · <span class="pick-meta-seg">매수가 근접 {row['Timing_Score']:.1f}/{t_max_card}</span>
                    </div>
                </div>
                """
            )

        _render_html(metrics_and_target_html)
        if is_fav_tile and fav_memo_txt:
            _render_html(render_memo_box_html(fav_memo_txt))

        with st.container(key=f"pcard_actions_{section_prefix}_{sym}"):
            if is_fav_tile:
                btn_detail_col, btn_ai_col, btn_memo_col = st.columns([1.02, 1.06, 0.62], gap="small")
            else:
                btn_detail_col, btn_ai_col = st.columns([1.0, 1.0], gap="small")
                btn_memo_col = None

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
                    f"🤖\u00a0 {sym} AI 심층 진단",
                    key=f"ai_btn_{section_prefix}_{sym}",
                    width="stretch",
                )
            if btn_memo_col is not None:
                with btn_memo_col:
                    _render_watchlist_memo_popover(
                        ticker=sym,
                        current_memo=fav_memo_txt,
                        key_scope="fav",
                        profile_id=active_profile_id,
                        stretch=True,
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


VIEW3_DEFAULT_BOARD_MODE: str = "종합 점수 보드"
VIEW3_BOARD_MODES: tuple[str, str] = ("종합 점수 보드", "섹터별 밸류·마진 비교")


def build_view3_column_configs(
    q_max_s: str = "40",
    v_max_s: str = "40",
    t_max_s: str = "20",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(sb_col_cfg, vm_col_cfg)` for View 3 tables with left-pinned `종목` and comma-formatted numbers."""
    vm_col_cfg: dict[str, Any] = {
        "종목": st.column_config.TextColumn("종목", pinned=True, help="미국 증시 티커 심볼 (표 좌측 체크박스 클릭 시 02 종목 상세 이동)"),
        "섹터/트랙": st.column_config.TextColumn("섹터/트랙", help="산업 섹터 및 평가 트랙(일반기업 / 순수 금융주)"),
        "현재가": st.column_config.NumberColumn("현재가", format="$%,.2f", help="최근 일봉 종가 (USD)"),
        "시가총액": st.column_config.NumberColumn("시가총액", format="$%,.1fB", help="시가총액 (십억 달러, B 단위)"),
        "52주 고점 대비(%)": st.column_config.NumberColumn("52주 고점 대비(%)", format="%+.1f%%", help="최근 252거래일 최고가 대비 현재 주가 등락률"),
        "YTD(%)": st.column_config.NumberColumn("YTD(%)", format="%+.1f%%", help="올해 연초 대비 수익률"),
        "PER": st.column_config.NumberColumn("PER", format="%.1fx", help="최근 12개월(TTM) 실적 기준 PER"),
        "Forward PER": st.column_config.NumberColumn("Forward PER", format="%.1fx", help="향후 12개월 예상 실적 기준 선행 PER"),
        "5Y PER 괴리율(%)": st.column_config.NumberColumn("5Y PER 괴리율(%)", format="%+.1f%%", help="음수(-) = 5년 중앙값 대비 저평가(할인), 양수(+) = 고평가(할증); 단 PER>45x & Fwd PER>35x 초고밸류는 저평가 제외"),
        "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1fx", help="기업가치(EV) 대비 현금영업이익(EBITDA) 배수 (일반기업 핵심 지표)"),
        "P/FCF": st.column_config.NumberColumn("P/FCF", format="%.1fx", help="시가총액 대비 잉여현금흐름(FCF) 배수"),
        "Gross Margin(%)": st.column_config.NumberColumn("Gross Margin(%)", format="%.1f%%", help="매출총이익률 (일반기업 건전성 기준 ≥ 40%)"),
        "Operating Margin(%)": st.column_config.NumberColumn("Operating Margin(%)", format="%.1f%%", help="영업이익률 (일반기업 건전성 기준 ≥ 20%)"),
        "Profit Margin(%)": st.column_config.NumberColumn("Profit Margin(%)", format="%.1f%%", help="순이익률 (일반기업 기준 ≥ 10%, 금융주는 ROE·Profit 기준 적용)"),
    }
    sb_col_cfg: dict[str, Any] = {
        "Rank": st.column_config.NumberColumn("순위", format="%d", help="전체 유니버스 내 종합 점수 순위"),
        "종목": st.column_config.TextColumn("종목", pinned=True, help="미국 증시 종목 코드 (표 좌측 체크박스 클릭 시 02 종목 상세 이동)"),
        "Company": st.column_config.TextColumn("기업명", help="회사명"),
        "Index_Tag": st.column_config.TextColumn("지수", help="소속 지수 (BOTH/SP500/NDX100/CUSTOM)"),
        "Sector": st.column_config.TextColumn("섹터", help="산업 섹터"),
        "Track": st.column_config.TextColumn("트랙", help="평가 방식 (Standard 일반기업 / Financial 금융주)"),
        "Action_Signal": st.column_config.TextColumn("투자 신호", help="현재 투자 분류 시그널 (강력 분할매수 / 1차 분할매수 / Top 5 대기 / 보유·관망 / 주의)"),
        "Sell_Signal_Label": st.column_config.TextColumn("보유·매도 신호", help="보유자 관리용 4단계 매도·익절 판정 (보유 유지 / 소폭 익절 5~10% / 분할 익절 10~20% / 실적 훼손 50%+)"),
        "Total_Score": st.column_config.NumberColumn("총점", format="%.1f", help="100점 만점 종합 점수 (우량도 + 저평가 + 매수가근접 합계)"),
        "Quality_Score": st.column_config.NumberColumn(f"우량({q_max_s})", format="%.1f", help=f"우량도 및 실적 추세 환산 점수 ({q_max_s}점 만점)"),
        "Valuation_Score": st.column_config.NumberColumn(f"저평가({v_max_s})", format="%.1f", help=f"역사적 밸류에이션 할인 환산 점수 ({v_max_s}점 만점)"),
        "Timing_Score": st.column_config.NumberColumn(f"매수가근접({t_max_s})", format="%.1f", help=f"목표 매수가(200일선·볼린저 하단) 근접도 환산 점수 ({t_max_s}점 만점)"),
        "Close": st.column_config.NumberColumn("현재가", format="$%,.2f", help="최근 종가 (USD)"),
        "Target_SMA200": st.column_config.NumberColumn("200일선", format="$%,.2f", help="200일 이동평균선 목표 매수가"),
        "Target_BB40_Lower": st.column_config.NumberColumn("BB(40,2)하단", format="$%,.2f", help="볼린저밴드(40,2) 하단 목표 매수가"),
        "SMA_200_diff_pct": st.column_config.NumberColumn("200일선 이격", format="%+.1f%%", help="200일선 대비 현재가 이격률 (음수 = 200일선 하회)"),
        "BB40_pct_b": st.column_config.NumberColumn("%B(40,2)", format="%.2f", help="볼린저밴드(40,2) 내 주가 위치 (0 이하 하단 이탈)"),
        "Current_PER": st.column_config.NumberColumn("PER", format="%.1fx", help="현재 TTM PER"),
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
    return sb_col_cfg, vm_col_cfg


# ===========================================================================
# VIEW 1: 시그널 보드 (Tier 1-2 Market Environment Zone + STEP 03 Stock Picks)
# ===========================================================================
if active_view == "시그널 보드":
    _render_macro_environment_zone()

    strong_buys_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["STRONG_BUY"]].copy()
    first_buys_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["FIRST_BUY"]].copy()
    active_buys_df = pd.concat([strong_buys_df, first_buys_df], ignore_index=True)
    watchlist_df = (
        scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]]
        .sort_values(by=["Fundamental_Score", "Total_Score"], ascending=[False, False])
        .copy()
    )
    warnings_df = scored_df[scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WARNING"]].copy()

    if is_buy_locked:
        step3_budget_badge = f'<span class="uv-dot-inline">{render_dot_html("RED", size="sm")}<span>신규 매수 중단 · 권장 예산: 평소 예산의 0%</span></span>'
    elif is_overheated_lock:
        step3_budget_badge = f'<span class="uv-dot-inline">{render_dot_html("ORANGE", size="sm")}<span>단기 과열(RSI) · 권장 예산: 평소 예산의 0%</span></span>'
    elif is_skew_partial:
        step3_budget_badge = f'<span class="uv-dot-inline">{render_dot_html("ORANGE", size="sm")}<span>옵션 SKEW 경계 · 목표 매수가 도달 시 권장 예산: 평소 예산의 {scale_pct_int}%</span></span>'
    else:
        step3_budget_badge = f"목표 매수가 도달 시 권장 예산: 평소 예산의 {scale_pct_int}%"

    step3_subtitle_ko = (
        f"분석 대상 총 {len(scored_df)}종목 · 강력 분할매수 {len(strong_buys_df)}종목 · "
        f"1차 분할매수(눌림목) {len(first_buys_df)}종목 · 상시 저평가 우량 Top 5 · "
        f"관심종목({active_profile_label}) {len(persistent_watchlist)}종목"
    )
    _render_html('<div class="step3-zone-divider"></div>')
    render_major_step_header(
        step_badge="STEP 03",
        title_ko="우량 저평가 종목 선별",
        subtitle_ko=step3_subtitle_ko,
        right_badge_html=step3_budget_badge,
    )

    if persistent_watchlist:
        with st.container(key="bento_wl_strip", horizontal=True, vertical_alignment="center"):
            _render_html(
                f'<span style="font-size:0.78rem;font-weight:800;color:var(--text-color);margin-right:4px;">'
                f'⭐ 내 관심종목 · {_esc_tip(active_profile_label)} 바로가기 ({len(persistent_watchlist)}) :</span>'
            )
            for w_sym in persistent_watchlist:
                if w_sym in valid_ticker_set:
                    st.button(
                        f"★ {w_sym}",
                        key=f"bento_wl_jump_{active_profile_id}_{w_sym}",
                        on_click=_navigate_to_ticker,
                        args=(w_sym,),
                        help=f"{w_sym} 종목 상세 화면으로 바로 이동",
                        width="content",
                    )

    if is_buy_locked:
        _render_html(
            f'<div class="st-timing-bar st-bar-blocked" style="margin:6px 0 12px 0;">'
            f'<div>{render_status_badge_html("신규 매수 중단", tone="RED", pill=True)} '
            f'<span style="margin-left:6px;">거시경제 위험 경보가 켜져 있어 관심종목 관찰만 권장합니다 (권장 매수 금액: 신규 매수 보류 0%).</span></div>'
            f'</div>'
        )
    elif is_overheated_lock:
        _render_html(
            f'<div class="st-timing-bar st-bar-orange" style="margin:6px 0 12px 0;">'
            f'<div>{render_status_badge_html("단기 과열 보류 (0%)", tone="ORANGE", pill=True)} '
            f'<span style="margin-left:6px;">S&amp;P 500 RSI(14) 75 이상 과열 구간입니다. 추격 매수를 전면 보류하고 목표 매수가까지 기다리세요.</span></div>'
            f'</div>'
        )
    elif is_skew_partial:
        _render_html(
            f'<div class="st-timing-bar st-bar-orange" style="margin:6px 0 12px 0;">'
            f'<div>{render_status_badge_html(f"옵션 SKEW 경계 ({scale_pct_int}%)", tone="ORANGE", pill=True)} '
            f'<span style="margin-left:6px;">지수·과열주 추격 매수는 자제하되, <b>3단계 목표 매수가에 도달한 소외 우량주에 한해 평소 예산의 {scale_pct_int}% 이내</b> 선별 분할매수를 허용합니다.</span></div>'
            f'</div>'
        )
    elif is_active_buy_mode:
        _act_b_clean, _ = strip_leading_status_emoji(tactical_details.get("action_badge", ""))
        _act_b_tone = "PURPLE" if tactical_action == "BOTTOM_SCOUT" else "BLUE"
        _render_html(
            f'<div class="st-timing-bar" style="margin:6px 0 12px 0; border-left:5px solid #3B82F6; border-color:#3B82F6;">'
            f'<div>{render_status_badge_html(_act_b_clean, tone=_act_b_tone, pill=True)} '
            f'<span style="margin-left:6px;">아래 추천 및 관심 Top 5 종목 매수 시 <b>권장 매수 금액({_esc_tip(scale_label)})</b> 기준을 적용하세요.</span></div>'
            f'</div>'
        )

    if user_watchlist:
        user_cards_df = scored_df[
            scored_df["Ticker"].isin(user_watchlist_set) & scored_df["Close"].notna()
        ].copy()
        order_map = {sym: i for i, sym in enumerate(user_watchlist)}
        user_cards_df["_wl_order"] = user_cards_df["Ticker"].map(order_map)
        user_cards_df = user_cards_df.sort_values("_wl_order")

        render_step3_sub_header(
            f"수동 추가 분석 종목 ({len(user_cards_df)}종목)",
            dot_tone="PURPLE",
        )
        st.caption("사이드바에 직접 입력하신 분석 종목입니다. 우측 상단의 ☆ 버튼을 누르면 아래 ⭐ 관심종목에 영구 저장됩니다.")
        if user_cards_df.empty:
            st.warning("입력하신 티커의 시세 데이터를 찾을 수 없습니다. 미국 상장 티커 심볼(예: AVGO, NKE, BRK-B)을 확인해 주세요.")
        else:
            u_cols = st.columns(2)
            for idx, (_, u_row) in enumerate(user_cards_df.iterrows()):
                with u_cols[idx % 2]:
                    _render_stock_recommendation_card(u_row, card_kind="custom", key_prefix="custom")

    sb_conc_info = detect_sector_concentration(active_buys_df, min_total=3, min_same_sector=3)
    sb_conc_badge_html = _render_sector_conc_badge_html(sb_conc_info, align="right")
    render_step3_sub_header(
        f"분할매수 추천 후보 — 핵심 타점 & 주도주 눌림목 (총 {len(active_buys_df)}종목)",
        dot_tone="COBALT",
        right_badge_html=sb_conc_badge_html,
    )
    st.caption(
        f"구성: **강력 분할매수 {len(strong_buys_df)}종목**(기본가치 55/80점+ & 200일선 하회·BB(40,2) %B ≤ 0.20 또는 깊은 조정 후 단기 반등 확인) · "
        f"**1차 분할매수 · 눌림목 {len(first_buys_df)}종목**(기본가치 60/80점+ 초우량 주도주 & 200일선 -3~+4% 지지 또는 단기 BB(20,2) %B ≤ 0.20 — 권장 예산 절반 1차 진입)"
    )

    if active_buys_df.empty:
        st.info(
            "현재 핵심 매수 구간(강력 분할매수)이나 초우량 주도주 눌림목(1차 분할매수)에 진입한 종목이 없습니다. "
            "아래 **상시 저평가 우량주 Top 5**의 목표 매수가에 가격 알림을 설정해 두세요."
        )
    else:
        sb_cols = st.columns(2)
        for idx, (_, sb_row) in enumerate(active_buys_df.iterrows()):
            with sb_cols[idx % 2]:
                _render_stock_recommendation_card(sb_row, card_kind="buy", key_prefix="buy")

    if "top5_sector_diversify_toggle" not in st.session_state:
        st.session_state["top5_sector_diversify_toggle"] = False
    top5_sector_diversify_pre = bool(st.session_state.get("top5_sector_diversify_toggle", False))
    display_watchlist_df = select_top_watchlist_stocks(
        scored_df,
        top_n=5,
        diversify_sectors=top5_sector_diversify_pre,
        max_per_sector=2,
    )
    top5_conc_info = detect_sector_concentration(display_watchlist_df, min_total=3, min_same_sector=3)
    top5_conc_badge_html = _render_sector_conc_badge_html(top5_conc_info, align="right")
    render_step3_sub_header(
        "상시 저평가 우량주 Top 5 — 목표 매수가 대기",
        dot_tone="SLATE",
        right_badge_html=top5_conc_badge_html,
    )
    top5_cap_col, top5_tog_col = st.columns([2.45, 1.15], vertical_alignment="center")
    with top5_tog_col:
        top5_sector_diversify = st.toggle(
            "섹터 분산 보기 (섹터당 최대 2종목)",
            key="top5_sector_diversify_toggle",
        )
    with top5_cap_col:
        if top5_sector_diversify:
            st.caption("선정 기준: 기본 기업가치(우량도+저평가) 55점/80점 이상 목표 매수가 대기 우량주 중 **동일 섹터 최대 2종목** 제한을 적용해 고르게 선별한 상위 5개 종목입니다.")
        else:
            st.caption("선정 기준: 아직 목표 매수가에 도달하지 않은 우량 종목 중 **(우량도 + 역사적 저평가 점수)** 합계 최상위 5개 종목과 목표 매수가입니다.")

    if display_watchlist_df.empty:
        st.warning("표시할 예비 관심종목이 없습니다.")
    else:
        wl_cols = st.columns(2)
        for idx, (_, wl_row) in enumerate(display_watchlist_df.iterrows()):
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

    render_step3_sub_header(
        f"관심종목 · {active_profile_label} ({len(persistent_watchlist)}종목)",
        dot_tone="YELLOW",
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
        str(r["Ticker"]): f"{r['Ticker']} — {r.get('Company', r['Ticker'])} ({int(r['Rank'])}위 · {float(r['Total_Score']):.1f}점)"
        for _, r in scored_df.iterrows()
    }
    _wl_ms_key = f"wl_quick_editor_ms_{active_profile_id}"
    _wl_add_in_key = f"wl_direct_add_input_{active_profile_id}"
    if _wl_ms_key not in st.session_state:
        st.session_state[_wl_ms_key] = [t for t in persistent_watchlist if t in set(all_editor_opts)]

    def _on_wl_quick_editor_change() -> None:
        picked_list = st.session_state.get(_wl_ms_key, [])
        set_watchlist_session(picked_list, user_id=active_profile_id)

    def _on_wl_direct_add() -> None:
        raw_add = str(st.session_state.get(_wl_add_in_key, "") or "").strip()
        add_syms = normalize_watchlist_tickers(raw_add)
        if add_syms:
            merged_wl = list(dict.fromkeys([*st.session_state.get("watchlist", []), *add_syms]))
            set_watchlist_session(merged_wl, user_id=active_profile_id)
            st.session_state.pop(_wl_ms_key, None)
        st.session_state[_wl_add_in_key] = ""

    with st.expander("➕ 관심종목 빠른 추가 · 편집", expanded=(len(persistent_watchlist) == 0)):
        st.multiselect(
            "분석 유니버스 종목 검색 및 다중 선택 (선택·해제 즉시 동기화)",
            options=all_editor_opts,
            key=_wl_ms_key,
            on_change=_on_wl_quick_editor_change,
            format_func=lambda t: editor_label_map.get(t, f"{t} (유니버스 외 추가 종목)"),
            placeholder="티커 또는 기업명 검색 (예: NVDA, MSFT, AVGO, JPM...)",
            **_MS_WRAP_KW,
        )
        da_col1, da_col2 = st.columns([2.6, 0.9], vertical_alignment="bottom")
        with da_col1:
            st.text_input(
                "유니버스 외 미국 티커 직접 추가 (쉼표 구분)",
                key=_wl_add_in_key,
                placeholder="예: NKE, TSM, BRK-B",
            )
        with da_col2:
            st.button(
                "⭐ 관심종목 추가",
                key=f"wl_direct_add_btn_{active_profile_id}",
                on_click=_on_wl_direct_add,
                width="stretch",
            )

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
        with st.expander(f"🟥 실적 하향 주의 종목 ({len(warnings_df)}개 — 밸류에이션 무관 추천 제외)", expanded=False):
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
    if "board_mode_switch" in st.session_state and st.session_state["board_mode_switch"] not in VIEW3_BOARD_MODES:
        del st.session_state["board_mode_switch"]

    top_ctrl1, top_ctrl_wl, top_ctrl2 = st.columns([1.75, 1.25, 1.0], vertical_alignment="center")
    with top_ctrl1:
        board_mode = st.segmented_control(
            "보기 모드",
            options=list(VIEW3_BOARD_MODES),
            default=VIEW3_DEFAULT_BOARD_MODE,
            key="board_mode_switch",
            required=True,
            label_visibility="collapsed",
        )
    if not board_mode:
        board_mode = VIEW3_DEFAULT_BOARD_MODE
    with top_ctrl_wl:
        only_watchlist_mode = st.toggle(
            f"⭐ 관심종목만 보기 ({len(persistent_watchlist)})",
            value=False,
            key="vm_only_watchlist_toggle",
            help="활성화하면 등록된 ★ 관심종목만 필터링하여 비교합니다.",
        )

    all_sectors = sorted(scored_df["Sector"].dropna().unique().tolist())
    all_signals = [
        ACTION_SIGNAL_LABELS["STRONG_BUY"],
        ACTION_SIGNAL_LABELS["FIRST_BUY"],
        ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"],
        ACTION_SIGNAL_LABELS["HOLD"],
        ACTION_SIGNAL_LABELS["WARNING"],
    ]
    present_signal_labels = [
        VIEW3_ACTION_SIGNAL_MAP[s] for s in all_signals if s in set(scored_df["Action_Signal"])
    ]

    # Sanitize existing widget session state so invalid/stale items never cause errors
    if "vm_sector_multiselect" in st.session_state:
        st.session_state["vm_sector_multiselect"] = [
            s for s in (st.session_state.get("vm_sector_multiselect") or []) if s in set(all_sectors)
        ]
    if "vm_signal_multiselect" in st.session_state:
        st.session_state["vm_signal_multiselect"] = [
            VIEW3_ACTION_SIGNAL_MAP.get(s, s)
            for s in (st.session_state.get("vm_signal_multiselect") or [])
            if VIEW3_ACTION_SIGNAL_MAP.get(s, s) in set(present_signal_labels)
        ]

    with st.container(key="vm_filter_bar"):
        f_col1, f_col2, f_col3, f_col4 = st.columns([2.2, 1.3, 2.1, 1.2])
        with f_col1:
            sel_sectors = st.multiselect(
                "섹터 필터",
                options=all_sectors,
                default=[],
                key="vm_sector_multiselect",
                placeholder="전체",
                help="비워두면 전체 섹터가 표시되며, 원하는 섹터를 1개 이상 선택해 좁혀볼 수 있습니다.",
                **_MS_WRAP_KW,
            )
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
                options=present_signal_labels,
                default=[],
                key="vm_signal_multiselect",
                placeholder="전체",
                help="비워두면 전체 투자 신호가 표시되며, 특정 신호만 선택해 필터링할 수 있습니다.",
                **_MS_WRAP_KW,
            )
        with f_col4:
            track_label_map = {"전체": "전체", "Standard": "일반기업 평가", "Financial": "금융주 평가"}
            sel_track = st.selectbox("평가 기준", options=["전체", "Standard", "Financial"], format_func=lambda k: track_label_map.get(k, k))

    filtered_df = apply_view3_filters(
        df=scored_df,
        selected_sectors=sel_sectors,
        selected_signals=sel_signals,
        only_watchlist=bool(only_watchlist_mode),
        selected_index=sel_index,
        selected_track=sel_track,
        persistent_wl=persistent_wl_set,
        manual_wl=user_watchlist_set,
    )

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

    _sb_q_max = _fmt_max_pts(scored_df["Quality_Max"].iloc[0] if (not scored_df.empty and "Quality_Max" in scored_df.columns) else 40.0, 40.0)
    _sb_v_max = _fmt_max_pts(scored_df["Valuation_Max"].iloc[0] if (not scored_df.empty and "Valuation_Max" in scored_df.columns) else 40.0, 40.0)
    _sb_t_max = _fmt_max_pts(scored_df["Timing_Max"].iloc[0] if (not scored_df.empty and "Timing_Max" in scored_df.columns) else 20.0, 20.0)
    sb_col_cfg, vm_col_cfg = build_view3_column_configs(_sb_q_max, _sb_v_max, _sb_t_max)

    if board_mode == "섹터별 밸류·마진 비교":
        _render_html(
            '<div class="vm-table-guide">'
            '<b>표 좌측 체크박스(행) 클릭 시 02 종목 상세로 이동</b> &nbsp;·&nbsp; '
            '색상 범례: <b>코발트 블루</b>(건전 마진 Gross ≥ 40% · Op ≥ 20% · Profit ≥ 10% 및 5Y PER 괴리율 음수 역사적 저평가, 금융주는 ROE·Profit 기준) vs '
            '<b>앰버 오렌지</b>(마진 기준 미달 / 5Y PER 할증 +15% 이상 · 초고멀티플 주의)'
            '</div>'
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

            cobalt_good = "background-color: rgba(59, 130, 246, 0.22); font-weight: 700;"
            amber_warn = "background-color: rgba(234, 88, 12, 0.22); font-weight: 600;"

            # 5Y PER 괴리율(%): negative = cheaper than 5Y median (Cobalt Blue), EXCEPT high-multiple illusion (PER > 45x & Fwd PER > 35x)
            if "5Y PER 괴리율(%)" in cols:
                v = pd.to_numeric(row_vals["5Y PER 괴리율(%)"], errors="coerce")
                curr_pe_cell = pd.to_numeric(row_vals.get("PER"), errors="coerce")
                fwd_pe_cell = pd.to_numeric(row_vals.get("Forward PER"), errors="coerce")
                is_high_mult_illusion = bool(
                    pd.notna(curr_pe_cell)
                    and float(curr_pe_cell) > 45.0
                    and pd.notna(fwd_pe_cell)
                    and float(fwd_pe_cell) > 35.0
                )
                i = cols.index("5Y PER 괴리율(%)")
                if pd.notna(v):
                    if float(v) < 0.0 and not is_high_mult_illusion:
                        styles[i] = cobalt_good
                    elif float(v) >= 15.0:
                        styles[i] = amber_warn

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
                                styles[i] = cobalt_good
                            elif float(v) < bad_thr:
                                styles[i] = amber_warn
            else:
                if "Profit Margin(%)" in cols:
                    v = pd.to_numeric(row_vals["Profit Margin(%)"], errors="coerce")
                    i = cols.index("Profit Margin(%)")
                    if pd.notna(v):
                        if float(v) >= 15.0 or (float(v) >= 10.0 and pd.notna(roe_v) and float(roe_v) >= 12.0):
                            styles[i] = cobalt_good
                        elif float(v) < 10.0 or (pd.notna(roe_v) and float(roe_v) < 8.0):
                            styles[i] = amber_warn
            return styles

        vm_styled = vm_display.style.apply(_style_vm_row, axis=1)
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
        _render_html(
            '<div class="vm-table-guide">'
            '<b>표 좌측 체크박스(행) 클릭 시 02 종목 상세로 이동</b> &nbsp;·&nbsp; '
            '색상 범례: <b>코발트·스카이 블루</b>(총점 65·80+ / 분할매수 / 실질 할인 +15% 이상 · 200일선 하회) vs '
            '<b>앰버 오렌지·버건디</b>(총점 45 미만 / 5Y 할증 -15% 이하 / 고밸류 익절 · 실적 훼손 주의)'
            '</div>'
        )
        sb_src_df = filtered_df.copy().reset_index(drop=True)
        board_cols = [
            "Rank",
            "Ticker",
            "Company",
            "Index_Tag",
            "Sector",
            "Track",
            "Action_Signal",
            "Sell_Signal_Label",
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
        if "Sell_Signal_Code" in sb_src_df.columns:
            view_df["Sell_Signal_Label"] = sb_src_df["Sell_Signal_Code"].map(_display_sell_signal)
        elif "Sell_Signal_Label" in view_df.columns:
            view_df["Sell_Signal_Label"] = view_df["Sell_Signal_Label"].map(_display_sell_signal)
        if "Ticker" in view_df.columns:
            view_df["Ticker"] = view_df["Ticker"].astype(str).map(
                lambda t: f"★ {t}" if t in persistent_wl_set else t
            )
            view_df = view_df.rename(columns={"Ticker": "종목"})
        if "Action_Signal" in view_df.columns:
            view_df["Action_Signal"] = view_df["Action_Signal"].map(_display_signal)

        def _style_signal(val: Any) -> str:
            s = str(val)
            if "강력 분할매수" in s:
                return "background-color: rgba(59, 130, 246, 0.24); font-weight: 700;"
            if "1차 분할매수" in s:
                return "background-color: rgba(2, 132, 199, 0.18); font-weight: 700;"
            if "Top 5" in s:
                return "background-color: rgba(100, 116, 139, 0.14); font-weight: 700;"
            if "실적 하향 주의" in s:
                return "background-color: rgba(136, 19, 55, 0.20); font-weight: 700;"
            return ""

        def _style_sell_signal(val: Any) -> str:
            s = str(val)
            if "실적 훼손" in s:
                return "background-color: rgba(136, 19, 55, 0.22); font-weight: 700;"
            if "분할 익절" in s or "소폭 익절" in s:
                return "background-color: rgba(234, 88, 12, 0.22); font-weight: 700;"
            return ""

        def _style_total_score(val: Any) -> str:
            if pd.isna(val):
                return ""
            v = float(val)
            if v >= 80:
                return "background-color: rgba(59, 130, 246, 0.24); font-weight: 700;"
            if v >= 65:
                return "background-color: rgba(2, 132, 199, 0.14); font-weight: 600;"
            if v < 45:
                return "background-color: rgba(234, 88, 12, 0.20); font-weight: 600;"
            return ""

        def _style_sb_discounts(row_vals: pd.Series) -> list[str]:
            styles = [""] * len(row_vals)
            cols = list(row_vals.index)
            is_fin_r = str(row_vals.get("Track", "")) == "Financial"
            pe_cap_r = VALUATION_BASELINE_CAP_FIN_PER if is_fin_r else VALUATION_BASELINE_CAP_STD_PER
            curr_pe_r = pd.to_numeric(row_vals.get("Current_PER"), errors="coerce")
            curr_ev_r = pd.to_numeric(row_vals.get("Current_EV_EBITDA"), errors="coerce")

            if "PER_5Y_Discount_Pct" in cols:
                v = pd.to_numeric(row_vals["PER_5Y_Discount_Pct"], errors="coerce")
                i = cols.index("PER_5Y_Discount_Pct")
                if pd.notna(v):
                    if float(v) >= 15.0 and not (pd.notna(curr_pe_r) and float(curr_pe_r) > pe_cap_r):
                        styles[i] = "background-color: rgba(59, 130, 246, 0.22); font-weight: 700;"
                    elif float(v) <= -15.0 or (pd.notna(curr_pe_r) and float(curr_pe_r) > pe_cap_r):
                        styles[i] = "background-color: rgba(234, 88, 12, 0.20); font-weight: 600;"

            if "EV_EBITDA_5Y_Discount_Pct" in cols:
                v = pd.to_numeric(row_vals["EV_EBITDA_5Y_Discount_Pct"], errors="coerce")
                i = cols.index("EV_EBITDA_5Y_Discount_Pct")
                if pd.notna(v):
                    if float(v) >= 15.0 and not (pd.notna(curr_ev_r) and float(curr_ev_r) > VALUATION_BASELINE_CAP_STD_EV_EBITDA):
                        styles[i] = "background-color: rgba(59, 130, 246, 0.22); font-weight: 700;"
                    elif float(v) <= -15.0 or (pd.notna(curr_ev_r) and float(curr_ev_r) > VALUATION_BASELINE_CAP_STD_EV_EBITDA):
                        styles[i] = "background-color: rgba(234, 88, 12, 0.20); font-weight: 600;"
            return styles

        def _style_sma_diff(val: Any) -> str:
            if pd.isna(val):
                return ""
            return "background-color: rgba(2, 132, 199, 0.16); font-weight: 600;" if float(val) < 0 else ""

        styled_board = (
            view_df.style.map(_style_signal, subset=["Action_Signal"])
            .map(_style_sell_signal, subset=["Sell_Signal_Label"])
            .map(_style_total_score, subset=["Total_Score"])
            .apply(_style_sb_discounts, axis=1)
            .map(_style_sma_diff, subset=["SMA_200_diff_pct"])
        )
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
        default_opt = resolve_default_detail_ticker(scored_df, persistent_watchlist)
        st.session_state["deep_dive_ticker_select"] = (
            fallback_t
            if fallback_t in set(ticker_options)
            else (default_opt if default_opt in set(ticker_options) else ticker_options[0])
        )

    option_labels: dict[str, str] = {}
    for _, r in scored_df.iterrows():
        _b_code = str(r.get("Bento_Bucket") or classify_bento_bucket(r))
        _b_lbl_shape = to_colorblind_safe_text(_STAGE5_BADGE_MAP.get(_b_code, _STAGE5_BADGE_MAP["NEUTRAL_HOLD"])[0])
        _star_pfx = "★ " if r["Ticker"] in persistent_wl_set else ""
        option_labels[r["Ticker"]] = (
            f"{_star_pfx}{r['Ticker']} — {r['Company']} ({int(r['Rank'])}위 · {r['Total_Score']:.1f}점 · {_b_lbl_shape})"
        )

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
    track_kr = "금융 트랙" if is_fin_sel else "일반 트랙"
    active_bucket = str(sel_row.get("Bento_Bucket") or classify_bento_bucket(sel_row))
    st5_lbl_sel, st5_cls_sel, st5_tone_sel, _ = _STAGE5_BADGE_MAP.get(active_bucket, _STAGE5_BADGE_MAP["NEUTRAL_HOLD"])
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
    sel_sell_live = evaluate_stock_sell_signal(sel_dict, macro_dash=macro_dash, rev_data=sel_rev_data)
    sel_dict.update(sel_sell_live)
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
        f"01 종합 판단  ｜  종합 {float(sel_row['Total_Score']):.1f}점 ({int(sel_row['Rank'])}위) · "
        f"{to_colorblind_safe_text(st5_lbl_sel)} · 현재가 {_fmt_num(sel_row.get('Close'), prefix='$')} (YTD {_fmt_signed_pct(ytd_v)}){zw_suffix}"
    )
    if is_fin_sel:
        _exp2_pbr_txt, _, _ = _format_valuation_discount_status(
            sel_row.get("Current_PBR"),
            sel_row.get("PBR_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_FIN_PBR,
        )
        exp2_title = (
            f"02 가치·퀄리티  ｜  PBR {_fmt_num(sel_row.get('Current_PBR'), suffix='x', decimals=2)} "
            f"(5Y {_exp2_pbr_txt}) · "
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
        _exp2_per_txt, _, _ = _format_valuation_discount_status(
            sel_row.get("Current_PER"),
            sel_row.get("PER_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_STD_PER,
        )
        exp2_title = (
            f"02 가치·퀄리티  ｜  현재 PER {_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)} "
            f"(5Y {_exp2_per_txt}) · "
            f"우량도 {float(sel_row['Quality_Score']):.1f}/{sel_q_max_s}점{zw_suffix}"
        )
        exp4_title = (
            f"04 재무제표  ｜  매출 YoY {_fmt_signed_pct(sel_row.get('Rev_YoY_Pct'))} · "
            f"영업이익률 {_fmt_num(sel_row.get('Oper_Margin_Pct'), suffix='%', decimals=1)} · "
            f"TTM FCF {_fmt_num(sel_row.get('TTM_FCF_B'), prefix='$', suffix='B')} "
            f"(YoY {_fmt_signed_pct(sel_row.get('FCF_YoY_Pct'))}){zw_suffix}"
        )

    _exp3_badge_plain = to_colorblind_safe_text(sel_short_timing.get("verdict_badge", "⚪ 중립 · 대기"))
    exp3_title = (
        f"03 차트·단기시점  ｜  200일선 {_fmt_signed_pct(sel_row.get('SMA_200_diff_pct'))} · "
        f"볼린저 %B {_fmt_num(sel_row.get('BB40_pct_b'), decimals=2)} · "
        f"{_exp3_badge_plain}{zw_suffix}"
    )

    if st.session_state.get("rev_window_ctrl") not in ("30일 기준", "90일 기준"):
        st.session_state["rev_window_ctrl"] = "30일 기준"
    active_rev_win_pre = st.session_state.get("rev_window_ctrl", "30일 기준")
    v30_obj = sel_rev_data.get("verdict_30d") or {}
    v90_obj = sel_rev_data.get("verdict_90d") or {}
    active_v_pre = v90_obj if active_rev_win_pre == "90일 기준" else v30_obj

    _fy_periods = cons_data.get("periods") or []
    _fy1_period_item = next(
        (p for p in _fy_periods if p.get("period") == "FY1" or p.get("period_key") == "0y"),
        None,
    )
    _best_fy = next((p for p in reversed(_fy_periods) if p.get("implied_price") is not None), None)
    if _best_fy and cons_data.get("can_estimate_price"):
        _fy_up = f" ({_fmt_signed_pct(_best_fy.get('upside_pct'))})" if _best_fy.get("upside_pct") is not None else ""
        _target_1line = f"{_best_fy.get('label', 'FY2')} 예상주가 ${_best_fy['implied_price']:,.2f}{_fy_up}"
    else:
        _target_1line = "예상주가 산출 보류"
    _rev_1line_raw = str(active_v_pre.get("label") or v30_obj.get("label") or "컨센서스 점검")
    _rev_1line = to_colorblind_safe_text(_rev_1line_raw)
    if "상향" in _rev_1line and _rev_1line.startswith("🔵"):
        _rev_1line = "🩵" + _rev_1line[len("🔵") :]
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
            sel_idx_raw = str(sel_row.get("Index_Tag", "") or "").strip()
            sel_idx_ko = _CARD_INDEX_LABEL_MAP.get(sel_idx_raw, sel_idx_raw or "-")
            tile_mcap = _tip_html(
                f'<span class="snap-tile"><span class="snap-lbl">시가총액</span>'
                f'<span class="snap-val uv-num">{_fmt_mcap_smart(sel_row.get("Market_Cap_B"))}</span>'
                f'<span class="snap-sub"><span class="nw-tok">{_esc_tip(sel_idx_ko)}</span> · <span class="nw-tok">전체 {int(sel_row["Rank"])}위</span></span></span>',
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
                ("EARNINGS_WARNING", "실적하향주의", "pg-seg-burgundy", "매출 역성장·마진 하락·선행 EPS 하향이 동반된 추천 제외 구간", "left"),
                ("OVERVALUED_HOT", "고평가·과열", "pg-seg-orange", "5년 중앙값 대비 할증(≤-15% 할인), 평가상한 초과, 또는 단기 과열(BB%B ≥ 0.85) 구간", "center"),
                ("NEUTRAL_HOLD", "중립·보유", "pg-seg-slate", "적정 밸류에이션 밴드에서 순항 중인 보유·관망 구간", "center"),
                ("QUALITY_WATCH", "목표가 대기", "pg-seg-slate", "펀더멘털 55/80점 이상 우수·저평가이나 목표 매수가 미도달 구간", "center"),
                ("FIRST_BUY", "1차 매수(눌림)", "pg-seg-sky", "펀더멘털 60/80점 이상 초우량 주도주 눌림목(200일선 -3~+4% 또는 단기 BB20 %B≤0.20) — 권장 예산 절반 1차 진입", "center"),
                ("STRONG_BUY", "강력 분할매수", "pg-seg-cobalt", "펀더멘털 55/80점 이상 &amp; 핵심 매수 구간(200일선 하회·BB40 %B≤0.20 또는 깊은 조정 후 반등 확인) 도달", "right"),
            ]
            gauge_segs_html = ""
            for g_key, g_lbl, g_cls, g_tip, g_align in gauge_defs:
                act_cls = "pg-active" if active_bucket == g_key else ""
                seg_inner = f'<span class="pg-seg {g_cls} {act_cls}">{g_lbl}</span>'
                gauge_segs_html += _tip_html(seg_inner, f"<b>{g_lbl}</b><br/>{g_tip}", align=g_align, block=True)

            if is_buy_locked:
                det_alloc_pill = (
                    f'<div class="det-budget-pill det-budget-lock">'
                    f'{render_symbol_html("BURGUNDY", size="sm", shape="sell")}<span>신규 매수 중단 · 목표 매수가 도달 시 권장 예산 · 평소 예산의 0%</span>'
                    f'</div>'
                )
            elif is_overheated_lock:
                det_alloc_pill = (
                    f'<div class="det-budget-pill det-budget-warn">'
                    f'{render_symbol_html("ORANGE", size="sm", shape="sell")}<span>단기 과열(RSI 75+) · 목표 매수가 도달 시 권장 예산 · 평소 예산의 0%</span>'
                    f'</div>'
                )
            elif is_skew_partial:
                det_alloc_pill = (
                    f'<div class="det-budget-pill det-budget-warn">'
                    f'{render_symbol_html("ORANGE", size="sm", shape="sell")}<span>옵션 SKEW 경계 · 목표 매수가 도달 시 권장 예산 · 평소 예산의 {scale_pct_int}%</span>'
                    f'</div>'
                )
            else:
                det_alloc_pill = (
                    f'<div class="det-budget-pill">'
                    f'목표 매수가 도달 시 권장 예산 · 평소 예산의 {scale_pct_int}%'
                    f'</div>'
                )

            auto_comment = generate_rule_based_commentary(sel_row, rev_data=sel_rev_data)
            comm_cls = "auto-comm-box comm-warn" if bool(sel_row.get("Is_Earnings_Warning", False)) else "auto-comm-box"
            sel_is_starred = selected_ticker in persistent_wl_set
            det_star_state = "on" if sel_is_starred else "off"
            sel_memo_txt = persistent_wl_memos.get(selected_ticker, "") if sel_is_starred else ""
            det_memo_box_html = render_memo_box_html(sel_memo_txt, extra_style="margin:10px 0 2px 0;") if (sel_is_starred and sel_memo_txt) else ""

            sel_top5_tag = (
                '<span class="det-tag">저평가 우량 Top 5</span>'
                if sel_row.get("Action_Signal") == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]
                else ""
            )
            sel_idio_badge_html = _render_idiosyncratic_shock_badge_html(sel_row, align="left", down=True)
            sel_sell_badge_html = _render_sell_signal_badge_html(
                sel_dict,
                macro_ctx=macro_dash,
                rev_ctx=sel_rev_data,
                align="left",
                down=True,
            )
            sel_regime_banner_html = _render_valuation_regime_banner_html(sel_row)
            det_weight_pill_html = (
                '<div style="text-align:right;margin-top:3px;"><span class="weight-adj-pill">⚖️ 가중치 환산 적용 중</span></div>'
                if sel_is_custom_w
                else ""
            )

            with st.container(key=f"det_summary_card_{selected_ticker}"):
                dh_info_col, dh_right_col = st.columns([1.24, 1.16], gap="small", vertical_alignment="top")
                with dh_info_col:
                    _render_html(
                        f"""
                        <div>
                            <div class="det-title-row">
                                <span class="det-ticker">{_esc_tip(selected_ticker)}</span>
                                <span class="det-company">{_esc_tip(sel_row.get('Company', selected_ticker))}</span>
                            </div>
                            <div class="det-meta-badges">
                                {_render_stage5_pill_html(st5_lbl_sel, st5_cls_sel, st5_tone_sel, margin_zero=True)}
                                {sel_idio_badge_html}
                                <span class="det-tag">{_esc_tip(sel_row.get('Sector', 'Unknown'))}</span>
                                <span class="det-tag">{track_kr}</span>
                                {sel_top5_tag}
                            </div>
                            {det_alloc_pill}
                            <div class="det-sell-row">{sel_sell_badge_html}<span>{_esc_tip(sel_sell_live.get('Sell_Reason', ''))}</span></div>
                        </div>
                        """
                    )
                with dh_right_col:
                    with st.container(
                        key=f"det_wl_bar_{selected_ticker}",
                        horizontal=True,
                        horizontal_alignment="right",
                        vertical_alignment="center",
                        gap="small",
                    ):
                        if sel_is_starred:
                            with st.container(key=f"wlmemo_detail_{selected_ticker}"):
                                _render_watchlist_memo_popover(
                                    ticker=selected_ticker,
                                    current_memo=sel_memo_txt,
                                    key_scope="detail",
                                    profile_id=active_profile_id,
                                )
                        with st.container(
                            key=f"wlstar_{det_star_state}_detail_{selected_ticker}",
                            horizontal=True,
                            horizontal_alignment="right",
                        ):
                            st.button(
                                "★ 관심종목" if sel_is_starred else "☆ 관심종목 추가",
                                key=f"wl_btn_detail_{selected_ticker}",
                                on_click=_on_detail_watchlist_toggle,
                                args=(selected_ticker, active_profile_id),
                                help=f"[{active_profile_label}] 관심종목 해제" if sel_is_starred else f"[{active_profile_label}] 관심종목에 추가 (PC·모바일 영구 동기화)",
                                width="content",
                            )
                    _render_html(
                        f"""
                        <div style="margin-top:5px;">
                            <div class="det-score-big uv-num">{float(sel_row['Total_Score']):.1f} <span style="font-size:0.88rem;opacity:0.70;">/ 100점</span></div>
                            {det_weight_pill_html}
                            <div class="det-score-sub uv-num">
                                <span class="nw-tok">우량 {float(sel_row['Quality_Score']):.1f}/{sel_q_max_s}</span> · <span class="nw-tok">저평가 {float(sel_row['Valuation_Score']):.1f}/{sel_v_max_s}</span> · <span class="nw-tok">매수가 근접 {float(sel_row['Timing_Score']):.1f}/{sel_t_max_s}</span>
                            </div>
                        </div>
                        """
                    )

                _render_html(
                    f"""
                    {det_memo_box_html}
                    <div class="snap-grid-4">{tile_price}{tile_mcap}{tile_52w}{tile_vs}</div>
                    <div class="pos-gauge-wrap">
                        <div class="pos-gauge-lbl">6단계 종목 위치 게이지</div>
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
            q_cat_cls = "bd-fill-hi" if q_bar_w >= 70.0 else ("bd-fill-mid" if q_bar_w >= 40.0 else "bd-fill-low")
            v_cat_cls = "bd-fill-hi" if v_bar_w >= 70.0 else ("bd-fill-mid" if v_bar_w >= 40.0 else "bd-fill-low")
            t_cat_cls = "bd-fill-hi" if t_bar_w >= 70.0 else ("bd-fill-mid" if t_bar_w >= 40.0 else "bd-fill-low")

            _render_html(
                f"""
                <div class="uv-card" style="height:100%;">
                    <div class="uv-card-title">
                        <span>왜 이 점수인가 (세부 기여도 분해)</span>
                        {why_sub_html}
                    </div>
                    {sel_regime_banner_html}
                    <div class="cat-bar-grid">
                        <div class="cat-bar-card">
                            <div class="cat-bar-top-row">
                                <span class="cat-bar-lbl">우량도</span>
                                <span class="cat-bar-pts uv-num">{q_val:.1f}/{sel_q_max_s}</span>
                            </div>
                            <div class="cat-bar-val-row">
                                <div class="bd-track"><div class="bd-fill {q_cat_cls}" style="width:{q_bar_w:.1f}%;"></div></div>
                            </div>
                        </div>
                        <div class="cat-bar-card">
                            <div class="cat-bar-top-row">
                                <span class="cat-bar-lbl">저평가도</span>
                                <span class="cat-bar-pts uv-num">{v_val:.1f}/{sel_v_max_s}</span>
                            </div>
                            <div class="cat-bar-val-row">
                                <div class="bd-track"><div class="bd-fill {v_cat_cls}" style="width:{v_bar_w:.1f}%;"></div></div>
                            </div>
                        </div>
                        <div class="cat-bar-card">
                            <div class="cat-bar-top-row">
                                <span class="cat-bar-lbl">목표가 근접도</span>
                                <span class="cat-bar-pts uv-num">{t_val:.1f}/{sel_t_max_s}</span>
                            </div>
                            <div class="cat-bar-val-row">
                                <div class="bd-track"><div class="bd-fill {t_cat_cls}" style="width:{t_bar_w:.1f}%;"></div></div>
                            </div>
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
                pbr_over_cap = pd.notna(pbr_curr_v) and float(pbr_curr_v) > VALUATION_BASELINE_CAP_FIN_PBR
                hero_cls = (
                    "val-hero-warn"
                    if pbr_over_cap
                    else ("val-hero-good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) >= 5.0) else ("val-hero-bad" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) <= -10.0) else ""))
                )
                hero_top_lbl = "금융주 핵심 · 현재 PBR vs 5년 중앙값 PBR"
                hero_pair = f"{_fmt_num(pbr_curr_v, suffix='x')} vs {_fmt_num(pbr_5y_v, suffix='x')}"
                hero_badge_txt = f"평가상한({VALUATION_BASELINE_CAP_FIN_PBR:g}x) 초과 · 고밸류" if pbr_over_cap else f"5Y PBR 할인율 {_fmt_signed_pct(pbr_disc_v)}"
                pbr_tile_disp = f"상한({VALUATION_BASELINE_CAP_FIN_PBR:g}x) 초과" if pbr_over_cap else _fmt_signed_pct(pbr_disc_v)
                pbr_tile_tone = "warn" if pbr_over_cap else ("good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) >= 5) else ("bad" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) <= -10) else ""))
                val_tiles = [
                    _mq_tile("현재 PBR", _fmt_num(pbr_curr_v, suffix="x"), "현재 주가순자산비율(금융주 핵심 멀티플)", "warn" if pbr_over_cap else ("good" if (pd.notna(pbr_disc_v) and float(pbr_disc_v) > 0) else ""), "left", bottom=True),
                    _mq_tile("5Y 중앙값 PBR", _fmt_num(pbr_5y_v, suffix="x"), "최근 5년 PBR 중앙값 기준선 (채점 기준 상한 3.5x)", "", "center", bottom=True),
                    _mq_tile("1Y 중앙값 PBR", _fmt_num(sel_row.get("PBR_1Y_Median"), suffix="x"), "최근 1년 PBR 중앙값 기준선", "", "center", bottom=True),
                    _mq_tile("5Y PBR 할인율", pbr_tile_disp, "양수(+)는 5년 중앙값(상한 3.5x) 대비 할인 구간", pbr_tile_tone, "right", bottom=True),
                    _mq_tile("Trailing PER", _fmt_num(per_curr_v, suffix="x", decimals=1), "최근 12개월(TTM) 실적 기준 PER", "", "left"),
                    _mq_tile("Forward PER", _fmt_num(fwd_pe_v, suffix="x", decimals=1), "향후 12개월 예상 실적 기준 선행 PER", "good" if (pd.notna(fwd_pe_v) and pd.notna(per_curr_v) and float(fwd_pe_v) < float(per_curr_v)) else "", "center"),
                    _mq_tile("5Y 중앙값 PER", _fmt_num(per_5y_v, suffix="x", decimals=1), "최근 5년 PER 중앙값 (채점 기준 상한 25x)", "", "center"),
                    _mq_tile("배당수익률", _fmt_num(sel_row.get("Dividend_Pct"), suffix="%", decimals=2), "현재 주가 대비 연간 예상 배당수익률", "good" if (pd.notna(sel_row.get("Dividend_Pct")) and float(sel_row.get("Dividend_Pct")) >= 2.0) else "", "right"),
                ]
            else:
                per_over_cap = pd.notna(per_curr_v) and float(per_curr_v) > VALUATION_BASELINE_CAP_STD_PER
                ev_over_cap = pd.notna(ev_curr_v) and float(ev_curr_v) > VALUATION_BASELINE_CAP_STD_EV_EBITDA
                fwd_below_cap = pd.notna(fwd_pe_v) and float(fwd_pe_v) <= VALUATION_BASELINE_CAP_STD_PER
                hero_cls = (
                    "val-hero-warn"
                    if per_over_cap
                    else ("val-hero-good" if (pd.notna(per_disc_v) and float(per_disc_v) >= 5.0) else ("val-hero-bad" if (pd.notna(per_disc_v) and float(per_disc_v) <= -15.0) else ""))
                )
                hero_top_lbl = "현재 Forward PER vs 5년 중앙값 PER"
                hero_pair = f"{_fmt_num(fwd_pe_v, suffix='x', decimals=1)} vs {_fmt_num(per_5y_v, suffix='x', decimals=1)}"
                hero_badge_txt = f"평가상한({VALUATION_BASELINE_CAP_STD_PER:g}x) 초과 · 고밸류" if per_over_cap else f"5Y PER 할인율 {_fmt_signed_pct(per_disc_v)}"
                ev_tile_tone = "warn" if ev_over_cap else ("good" if (pd.notna(ev_disc_v) and float(ev_disc_v) >= 5) else ("bad" if (pd.notna(ev_disc_v) and float(ev_disc_v) <= -15) else ""))
                val_tiles = [
                    _mq_tile("Trailing PER", _fmt_num(per_curr_v, suffix="x", decimals=1), "최근 12개월(TTM) 순이익 기준 PER", "warn" if per_over_cap else "", "left", bottom=True),
                    _mq_tile("Forward PER", _fmt_num(fwd_pe_v, suffix="x", decimals=1), "향후 12개월 예상 이익 기준 선행 PER", "good" if (fwd_below_cap and pd.notna(per_5y_v) and float(fwd_pe_v) < float(per_5y_v)) else "", "center", bottom=True),
                    _mq_tile("5Y 중앙값 PER", _fmt_num(per_5y_v, suffix="x", decimals=1), "최근 5년 TTM PER 중앙값 (채점 평가 기준 상한 45x)", "", "center", bottom=True),
                    _mq_tile("1Y 중앙값 PER", _fmt_num(sel_row.get("PER_1Y_Median"), suffix="x", decimals=1), "최근 1년 TTM PER 중앙값", "", "right", bottom=True),
                    _mq_tile("EV/EBITDA", _fmt_num(ev_curr_v, suffix="x", decimals=1), "기업가치(EV) 대비 현금영업이익(EBITDA) 배수 (채점 기준 상한 35x)", ev_tile_tone, "left"),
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
                    {sel_regime_banner_html}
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
            s1_verdict = f'{render_dot_html("RED", size="sm")} <b>현재 진단 — 실적 둔화 경계:</b> 매출 성장세와 이익률이 동반 둔화하고 있어 단순 저평가 착시(가치 함정) 여부를 우선 확인해야 합니다.'
        elif pd.notna(rev_yoy) and float(rev_yoy) > 0 and (cash_growing or (pd.notna(om_diff) and float(om_diff) >= -1.0)):
            if pd.notna(sma_diff) and float(sma_diff) < 0:
                s1_verdict = f'{render_dot_html("GREEN", size="sm")} <b>현재 진단 — 펀더멘털 견조 vs 주가 눌림목:</b> 본업 매출·현금창출력은 성장 중이나 주가는 장기 추세선 아래로 조정받아 괴리(매수 기회 후보)가 발생한 구간입니다.'
            else:
                s1_verdict = f'{render_dot_html("GREEN", size="sm")} <b>현재 진단 — 실적·주가 동행 우상향:</b> 외형 성장과 마진·현금창출력이 뒷받침되며 주가 상승을 정당화하고 있는 우량 성장 국면입니다.'
        else:
            s1_verdict = f'{render_dot_html("YELLOW", size="sm")} <b>현재 진단 — 실적 지표 혼조:</b> 매출 성장률·이익률·현금흐름 중 일부 지표가 둔화 또는 횡보 중이므로 다음 분기 마진 방어력을 점검하세요.'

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
        eff_per_disc_5y = sel_row.get("Effective_PER_5Y_Discount_Pct", per_disc_5y)
        _s2_pe_cap = VALUATION_BASELINE_CAP_FIN_PER if sel_track == "Financial" else VALUATION_BASELINE_CAP_STD_PER
        _s2_pe_txt, _, _s2_pe_over = _format_valuation_discount_status(sel_row.get("Current_PER"), per_disc_5y, _s2_pe_cap)
        if sel_track == "Financial":
            sec_mult_name = "PBR"
            sec_curr_str = _fmt_num(sel_row.get("Current_PBR"), suffix="x")
            sec_5y_str = _fmt_num(sel_row.get("PBR_5Y_Median"), suffix="x")
            sec_disc_5y = sel_row.get("PBR_5Y_Discount_Pct")
            eff_sec_disc_5y = sel_row.get("Effective_PBR_5Y_Discount_Pct", sec_disc_5y)
            _s2_sec_txt, _, _s2_sec_over = _format_valuation_discount_status(
                sel_row.get("Current_PBR"), sec_disc_5y, VALUATION_BASELINE_CAP_FIN_PBR
            )
        else:
            sec_mult_name = "EV/EBITDA"
            sec_curr_str = _fmt_num(sel_row.get("Current_EV_EBITDA"), suffix="x", decimals=1)
            sec_5y_str = _fmt_num(sel_row.get("EV_EBITDA_5Y_Median"), suffix="x", decimals=1)
            sec_disc_5y = sel_row.get("EV_EBITDA_5Y_Discount_Pct")
            eff_sec_disc_5y = sel_row.get("Effective_EV_EBITDA_5Y_Discount_Pct", sec_disc_5y)
            _s2_sec_txt, _, _s2_sec_over = _format_valuation_discount_status(
                sel_row.get("Current_EV_EBITDA"), sec_disc_5y, VALUATION_BASELINE_CAP_STD_EV_EBITDA
            )

        p_d = float(eff_per_disc_5y) if pd.notna(eff_per_disc_5y) else np.nan
        s_d = float(eff_sec_disc_5y) if pd.notna(eff_sec_disc_5y) else np.nan
        if _s2_pe_over and _s2_sec_over:
            s2_verdict = f'{render_dot_html("ORANGE", size="sm")} <b>현재 진단 — 평가상한 초과 고밸류 구간:</b> 과거 5년 중앙값보다 낮더라도 현재 PER과 {sec_mult_name} 모두 절대 평가 기준 상한을 초과한 고멀티플 구간이므로 목표 매수가 대기가 유리합니다.'
        elif pd.notna(p_d) and pd.notna(s_d) and p_d >= 10.0 and s_d >= 10.0:
            s2_verdict = f'{render_dot_html("COBALT", size="sm")} <b>현재 진단 — 뚜렷한 역사적 저평가:</b> PER과 {sec_mult_name} 모두 5년 장기 중앙값(버건디 파선) 아래로 충분히 내려온 역사적 할인 구간입니다.'
        elif (pd.notna(p_d) and p_d > 0) or (pd.notna(s_d) and s_d > 0):
            s2_verdict = f'{render_dot_html("SKY", size="sm")} <b>현재 진단 — 부분 할인 구간:</b> 최소 1개 핵심 배수가 평가 기준선 아래에 위치해 밸류에이션 부담이 완화된 상태입니다.'
        elif (pd.notna(p_d) and p_d <= -15.0) and (pd.notna(s_d) and s_d <= -15.0):
            s2_verdict = f'{render_dot_html("ORANGE", size="sm")} <b>현재 진단 — 역사적 프리미엄 구간:</b> 배수 선이 기준선보다 상당히 위에 있어 성장 기대감이 선반영된 상태이므로 목표 매수가까지 분할 대기가 유리합니다.'
        else:
            s2_verdict = f'{render_dot_html("SLATE", size="sm")} <b>현재 진단 — 역사적 평균 부근:</b> 5년 중앙값 밴드 인근의 적정 멀티플 구간에서 거래 중입니다.'

        st.markdown("#### ② 5년 / 1년 평균 밸류에이션 밴드 차트")
        _render_html(
            f"""
            <div class="chart-guide-box">
                <div>
                    📌 <b>그래프 의미:</b> 단순 주가 등락이 아니라 기업 이익·자산 대비 주가 배수인 <b>PER(코발트 블루선)</b>과
                    <b>{sec_mult_name}(스카이 시안선)</b>를 해당 종목의 <b>과거 5년 장기 중앙값(버건디 파선)</b> 및
                    <b>최근 1년 중앙값(오렌지 점선)</b>과 비교해 역사적 저평가·고평가 위치를 진단합니다.
                </div>
                <div style="margin-top:4px;">
                    🧭 <b>상황별 해석:</b>
                    <b>[저평가 구간]</b> 배수 실선이 <b>버건디 파선(5년 중앙값) 아래</b>에 있을수록 과거 평균 대비 싸게 거래되는 할인 구간입니다(할인율 <b>+</b>).
                    특히 일회성 비용으로 PER만 일시 상승했더라도 <b>{sec_mult_name}가 5년 중앙값 아래</b>라면 실질 현금창출력 기준 저평가 상태입니다.
                    <b>[고평가 구간]</b> 배수 선이 버건디 파선보다 크게 위에 있거나 평가 기준 상한(PER 45x · EV/EBITDA 35x)을 초과하면 실적 둔화 시 배수 축소(디레이팅) 변동성에 유의해야 합니다.
                </div>
                <div class="chart-guide-status">
                    📊 <b>{selected_ticker} 실측 수치:</b>
                    현재 PER <b>{_fmt_num(sel_row.get('Current_PER'), suffix='x', decimals=1)}</b>
                    (5Y 중앙 <b>{_fmt_num(sel_row.get('PER_5Y_Median'), suffix='x', decimals=1)}</b>, <b>{_esc_tip(_s2_pe_txt)}</b>) ·
                    현재 {sec_mult_name} <b>{sec_curr_str}</b>
                    (5Y 중앙 <b>{sec_5y_str}</b>, <b>{_esc_tip(_s2_sec_txt)}</b>) ·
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
        near_bb_low = pd.notna(bb_pct_b) and float(bb_pct_b) <= 0.20
        if below_sma200 and near_bb_low:
            s3_verdict = f'{render_dot_html("COBALT", size="sm")} <b>현재 진단 — 목표 매수가 도달 (강력 분할매수 구간):</b> 주가가 200일선 아래이면서 볼린저밴드(40,2) 하단권(%B ≤ 0.20)에 진입해 두 가지 목표 매수가 조건을 동시에 충족했습니다.'
        elif below_sma200 or (pd.notna(bb_pct_b) and float(bb_pct_b) <= 0.25):
            s3_verdict = f'{render_dot_html("SKY", size="sm")} <b>현재 진단 — 목표 매수가 근접 관찰:</b> 장기 추세 하단(200일선) 또는 중기 과매도 밴드(볼린저 하단) 중 한 곳에 근접/진입해 분할매수 대기권에 들어섰습니다.'
        elif pd.notna(bb_pct_b) and float(bb_pct_b) >= 0.85 and pd.notna(sma_diff) and float(sma_diff) > 10.0:
            s3_verdict = f'{render_dot_html("ORANGE", size="sm")} <b>현재 진단 — 단기 상단 과열권:</b> 주가가 200일선 대비 크게 높고 볼린저밴드 상단 과열선(%B ≥ 0.85)에 위치해 추격 매수보다 조정 대기가 바람직합니다.'
        else:
            s3_verdict = (
                f'{render_dot_html("SLATE", size="sm")} <b>현재 진단 — 상승 추세 내 목표 매수가 대기:</b> 주가가 200일선 위에서 정상 운행 중이며, '
                f"기계적 목표 매수가(<b>{_fmt_num(sel_row.get('Mechanical_Buy_Trigger'), prefix='$')}</b>) 도달 시까지 가격 알림 설정 후 대기하는 구간입니다."
            )

        st.markdown("#### ③ 목표 매수가 차트 (일봉 캔들 + 오렌지 200일선 + 코발트 블루 볼린저밴드 40,2 하단 + 버건디 점선 상단)")
        _render_html(
            f"""
            <div class="chart-guide-box">
                <div>
                    📌 <b>그래프 의미:</b> 장기 평균 회귀 기준선인 <b>200일 이동평균선(앰버 오렌지 실선)</b>과 중기 과매도 극단치를 잡아내는
                    <b>볼린저밴드(40일, 2표준편차) 하단 목표선(코발트 블루 실선)</b> 및 <b>상단 과열선(버건디 점선)</b>을 결합하여, 감정적 추격 매수를 막고 통계적으로 유리한 양방향 타점을 제시합니다.
                </div>
                <div style="margin-top:4px;">
                    🧭 <b>상황별 해석:</b>
                    <b>[강력 분할매수 구간 · 레몬 골드 ▲ 마커]</b> 우량 기업의 종가가 <b>오렌지 200일선 아래</b>로 내려온 상태에서 주가가 <b>코발트 블루 볼린저 하단 목표선에 근접·이탈(%B ≤ 0.20)</b>할 때가 장기 조정과 단기 투매가 겹치는 핵심 매수 구간입니다(차트의 <b>▲ 마커</b>로 과거 동일 신호 발생 시 반등 여부를 즉시 검증 가능).
                    반대로 캔들이 오렌지 200일선 훨씬 위·버건디 점선(상단 과열선) 부근에 있을 때는 신규 추격 매수를 자제하고 보유 과열주의 소폭 익절을 점검합니다.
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
        st_raw_tone = str(sel_short_timing.get("tone", "NEUTRAL"))
        st_bar_cls = bar_tone_map.get(st_raw_tone, "st-bar-neutral")
        st_verdict_pill_html = render_status_badge_html(
            sel_short_timing.get("verdict_badge", "중립 · 대기"),
            tone=st_raw_tone,
            pill=True,
        )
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
        _fy1_imp_val = (
            _fy1_period_item.get("implied_price")
            if isinstance(_fy1_period_item, dict) and _fy1_period_item.get("implied_price") is not None
            else sel_row.get("Implied_FY1_Target_Price")
        )
        _fy1_ref_str = (
            _fmt_num(_fy1_imp_val, prefix="$")
            if (_fy1_imp_val is not None and pd.notna(_fy1_imp_val) and float(_fy1_imp_val) > 0)
            else "산출 보류"
        )
        _bb20_up_str = _fmt_num(st_ind.get("bb20_upper"), prefix="$")
        _sma50_ref_val = st_ind.get("sma50") if st_ind.get("sma50") is not None else sel_row.get("SMA_50")
        _sma50_ref_str = _fmt_num(_sma50_ref_val, prefix="$")
        _sma200_ref_val = sel_row.get("Target_SMA200") if pd.notna(sel_row.get("Target_SMA200")) else sel_row.get("SMA_200")
        _sma200_ref_str = _fmt_num(_sma200_ref_val, prefix="$")

        _render_html(
            f"""
            <div class="st-timing-wrap">
                <div class="st-timing-head">
                    <span>⏱️ 단기 차트 시점 요약 — 매수 진입 &amp; 보유자 익절·방어 점검</span>
                    {dday_html}
                </div>
                <div class="st-timing-bar {st_bar_cls}">
                    <div>
                        <span class="st-verdict-badge">{st_verdict_pill_html}</span>
                        <span>{_esc_tip(sel_short_timing.get('verdict_message', ''))}</span>
                    </div>
                </div>
                <div class="st-two-way-ref">
                    <span><span class="st-ref-trim">익절·저항 참고선</span> (단기 볼린저 상단 <b>{_bb20_up_str}</b> · 올해 예상주가 <b>{_fy1_ref_str}</b>)</span>
                    <span><span class="st-ref-def">추세 방어선</span> (50일선 <b>{_sma50_ref_str}</b> · 200일선 <b>{_sma200_ref_str}</b>)</span>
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

        cons_1y_info = compute_conservative_1y_target(cons_data, sel_dict)
        cons_1y_notice_html = (
            f'<div class="cons-neutral-box">📉 <b>{_esc_tip(cons_1y_info["summary_text"])}</b></div>'
            if cons_1y_info.get("show") and cons_1y_info.get("summary_text")
            else ""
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
                        {cons_1y_notice_html}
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

            rev_verdict_pill = render_status_badge_html(active_v.get("label", ""), tone=v_tone, pill=True)
            verdict_tip_html = _tip_html(
                f'<span class="rev-verdict-title">{rev_verdict_pill} <span style="font-size:0.82rem;opacity:0.75;margin-left:3px;">ⓘ</span></span>',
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
    model_pill_html = (
        f'<span class="ai-model-pill">⚡ 모델: {_esc_tip(gemini_status["primary_model"])} (고정)</span>'
        if gemini_status.get("configured")
        else render_status_badge_html("GEMINI_API_KEY 미설정", tone="YELLOW", pill=True, size="sm")
    )

    with st.container(key=f"standalone_ai_card_{selected_ticker}"):
        _render_html(
            f"""
            <div class="ai-sec-head">
                <div class="ai-sec-title"><span aria-hidden="true">🤖</span><span>&nbsp;{_esc_tip(selected_ticker)} Gemini AI 심층 진단</span></div>
                {model_pill_html}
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
                    "🔄\u00a0 AI 진단 재생성",
                    key=f"deep_ai_force_{selected_ticker}",
                    width="stretch",
                    help="24시간 SQLite 캐시를 무시하고 최신 뉴스·지표·추정치 괴리로 AI 리포트를 다시 생성합니다.",
                )
            if force_deep_ai:
                with st.spinner(f"Gemini AI가 {selected_ticker}의 뉴스·재무·밸류에이션·30/90일 추정치 괴리 및 단기 시점을 재진단 중입니다..."):
                    st.session_state["ai_reports"][selected_ticker] = analyze_stock_with_gemini(
                        sel_dict,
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
                    f"🤖\u00a0 Gemini AI 심층 진단 실행 ({selected_ticker})",
                    type="primary",
                    key=f"deep_ai_run_{selected_ticker}",
                    width="stretch",
                )
            if trigger_deep_ai:
                with st.spinner(f"Gemini AI가 {selected_ticker}의 뉴스·재무·밸류에이션·30/90일 추정치 괴리 및 단기 시점을 심층 진단 중입니다..."):
                    st.session_state["ai_reports"][selected_ticker] = analyze_stock_with_gemini(
                        sel_dict,
                        news_items=news_items,
                        force_refresh=False,
                        macro_context=macro_dash,
                        short_term_timing=sel_short_timing,
                        estimate_revision=sel_rev_data,
                    )
                    st.rerun()
