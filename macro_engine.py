"""Zero-scraping, 100% official-API 3-Tier Macro & Market Timing Engine.

Data Sources (10 Official Series Only):
  - FRED API (6): BAMLH0A0HYM2, THREEFYTP10, NFCI, SAHMREALTIME, PPIFIS, CPIAUCSL
  - yfinance (4): ^MOVE, ^VIX, ^GSPC, ^SKEW
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from fredapi import Fred

from config import (
    BOTTOM_SCOUT_CONFIRMED_SCALE,
    BOTTOM_SCOUT_DRAWDOWN_MAX,
    BOTTOM_SCOUT_EARLY_SCALE,
    BOTTOM_SCOUT_VIX_MIN,
    BUY_STEP_BASE_SCALES,
    BUY_STEP_STRICT_MULTIPLIER,
    FRED_SERIES_IDS,
    HY_SPREAD_BOTTOM_DROP_MIN,
    HY_SPREAD_BOTTOM_PEAK_MIN,
    HY_SPREAD_EXTREME_RED,
    HY_SPREAD_GREEN_MAX,
    HY_SPREAD_HEALING_MIN,
    MACRO_SCALE_GREEN,
    MACRO_SCALE_RED,
    MACRO_SCALE_YELLOW_MILD,
    MACRO_SCALE_YELLOW_STRICT,
    MACRO_YF_TICKERS,
    MARKET_PANIC_SELL_BLOCK_DD_MAX,
    MARKET_STRICT_OVERHEAT_RSI_MIN,
    MARKET_TREND_OVERHEAT_RSI_MIN,
    MARKET_TREND_OVERHEAT_SMA200_MIN,
    NFCI_BOTTOM_DROP_MIN,
    NFCI_BOTTOM_PEAK_MIN,
    NFCI_GREEN_MAX,
    NFCI_RED_MIN,
    RSI_PERIOD,
    SKEW_PARTIAL_CAP_SCALE,
    TERM_PREMIUM_21D_SURGE_WARN,
    TERM_PREMIUM_21D_YELLOW_JUMP,
    TERM_PREMIUM_BRIDGE_DAILY_CLAMP,
    TERM_PREMIUM_BRIDGE_LOOKBACK_DAYS,
    TERM_PREMIUM_BRIDGE_MAX_GAP_DAYS,
    TERM_PREMIUM_BRIDGE_MIN_OBS,
    TERM_PREMIUM_RED_MIN,
    TERM_PREMIUM_YELLOW_MIN,
    TREASURY_CURVE_YF_TICKERS,
    TTL_DAILY_DATA,
    get_fred_api_key,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

MACRO_CACHE_KEY = "macro:official_3tier_v8"

RISK_BADGE_MAP: dict[str, str] = {
    "GREEN": "🟢 안정",
    "YELLOW": "🟡 주의",
    "RED": "🔴 위험",
    "ORANGE": "🟠 과열주의",
}


# ---------------------------------------------------------------------------
# Helpers: Wilder's RSI(14), Delta Formatting & Fault-Tolerant Delayed Card
# ---------------------------------------------------------------------------
def compute_wilder_rsi(closes: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Compute Wilder's smoothed Relative Strength Index (RSI) from daily close prices."""
    s = pd.to_numeric(closes, errors="coerce").ffill().dropna()
    if len(s) < period + 1:
        return pd.Series(dtype="float64")

    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / float(period), min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / float(period), min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    return pd.Series(rsi, index=s.index, dtype="float64").dropna()


def _fmt_delta(delta: float | None, decimals: int = 2, unit: str = "") -> str:
    if delta is None or pd.isna(delta):
        return "→ 변동없음"
    eps = 0.5 * (10 ** (-decimals))
    if delta > eps:
        return f"▲ {delta:+.{decimals}f}{unit}"
    if delta < -eps:
        return f"▼ {delta:+.{decimals}f}{unit}"
    return f"→ {0.0:.{decimals}f}{unit}"


def _delayed_card(
    ind_id: str,
    name: str,
    frequency: str,
    source: str,
    group: str = "",
    reason: str = "데이터 수신이 일시 지연되고 있습니다",
) -> dict[str, Any]:
    """Fault-tolerant fallback card when a single external API series fails temporarily."""
    return {
        "id": ind_id,
        "group": group,
        "frequency": frequency,
        "name": name,
        "source": source,
        "as_of": "-",
        "value": None,
        "display_value": "데이터 일시 지연",
        "delta": None,
        "delta_text": "→ 일시 지연",
        "risk_level": "GREEN",
        "display_tone": "GREEN",
        "is_bottom_signal": False,
        "bottom_note": "",
        "status_label": "🟢 데이터 일시 지연",
        "interpretation": reason,
        "is_delayed": True,
    }


def _vix_to_stage(vix_val: float | None) -> int:
    if vix_val is None or pd.isna(vix_val):
        return 0
    if vix_val >= 40.0:
        return 4
    if vix_val >= 30.0:
        return 3
    if vix_val >= 25.0:
        return 2
    if vix_val >= 20.0:
        return 1
    return 0


def _drawdown_to_stage(dd_pct: float | None) -> int:
    if dd_pct is None or pd.isna(dd_pct):
        return 0
    if dd_pct <= -30.0:
        return 4
    if dd_pct <= -20.0:
        return 3
    if dd_pct <= -15.0:
        return 2
    if dd_pct <= -10.0:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Raw Series Fetchers (100% Official FRED + yfinance, Fault-Isolated)
# ---------------------------------------------------------------------------
def _normalize_daily_series(s: pd.Series | None) -> pd.Series:
    """Normalize a raw daily Close series to timezone-naive calendar dates, dropping genuine NaNs first."""
    if s is None or s.empty:
        return pd.Series(dtype="float64")
    clean = pd.to_numeric(s, errors="coerce").dropna()
    if clean.empty:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime(clean.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        try:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        except Exception:
            idx = idx.tz_localize(None)
    clean.index = pd.DatetimeIndex(idx.normalize()).astype("datetime64[ns]")
    clean = clean[~clean.index.isna()].sort_index()
    clean = clean[~clean.index.duplicated(keep="last")]
    return clean.astype("float64")


def _align_yf_series_map_to_gspc(raw_map: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Align `^MOVE`, `^VIX`, `^GSPC`, `^SKEW` to `^GSPC` trading dates (`<= last_gspc_date`).

    Prevents pre-market CBOE global session `^VIX` ticks (dated ahead of `^GSPC`'s last completed
    or active cash session) from shifting the previous close's macro/tactical verdict before US market open.
    Once US regular trading opens, `^GSPC` has today's date so live intraday values flow through normally.
    """
    cleaned_map: dict[str, pd.Series] = {
        sym: _normalize_daily_series(raw_map.get(sym)) for sym in MACRO_YF_TICKERS
    }
    for sym, s in raw_map.items():
        if sym not in cleaned_map:
            cleaned_map[sym] = _normalize_daily_series(s)

    gspc_s = cleaned_map.get("^GSPC", pd.Series(dtype="float64"))
    if gspc_s.empty:
        return cleaned_map

    last_gspc_date = gspc_s.index[-1]
    gspc_cal = gspc_s.index

    aligned_map: dict[str, pd.Series] = {}
    for sym, s in cleaned_map.items():
        if s.empty:
            aligned_map[sym] = s
            continue
        clipped = s.loc[s.index <= last_gspc_date]
        if clipped.empty:
            aligned_map[sym] = pd.Series(dtype="float64")
            continue
        if sym == "^GSPC":
            aligned_map[sym] = clipped
        else:
            union_idx = clipped.index.union(gspc_cal).sort_values()
            aligned_map[sym] = clipped.reindex(union_idx).ffill(limit=5).reindex(gspc_cal).dropna()
    return aligned_map


def _now_us_eastern() -> pd.Timestamp:
    """Return current timestamp in `America/New_York`."""
    try:
        return pd.Timestamp.now(tz="America/New_York")
    except Exception:
        return pd.Timestamp(datetime.now(timezone.utc)) - pd.Timedelta(hours=5)


def resolve_latest_completed_gspc_date(
    gspc_series: pd.Series | None,
    now_et: pd.Timestamp | None = None,
) -> pd.Timestamp | None:
    """Return the latest completed regular US trading date from `^GSPC` daily bars.

    Excludes pre-market ticks ahead of `^GSPC` and any unfinished intraday bar dated `now_et.date()`
    prior to `16:15 ET` so daily Treasury-curve Term Premium bridging uses only settled regular closes.
    """
    gspc_s = _normalize_daily_series(gspc_series)
    if gspc_s.empty:
        return None
    eff_now = now_et if now_et is not None else _now_us_eastern()
    if getattr(eff_now, "tzinfo", None) is not None:
        try:
            eff_now = eff_now.tz_convert("America/New_York")
        except Exception:
            pass
    last_ts = pd.Timestamp(gspc_s.index[-1])
    if last_ts.date() == eff_now.date() and (eff_now.hour, eff_now.minute) < (16, 15):
        if len(gspc_s) >= 2:
            return pd.Timestamp(gspc_s.index[-2])
        return None
    return last_ts


def _fetch_yfinance_series_map() -> dict[str, pd.Series]:
    """Batch-download 2Y daily Close series for core macro indices + US Treasury curve (`^IRX`, `^FVX`, `^TNX`)."""
    all_yf_tickers: list[str] = list(dict.fromkeys([*MACRO_YF_TICKERS, *TREASURY_CURVE_YF_TICKERS]))
    raw_series_map: dict[str, pd.Series] = {}
    try:
        raw = yf.download(
            all_yf_tickers,
            period="2y",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        logger.warning("Batch yfinance macro download failed (%s); trying per-ticker fallback.", exc)
        raw = pd.DataFrame()

    has_multi = isinstance(raw.columns, pd.MultiIndex) if raw is not None and not raw.empty else False

    for sym in all_yf_tickers:
        s = pd.Series(dtype="float64")
        try:
            if raw is not None and not raw.empty:
                if has_multi:
                    if sym in raw.columns.get_level_values(0):
                        sub = raw[sym]
                    elif sym in raw.columns.get_level_values(-1):
                        sub = raw.xs(sym, axis=1, level=-1)
                    else:
                        sub = pd.DataFrame()
                else:
                    sub = raw
                if not sub.empty and "Close" in sub.columns:
                    # Drop genuine NaNs BEFORE any ffill so pre-market rows on sibling tickers don't leak fake dates
                    s = pd.to_numeric(sub["Close"], errors="coerce").dropna()

            if s.empty:
                hist = yf.Ticker(sym).history(period="2y", auto_adjust=False)
                if hist is not None and not hist.empty and "Close" in hist.columns:
                    s = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        except Exception as exc:
            logger.warning("yfinance series extraction failed for %s: %s", sym, exc)
            s = pd.Series(dtype="float64")
        raw_series_map[sym] = s

    aligned_core = _align_yf_series_map_to_gspc({sym: raw_series_map.get(sym, pd.Series(dtype="float64")) for sym in MACRO_YF_TICKERS})
    latest_completed_dt = resolve_latest_completed_gspc_date(raw_series_map.get("^GSPC"))
    for y_sym in TREASURY_CURVE_YF_TICKERS:
        y_clean = _normalize_daily_series(raw_series_map.get(y_sym))
        if latest_completed_dt is not None and not y_clean.empty:
            y_clean = y_clean.loc[y_clean.index <= latest_completed_dt]
        aligned_core[y_sym] = y_clean
    return aligned_core


def _fetch_fred_series_map() -> dict[str, pd.Series]:
    """Fetch 4 years of the 6 official FRED series, each isolated by try-except."""
    api_key = get_fred_api_key()
    series_map: dict[str, pd.Series] = {}
    if not api_key:
        logger.warning("FRED_API_KEY is not configured; FRED indicators will show delayed fallback.")
        return series_map

    try:
        fred = Fred(api_key=api_key)
    except Exception as exc:
        logger.warning("Fred client init failed: %s", exc)
        return series_map

    obs_start = (pd.Timestamp.now() - pd.DateOffset(years=4)).strftime("%Y-%m-%d")
    for alias, sid in FRED_SERIES_IDS.items():
        try:
            raw_s = fred.get_series(sid, observation_start=obs_start)
            if raw_s is not None and not raw_s.empty:
                s = pd.to_numeric(raw_s, errors="coerce")
                s.index = pd.to_datetime(s.index)
                if alias == "term_premium_10y":
                    # Preserve exact official observation dates without ffilling across trailing/holiday NaNs
                    series_map[alias] = s.sort_index().dropna()
                else:
                    series_map[alias] = s.sort_index().ffill().dropna()
            else:
                series_map[alias] = pd.Series(dtype="float64")
        except Exception as exc:
            logger.warning("FRED series %s (%s) fetch failed: %s", alias, sid, exc)
            series_map[alias] = pd.Series(dtype="float64")

    return series_map


# ---------------------------------------------------------------------------
# Stage 1: Macro Check Evaluators (6 Official Indicators: Group A + Group B)
# ---------------------------------------------------------------------------
def _eval_hy_spread(s: pd.Series | None) -> dict[str, Any]:
    """1. High Yield Spread (FRED: BAMLH0A0HYM2, Daily, %) — Asymmetric widening vs healing phase."""
    if s is None or len(s) < 2:
        return _delayed_card("hy_spread", "High Yield Spread", "[일간]", "FRED: BAMLH0A0HYM2", group="A")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_60d = float(s.tail(60).max())
    ma_20d = float(s.tail(20).mean())
    is_healing = False

    if curr >= HY_SPREAD_EXTREME_RED:
        risk = "RED"
        badge = RISK_BADGE_MAP["RED"]
        note = f"High Yield Spread 극단적 신용 위기 경보 ({HY_SPREAD_EXTREME_RED:.2f}% 이상)"
    elif curr >= HY_SPREAD_HEALING_MIN and curr >= ma_20d:
        risk = "RED"
        badge = RISK_BADGE_MAP["RED"]
        note = f"High Yield Spread 위험선 상회 및 확장 중 — 신용 경색 경보 ({HY_SPREAD_HEALING_MIN:.2f}% 이상 & 20일선 상회)"
    elif curr >= HY_SPREAD_HEALING_MIN and curr < ma_20d:
        risk = "YELLOW"
        is_healing = True
        badge = "🟡 주의 (고점 통과 진정 국면)"
        note = f"고점 통과 진정 국면 — {HY_SPREAD_HEALING_MIN:.2f}~{HY_SPREAD_EXTREME_RED:.2f}% 구간이나 20일선 하회 치유 중"
    elif curr >= HY_SPREAD_GREEN_MAX:
        risk = "YELLOW"
        badge = RISK_BADGE_MAP["YELLOW"]
        note = f"High Yield Spread 확대 주의 ({HY_SPREAD_GREEN_MAX:.2f}% ~ {HY_SPREAD_HEALING_MIN:.2f}%)"
    else:
        risk = "GREEN"
        badge = RISK_BADGE_MAP["GREEN"]
        note = f"High Yield Spread 안정 — 기업 신용 위험 낮음 ({HY_SPREAD_GREEN_MAX:.2f}% 미만)"

    is_bottom = bool(
        max_60d >= HY_SPREAD_BOTTOM_PEAK_MIN
        and curr <= (max_60d - HY_SPREAD_BOTTOM_DROP_MIN)
        and curr < ma_20d
    )
    bottom_note = (
        f"60일 최고치({max_60d:.2f}%) 통과 후 {HY_SPREAD_BOTTOM_DROP_MIN:.2f}%p 이상 축소 및 20일 평균({ma_20d:.2f}%) 하회"
        if is_bottom
        else ""
    )

    return {
        "id": "hy_spread",
        "group": "A",
        "frequency": "[일간]",
        "name": "High Yield Spread",
        "source": "FRED: BAMLH0A0HYM2",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "ma_20d": round(ma_20d, 3),
        "max_60d": round(max_60d, 2),
        "is_healing": is_healing,
        "display_value": f"{curr:.2f}%",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2, "%p"),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": badge,
        "interpretation": f"{note} · 20일 평균 {ma_20d:.2f}%",
        "is_delayed": False,
    }


def _eval_move(s: pd.Series | None) -> dict[str, Any]:
    """2. MOVE Index (yfinance: ^MOVE, Daily)."""
    if s is None or len(s) < 2:
        return _delayed_card("move", "MOVE", "[일간]", "yfinance: ^MOVE", group="A")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_60d = float(s.tail(60).max())
    ma_20d = float(s.tail(20).mean())

    if curr >= 130.0:
        risk = "RED"
        note = "국채 금리 변동성 급등 및 채권 유동성 불안 (130 이상)"
    elif curr >= 100.0:
        risk = "YELLOW"
        extra = " · 경계 강화" if curr >= 120.0 else ""
        note = f"국채 금리 변동성 확대 주의 (100~130{extra})"
    else:
        risk = "GREEN"
        note = "국채 금리 변동성 안정 (100 미만)"

    is_bottom = bool(max_60d >= 130.0 and curr < ma_20d)
    bottom_note = f"60일 최고치({max_60d:.1f}) 통과 후 20일 평균({ma_20d:.1f}) 하회" if is_bottom else ""
    badge = "🟡 주의 (경계 강화)" if (risk == "YELLOW" and curr >= 120.0) else RISK_BADGE_MAP[risk]

    return {
        "id": "move",
        "group": "A",
        "frequency": "[일간]",
        "name": "MOVE",
        "source": "yfinance: ^MOVE",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.2f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": badge,
        "interpretation": f"{note} · 20일 평균 {ma_20d:.1f}",
        "is_delayed": False,
    }


def format_term_premium_bridge_note(
    official_as_of: str,
    official_val: float,
    bridged_days: int,
) -> str:
    """Format transparent `.uv-tooltip` explanation when daily Term Premium is bridged via US Treasury yields."""
    return (
        f"공식 FRED 확정치({official_as_of}: {official_val:+.2f}%) 이후 최근 {int(bridged_days)}거래일은 "
        "미국 국채 수익률 곡선(^IRX·^FVX·^TNX) 변동분으로 일별 산출된 추정치이며, "
        "연준 주간 발표 시 확정치로 자동 교체됩니다."
    )


def bridge_term_premium_series(
    tp_official: pd.Series | None,
    irx_series: pd.Series | None,
    fvx_series: pd.Series | None,
    tnx_series: pd.Series | None,
    gspc_series: pd.Series | None = None,
    now_et: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Bridge FRED `THREEFYTP10` weekly publication gap (1~15 trading days) via 3-factor Treasury yield curve OLS.

    - Aligns yield series strictly up to `^GSPC`'s latest completed regular trading day (`resolve_latest_completed_gspc_date`).
    - When `1 <= missing_trading_days <= 15` after `t_official`, fits no-intercept least squares (`np.linalg.lstsq`)
      on `(ΔTP_t, Δy_10,t, Δy_5,t, Δy_3m,t)` over the trailing 252 common observations (`>= 60` required).
    - Clamps predicted daily changes to `[-0.25, +0.25]` %p and cumulatively extends from `THREEFYTP10[t_official]`.
    - Automatically reverts to exact official FRED values once weekly FRED data arrives, and falls back without error
      to `tp_official` whenever Treasury yields are unavailable or insufficient.
    """
    tp_clean = _normalize_daily_series(tp_official)
    if tp_clean.empty:
        return {
            "series": tp_clean,
            "is_bridged": False,
            "bridged_days": 0,
            "official_as_of": None,
            "official_value": None,
            "betas": None,
            "bridge_tooltip_note": "",
        }

    t_official = pd.Timestamp(tp_clean.index[-1])
    official_val = float(tp_clean.iloc[-1])
    official_as_of = str(t_official.date())

    def _fallback() -> dict[str, Any]:
        return {
            "series": tp_clean,
            "is_bridged": False,
            "bridged_days": 0,
            "official_as_of": official_as_of,
            "official_value": official_val,
            "betas": None,
            "bridge_tooltip_note": "",
        }

    try:
        latest_completed_dt = resolve_latest_completed_gspc_date(gspc_series, now_et=now_et)
        if latest_completed_dt is None:
            return _fallback()

        gspc_s = _normalize_daily_series(gspc_series)
        completed_cal = gspc_s.loc[gspc_s.index <= latest_completed_dt].index
        if completed_cal.empty:
            return _fallback()

        missing_dates = completed_cal[completed_cal > t_official]
        n_gap = int(len(missing_dates))
        if n_gap < 1 or n_gap > TERM_PREMIUM_BRIDGE_MAX_GAP_DAYS:
            return _fallback()

        irx_s = _normalize_daily_series(irx_series)
        fvx_s = _normalize_daily_series(fvx_series)
        tnx_s = _normalize_daily_series(tnx_series)
        if irx_s.empty or fvx_s.empty or tnx_s.empty:
            return _fallback()

        irx_clip = irx_s.loc[irx_s.index <= latest_completed_dt]
        fvx_clip = fvx_s.loc[fvx_s.index <= latest_completed_dt]
        tnx_clip = tnx_s.loc[tnx_s.index <= latest_completed_dt]
        if irx_clip.empty or fvx_clip.empty or tnx_clip.empty:
            return _fallback()

        # Ensure all 3 Treasury yield series have real observations past `t_official`
        if (
            tnx_clip.index[-1] <= t_official
            or fvx_clip.index[-1] <= t_official
            or irx_clip.index[-1] <= t_official
        ):
            return _fallback()

        common_hist = (
            pd.concat(
                {"tp": tp_clean, "y10": tnx_clip, "y5": fvx_clip, "y3m": irx_clip},
                axis=1,
                join="inner",
            )
            .loc[:t_official]
            .dropna()
        )
        hist_window = common_hist.tail(int(TERM_PREMIUM_BRIDGE_LOOKBACK_DAYS) + 1)
        train_diffs = hist_window.diff().dropna()
        if len(train_diffs) < int(TERM_PREMIUM_BRIDGE_MIN_OBS):
            return _fallback()

        x_mat = train_diffs[["y10", "y5", "y3m"]].to_numpy(dtype="float64")
        y_vec = train_diffs["tp"].to_numpy(dtype="float64")
        if not (np.all(np.isfinite(x_mat)) and np.all(np.isfinite(y_vec))):
            return _fallback()

        betas, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        if betas.shape != (3,) or not np.all(np.isfinite(betas)):
            return _fallback()

        yield_df = pd.concat({"y10": tnx_clip, "y5": fvx_clip, "y3m": irx_clip}, axis=1).sort_index()
        bridge_idx = pd.DatetimeIndex([t_official, *missing_dates]).unique().sort_values()
        union_idx = yield_df.index.union(bridge_idx).sort_values()
        aligned_yields = yield_df.reindex(union_idx).ffill(limit=2).reindex(bridge_idx)
        if aligned_yields.isna().any().any():
            return _fallback()

        delta_yields = aligned_yields.diff().loc[missing_dates, ["y10", "y5", "y3m"]].to_numpy(dtype="float64")
        if not np.all(np.isfinite(delta_yields)):
            return _fallback()

        raw_dtp = delta_yields @ betas
        clamp_lim = float(TERM_PREMIUM_BRIDGE_DAILY_CLAMP)
        clamped_dtp = np.clip(raw_dtp, -clamp_lim, clamp_lim)
        projected_vals = official_val + np.cumsum(clamped_dtp)
        projected_tail = pd.Series(projected_vals, index=missing_dates, dtype="float64")

        extended = pd.concat([tp_clean.loc[:t_official], projected_tail]).sort_index()
        extended = extended[~extended.index.duplicated(keep="last")].astype("float64")
        note = format_term_premium_bridge_note(
            official_as_of=official_as_of,
            official_val=official_val,
            bridged_days=n_gap,
        )
        return {
            "series": extended,
            "is_bridged": True,
            "bridged_days": n_gap,
            "official_as_of": official_as_of,
            "official_value": official_val,
            "betas": (float(betas[0]), float(betas[1]), float(betas[2])),
            "bridge_tooltip_note": note,
        }
    except Exception as exc:
        logger.warning("Term premium daily Treasury-curve bridge failed, falling back to official FRED: %s", exc)
        return _fallback()


def _eval_term_premium_10y(
    s: pd.Series | None,
    yf_map: dict[str, pd.Series] | None = None,
    now_et: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """3. 10-Year Term Premium (FRED: THREEFYTP10 + daily US Treasury yield curve bridge, %)."""
    if s is None or len(s) < 2:
        return _delayed_card("term_premium_10y", "10년물 Term Premium", "[일간]", "FRED: THREEFYTP10", group="A")

    if isinstance(yf_map, dict):
        bridge_res = bridge_term_premium_series(
            tp_official=s,
            irx_series=yf_map.get("^IRX"),
            fvx_series=yf_map.get("^FVX"),
            tnx_series=yf_map.get("^TNX"),
            gspc_series=yf_map.get("^GSPC"),
            now_et=now_et,
        )
        eff_s = bridge_res["series"]
        is_bridged = bool(bridge_res.get("is_bridged", False))
        bridged_days = int(bridge_res.get("bridged_days", 0) or 0)
        official_as_of = bridge_res.get("official_as_of")
        official_val = bridge_res.get("official_value")
        bridge_note = str(bridge_res.get("bridge_tooltip_note") or "")
    else:
        eff_s = _normalize_daily_series(s)
        if len(eff_s) < 2:
            eff_s = s
        is_bridged = False
        bridged_days = 0
        official_as_of = str(pd.Timestamp(eff_s.index[-1]).date())
        official_val = float(eff_s.iloc[-1])
        bridge_note = ""

    if eff_s is None or len(eff_s) < 2:
        return _delayed_card("term_premium_10y", "10년물 Term Premium", "[일간]", "FRED: THREEFYTP10", group="A")

    curr = float(eff_s.iloc[-1])
    prev = float(eff_s.iloc[-2])
    delta = curr - prev
    ref_21d = float(eff_s.iloc[-22]) if len(eff_s) >= 22 else float(eff_s.iloc[0])
    chg_21d = curr - ref_21d
    max_60d = float(eff_s.tail(60).max())
    ma_20d = float(eff_s.tail(20).mean())
    is_rate_surge = bool(chg_21d >= TERM_PREMIUM_21D_SURGE_WARN)
    surge_suffix = " · 단기 금리 급등 주의" if is_rate_surge else ""

    if curr >= TERM_PREMIUM_RED_MIN:
        risk = "RED"
        note = f"10년물 Term Premium 급등 — 주식 밸류에이션 부담 경보 (1.0% 이상, 최근 1개월 {chg_21d:+.2f}%p){surge_suffix}"
    elif curr >= TERM_PREMIUM_YELLOW_MIN or chg_21d >= TERM_PREMIUM_21D_YELLOW_JUMP:
        risk = "YELLOW"
        if curr < TERM_PREMIUM_YELLOW_MIN and chg_21d >= TERM_PREMIUM_21D_YELLOW_JUMP:
            note = f"최근 1개월 10년물 Term Premium 급등 주의 (21거래일 {chg_21d:+.2f}%p){surge_suffix}"
        else:
            note = f"10년물 Term Premium 상승 주의 (0.5~1.0%, 최근 1개월 {chg_21d:+.2f}%p){surge_suffix}"
    else:
        risk = "GREEN"
        note = f"10년물 Term Premium 안정 (0.5% 미만, 최근 1개월 {chg_21d:+.2f}%p)"

    is_bottom = bool(max_60d >= 1.0 and curr <= (max_60d - 0.15) and curr < ma_20d)
    bottom_note = f"60일 최고치({max_60d:.2f}%) 통과 후 0.15%p 이상 하락 및 20일 평균({ma_20d:.2f}%) 하회" if is_bottom else ""
    freq_tag = "[일간·실시간 보정]" if is_bridged else "[일간]"

    return {
        "id": "term_premium_10y",
        "group": "A",
        "frequency": freq_tag,
        "name": "10년물 Term Premium",
        "source": "FRED: THREEFYTP10",
        "as_of": str(pd.Timestamp(eff_s.index[-1]).date()),
        "value": round(curr, 3),
        "ma_20d": round(ma_20d, 3),
        "max_60d": round(max_60d, 3),
        "display_value": f"{curr:+.2f}%",
        "delta": round(delta, 3),
        "delta_text": _fmt_delta(delta, 2, "%p"),
        "change_21d": round(chg_21d, 3),
        "is_rate_surge_21d": is_rate_surge,
        "is_bridged": is_bridged,
        "bridged_days": bridged_days,
        "official_as_of": official_as_of,
        "official_value": round(float(official_val), 3) if official_val is not None else None,
        "bridge_tooltip_note": bridge_note,
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": RISK_BADGE_MAP[risk],
        "interpretation": note,
        "is_delayed": False,
    }


def _eval_nfci(s: pd.Series | None) -> dict[str, Any]:
    """4. Chicago Fed National Financial Conditions Index (FRED: NFCI, Weekly) — Post-2010 calibrated."""
    if s is None or len(s) < 2:
        return _delayed_card("nfci", "NFCI", "[주간]", "FRED: NFCI", group="B")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_26w = float(s.tail(26).max())
    ma_4w = float(s.tail(4).mean())

    if curr >= NFCI_RED_MIN:
        risk = "RED"
        badge = "🔴 위험 (금융 경색)"
        note = f"시중 유동성 및 신용 여건 경색 ({NFCI_RED_MIN:+.2f} 이상)"
    elif curr >= NFCI_GREEN_MAX:
        risk = "YELLOW"
        badge = "🟡 주의 (긴축 주의)"
        note = f"시중 금융 여건 긴축 전환 주의 ({NFCI_GREEN_MAX:+.2f} ~ {NFCI_RED_MIN:+.2f})"
    else:
        risk = "GREEN"
        badge = "🟢 안정 (완화·양호)"
        note = f"시중 금융 여건 완화 및 유동성 양호 ({NFCI_GREEN_MAX:+.2f} 미만)"

    is_bottom = bool(
        max_26w >= NFCI_BOTTOM_PEAK_MIN
        and curr <= (max_26w - NFCI_BOTTOM_DROP_MIN)
        and curr < ma_4w
    )
    bottom_note = (
        f"26주 고점({max_26w:+.2f}) 통과 후 {NFCI_BOTTOM_DROP_MIN:.2f}p 이상 완화 및 최근 4주 평균({ma_4w:+.2f}) 하회"
        if is_bottom
        else ""
    )

    return {
        "id": "nfci",
        "group": "B",
        "frequency": "[주간]",
        "name": "NFCI",
        "source": "FRED: NFCI",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 3),
        "display_value": f"{curr:+.2f}",
        "delta": round(delta, 3),
        "delta_text": _fmt_delta(delta, 3),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": badge,
        "interpretation": f"{note} · 4주 평균 {ma_4w:+.2f}",
        "is_delayed": False,
    }


def _eval_sahm_rule(s: pd.Series | None) -> dict[str, Any]:
    """5. Real-time Sahm Rule Recession Indicator (FRED: SAHMREALTIME, Monthly, %p)."""
    if s is None or len(s) < 2:
        return _delayed_card("sahm", "Sahm Rule", "[월간]", "FRED: SAHMREALTIME", group="B")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_12m = float(s.tail(12).max())

    if curr >= 0.50:
        risk = "RED"
        badge = "🔴 위험 (침체 경보)"
        note = "Sahm Rule 기준선 돌파 — 고용 둔화·경기침체 경보 (0.50%p 이상)"
    elif curr >= 0.30:
        risk = "YELLOW"
        badge = "🟡 주의 (고용 둔화)"
        note = "실업률 완만한 상승 — 고용 둔화 주의 구간 (0.30~0.50%p)"
    else:
        risk = "GREEN"
        badge = "🟢 안정 (고용 정상)"
        note = "고용 지표 안정 및 정상 범위 유지 (0.30%p 미만)"

    is_bottom = bool(max_12m >= 0.50 and curr < prev)
    bottom_note = f"최근 1년 최고치({max_12m:.2f}%p) 통과 후 전월({prev:.2f}%p) 대비 하락 전환" if is_bottom else ""

    return {
        "id": "sahm",
        "group": "B",
        "frequency": "[월간]",
        "name": "Sahm Rule",
        "source": "FRED: SAHMREALTIME",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:+.2f}%p",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2, "%p"),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": badge,
        "interpretation": f"{note} · 최근 1년 최고 {max_12m:.2f}%p",
        "is_delayed": False,
    }


def _eval_inflation_cross(ppi_raw: pd.Series | None, cpi_raw: pd.Series | None) -> dict[str, Any]:
    """6. Inflation Trend (FRED: PPIFIS YoY % vs CPIAUCSL YoY %, Monthly)."""
    if ppi_raw is None or cpi_raw is None or len(ppi_raw) < 14 or len(cpi_raw) < 14:
        return _delayed_card(
            "inflation_cross",
            "PPI vs CPI 추세",
            "[월간]",
            "FRED: PPIFIS / CPIAUCSL",
            group="B",
        )

    cpi_ms = cpi_raw.resample("MS").last().ffill().dropna()
    ppi_ms = ppi_raw.resample("MS").last().ffill().dropna()

    cpi_yoy = (cpi_ms.pct_change(12) * 100.0).dropna()
    ppi_yoy = (ppi_ms.pct_change(12) * 100.0).dropna()
    if len(cpi_yoy) < 4 or len(ppi_yoy) < 2:
        return _delayed_card(
            "inflation_cross",
            "PPI vs CPI 추세",
            "[월간]",
            "FRED: PPIFIS / CPIAUCSL",
            group="B",
        )

    curr_cpi = float(cpi_yoy.iloc[-1])
    prev_cpi = float(cpi_yoy.iloc[-2])
    cpi_3m_ago = float(cpi_yoy.iloc[-4])
    max_cpi_12m = float(cpi_yoy.tail(12).max())

    curr_ppi = float(ppi_yoy.iloc[-1])
    prev_ppi = float(ppi_yoy.iloc[-2])
    ppi_delta = curr_ppi - prev_ppi
    spread = curr_ppi - curr_cpi

    if curr_cpi < 3.0 and curr_ppi <= curr_cpi:
        risk = "GREEN"
        note = "CPI 3.0% 미만 안정 및 PPI 하회 — 기업 원가 부담 낮음"
    elif curr_cpi >= 3.5 and (curr_ppi > prev_ppi):
        risk = "RED"
        note = "CPI 3.5% 이상 고물가 속 PPI 재상승 — 기업 마진 압박 경보"
    else:
        risk = "YELLOW"
        if curr_ppi > curr_cpi:
            note = f"PPI가 CPI를 상회 ({spread:+.2f}%p) — 기업 원가 부담 주의"
        else:
            note = f"CPI {curr_cpi:.2f}% — 물가 둔화 추이 관찰 구간"

    is_bottom = bool(max_cpi_12m >= 3.0 and (curr_ppi < curr_cpi) and (curr_cpi < cpi_3m_ago))
    bottom_note = (
        f"CPI 고점({max_cpi_12m:.1f}%) 통과 후 PPI가 CPI 아래로 안정 및 3개월 전({cpi_3m_ago:.2f}%) 대비 둔화"
        if is_bottom
        else ""
    )

    return {
        "id": "inflation_cross",
        "group": "B",
        "frequency": "[월간]",
        "name": "PPI vs CPI 추세",
        "source": "FRED: PPIFIS / CPIAUCSL",
        "as_of": str(cpi_yoy.index[-1].date()),
        "value": round(spread, 2),
        "ppi_yoy": round(curr_ppi, 2),
        "prev_ppi_yoy": round(prev_ppi, 2),
        "cpi_yoy": round(curr_cpi, 2),
        "prev_cpi_yoy": round(prev_cpi, 2),
        "cpi_3m_ago": round(cpi_3m_ago, 2),
        "display_value": f"PPI {curr_ppi:+.2f}% / CPI {curr_cpi:+.2f}%",
        "delta": round(ppi_delta, 2),
        "delta_text": f"PPI {_fmt_delta(ppi_delta, 2, '%p')}",
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": RISK_BADGE_MAP[risk],
        "interpretation": note,
        "is_delayed": False,
    }


# ---------------------------------------------------------------------------
# Stage 2: Market Timing Evaluators (4 yfinance Standard Indices)
# ---------------------------------------------------------------------------
def _eval_vix(s: pd.Series | None) -> dict[str, Any]:
    """7. VIX Index (^VIX, Daily) + split-buy stage (1~4) + high-passed-turn-down detector."""
    if s is None or len(s) < 3:
        card = _delayed_card("vix", "VIX", "[일간]", "yfinance: ^VIX", group="T")
        card["vix_stage"] = 0
        card["vix_peaked_out"] = False
        card["cooldown_note"] = ""
        return card

    curr = float(s.iloc[-1])
    prev_1 = float(s.iloc[-2])
    prev_2 = float(s.iloc[-3])
    delta = curr - prev_1

    high_5d = float(s.tail(5).max())
    drop_5d_pct = ((curr / high_5d) - 1.0) * 100.0 if high_5d > 0 else 0.0
    two_day_fall = bool(curr < prev_1 < prev_2)
    peaked_out = bool((drop_5d_pct <= -8.0) or two_day_fall)
    stage = _vix_to_stage(curr)

    if curr < 15.0:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 낮은 변동성 (<15)"
        note = "시장 안도 구간 (SKEW 급등 여부와 함께 점검)"
    elif curr < 20.0:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 정상 (15~20)"
        note = "평소 수준의 시장 변동성 (분할매수 대기)"
    else:
        risk = "RED" if curr >= 30.0 else "YELLOW"
        tone = "BLUE"
        is_bottom = True
        badge = f"🔵 분할매수 {stage}단계 후보"
        note = f"시장 변동성 확대 — VIX 기준 {stage}단계(20/25/30/40) 분할매수 후보"

    cooldown_note = "직전 매수 후 매수 간격 1~2주 유지 권장" if peaked_out else ""
    if peaked_out:
        reason_detail = "2거래일 연속 하락" if two_day_fall and drop_5d_pct > -8.0 else f"5일 최고치 {high_5d:.1f} 대비 {drop_5d_pct:+.1f}%"
        peak_reason = f"고점 통과 후 하락 전환 ({reason_detail})"
    else:
        peak_reason = f"최근 5일 최고치 {high_5d:.1f} ({drop_5d_pct:+.1f}%)"

    return {
        "id": "vix",
        "group": "T",
        "frequency": "[일간]",
        "name": "VIX",
        "source": "yfinance: ^VIX",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.2f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"VIX {stage}단계 분할매수 구간" if is_bottom else "",
        "status_label": badge,
        "interpretation": f"{note} · {peak_reason}",
        "vix_stage": stage,
        "vix_peaked_out": peaked_out,
        "drop_from_5d_high_pct": round(drop_5d_pct, 2),
        "cooldown_note": cooldown_note,
        "is_delayed": False,
    }


def _eval_sp500_drawdown(s: pd.Series | None) -> dict[str, Any]:
    """8. S&P 500 Drawdown from 252-Trading-Day Highest Close (^GSPC, Daily, %) + 50D/200D SMA state."""
    if s is None or len(s) < 2:
        card = _delayed_card("sp500_drawdown", "S&P 500 고점 대비 하락률", "[일간]", "yfinance: ^GSPC", group="T")
        card["dd_stage"] = 0
        card["close"] = None
        card["high_252d"] = None
        card["sma_50d"] = None
        card["sma_200d"] = None
        card["sma_200d_diff_pct"] = 0.0
        card["below_sma50"] = False
        return card

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    chg_1d_pct = ((curr / prev) - 1.0) * 100.0 if prev > 0 else 0.0
    high_252 = float(s.tail(252).max())
    dd_pct = ((curr / high_252) - 1.0) * 100.0 if high_252 > 0 else 0.0
    dd_stage = _drawdown_to_stage(dd_pct)
    sma_50d = float(s.tail(50).mean())
    sma_200d = float(s.tail(200).mean())
    sma_200d_diff_pct = ((curr / sma_200d) - 1.0) * 100.0 if sma_200d > 0 else 0.0
    below_sma50 = bool(curr < sma_50d)

    if dd_pct <= -20.0:
        risk = "RED"
        tone = "RED_BLUE"
        is_bottom = True
        badge = f"🔴 약세장 진입 ({dd_stage}단계)"
        note = f"52주 최고가({high_252:,.1f}) 대비 20% 이상 하락 (분할매수 {dd_stage}단계 구간)"
    elif dd_pct <= -10.0:
        risk = "YELLOW"
        tone = "BLUE"
        is_bottom = True
        badge = f"🔵 공식 조정 ({dd_stage}단계)"
        note = f"52주 최고가({high_252:,.1f}) 대비 본격 가격 조정 (분할매수 {dd_stage}단계 구간)"
    elif dd_pct <= -5.0:
        risk = "YELLOW"
        tone = "YELLOW"
        is_bottom = False
        badge = "🟡 조정 초입 (-5~-10%)"
        note = f"52주 최고가({high_252:,.1f}) 대비 단기 가격 조정 초입"
    else:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 정상 (0~-5%)"
        note = f"52주 최고가({high_252:,.1f}) 부근의 완만한 흐름"

    return {
        "id": "sp500_drawdown",
        "group": "T",
        "frequency": "[일간]",
        "name": "S&P 500 고점 대비 하락률",
        "source": "yfinance: ^GSPC",
        "as_of": str(s.index[-1].date()),
        "value": round(dd_pct, 2),
        "close": round(curr, 2),
        "high_252d": round(high_252, 2),
        "sma_50d": round(sma_50d, 2),
        "sma_200d": round(sma_200d, 2),
        "sma_200d_diff_pct": round(sma_200d_diff_pct, 2),
        "below_sma50": below_sma50,
        "display_value": f"{dd_pct:+.2f}%",
        "delta": round(chg_1d_pct, 2),
        "delta_text": _fmt_delta(chg_1d_pct, 2, "%"),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"S&P 500 하락 {dd_stage}단계 ({dd_pct:+.1f}%)" if is_bottom else "",
        "status_label": badge,
        "interpretation": f"현재 {curr:,.1f}pt · {note}",
        "dd_stage": dd_stage,
        "is_delayed": False,
    }


def _eval_sp500_rsi14(s: pd.Series | None) -> dict[str, Any]:
    """9. S&P 500 Short-Term Sentiment Wilder's RSI(14) (^GSPC Daily Close)."""
    rsi_series = compute_wilder_rsi(s, period=RSI_PERIOD) if s is not None else pd.Series(dtype="float64")
    if rsi_series.empty or len(rsi_series) < 2:
        return _delayed_card("sp500_rsi14", "S&P 500 14일 RSI", "[일간]", "yfinance: ^GSPC (14D RSI)", group="T")

    curr = float(rsi_series.iloc[-1])
    prev = float(rsi_series.iloc[-2])
    delta = curr - prev

    if curr <= 30.0:
        risk = "GREEN"
        tone = "BLUE"
        is_bottom = True
        extreme_txt = " (투매 극점)" if curr <= 25.0 else ""
        badge = f"🔵 과매도 공포{extreme_txt}"
        note = f"단기 과매도 구간{extreme_txt} — 분할매수 유리"
    elif curr >= 75.0:
        risk = "ORANGE"
        tone = "ORANGE"
        is_bottom = False
        badge = "🟠 단기 과열 경보 (75+)"
        note = "RSI 75 이상 단기 과열 — 추격 매수를 자제하고 목표 매수가까지 대기"
    elif curr >= 70.0:
        risk = "YELLOW"
        tone = "YELLOW"
        is_bottom = False
        badge = "🟡 단기 과열 주의 (70~75)"
        note = "단기 상승폭 확대로 숨고르기 조정이 나올 수 있는 구간"
    else:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 중립 (30~70)"
        note = "단기 매수·매도 수급이 균형 잡힌 구간"

    return {
        "id": "sp500_rsi14",
        "group": "T",
        "frequency": "[일간]",
        "name": "S&P 500 14일 RSI",
        "source": "yfinance: ^GSPC (14D RSI)",
        "as_of": str(rsi_series.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.1f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 1, "pt"),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"S&P 500 RSI 과매도 ({curr:.1f})" if is_bottom else "",
        "status_label": badge,
        "interpretation": note,
        "is_delayed": False,
    }


def _eval_skew(s: pd.Series | None, vix_curr: float | None) -> dict[str, Any]:
    """10. SKEW Index (^SKEW, Daily) — Strictly evaluated ONLY in combination with VIX < 15."""
    if s is None or len(s) < 2:
        return _delayed_card("skew", "SKEW", "[일간]", "yfinance: ^SKEW", group="T")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    vix_low = vix_curr is not None and not pd.isna(vix_curr) and float(vix_curr) < 15.0

    if vix_low and curr >= 150.0:
        risk = "ORANGE"
        tone = "ORANGE"
        badge = "🟠 SKEW 경보 (고점 주의)"
        note = f"VIX {vix_curr:.1f} 저변동성 속 SKEW 경보 — 기관의 하방 헤지 수요 급증"
    elif vix_low and curr >= 140.0:
        risk = "YELLOW"
        tone = "YELLOW"
        badge = "🟡 옵션 헤지 주의"
        note = f"VIX {vix_curr:.1f} 저변동성 속 기관의 하방 헤지 수요 증가 (140~150)"
    else:
        risk = "GREEN"
        tone = "GREEN"
        badge = "🟢 정상"
        v_txt = f"현재 VIX {vix_curr:.1f}" if (vix_curr is not None and not vix_low) else "정상 범위"
        note = f"특이 경보 없음 ({v_txt} · VIX 15 미만 구간에서만 SKEW 경보 작동)"

    return {
        "id": "skew",
        "group": "T",
        "frequency": "[일간]",
        "name": "SKEW",
        "source": "yfinance: ^SKEW",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.2f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": False,
        "bottom_note": "",
        "status_label": badge,
        "interpretation": note,
        "is_delayed": False,
    }


# ---------------------------------------------------------------------------
# Pure Deterministic Market Sell Guidance & 5-Branch Priority Tree (Phase 4)
# ---------------------------------------------------------------------------
def evaluate_market_sell_guidance(
    macro_status: str,
    macro_caution_tier: str,
    tactical_action: str,
    overheated_submode: str,
    dd_card: dict[str, Any] | None,
    rsi_card: dict[str, Any] | None,
) -> dict[str, str]:
    """Compute selective market-level sell action code (`market_sell_mode`, `market_sell_pct_guide`).

    Prevents indiscriminate index-wide liquidation (cash drag & capital-gains tax leakage) while
    blocking late panic-selling once S&P 500 52W drawdown reaches `<= -12.0%`.
    """
    m_stat = str(macro_status or "GREEN").upper()
    c_tier = str(macro_caution_tier or "NONE").upper()
    t_act = str(tactical_action or "NORMAL_HOLD").upper()
    oh_sub = str(overheated_submode or "NONE").upper()

    dd_c = dd_card if isinstance(dd_card, dict) else {}
    rsi_c = rsi_card if isinstance(rsi_card, dict) else {}

    dd_val = dd_c.get("value")
    rsi_val = rsi_c.get("value")
    sma200_val = dd_c.get("sma_200d_diff_pct")

    dd_num = float(dd_val) if dd_val is not None and not pd.isna(dd_val) else 0.0
    rsi_num = float(rsi_val) if rsi_val is not None and not pd.isna(rsi_val) else 50.0
    sma200_diff = float(sma200_val) if sma200_val is not None and not pd.isna(sma200_val) else 0.0

    if "below_sma50" in dd_c and dd_c["below_sma50"] is not None:
        below_sma50 = bool(dd_c["below_sma50"])
    elif (
        dd_c.get("close") is not None
        and dd_c.get("sma_50d") is not None
        and not pd.isna(dd_c.get("close"))
        and not pd.isna(dd_c.get("sma_50d"))
    ):
        below_sma50 = float(dd_c["close"]) < float(dd_c["sma_50d"])
    else:
        below_sma50 = False

    if t_act == "BOTTOM_SCOUT":
        return {
            "market_sell_mode": "HOLD_0",
            "market_sell_pct_guide": "0% 매도 · 우량주 보유 유지",
        }

    if t_act == "LOCK_DEFENSE" or m_stat == "RED":
        if dd_num <= MARKET_PANIC_SELL_BLOCK_DD_MAX:
            return {
                "market_sell_mode": "PANIC_SELL_BLOCK_0",
                "market_sell_pct_guide": "0% 매도 · 깊은 하락 구간 뒷북 패닉 손절 금지",
            }
        if below_sma50:
            return {
                "market_sell_mode": "DEFENSE_EARLY_10_15",
                "market_sell_pct_guide": "추세 이탈·고밸류 종목 10~15% 선제 비중 축소",
            }
        return {
            "market_sell_mode": "HOLD_0",
            "market_sell_pct_guide": "0% 매도 · 우량주 보유 유지 (50일선 이탈 시 선별 축소)",
        }

    if t_act.startswith("BUY_STEP_"):
        return {
            "market_sell_mode": "HOLD_0",
            "market_sell_pct_guide": "0% 매도 · 우량주 보유 유지",
        }

    if t_act == "OVERHEATED_CAUTION":
        if oh_sub == "RSI_LOCK" or rsi_num >= 75.0:
            return {
                "market_sell_mode": "TRIM_OVERHEAT_10_15",
                "market_sell_pct_guide": "급등·고밸류 종목 10~15% 분할 익절",
            }
        return {
            "market_sell_mode": "TRIM_MINOR_5_10",
            "market_sell_pct_guide": "고밸류·단기 과열 종목만 5~10% 이내 소폭 익절",
        }

    # NORMAL_HOLD (`m_stat != "RED"`): check trend overheat (`SMA200 >= +12% & RSI >= 70`) or `YELLOW STRICT & RSI >= 68`
    is_trend_overheat = bool(
        sma200_diff >= MARKET_TREND_OVERHEAT_SMA200_MIN
        and rsi_num >= MARKET_TREND_OVERHEAT_RSI_MIN
    )
    is_strict_rsi_hot = bool(
        m_stat == "YELLOW"
        and c_tier == "STRICT"
        and rsi_num >= MARKET_STRICT_OVERHEAT_RSI_MIN
    )
    if is_trend_overheat or is_strict_rsi_hot:
        return {
            "market_sell_mode": "TRIM_MINOR_5_10",
            "market_sell_pct_guide": "고밸류·단기 과열 종목만 5~10% 이내 소폭 익절",
        }

    return {
        "market_sell_mode": "HOLD_0",
        "market_sell_pct_guide": "0% 매도 · 우량주 보유 유지",
    }


def evaluate_priority_tree(
    macro_details: dict[str, dict[str, Any]],
    tactical_cards: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Stage-1 `macro_status` (with 2-tier `YELLOW`: MILD 85% vs STRICT 60%),
    `macro_bottom_turn`, strict 5-branch `tactical_action` (with 100%~160% split-buy acceleration),
    and selective `market_sell_mode`."""
    hy_card = macro_details.get("hy_spread", {})
    move_card = macro_details.get("move", {})
    tp_card = macro_details.get("term_premium_10y", {})

    group_a = [macro_details[k] for k in ("hy_spread", "move", "term_premium_10y") if k in macro_details]
    group_b = [macro_details[k] for k in ("nfci", "sahm", "inflation_cross") if k in macro_details]

    hy_rl = str(hy_card.get("risk_level", "GREEN"))
    mv_rl = str(move_card.get("risk_level", "GREEN"))
    tp_rl = str(tp_card.get("risk_level", "GREEN"))

    a_yellow = sum(1 for c in group_a if c.get("risk_level") == "YELLOW")
    b_red = sum(1 for c in group_b if c.get("risk_level") == "RED")
    b_yellow = sum(1 for c in group_b if c.get("risk_level") == "YELLOW")
    all_green = all(c.get("risk_level", "GREEN") == "GREEN" for c in (group_a + group_b))

    # ① Stage-1 Composite Macro Verdict (`macro_status`, `macro_caution_tier`, `macro_base_scale`)
    # Note: Sole Term Premium RED (when HY != RED, MOVE != RED, Group B RED < 2) routes to YELLOW (STRICT, 60%).
    if (hy_rl == "RED") or (mv_rl == "RED") or (b_red >= 2):
        macro_status = "RED"
        macro_caution_tier = "NONE"
        macro_base_scale = MACRO_SCALE_RED
    elif all_green:
        macro_status = "GREEN"
        macro_caution_tier = "NONE"
        macro_base_scale = MACRO_SCALE_GREEN
    else:
        macro_status = "YELLOW"
        is_strict_caution = bool(
            (tp_rl == "RED")
            or (b_red >= 1)
            or (a_yellow >= 2)
            or (a_yellow >= 1 and b_yellow >= 1)
        )
        if is_strict_caution:
            macro_caution_tier = "STRICT"
            macro_base_scale = MACRO_SCALE_YELLOW_STRICT
        else:
            macro_caution_tier = "MILD"
            macro_base_scale = MACRO_SCALE_YELLOW_MILD

    # Stage-1 Bottom Turn Auxiliary Badge (`macro_bottom_turn`)
    a_bottoms = sum(1 for c in group_a if c.get("is_bottom_signal"))
    b_bottoms = sum(1 for c in group_b if c.get("is_bottom_signal"))
    macro_bottom_turn = bool((b_bottoms >= 2) or (b_bottoms >= 1 and a_bottoms >= 2))

    # Extract Stage-2 Timing values safely
    vix_card = tactical_cards.get("vix", {})
    dd_card = tactical_cards.get("sp500_drawdown", {})
    rsi_card = tactical_cards.get("sp500_rsi14", {})
    skew_card = tactical_cards.get("skew", {})

    vix_val = vix_card.get("value")
    sp500_dd = dd_card.get("value")
    sp500_rsi = rsi_card.get("value")
    skew_val = skew_card.get("value")

    vix_num = float(vix_val) if vix_val is not None and not pd.isna(vix_val) else 18.0
    dd_num = float(sp500_dd) if sp500_dd is not None and not pd.isna(sp500_dd) else 0.0
    rsi_num = float(sp500_rsi) if sp500_rsi is not None and not pd.isna(sp500_rsi) else 50.0
    skew_num = float(skew_val) if skew_val is not None and not pd.isna(skew_val) else 125.0

    vix_stage = int(vix_card.get("vix_stage", _vix_to_stage(vix_val)))
    dd_stage = int(dd_card.get("dd_stage", _drawdown_to_stage(sp500_dd)))
    vix_buy_stage = max(vix_stage, dd_stage)
    vix_peaked_out = bool(vix_card.get("vix_peaked_out", False))
    cooldown_notice = "직전 매수 후 매수 간격 1~2주 유지 권장" if vix_peaked_out else ""

    sub_tags: list[str] = []
    bottom_scout_mode = "NONE"
    overheated_submode = "NONE"

    # Helper checks for Branch 1 (BOTTOM_SCOUT) and Branch 3 (BUY_STEP)
    vix_35_peaked = bool(vix_num >= BOTTOM_SCOUT_VIX_MIN and vix_peaked_out)
    dd_deep_185 = bool(dd_num <= BOTTOM_SCOUT_DRAWDOWN_MAX)
    confirmed_bottom = bool(
        macro_status == "RED" and macro_bottom_turn and (dd_deep_185 or vix_35_peaked)
    )
    early_bottom = bool(
        macro_status == "RED"
        and (not macro_bottom_turn)
        and dd_deep_185
        and (vix_35_peaked or a_bottoms >= 1)
    )

    is_strict_yellow = macro_status == "YELLOW" and macro_caution_tier == "STRICT"
    mild_pct = int(round(MACRO_SCALE_YELLOW_MILD * 100))
    strict_pct = int(round(MACRO_SCALE_YELLOW_STRICT * 100))

    # ② Strict 5-Priority Action Tree (`if / elif` order strictly enforced)
    # 1순위: BOTTOM_SCOUT (🟣 대바닥 선행 정찰 60% / 매크로 바닥 전환 확인 100%)
    if confirmed_bottom or early_bottom:
        tactical_action = "BOTTOM_SCOUT"
        action_color = "PURPLE"
        tier2_badge_tone = "PURPLE"
        if confirmed_bottom:
            bottom_scout_mode = "CONFIRMED"
            position_scale = BOTTOM_SCOUT_CONFIRMED_SCALE
            pct_int = int(round(position_scale * 100))
            scale_label = f"매크로 바닥 전환 확인 · 평소 예산의 {pct_int}%"
            action_badge = f"🟣 대바닥 전환 확인 분할매수 — 평소 예산의 {pct_int}%"
            tier2_header_badge = f"🟣 대바닥 전환 확인 · 분할매수 ({pct_int}%)"
            one_line_guide = (
                "거시경제 위험 구간이지만 매크로 바닥 전환 확인과 극심한 과매도(S&P 500 -18.5% 이하 하락 또는 VIX 35 이상 피크아웃)가 "
                f"동시에 확인되었습니다. 매크로 바닥 전환 확인 기준으로 평소 예산의 {pct_int}% 분할매수를 검토하세요."
            )
            sub_tags.append(f"🌟 매크로 바닥 전환 확인 · 평소 예산의 {pct_int}% 분할매수")
        else:
            bottom_scout_mode = "EARLY"
            position_scale = BOTTOM_SCOUT_EARLY_SCALE
            pct_int = int(round(position_scale * 100))
            scale_label = f"선행 바닥 정찰 · 평소 예산의 {pct_int}%"
            action_badge = f"🟣 대바닥 선행 정찰 분할매수 — 평소 예산의 {pct_int}%"
            tier2_header_badge = f"🟣 대바닥 선행 정찰 · 분할매수 ({pct_int}%)"
            one_line_guide = (
                "거시경제 위험 구간에서 후행 월간 지표 전환 전이나, S&P 500 -18.5% 이하 하락과 일간 공포·채권 피크아웃이 선행 확인되었습니다. "
                f"평소 예산의 {pct_int}% 한도 선행 분할매수로 신중하게 접근하세요."
            )
            sub_tags.append(f"🟣 선행 바닥 정찰 · 평소 예산의 {pct_int}% 한도 선행 분할매수")

        if rsi_num <= 30.0:
            sub_tags.append("RSI 과매도 동반 (매수 신뢰도 상승)")
        if vix_peaked_out:
            sub_tags.append(cooldown_notice)

    # 2순위: LOCK_DEFENSE (🔴 신규 매수 중단 — 현금 비중 방어 우선)
    elif macro_status == "RED":
        tactical_action = "LOCK_DEFENSE"
        position_scale = 0.0
        scale_label = "신규 매수 보류 (0%)"
        action_badge = "🔴 신규 매수 중단 — 현금 비중 방어 우선"
        action_color = "RED"
        tier2_header_badge = "🔴 Macro 위험 구간 · 관망 (0%)"
        tier2_badge_tone = "RED"
        if macro_bottom_turn:
            one_line_guide = (
                "거시경제 위험 경보가 켜져 있어 신규 분할매수를 중단하고 현금 비중을 방어하는 구간입니다. "
                "(매크로 바닥 전환 신호가 감지되었으나, S&P 500 -18.5% 하락 또는 VIX 35 이상 피크아웃 전까지 매수 보류를 유지합니다.)"
            )
            sub_tags.append("매크로 바닥 전환 감지 — S&P 500 -18.5% 또는 VIX 35 피크아웃 대기")
        else:
            one_line_guide = (
                "채권·신용 시장 불안 또는 경기침체 위험 신호가 커진 상태입니다. "
                "단기 주가 하락과 관계없이 신규 매수를 멈추고 현금 비중을 방어하는 것이 우선입니다."
            )
            sub_tags.append("🔒 거시경제 위험 경보로 신규 매수 중단 중")

    # 3순위: BUY_STEP_1~4 (🔵 조정 분할매수 1~4단계 가속: GREEN/MILD 100~160%, STRICT 0.75배 -> 75~120%)
    elif macro_status != "RED" and (vix_num >= 20.0 or dd_num <= -10.0):
        eff_stage = max(1, min(4, vix_buy_stage))
        vix_buy_stage = eff_stage
        tactical_action = f"BUY_STEP_{eff_stage}"
        base_step_scale = float(BUY_STEP_BASE_SCALES.get(eff_stage, 1.0))
        if is_strict_yellow:
            position_scale = round(base_step_scale * BUY_STEP_STRICT_MULTIPLIER, 2)
        else:
            position_scale = round(base_step_scale, 2)
        pct_int = int(round(position_scale * 100))
        accel_note = " (100% 초과분은 대기 현금 여유분 내 가속)" if pct_int > 100 else ""
        scale_label = f"평소 예산의 {pct_int}%{accel_note}"
        tier2_header_badge = f"🔵 조정 진입 · 분할매수 {eff_stage}단계 ({pct_int}%)"
        tier2_badge_tone = "BLUE"
        action_color = "BLUE"

        if macro_status == "GREEN":
            action_badge = f"🔵 분할매수 {eff_stage}단계 구간 ({pct_int}%)"
            macro_ctx = "거시경제 여건이 안정적인 상태에서"
        elif macro_caution_tier == "MILD":
            action_badge = f"🔵 분할매수 {eff_stage}단계 구간 — 경미 주의 가속 {pct_int}%"
            macro_ctx = f"1단계 경미 주의 구간이나 조정 매집 기회를 살려 매수 배수를 {pct_int}%로 적용해"
            sub_tags.append(f"Macro 경미 주의 — 조정 매집 {pct_int}% 적용")
        else:
            action_badge = f"🔵 분할매수 {eff_stage}단계 구간 — 복합 주의 조절 {pct_int}%"
            macro_ctx = f"1단계 복합 주의 구간이므로 기본 가속 배수의 75%인 {pct_int}%로 조절하여"
            sub_tags.append(f"Macro 복합 주의 — 가속 배수×0.75 ({pct_int}%) 적용")

        if pct_int > 100:
            sub_tags.append("100% 초과분은 대기 현금 여유분 내 가속 투입")
        if tp_rl == "RED":
            sub_tags.append("10년물 Term Premium 1.0% 상회 — 복합 주의 반영")
        if rsi_num <= 30.0:
            sub_tags.append("RSI 과매도 동반 (매수 신뢰도 상승)")
        if vix_peaked_out:
            sub_tags.append(cooldown_notice)

        one_line_guide = (
            f"{macro_ctx} 분할매수 {eff_stage}단계 조건(VIX {vix_num:.1f} / S&P 500 {dd_num:+.1f}%)에 들어섰습니다. "
            f"아래 우량 저평가 종목 중 목표 매수가에 도달한 종목을 {scale_label}로 나누어 매수하세요."
        )

    # 4순위: OVERHEATED_CAUTION (🟠 단기 과열 이원화: RSI>=75 전면 보류 0% vs SKEW 단독 목표가 종목만 40%)
    elif macro_status != "RED" and (rsi_num >= 75.0 or (vix_num < 15.0 and skew_num >= 150.0)):
        tactical_action = "OVERHEATED_CAUTION"
        action_color = "ORANGE"
        tier2_badge_tone = "ORANGE"

        if rsi_num >= 75.0:
            overheated_submode = "RSI_LOCK"
            position_scale = 0.0
            scale_label = "신규 매수 보류 (0%)"
            action_badge = "🟠 단기 과열 주의(RSI 75+) — 추격 매수 보류 (0%)"
            tier2_header_badge = "🟠 단기 과열(RSI) · 매수 보류 (0%)"
            sub_tags.append(f"S&P 500 RSI 단기 과열 ({rsi_num:.1f})")
            if vix_num < 15.0 and skew_num >= 150.0:
                sub_tags.append(f"VIX {vix_num:.1f} 저변동성 · SKEW 경보 ({skew_num:.1f}) 동반")
            one_line_guide = (
                "S&P 500 RSI(14) 75 이상 단기 과열 구간입니다. "
                "성급한 추격 매수를 전면 보류하고 관심 종목이 목표 매수가(200일선 및 볼린저밴드 하단)로 내려올 때까지 기다리세요."
            )
        else:
            overheated_submode = "SKEW_PARTIAL"
            position_scale = round(min(macro_base_scale, SKEW_PARTIAL_CAP_SCALE), 2)
            pct_int = int(round(position_scale * 100))
            scale_label = f"목표 매수가 종목만 평소 예산의 {pct_int}%"
            action_badge = f"🟠 옵션 SKEW 경계 — 목표 매수가 종목만 {pct_int}% 선별 허용"
            tier2_header_badge = f"🟠 옵션 SKEW 경계 · 목표가 종목만 {pct_int}%"
            sub_tags.append(f"VIX {vix_num:.1f} 저변동성 · SKEW 경보 ({skew_num:.1f}) 단독")
            sub_tags.append(f"목표 매수가 도달 소외 우량주만 {pct_int}% 한도 허용")
            one_line_guide = (
                f"저변동성 속 옵션 SKEW 경보 구간입니다. 지수·과열주 추격 매수는 자제하되, "
                f"3단계 목표 매수가에 도달한 소외 우량주에 한해 평소 예산의 {pct_int}% 이내 선별 분할매수를 허용합니다."
            )

    # 5순위: NORMAL_HOLD (🟢 정상 구간 100% / 🟡 경미 주의 85% · 복합 주의 60%)
    else:
        tactical_action = "NORMAL_HOLD"
        position_scale = macro_base_scale
        pct_int = int(round(position_scale * 100))
        scale_label = f"평소 예산의 {pct_int}%"
        tier2_header_badge = f"🟢 타이밍 중립 · 목표 매수가 대기 ({pct_int}%)"
        tier2_badge_tone = "GREEN"

        if macro_status == "GREEN":
            action_badge = "🟢 정상 구간 — 기존 보유 및 적립 유지 (100%)"
            action_color = "GREEN"
        elif macro_caution_tier == "MILD":
            action_badge = f"🟡 경미 주의 모드 — 선별 접근 및 매수 금액 {mild_pct}% 조절"
            action_color = "YELLOW"
            sub_tags.append(f"Macro 경미 주의 — 비중 {mild_pct}% 적용")
        else:
            action_badge = f"🟡 복합 주의 모드 — 선별 접근 및 매수 금액 {strict_pct}% 조절"
            action_color = "YELLOW"
            sub_tags.append(f"Macro 복합 주의 — 비중 {strict_pct}% 조절")

        if tp_rl == "RED":
            sub_tags.append(f"10년물 Term Premium 1.0% 단독 위험 — 복합 주의({strict_pct}%) 완화 적용")
        if -10.0 < dd_num <= -5.0:
            sub_tags.append("S&P 500 단기 조정 초입 — 추가 하락 관망")
        if vix_peaked_out and vix_num >= 20.0:
            sub_tags.append(cooldown_notice)

        one_line_guide = (
            "시장 전체의 큰 폭 조정은 아직 없는 평시 흐름입니다. "
            f"기존 보유 비중을 유지하면서 개별 종목이 목표 매수가(200일선 및 볼린저밴드 하단)에 도달했을 때 평소 예산의 {pct_int}% 범위에서 선별적으로 검토하세요."
        )

    if macro_status == "GREEN":
        tier1_header_badge = "🟢 Macro 안정 · 비중 100%"
    elif macro_status == "YELLOW":
        if macro_caution_tier == "MILD":
            tier1_header_badge = f"🟡 Macro 경미 주의 · 비중 {mild_pct}%"
        else:
            tier1_header_badge = f"🟡 Macro 복합 주의 · 비중 {strict_pct}%"
    else:
        tier1_header_badge = "🔴 Macro 위험 · 신규 매수 중단"

    tier1_badge_tone = macro_status if macro_status in ("GREEN", "YELLOW", "RED") else "GREEN"
    if tactical_action == "BOTTOM_SCOUT" and bottom_scout_mode.startswith("EARLY"):
        tier1_turn_badge = "🟣 선행 바닥 정찰"
    elif macro_bottom_turn:
        tier1_turn_badge = "🌟 매크로 바닥 전환"
    else:
        tier1_turn_badge = ""

    sell_guide = evaluate_market_sell_guidance(
        macro_status=macro_status,
        macro_caution_tier=macro_caution_tier,
        tactical_action=tactical_action,
        overheated_submode=overheated_submode,
        dd_card=dd_card,
        rsi_card=rsi_card,
    )
    market_sell_mode = sell_guide["market_sell_mode"]
    market_sell_pct_guide = sell_guide["market_sell_pct_guide"]

    # Collect active warning chips & bottom-signal chips across all 10 indicators
    active_warnings: list[str] = []
    active_bottom_signals: list[str] = []

    for card in list(macro_details.values()) + list(tactical_cards.values()):
        rl = card.get("risk_level", "GREEN")
        tone = card.get("display_tone", rl)
        if card.get("group") in ("A", "B"):
            if rl == "RED":
                active_warnings.append(f"🔴 {card['name']} ({card['display_value']})")
            elif rl == "YELLOW":
                active_warnings.append(f"🟡 {card['name']} ({card['display_value']})")
        else:
            if rl == "ORANGE":
                active_warnings.append(f"🟠 {card['name']} ({card['display_value']})")
            elif rl == "YELLOW" and tone == "YELLOW":
                active_warnings.append(f"🟡 {card['name']} ({card['display_value']})")
            elif rl == "RED" and tone == "RED_BLUE":
                active_warnings.append(f"🔴 {card['name']} ({card['display_value']})")

        if card.get("is_bottom_signal"):
            active_bottom_signals.append(f"🔵 {card['name']} ({card['display_value']})")

    tactical_details: dict[str, Any] = {
        **tactical_cards,
        "cards": tactical_cards,
        "action_badge": action_badge,
        "action_color": action_color,
        "tier1_header_badge": tier1_header_badge,
        "tier1_badge_tone": tier1_badge_tone,
        "tier1_turn_badge": tier1_turn_badge,
        "tier2_header_badge": tier2_header_badge,
        "tier2_badge_tone": tier2_badge_tone,
        "one_line_guide": one_line_guide,
        "position_scale_label": scale_label,
        "sub_tags": sub_tags,
        "cooldown_notice": cooldown_notice,
        "is_buy_locked": tactical_action == "LOCK_DEFENSE",
        "macro_caution_tier": macro_caution_tier,
        "bottom_scout_mode": bottom_scout_mode,
        "overheated_submode": overheated_submode,
        "market_sell_mode": market_sell_mode,
        "market_sell_pct_guide": market_sell_pct_guide,
    }

    out_payload: dict[str, Any] = {
        "macro_status": macro_status,
        "macro_caution_tier": macro_caution_tier,
        "macro_base_scale": macro_base_scale,
        "macro_bottom_turn": macro_bottom_turn,
        "bottom_scout_mode": bottom_scout_mode,
        "overheated_submode": overheated_submode,
        "market_sell_mode": market_sell_mode,
        "market_sell_pct_guide": market_sell_pct_guide,
        "macro_details": macro_details,
        "tactical_action": tactical_action,
        "tactical_details": tactical_details,
        "tier1_header_badge": tier1_header_badge,
        "tier1_badge_tone": tier1_badge_tone,
        "tier1_turn_badge": tier1_turn_badge,
        "tier2_header_badge": tier2_header_badge,
        "tier2_badge_tone": tier2_badge_tone,
        "position_scale": position_scale,
        "vix_buy_stage": vix_buy_stage,
        "vix_peaked_out": vix_peaked_out,
        "active_warnings": active_warnings,
        "active_bottom_signals": active_bottom_signals,
    }
    briefing = build_strategy_briefing(out_payload)
    out_payload["strategy_briefing"] = briefing
    tactical_details["strategy_briefing"] = briefing
    return out_payload


_BRIEFING_PROPER_NAME_MAP: dict[str, str] = {
    "hy_spread": "High Yield Spread",
    "move": "MOVE",
    "term_premium_10y": "10년물 Term Premium",
    "nfci": "NFCI",
    "sahm": "Sahm Rule",
    "inflation_cross": "PPI·CPI",
    "vix": "VIX",
    "sp500_drawdown": "S&P 500 고점 대비 하락률",
    "sp500_rsi14": "S&P 500 RSI",
    "skew": "SKEW",
}


def _cite_macro_card(key: str, card: dict[str, Any] | None) -> str:
    """Format an indicator citation with English financial proper noun and live numerical value."""
    c = card if isinstance(card, dict) else {}
    label = _BRIEFING_PROPER_NAME_MAP.get(key, str(c.get("name") or key))
    disp = str(c.get("display_value") or "-").strip()
    if key == "inflation_cross" and ("PPI" in disp and "CPI" in disp):
        return f"물가 추세({disp})"
    if key == "hy_spread" and bool(c.get("is_healing")):
        return f"{label}({disp}, 20일선 하회 진정)"
    return f"{label}({disp})"


def build_strategy_briefing(macro_result: dict[str, Any]) -> dict[str, str]:
    """Build narrative market diagnosis plus two-way active buy & selective sell guidance with live indicator citations."""
    md = macro_result.get("macro_details") or {}
    td = macro_result.get("tactical_details") or {}
    t_cards = td.get("cards") if isinstance(td.get("cards"), dict) else td

    macro_status = str(macro_result.get("macro_status", "GREEN")).upper()
    caution_tier = str(macro_result.get("macro_caution_tier") or td.get("macro_caution_tier") or "NONE").upper()
    macro_bottom_turn = bool(macro_result.get("macro_bottom_turn", False))
    tactical_action = str(macro_result.get("tactical_action", "NORMAL_HOLD")).upper()
    scout_mode = str(macro_result.get("bottom_scout_mode") or td.get("bottom_scout_mode") or "NONE").upper()
    overheat_mode = str(macro_result.get("overheated_submode") or td.get("overheated_submode") or "NONE").upper()
    vix_peaked_out = bool(
        macro_result.get("vix_peaked_out")
        if macro_result.get("vix_peaked_out") is not None
        else (t_cards.get("vix") or {}).get("vix_peaked_out", False)
    )

    try:
        pos_scale = float(macro_result.get("position_scale", 1.0))
    except (TypeError, ValueError):
        pos_scale = 1.0
    pct_int = int(round(pos_scale * 100))

    ordered_macro_keys = ("hy_spread", "move", "term_premium_10y", "nfci", "sahm", "inflation_cross")
    macro_reds = [
        _cite_macro_card(k, md.get(k))
        for k in ordered_macro_keys
        if isinstance(md.get(k), dict) and str(md[k].get("risk_level", "GREEN")).upper() == "RED"
    ]
    macro_yellows = [
        _cite_macro_card(k, md.get(k))
        for k in ordered_macro_keys
        if isinstance(md.get(k), dict) and str(md[k].get("risk_level", "GREEN")).upper() == "YELLOW"
    ]
    macro_bottoms = [
        _cite_macro_card(k, md.get(k))
        for k in ordered_macro_keys
        if isinstance(md.get(k), dict) and bool(md[k].get("is_bottom_signal"))
    ]

    hy_disp = str((md.get("hy_spread") or {}).get("display_value") or "-")
    move_disp = str((md.get("move") or {}).get("display_value") or "-")
    nfci_disp = str((md.get("nfci") or {}).get("display_value") or "-")

    vix_card = t_cards.get("vix") if isinstance(t_cards.get("vix"), dict) else {}
    dd_card = t_cards.get("sp500_drawdown") if isinstance(t_cards.get("sp500_drawdown"), dict) else {}
    rsi_card = t_cards.get("sp500_rsi14") if isinstance(t_cards.get("sp500_rsi14"), dict) else {}
    skew_card = t_cards.get("skew") if isinstance(t_cards.get("skew"), dict) else {}

    vix_disp = str(vix_card.get("display_value") or "-")
    dd_disp = str(dd_card.get("display_value") or "-")
    rsi_disp = str(rsi_card.get("display_value") or "-")
    skew_disp = str(skew_card.get("display_value") or "-")

    rsi_val = rsi_card.get("value")
    rsi_num = float(rsi_val) if rsi_val is not None and not pd.isna(rsi_val) else 50.0

    sell_mode = str(macro_result.get("market_sell_mode") or td.get("market_sell_mode") or "").upper()
    if not sell_mode:
        computed_sell = evaluate_market_sell_guidance(
            macro_status=macro_status,
            macro_caution_tier=caution_tier,
            tactical_action=tactical_action,
            overheated_submode=overheat_mode,
            dd_card=dd_card,
            rsi_card=rsi_card,
        )
        sell_mode = computed_sell["market_sell_mode"]

    macro_warn_list = [*macro_reds, *macro_yellows]
    macro_warn_str = " · ".join(macro_warn_list) if macro_warn_list else f"High Yield Spread({hy_disp})"
    red_str = " · ".join(macro_reds) if macro_reds else macro_warn_str
    btm_str = " · ".join(macro_bottoms) if macro_bottoms else "주요 채권·거시 지표"

    # 1순위: BOTTOM_SCOUT (대바닥 전환 확인 100% / 선행 정찰 60%)
    if tactical_action == "BOTTOM_SCOUT":
        rsi_clause = f" 및 S&P 500 RSI({rsi_disp}) 과매도" if rsi_num <= 30.0 else ""
        if scout_mode.startswith("CONFIRMED") or pct_int >= 80:
            situation_summary = (
                f"1단계 거시 점검에서 {red_str} 위험 신호가 남아 있으나, {btm_str}에서 고점 통과·완화 전환이 확인되었습니다. "
                f"2단계 시장 타이밍 역시 S&P 500 고점 대비 하락률({dd_disp})과 VIX({vix_disp}){rsi_clause}로 극단적 투매 국면을 지나고 있습니다. "
                f"거시 지표 바닥 전환과 시장 과매도가 동시에 충족되어 대바닥 전환 확인 기준인 평소 예산의 {pct_int}% 분할매수 전략을 제안합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**이며, 실적 하향 경고가 없고 목표 매수가(200일선·볼린저 하단)에 도달한 우량 저평가 종목부터 적극 편입하세요. "
                "바닥권 변동성 재확대에 대비해 추격 매수는 자제하고 직전 매수 후 1~2주 간격으로 현금을 나누어 집행하는 것이 안전합니다."
            )
        else:
            early_turn_parts: list[str] = []
            if vix_peaked_out:
                early_turn_parts.append(f"VIX({vix_disp}) 피크아웃")
            if macro_bottoms:
                early_turn_parts.extend(macro_bottoms[:2])
            early_turn_str = " · ".join(early_turn_parts) if early_turn_parts else f"VIX({vix_disp})"
            situation_summary = (
                f"1단계 거시 지표 중 {red_str} 위험 경보가 유지되고 있어 후행 월간 지표의 본격 전환은 아직 확인 전입니다. "
                f"다만 S&P 500 고점 대비 하락률({dd_disp})의 깊은 가격 조정과 함께 {early_turn_str} 등 일간 공포·채권 지표의 피크아웃이 선행 포착되었습니다. "
                f"과매도 극점에서의 선행 기회를 포착하되 거시 불확실성을 방어하기 위해 평소 예산의 {pct_int}% 한도 선행 정찰 전략을 제안합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**로 적용하며, 목표 매수가(200일선·볼린저 하단) 아래로 충분히 할인된 최상위 우량주만 선별 분할 진입하세요. "
                "매수 간격을 1~2주 이상 유지하고 후행 거시 지표 전환이 확인될 때까지 추격 매수를 자제하세요."
            )

    # 2순위: LOCK_DEFENSE (신규 매수 중단 0%)
    elif tactical_action == "LOCK_DEFENSE":
        yellow_clause = f"와 {' · '.join(macro_yellows)} 주의 신호" if macro_yellows else ""
        if macro_bottom_turn:
            situation_summary = (
                f"1단계 거시경제 점검에서 {red_str} 위험 경보{yellow_clause}가 발동되어 신용·유동성 또는 경기 둔화 부담이 높은 구간입니다. "
                f"{btm_str}에서 완화 조짐이 감지되었으나, 현재 S&P 500 고점 대비 하락률({dd_disp}) 및 VIX({vix_disp})가 대바닥 진입 기준에 아직 도달하지 않았습니다. "
                f"충분한 가격 안전마진이 확보되기 전까지 계좌 방어를 최우선으로 신규 매수 예산 0% 보류 전략을 제안합니다."
            )
        else:
            situation_summary = (
                f"1단계 거시경제 점검에서 {red_str} 위험 경보{yellow_clause}가 발동되어 채권·신용 불안 또는 경기 둔화 압력이 확대된 상태입니다. "
                f"현재 2단계 VIX({vix_disp}) 및 S&P 500 고점 대비 하락률({dd_disp})의 단기 등락과 무관하게 거시 위험 국면에서는 성급한 저가 매수보다 현금 방어가 우선이므로 신규 매수 예산 0%를 제안합니다."
            )
        buy_guidance = (
            "권장 매수 예산은 **평소 예산의 0%(신규 매수 보류)**로, 개별 종목이 목표 매수가(200일선·볼린저 하단)에 근접하더라도 신규 현금 투입을 멈추고 관망하세요. "
            "신용·거시 위험 지표가 고점을 통과해 진정되거나 대바닥 분할매수 신호가 켜질 때까지 관심종목 가격 알림만 유지합니다."
        )

    # 3순위: BUY_STEP_1 ~ BUY_STEP_4 (조정 분할매수 1~4단계 가속: 100%~160% / 복합 주의 75%~120%)
    elif tactical_action.startswith("BUY_STEP_"):
        try:
            stage_num = int(tactical_action.split("_")[-1])
        except (TypeError, ValueError):
            stage_num = max(1, int(macro_result.get("vix_buy_stage") or 1))

        if macro_status == "GREEN":
            macro_sentence = (
                f"1단계 거시경제는 High Yield Spread({hy_disp})·MOVE({move_disp})·NFCI({nfci_disp}) 등 6개 지표가 모두 안정권에 머물러 시스템 위기 가능성이 낮습니다. "
                f"건전한 거시 여건 속 가격 조정이므로 권장 매수 예산을 평소 예산의 {pct_int}%로 가속 적용해 적극적인 분할 매집을 제안합니다."
            )
        elif caution_tier == "MILD":
            macro_sentence = (
                f"1단계 거시 지표 중 {macro_warn_str}에서 완만한 주의 신호가 관찰되나 핵심 신용·금융 여건은 안정 범위를 유지하고 있습니다. "
                f"본격적인 가격 조정 구간에 들어선 만큼 권장 매수 예산을 평소 예산의 {pct_int}%로 적용해 우량주 매집을 제안합니다."
            )
        else:
            macro_sentence = (
                f"다만 1단계 거시 점검에서 {macro_warn_str} 복합 주의 신호가 동반되어 금리·밸류에이션 부담을 함께 관리해야 하는 환경입니다. "
                f"시장 조정 기회를 놓치지 않되 리스크 통제를 위해 기본 가속 배수의 75%인 평소 예산의 {pct_int}%로 조절해 제안합니다."
            )

        situation_summary = (
            f"2단계 시장 타이밍에서 VIX({vix_disp})와 S&P 500 고점 대비 하락률({dd_disp}), S&P 500 RSI({rsi_disp})가 조정 구간에 진입하며 분할매수 {stage_num}단계 조건이 충족되었습니다. "
            f"{macro_sentence}"
        )
        accel_clause = (
            f"100%를 초과하는 가속 투입분({pct_int - 100}%p)은 보유 대기 현금 여유분 한도 내에서만 집행하고, "
            if pct_int > 100
            else ""
        )
        cadence_sentence = (
            "VIX 고점 통과 신호가 포착되었으므로 한 번에 추격 매수하지 말고 직전 매수 후 1~2주 간격을 두어 차분히 비중을 채우세요."
            if vix_peaked_out
            else "변동성이 이어질 수 있으므로 단기 반등 시 추격 매수는 자제하고 1~2주 간격으로 나누어 매수 단가를 관리하세요."
        )
        buy_guidance = (
            f"권장 매수 예산은 **평소 예산의 {pct_int}%**이며, {accel_clause}목표 매수가(200일선·볼린저 하단)에 도달한 우량 저평가 종목을 중심으로 선별 분할 진입하세요. "
            f"{cadence_sentence}"
        )

    # 4순위: OVERHEATED_CAUTION (RSI 75+ 과열 보류 0% / SKEW 경계 40%)
    elif tactical_action == "OVERHEATED_CAUTION":
        if overheat_mode == "RSI_LOCK" or pct_int <= 0:
            macro_ctx_line = (
                f"1단계 거시 지표(High Yield Spread({hy_disp})·MOVE({move_disp}) 등)는 안정적이나, 단기 급등 피로도에 따른 되돌림 위험이 높아 신규 매수 예산 0% 보류를 제안합니다."
                if macro_status == "GREEN"
                else f"1단계 거시 점검의 {macro_warn_str} 주의 신호에 지수 단기 과열까지 겹쳐 있어 고점 추격 위험을 피하고자 신규 매수 예산 0% 보류를 제안합니다."
            )
            situation_summary = (
                f"2단계 시장 타이밍에서 S&P 500 RSI({rsi_disp})가 단기 과열 기준(75.0)을 돌파했고, S&P 500 고점 대비 하락률({dd_disp}) 및 VIX({vix_disp}) 역시 강한 단기 매수 쏠림을 나타내고 있습니다. "
                f"{macro_ctx_line}"
            )
            buy_guidance = (
                "권장 매수 예산은 **평소 예산의 0%(추격 매수 보류)**로, 지수 및 급등 종목에 대한 성급한 추격 매수를 전면 자제하세요. "
                "관심 우량주가 숨고르기 조정을 거쳐 목표 매수가(200일선·볼린저 하단)로 내려올 때까지 가격 알림을 설정하고 대기합니다."
            )
        else:
            macro_ctx_line = (
                f"1단계 거시경제(High Yield Spread({hy_disp})·MOVE({move_disp}) 등)는 안정권이지만 저변동성 안도감 뒤의 기습 조정 가능성에 대비해야 합니다."
                if macro_status == "GREEN"
                else f"1단계 거시 점검에서도 {macro_warn_str} 주의 신호가 병존하고 있어 저변동성 구간의 변동성 확대 가능성을 경계해야 합니다."
            )
            situation_summary = (
                f"2단계 S&P 500 RSI({rsi_disp})는 과열 기준 미만이나, 낮은 VIX({vix_disp}) 속에서 SKEW({skew_disp})가 150 이상으로 상승해 기관의 하방 헤지 수요가 집중되고 있습니다. "
                f"{macro_ctx_line} "
                f"이에 지수 추격은 자제하고 개별 조정을 마친 소외 우량주에 한해 평소 예산의 {pct_int}% 선별 진입을 제안합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**로 제한하며, 고점 부근 과열주 추격은 피하고 목표 매수가(200일선·볼린저 하단)에 도달한 소외 우량주만 선별 분할매수하세요. "
                "기습 변동성 확대 시 추가 분할 여력을 남기도록 1회 진입 규모를 보수적으로 나누어 집행합니다."
            )

    # 5순위: NORMAL_HOLD (정상 100% / 경미 주의 85% / 복합 주의 60%)
    else:
        if macro_status == "GREEN":
            situation_summary = (
                f"1단계 거시경제 점검에서 High Yield Spread({hy_disp})·MOVE({move_disp})·NFCI({nfci_disp}) 등 6개 지표가 모두 안정 구간에 위치해 신용·유동성·실물 여건이 양호합니다. "
                f"2단계 시장 타이밍 또한 VIX({vix_disp}), S&P 500 고점 대비 하락률({dd_disp}), S&P 500 RSI({rsi_disp})로 과열이나 공포 쏠림 없는 균형 흐름을 보이고 있습니다. "
                f"시장 전반의 위험이나 과열 제약이 없는 평시 국면이므로 기본 매수 예산 비율 {pct_int}%를 유지하며 개별 종목 타점 중심으로 대응합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**이며, 고점 추격 매수 대신 개별 우량 저평가 종목이 목표 매수가(200일선·볼린저 하단) 또는 1차 눌림목에 도달했을 때 분할 진입하세요. "
                "목표 매수가 대기 중인 상시 저평가 우량주 Top 5는 가격 알림을 설정해 두고 눌림목 구간에서 차분히 접근합니다."
            )
        elif caution_tier == "MILD":
            situation_summary = (
                f"1단계 거시경제 지표 중 {macro_warn_str}가 주의 구간에 진입했으나, High Yield Spread({hy_disp}) 등 나머지 핵심 신용·금융 지표는 안정 범위를 유지하고 있습니다. "
                f"2단계 시장 타이밍은 VIX({vix_disp}), S&P 500 고점 대비 하락률({dd_disp}), S&P 500 RSI({rsi_disp})로 시장 전반의 급격한 조정이나 단기 과열은 없는 상태입니다. "
                f"단일·완만한 거시 주의 요인을 반영해 평시보다 소폭 조절한 평소 예산의 {pct_int}% 선별 대응을 제안합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**이며, 추격 매수를 자제하고 목표 매수가(200일선·볼린저 하단)에 도달한 우량 저평가 종목에 한해 분할 진입하세요. "
                "남은 현금 여력은 추가 시장 조정이나 거시 주의 지표 완화 시점에 맞추어 여유 있게 배분합니다."
            )
        else:
            situation_summary = (
                f"1단계 거시경제 점검에서 {macro_warn_str} 신호가 발생해 복합 주의 단계가 가동 중입니다. "
                f"2단계 시장 타이밍은 VIX({vix_disp}), S&P 500 고점 대비 하락률({dd_disp}), S&P 500 RSI({rsi_disp})로 본격적인 시장 조정 진입 전의 평시 흐름입니다. "
                f"금리·유동성 또는 물가 측면의 복합 부담을 방어하기 위해 권장 매수 예산을 평소 예산의 {pct_int}%로 낮추어 선별 운용을 제안합니다."
            )
            buy_guidance = (
                f"권장 매수 예산은 **평소 예산의 {pct_int}%**로 조절하며, 개별 종목이 목표 매수가(200일선·볼린저 하단)에 확실히 도달했을 때만 선별 분할 진입하세요. "
                "목표가 위에서 거래 중인 종목의 추격 매수는 삼가고 현금 여력을 충분히 남겨 두는 것이 유리합니다."
            )

    # Selective Market Sell Briefing (`market_sell_mode`) — avoids indiscriminate index selling & blocks <= -12% panic selling
    if sell_mode == "PANIC_SELL_BLOCK_0":
        sell_hold_guidance = (
            f"보유·매도 기준은 **0% 매도(깊은 하락 구간 뒷북 패닉 손절 금지)**이며, S&P 500 고점 대비 하락률({dd_disp})이 -12% 이하 투매 구간에 들어선 상태에서는 성급한 현금화보다 바닥 전환 대기가 유리합니다. "
            "본업 해자가 견조한 우량주는 패닉 투매 없이 보유를 유지하되, 실적 하향 주의(실적 훼손) 종목만 기술적 반등 구간에서 핵심 우량주로 교체를 검토하세요."
        )
    elif sell_mode == "DEFENSE_EARLY_10_15":
        sell_hold_guidance = (
            "보유·매도 기준은 **추세 이탈·고밸류 종목 10~15% 선제 비중 축소**이며, 거시 위험 진입 초입(S&P 500 50일선 하회 및 낙폭 -12% 이전)에서 고평가 · 과열 주의 및 단기 추세 이탈 종목만 선별 축소해 방어 현금을 확보하세요. "
            "지수 전체 일괄 매도는 피하고 저평가 핵심 우량주는 보유하되, 실적 하향 주의로 전환된 종목은 우선적으로 비중을 줄이세요."
        )
    elif sell_mode == "TRIM_OVERHEAT_10_15":
        sell_hold_guidance = (
            f"보유·매도 기준은 **급등·고밸류 종목 10~15% 분할 익절**이며, S&P 500 RSI({rsi_disp}) 극단 과열 구간을 활용해 고평가 · 과열 주의 등급이나 급등 종목만 선별 분할 익절해 현금 버퍼를 확보하세요. "
            "적정 밸류에이션 이하의 핵심 우량주는 보유를 유지하고, 실적 하향 주의 전환 종목은 수급이 우호적일 때 선제적으로 비중을 축소합니다."
        )
    elif sell_mode == "TRIM_MINOR_5_10":
        sell_hold_guidance = (
            "보유·매도 기준은 **고밸류·단기 과열 종목만 5~10% 이내 소폭 익절**이며, 일괄 매도로 인한 현금 방치·양도세 누수를 막기 위해 고평가 · 과열 주의 종목만 소폭 분할 익절해 대기 현금을 충전하세요. "
            "저평가 우량 보유주는 섣부른 매도 없이 보유를 유지하되, 실적 하향 주의로 전환된 종목은 선별적으로 비중을 축소합니다."
        )
    else:
        if tactical_action == "BOTTOM_SCOUT":
            sell_hold_guidance = (
                "보유·매도 기준은 **0% 매도 · 우량주 보유 유지**이며, 극단적 공포 구간에서 본업 경쟁력이 견조한 기존 우량주를 패닉 투매하는 것을 자제하고 장기 보유 원칙을 유지하세요. "
                "다만 기술적 반등 구간을 활용해 실적 하향 주의로 전환된 보유 종목만 비중을 축소하고 핵심 우량주로 압축하는 리밸런싱을 권장합니다."
            )
        elif tactical_action == "LOCK_DEFENSE":
            sell_hold_guidance = (
                "보유·매도 기준은 **0% 매도 · 우량주 보유 유지**로 아직 S&P 500 50일선이 지지되고 있어 성급한 일괄 매도는 자제하되, 50일선 하향 이탈 시 고평가 · 과열 주의 종목 중심의 선제 비중 축소에 대비하세요. "
                "거시 역풍 속에 실적 하향 주의로 전환된 보유 종목은 개별 신호에 따라 우선 비중을 줄여 하방 변동성을 낮추세요."
            )
        elif tactical_action.startswith("BUY_STEP_"):
            sell_hold_guidance = (
                "보유·매도 기준은 **0% 매도 · 우량주 보유 유지**이며, 조정 매집 구간에서 펀더멘털이 견조한 기존 우량주를 흔들려 매도하기보다 장기 보유 원칙을 지키는 것이 유리합니다. "
                "예외적으로 실적 하향 주의 전환 종목이나 고평가 · 과열 주의 종목만 개별 종목 신호에 따라 목표 매수가 도달 우량주 매수 재원으로 교체하세요."
            )
        else:
            sell_hold_guidance = (
                "보유·매도 기준은 **0% 매도 · 우량주 보유 유지**이며, 매출과 이익 성장이 뒷받침되는 기존 우량 보유주는 섣부른 매도 없이 장기 보유를 유지하세요. "
                "단, 개별적으로 급등한 고평가 · 과열 주의 종목은 종목 신호에 따라 소폭 분할 익절로 대기 현금을 비축하고, 실적 하향 주의 전환 종목은 비중을 축소하세요."
            )

    return {
        "situation_summary": situation_summary,
        "buy_guidance": buy_guidance,
        "sell_hold_guidance": sell_hold_guidance,
    }


def resolve_tier_header_badges(macro_dash: dict[str, Any]) -> dict[str, str]:
    """Return 1:1 synchronized Tier-1 and Tier-2 right-side header badges & tones from a macro_dash payload."""
    td = macro_dash.get("tactical_details") or {}
    m_status = str(macro_dash.get("macro_status", "GREEN")).upper()
    m_caution = str(macro_dash.get("macro_caution_tier") or td.get("macro_caution_tier") or "NONE").upper()
    m_turn = bool(macro_dash.get("macro_bottom_turn", False))
    t_action = str(macro_dash.get("tactical_action", "NORMAL_HOLD")).upper()
    scout_mode = str(macro_dash.get("bottom_scout_mode") or td.get("bottom_scout_mode") or "NONE").upper()
    overheat_mode = str(macro_dash.get("overheated_submode") or td.get("overheated_submode") or "NONE").upper()
    try:
        pos_scale = float(macro_dash.get("position_scale", 1.0))
    except (TypeError, ValueError):
        pos_scale = 1.0
    pct_int = int(round(pos_scale * 100))
    mild_pct = int(round(MACRO_SCALE_YELLOW_MILD * 100))
    strict_pct = int(round(MACRO_SCALE_YELLOW_STRICT * 100))

    if m_status == "GREEN":
        default_t1 = "🟢 Macro 안정 · 비중 100%"
    elif m_status == "YELLOW":
        default_t1 = f"🟡 Macro 경미 주의 · 비중 {mild_pct}%" if m_caution == "MILD" else f"🟡 Macro 복합 주의 · 비중 {strict_pct}%"
    else:
        default_t1 = "🔴 Macro 위험 · 신규 매수 중단"

    t1_badge = str(macro_dash.get("tier1_header_badge") or td.get("tier1_header_badge") or default_t1)
    t1_tone = str(
        macro_dash.get("tier1_badge_tone")
        or td.get("tier1_badge_tone")
        or (m_status if m_status in ("GREEN", "YELLOW", "RED") else "GREEN")
    )

    default_turn = (
        "🟣 선행 바닥 정찰"
        if (t_action == "BOTTOM_SCOUT" and scout_mode.startswith("EARLY"))
        else ("🌟 매크로 바닥 전환" if m_turn else "")
    )
    t1_turn = str(
        macro_dash.get("tier1_turn_badge")
        or td.get("tier1_turn_badge")
        or default_turn
    )

    t2_badge = macro_dash.get("tier2_header_badge") or td.get("tier2_header_badge")
    t2_tone = macro_dash.get("tier2_badge_tone") or td.get("tier2_badge_tone")

    if not t2_badge or not t2_tone:
        if t_action == "BOTTOM_SCOUT":
            if scout_mode.startswith("CONFIRMED") or pct_int >= 80:
                t2_badge = f"🟣 대바닥 전환 확인 · 분할매수 ({pct_int}%)"
            else:
                t2_badge = f"🟣 대바닥 선행 정찰 · 분할매수 ({pct_int}%)"
            t2_tone = "PURPLE"
        elif t_action == "LOCK_DEFENSE" or m_status == "RED":
            t2_badge = "🔴 Macro 위험 구간 · 관망 (0%)"
            t2_tone = "RED"
        elif t_action.startswith("BUY_STEP_"):
            try:
                stage_num = int(t_action.split("_")[-1])
            except (TypeError, ValueError):
                stage_num = int(macro_dash.get("vix_buy_stage") or 1)
            stage_num = max(1, min(4, stage_num))
            t2_badge = f"🔵 조정 진입 · 분할매수 {stage_num}단계 ({pct_int}%)"
            t2_tone = "BLUE"
        elif t_action == "OVERHEATED_CAUTION":
            if overheat_mode == "SKEW_PARTIAL" or pct_int > 0:
                t2_badge = f"🟠 옵션 SKEW 경계 · 목표가 종목만 {pct_int}%"
            else:
                t2_badge = "🟠 단기 과열(RSI) · 매수 보류 (0%)"
            t2_tone = "ORANGE"
        else:
            t2_badge = f"🟢 타이밍 중립 · 목표 매수가 대기 ({pct_int}%)"
            t2_tone = "GREEN"

    return {
        "tier1_header_badge": str(t1_badge),
        "tier1_badge_tone": str(t1_tone),
        "tier1_turn_badge": str(t1_turn),
        "tier2_header_badge": str(t2_badge),
        "tier2_badge_tone": str(t2_tone),
    }


# ---------------------------------------------------------------------------
# Full Pipeline Entry Point (12-Hour SQLite Cached)
# ---------------------------------------------------------------------------
def _safe_eval(fn: Any, *args: Any, fallback_card: dict[str, Any]) -> dict[str, Any]:
    try:
        return fn(*args)
    except Exception as exc:
        logger.warning("Indicator evaluator %s error (%s); using delayed fallback.", getattr(fn, "__name__", "fn"), exc)
        fb = dict(fallback_card)
        fb["interpretation"] = "데이터 수신이 일시 지연되고 있습니다"
        return fb


def get_macro_dashboard(
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """Fetch (or load from 12h SQLite cache) the 10 official macro & market timing indicators and evaluate priority tree."""
    cache_mgr = cache or default_cache

    if not force_refresh:
        cached = cache_mgr.get(MACRO_CACHE_KEY, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, dict) and "macro_status" in cached and "tactical_action" in cached:
            out = dict(cached)
            td_cached = dict(out.get("tactical_details") or {})
            t_cards_cached = td_cached.get("cards") if isinstance(td_cached.get("cards"), dict) else td_cached
            if not out.get("market_sell_mode") or not out.get("market_sell_pct_guide"):
                sg = evaluate_market_sell_guidance(
                    macro_status=str(out.get("macro_status", "GREEN")),
                    macro_caution_tier=str(out.get("macro_caution_tier") or td_cached.get("macro_caution_tier") or "NONE"),
                    tactical_action=str(out.get("tactical_action", "NORMAL_HOLD")),
                    overheated_submode=str(out.get("overheated_submode") or td_cached.get("overheated_submode") or "NONE"),
                    dd_card=t_cards_cached.get("sp500_drawdown") if isinstance(t_cards_cached, dict) else None,
                    rsi_card=t_cards_cached.get("sp500_rsi14") if isinstance(t_cards_cached, dict) else None,
                )
                out.update(sg)
                td_cached.update(sg)
                out["tactical_details"] = td_cached
            if not isinstance(out.get("strategy_briefing"), dict) or not out["strategy_briefing"].get("situation_summary"):
                out["strategy_briefing"] = build_strategy_briefing(out)
            out["from_cache"] = True
            return out

    fred_map = _fetch_fred_series_map()
    yf_map = _fetch_yfinance_series_map()

    macro_details: dict[str, dict[str, Any]] = {
        "hy_spread": _safe_eval(
            _eval_hy_spread,
            fred_map.get("hy_spread"),
            fallback_card=_delayed_card("hy_spread", "High Yield Spread", "[일간]", "FRED: BAMLH0A0HYM2", "A"),
        ),
        "move": _safe_eval(
            _eval_move,
            yf_map.get("^MOVE"),
            fallback_card=_delayed_card("move", "MOVE", "[일간]", "yfinance: ^MOVE", "A"),
        ),
        "term_premium_10y": _safe_eval(
            _eval_term_premium_10y,
            fred_map.get("term_premium_10y"),
            yf_map,
            fallback_card=_delayed_card("term_premium_10y", "10년물 Term Premium", "[일간]", "FRED: THREEFYTP10", "A"),
        ),
        "nfci": _safe_eval(
            _eval_nfci,
            fred_map.get("nfci"),
            fallback_card=_delayed_card("nfci", "NFCI", "[주간]", "FRED: NFCI", "B"),
        ),
        "sahm": _safe_eval(
            _eval_sahm_rule,
            fred_map.get("sahm_rule"),
            fallback_card=_delayed_card("sahm", "Sahm Rule", "[월간]", "FRED: SAHMREALTIME", "B"),
        ),
        "inflation_cross": _safe_eval(
            _eval_inflation_cross,
            fred_map.get("ppi_final_demand"),
            fred_map.get("cpi_all"),
            fallback_card=_delayed_card("inflation_cross", "PPI vs CPI 추세", "[월간]", "FRED: PPIFIS / CPIAUCSL", "B"),
        ),
    }

    vix_card = _safe_eval(
        _eval_vix,
        yf_map.get("^VIX"),
        fallback_card={
            **_delayed_card("vix", "VIX", "[일간]", "yfinance: ^VIX", "T"),
            "vix_stage": 0,
            "vix_peaked_out": False,
            "cooldown_note": "",
        },
    )
    dd_card = _safe_eval(
        _eval_sp500_drawdown,
        yf_map.get("^GSPC"),
        fallback_card={
            **_delayed_card("sp500_drawdown", "S&P 500 고점 대비 하락률", "[일간]", "yfinance: ^GSPC", "T"),
            "dd_stage": 0,
        },
    )
    rsi_card = _safe_eval(
        _eval_sp500_rsi14,
        yf_map.get("^GSPC"),
        fallback_card=_delayed_card("sp500_rsi14", "S&P 500 14일 RSI", "[일간]", "yfinance: ^GSPC (14D RSI)", "T"),
    )
    skew_card = _safe_eval(
        _eval_skew,
        yf_map.get("^SKEW"),
        vix_card.get("value"),
        fallback_card=_delayed_card("skew", "SKEW", "[일간]", "yfinance: ^SKEW", "T"),
    )

    tactical_cards: dict[str, dict[str, Any]] = {
        "vix": vix_card,
        "sp500_drawdown": dd_card,
        "sp500_rsi14": rsi_card,
        "skew": skew_card,
    }

    result = evaluate_priority_tree(macro_details=macro_details, tactical_cards=tactical_cards)
    result["fetched_at"] = datetime.now(timezone.utc).isoformat()
    result["from_cache"] = False

    cache_mgr.set(MACRO_CACHE_KEY, result, ttl_seconds=TTL_DAILY_DATA)
    return result


def get_macro_dataframe(force_refresh: bool = False) -> pd.DataFrame:
    """Return all 10 evaluated indicators as a tidy DataFrame."""
    res = get_macro_dashboard(force_refresh=force_refresh)
    cards = list(res["macro_details"].values()) + list(res["tactical_details"]["cards"].values())
    return pd.DataFrame(cards)


if __name__ == "__main__":
    t0 = time.perf_counter()
    live_res = get_macro_dashboard(force_refresh=True)
    dt_live = time.perf_counter() - t0

    t1 = time.perf_counter()
    cached_res = get_macro_dashboard(force_refresh=False)
    dt_cached = time.perf_counter() - t1

    td = live_res["tactical_details"]
    print("=" * 98)
    print("[US Value Screener] 3-Tier Official Macro & Market Timing Engine")
    print(f"Fetched At          : {live_res['fetched_at']}")
    print(f"Execution Time      : Live {dt_live:.2f}s | 12h SQLite Cache {dt_cached*1000:.1f}ms (from_cache={cached_res['from_cache']})")
    print(f"오늘의 투자 전략    : {td['action_badge']}")
    print(f"권장 매수 금액      : {td['position_scale_label']} (scale={live_res['position_scale']})")
    print(f"1단계 거시경제 점검 : {live_res['macro_status']} | 바닥 전환 신호: {live_res['macro_bottom_turn']}")
    print(f"한 줄 안내          : {td['one_line_guide']}")
    print(f"참고 태그           : {td['sub_tags']}")
    print(f"활성 주의/경고      : {live_res['active_warnings']}")
    print(f"바닥·매수 신호      : {live_res['active_bottom_signals']}")
    print("=" * 98)

    print("\n[1단계: 거시경제 점검]")
    for k, c in live_res["macro_details"].items():
        btm = " | 🔵 고점 통과 · 하락 전환" if c["is_bottom_signal"] else ""
        print(
            f"  [그룹{c['group']}] {c['frequency']} {c['name']:<26} | {c['display_value']:<26} | "
            f"{c['delta_text']:<14} | {c['status_label']}{btm} ({c['as_of']})"
        )
        print(f"          └─ {c['interpretation']}")

    print("\n[2단계: 시장 타이밍]")
    for k, c in td["cards"].items():
        print(
            f"  {c['frequency']} {c['name']:<28} | {c['display_value']:<12} | "
            f"{c['delta_text']:<12} | {c['status_label']} ({c['as_of']})"
        )
        print(f"          └─ {c['interpretation']}")
        if c.get("cooldown_note"):
            print(f"          └─ ⏱️ {c['cooldown_note']}")
