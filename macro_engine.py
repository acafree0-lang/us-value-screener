"""Zero-scraping, 100% official-API 3-Tier Macro Gate & Market Tactical Engine.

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
    FRED_SERIES_IDS,
    MACRO_YF_TICKERS,
    RSI_PERIOD,
    TTL_DAILY_DATA,
    get_fred_api_key,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

MACRO_CACHE_KEY = "macro:official_3tier_v2"

RISK_BADGE_MAP: dict[str, str] = {
    "GREEN": "🟢 안정",
    "YELLOW": "🟡 주의",
    "RED": "🔴 위험",
    "ORANGE": "🟠 과열경계",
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
    # Where avg_loss == 0 (all gains), RSI is 100; where both 0, 50
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    return pd.Series(rsi, index=s.index, dtype="float64").dropna()


def _fmt_delta(delta: float | None, decimals: int = 2, unit: str = "") -> str:
    if delta is None or pd.isna(delta):
        return "→ 보합"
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
    reason: str = "데이터 일시 지연",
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
def _fetch_yfinance_series_map() -> dict[str, pd.Series]:
    """Batch-download 2Y daily Close series for ^MOVE, ^VIX, ^GSPC, ^SKEW with ffill().dropna()."""
    series_map: dict[str, pd.Series] = {}
    try:
        raw = yf.download(
            MACRO_YF_TICKERS,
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

    for sym in MACRO_YF_TICKERS:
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
                    s = pd.to_numeric(sub["Close"], errors="coerce")

            if s.dropna().empty:
                hist = yf.Ticker(sym).history(period="2y", auto_adjust=False)
                if hist is not None and not hist.empty and "Close" in hist.columns:
                    s = pd.to_numeric(hist["Close"], errors="coerce")

            if not s.empty:
                if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
                    s.index = s.index.tz_localize(None)
                s = s.sort_index().ffill().dropna()
        except Exception as exc:
            logger.warning("yfinance series extraction failed for %s: %s", sym, exc)
            s = pd.Series(dtype="float64")
        series_map[sym] = s

    return series_map


def _fetch_fred_series_map() -> dict[str, pd.Series]:
    """Fetch 4 years of the 6 official FRED series, each isolated by try-except and ffill().dropna()."""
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
                series_map[alias] = s.sort_index().ffill().dropna()
            else:
                series_map[alias] = pd.Series(dtype="float64")
        except Exception as exc:
            logger.warning("FRED series %s (%s) fetch failed: %s", alias, sid, exc)
            series_map[alias] = pd.Series(dtype="float64")

    return series_map


# ---------------------------------------------------------------------------
# Tier-1 Macro Gate Evaluators (6 Official Indicators: Group A + Group B)
# ---------------------------------------------------------------------------
def _eval_hy_spread(s: pd.Series | None) -> dict[str, Any]:
    """1. High Yield Spread (FRED: BAMLH0A0HYM2, Daily, %)."""
    if s is None or len(s) < 2:
        return _delayed_card("hy_spread", "하이일드 스프레드", "[일간]", "FRED: BAMLH0A0HYM2", group="A")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_60d = float(s.tail(60).max())
    ma_20d = float(s.tail(20).mean())

    if curr >= 5.0:
        risk = "RED"
        note = "신용 경색 경보 (>= 5.0%)"
    elif curr >= 4.0:
        risk = "YELLOW"
        note = "신용 스프레드 확대 주의 (4.0% ~ 5.0%)"
    else:
        risk = "GREEN"
        note = "회사채 신용 스프레드 안정 (< 4.0%)"

    is_bottom = bool(max_60d >= 6.5 and curr <= (max_60d - 0.5) and curr < ma_20d)
    bottom_note = f"60일 고점({max_60d:.2f}%) 대비 -0.5%p 이상 축소 & 20일선({ma_20d:.2f}%) 하회" if is_bottom else ""

    return {
        "id": "hy_spread",
        "group": "A",
        "frequency": "[일간]",
        "name": "하이일드 스프레드",
        "source": "FRED: BAMLH0A0HYM2",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.2f}%",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2, "%p"),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": RISK_BADGE_MAP[risk],
        "interpretation": f"{note} | 20일평균 {ma_20d:.2f}%",
        "is_delayed": False,
    }


def _eval_move(s: pd.Series | None) -> dict[str, Any]:
    """2. MOVE Index (yfinance: ^MOVE, Daily)."""
    if s is None or len(s) < 2:
        return _delayed_card("move", "MOVE 국채변동성", "[일간]", "yfinance: ^MOVE", group="A")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_60d = float(s.tail(60).max())
    ma_20d = float(s.tail(20).mean())

    if curr >= 130.0:
        risk = "RED"
        note = "국채 시장 발작·유동성 경색 (>= 130)"
    elif curr >= 100.0:
        risk = "YELLOW"
        extra = " · 경계 강화(120+)" if curr >= 120.0 else ""
        note = f"국채 변동성 주의 구간 (100~130{extra})"
    else:
        risk = "GREEN"
        note = "국채 금리 변동성 안정 (< 100)"

    is_bottom = bool(max_60d >= 130.0 and curr < ma_20d)
    bottom_note = f"60일 발작 고점({max_60d:.1f}) 이후 20일선({ma_20d:.1f}) 하향 진정" if is_bottom else ""
    badge = "🟡 주의(경계강화)" if (risk == "YELLOW" and curr >= 120.0) else RISK_BADGE_MAP[risk]

    return {
        "id": "move",
        "group": "A",
        "frequency": "[일간]",
        "name": "MOVE 국채변동성",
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
        "interpretation": f"{note} | 20일평균 {ma_20d:.1f}",
        "is_delayed": False,
    }


def _eval_term_premium_10y(s: pd.Series | None) -> dict[str, Any]:
    """3. 10-Year Term Premium (FRED: THREEFYTP10, Daily, %)."""
    if s is None or len(s) < 2:
        return _delayed_card("term_premium_10y", "10년물 기간 프리미엄", "[일간]", "FRED: THREEFYTP10", group="A")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    ref_21d = float(s.iloc[-22]) if len(s) >= 22 else float(s.iloc[0])
    chg_21d = curr - ref_21d
    max_60d = float(s.tail(60).max())
    ma_20d = float(s.tail(20).mean())

    if curr >= 1.0:
        risk = "RED"
        note = "장기 할인율 발작 위험 (>= 1.0%)"
    elif curr >= 0.5 or chg_21d >= 0.30:
        risk = "YELLOW"
        if curr < 0.5 and chg_21d >= 0.30:
            note = f"21거래일 급등 경계 ({chg_21d:+.2f}%p >= +0.30%p)"
        else:
            note = f"기간 프리미엄 상승 주의 (0.5~1.0%, 21일 {chg_21d:+.2f}%p)"
    else:
        risk = "GREEN"
        note = f"기간 프리미엄 안정 (< 0.5%, 21일 {chg_21d:+.2f}%p)"

    is_bottom = bool(max_60d >= 1.0 and curr <= (max_60d - 0.15) and curr < ma_20d)
    bottom_note = f"60일 고점({max_60d:.2f}%) 대비 -0.15%p 이상 하락 & 20일선({ma_20d:.2f}%) 하회" if is_bottom else ""

    return {
        "id": "term_premium_10y",
        "group": "A",
        "frequency": "[일간]",
        "name": "10년물 기간 프리미엄",
        "source": "FRED: THREEFYTP10",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 3),
        "display_value": f"{curr:+.2f}%",
        "delta": round(delta, 3),
        "delta_text": _fmt_delta(delta, 2, "%p"),
        "change_21d": round(chg_21d, 3),
        "risk_level": risk,
        "display_tone": risk,
        "is_bottom_signal": is_bottom,
        "bottom_note": bottom_note,
        "status_label": RISK_BADGE_MAP[risk],
        "interpretation": note,
        "is_delayed": False,
    }


def _eval_nfci(s: pd.Series | None) -> dict[str, Any]:
    """4. Chicago Fed National Financial Conditions Index (FRED: NFCI, Weekly)."""
    if s is None or len(s) < 2:
        return _delayed_card("nfci", "시카고연준 금융상황(NFCI)", "[주간]", "FRED: NFCI", group="B")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_26w = float(s.tail(26).max())
    ma_4w = float(s.tail(4).mean())

    if curr >= 0.50:
        risk = "RED"
        badge = "🔴 위험 (금융경색)"
        note = "레버리지·금융여건 경색 (>= +0.50)"
    elif curr >= 0.0:
        risk = "YELLOW"
        badge = "🟡 주의 (긴축주의)"
        note = "평균 대비 금융여건 긴축 (0.0 ~ +0.50)"
    else:
        risk = "GREEN"
        badge = "🟢 안정 (완화·양호)"
        note = "금융·유동성 여건 완화 및 양호 (< 0.0)"

    is_bottom = bool(max_26w >= 0.50 and curr < ma_4w)
    bottom_note = f"26주 경색 고점({max_26w:+.2f}) 이후 4주 평균({ma_4w:+.2f}) 하향 완화" if is_bottom else ""

    return {
        "id": "nfci",
        "group": "B",
        "frequency": "[주간]",
        "name": "시카고연준 금융상황(NFCI)",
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
        "interpretation": f"{note} | 4주평균 {ma_4w:+.2f}",
        "is_delayed": False,
    }


def _eval_sahm_rule(s: pd.Series | None) -> dict[str, Any]:
    """5. Real-time Sahm Rule Recession Indicator (FRED: SAHMREALTIME, Monthly, %p)."""
    if s is None or len(s) < 2:
        return _delayed_card("sahm", "삼의 법칙 경기침체(Sahm)", "[월간]", "FRED: SAHMREALTIME", group="B")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    max_12m = float(s.tail(12).max())

    if curr >= 0.50:
        risk = "RED"
        badge = "🔴 위험 (침체경보)"
        note = "삼의 법칙 경기침체 임계치 돌파 (>= 0.50%p)"
    elif curr >= 0.30:
        risk = "YELLOW"
        badge = "🟡 주의 (고용둔화)"
        note = "실업률 이동평균 상승 — 고용 둔화 주의 (0.30~0.50%p)"
    else:
        risk = "GREEN"
        badge = "🟢 안정 (고용정상)"
        note = "고용 시장 안정 (< 0.30%p)"

    is_bottom = bool(max_12m >= 0.50 and curr < prev)
    bottom_note = f"12개월 최고({max_12m:.2f}%p) 침체권 도달 후 전월({prev:.2f}%p) 대비 하락 반전" if is_bottom else ""

    return {
        "id": "sahm",
        "group": "B",
        "frequency": "[월간]",
        "name": "삼의 법칙 경기침체(Sahm)",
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
        "interpretation": f"{note} | 12M 최고 {max_12m:.2f}%p",
        "is_delayed": False,
    }


def _eval_inflation_cross(ppi_raw: pd.Series | None, cpi_raw: pd.Series | None) -> dict[str, Any]:
    """6. Inflation Pressure Cross (FRED: PPIFIS YoY % vs CPIAUCSL YoY %, Monthly)."""
    if ppi_raw is None or cpi_raw is None or len(ppi_raw) < 14 or len(cpi_raw) < 14:
        return _delayed_card(
            "inflation_cross",
            "물가 압력 교차(PPI vs CPI)",
            "[월간]",
            "FRED: PPIFIS / CPIAUCSL",
            group="B",
        )

    # Align on strict calendar month-start grid with ffill().dropna() before 12-month YoY %
    cpi_ms = cpi_raw.resample("MS").last().ffill().dropna()
    ppi_ms = ppi_raw.resample("MS").last().ffill().dropna()

    cpi_yoy = (cpi_ms.pct_change(12) * 100.0).dropna()
    ppi_yoy = (ppi_ms.pct_change(12) * 100.0).dropna()
    if len(cpi_yoy) < 4 or len(ppi_yoy) < 2:
        return _delayed_card(
            "inflation_cross",
            "물가 압력 교차(PPI vs CPI)",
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
        note = "물가 안정 & 생산자원가 하회 (기업 마진 우호적)"
    elif curr_cpi >= 3.5 and (curr_ppi > prev_ppi):
        risk = "RED"
        note = "고물가(CPI>=3.5%) 속 PPI 재가속 — 인플레·마진 압박 경보"
    else:
        risk = "YELLOW"
        if curr_ppi > curr_cpi:
            note = f"PPI > CPI 상회 ({spread:+.2f}%p) — 원가 부담 주의"
        else:
            note = f"CPI {curr_cpi:.2f}% — 물가 둔화 관찰 구간"

    is_bottom = bool(max_cpi_12m >= 3.0 and (curr_ppi < curr_cpi) and (curr_cpi < cpi_3m_ago))
    bottom_note = (
        f"12M 고물가({max_cpi_12m:.1f}%) 이후 PPI<CPI 하향교차 & CPI 3개월 전({cpi_3m_ago:.2f}%) 대비 둔화"
        if is_bottom
        else ""
    )

    return {
        "id": "inflation_cross",
        "group": "B",
        "frequency": "[월간]",
        "name": "물가 압력 교차(PPI vs CPI)",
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
# Tier-2 Market Tactical Evaluators (4 yfinance Standard Indices)
# ---------------------------------------------------------------------------
def _eval_vix(s: pd.Series | None) -> dict[str, Any]:
    """7. VIX Index (^VIX, Daily) + split-buy stage (1~4) + peak-out detector."""
    if s is None or len(s) < 3:
        card = _delayed_card("vix", "VIX 공포지수", "[일간]", "yfinance: ^VIX", group="T")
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
        badge = "🟢 자만 구간 (<15)"
        note = "저변동성 안도·자만 구간 (SKEW 꼬리위험 복합 점검)"
    elif curr < 20.0:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 정상 (15~20)"
        note = "평시 변동성 구간 (분할매수 대기)"
    else:
        risk = "RED" if curr >= 30.0 else "YELLOW"
        tone = "BLUE"
        is_bottom = True
        badge = f"🔵 분할매수 {stage}단 후보 ({curr:.1f})"
        note = f"공포 확산 구간 — VIX {stage}단(20/25/30/40) 분할매수 후보"

    cooldown_note = "직전 매수 후 최소 1~2주 쿨타임 권장" if peaked_out else ""
    peak_reason = (
        f"피크아웃 감지(5일 고점 {high_5d:.1f} 대비 {drop_5d_pct:+.1f}% / 2일연속하락={two_day_fall})"
        if peaked_out
        else f"5일 고점 {high_5d:.1f} ({drop_5d_pct:+.1f}%)"
    )

    return {
        "id": "vix",
        "group": "T",
        "frequency": "[일간]",
        "name": "VIX 변동성 지수",
        "source": "yfinance: ^VIX",
        "as_of": str(s.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.2f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 2),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"VIX {stage}단 분할매수 구간" if is_bottom else "",
        "status_label": badge,
        "interpretation": f"{note} | {peak_reason}",
        "vix_stage": stage,
        "vix_peaked_out": peaked_out,
        "drop_from_5d_high_pct": round(drop_5d_pct, 2),
        "cooldown_note": cooldown_note,
        "is_delayed": False,
    }


def _eval_sp500_drawdown(s: pd.Series | None) -> dict[str, Any]:
    """8. S&P 500 Drawdown from 252-Trading-Day Highest Close (^GSPC, Daily, %)."""
    if s is None or len(s) < 2:
        card = _delayed_card("sp500_drawdown", "S&P 500 52주 낙폭", "[일간]", "yfinance: ^GSPC", group="T")
        card["dd_stage"] = 0
        card["close"] = None
        card["high_252d"] = None
        return card

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    chg_1d_pct = ((curr / prev) - 1.0) * 100.0 if prev > 0 else 0.0
    high_252 = float(s.tail(252).max())
    dd_pct = ((curr / high_252) - 1.0) * 100.0 if high_252 > 0 else 0.0
    dd_stage = _drawdown_to_stage(dd_pct)

    if dd_pct <= -20.0:
        risk = "RED"
        tone = "RED_BLUE"
        is_bottom = True
        badge = f"🔴/🔵 약세장 ({dd_stage}단)"
        note = f"52주 최고 종가({high_252:,.1f}) 대비 약세장 진입 (낙폭 {dd_stage}단)"
    elif dd_pct <= -10.0:
        risk = "YELLOW"
        tone = "BLUE"
        is_bottom = True
        badge = f"🔵 공식 조정 ({dd_stage}단)"
        note = f"52주 최고 종가({high_252:,.1f}) 대비 공식 조정 구간 (낙폭 {dd_stage}단)"
    elif dd_pct <= -5.0:
        risk = "YELLOW"
        tone = "YELLOW"
        is_bottom = False
        badge = "🟡 조정 초입 (-5~-10%)"
        note = f"52주 최고 종가({high_252:,.1f}) 대비 단기 조정 초입"
    else:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 정상 (0~-5%)"
        note = f"52주 최고 종가({high_252:,.1f}) 부근 순항"

    return {
        "id": "sp500_drawdown",
        "group": "T",
        "frequency": "[일간]",
        "name": "S&P 500 52주 고점 낙폭",
        "source": "yfinance: ^GSPC",
        "as_of": str(s.index[-1].date()),
        "value": round(dd_pct, 2),
        "close": round(curr, 2),
        "high_252d": round(high_252, 2),
        "display_value": f"{dd_pct:+.2f}%",
        "delta": round(chg_1d_pct, 2),
        "delta_text": _fmt_delta(chg_1d_pct, 2, "%"),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"S&P 500 낙폭 {dd_stage}단 ({dd_pct:+.1f}%)" if is_bottom else "",
        "status_label": badge,
        "interpretation": f"현재 {curr:,.1f}pt | {note}",
        "dd_stage": dd_stage,
        "is_delayed": False,
    }


def _eval_sp500_rsi14(s: pd.Series | None) -> dict[str, Any]:
    """9. S&P 500 Short-Term Sentiment Wilder's RSI(14) (^GSPC Daily Close)."""
    rsi_series = compute_wilder_rsi(s, period=RSI_PERIOD) if s is not None else pd.Series(dtype="float64")
    if rsi_series.empty or len(rsi_series) < 2:
        return _delayed_card("sp500_rsi14", "S&P 500 심리 RSI(14)", "[일간]", "yfinance: ^GSPC (Wilder RSI)", group="T")

    curr = float(rsi_series.iloc[-1])
    prev = float(rsi_series.iloc[-2])
    delta = curr - prev

    if curr <= 30.0:
        risk = "GREEN"
        tone = "BLUE"
        is_bottom = True
        extreme_txt = " · 투매 극점(<=25)" if curr <= 25.0 else ""
        badge = f"🔵 과매도·공포{extreme_txt}"
        note = f"단기 투매 과매도 구간 (RSI <= 30{extreme_txt}) — 분할매수 확신 강화"
    elif curr >= 75.0:
        risk = "ORANGE"
        tone = "ORANGE"
        is_bottom = False
        badge = "🟠 극단적 과열 (>=75)"
        note = "극단적 단기 과열 — 신규 추격매수 금지, 대기 타점까지 인내"
    elif curr >= 70.0:
        risk = "YELLOW"
        tone = "YELLOW"
        is_bottom = False
        badge = "🟡 단기 과열 주의 (70~75)"
        note = "단기 매수 과열 주의 구간"
    else:
        risk = "GREEN"
        tone = "GREEN"
        is_bottom = False
        badge = "🟢 중립 (30~70)"
        note = "단기 수급·심리 중립 구간"

    return {
        "id": "sp500_rsi14",
        "group": "T",
        "frequency": "[일간]",
        "name": "S&P 500 심리 RSI(14)",
        "source": "yfinance: ^GSPC (Wilder 14D)",
        "as_of": str(rsi_series.index[-1].date()),
        "value": round(curr, 2),
        "display_value": f"{curr:.1f}",
        "delta": round(delta, 2),
        "delta_text": _fmt_delta(delta, 1, "pt"),
        "risk_level": risk,
        "display_tone": tone,
        "is_bottom_signal": is_bottom,
        "bottom_note": f"S&P 500 RSI(14) 과매도 ({curr:.1f})" if is_bottom else "",
        "status_label": badge,
        "interpretation": note,
        "is_delayed": False,
    }


def _eval_skew(s: pd.Series | None, vix_curr: float | None) -> dict[str, Any]:
    """10. SKEW Index (^SKEW, Daily) — Strictly evaluated ONLY in combination with VIX < 15."""
    if s is None or len(s) < 2:
        return _delayed_card("skew", "SKEW 꼬리위험(VIX복합)", "[일간]", "yfinance: ^SKEW", group="T")

    curr = float(s.iloc[-1])
    prev = float(s.iloc[-2])
    delta = curr - prev
    vix_low = vix_curr is not None and not pd.isna(vix_curr) and float(vix_curr) < 15.0

    if vix_low and curr >= 150.0:
        risk = "ORANGE"
        tone = "ORANGE"
        badge = "🟠 고점 꼬리위험 경계"
        note = f"VIX 자만(<15, 현재 {vix_curr:.1f}) + SKEW>=150 동반 — 급락 꼬리위험 경계"
    elif vix_low and curr >= 140.0:
        risk = "YELLOW"
        tone = "YELLOW"
        badge = "🟡 옵션 헤지 주의"
        note = f"VIX < 15 ({vix_curr:.1f}) 속 기관 OTM 풋 헤지 증가 (140~150)"
    else:
        risk = "GREEN"
        tone = "GREEN"
        badge = "🟢 정상"
        v_txt = f"현재 VIX {vix_curr:.1f} >= 15" if (vix_curr is not None and not vix_low) else "정상 범위"
        note = f"단독 경보 비활성 ({v_txt}, VIX<15 결합 시에만 경보 점등)"

    return {
        "id": "skew",
        "group": "T",
        "frequency": "[일간]",
        "name": "SKEW 꼬리위험 (VIX복합)",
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
# Pure Deterministic Composite Verdict & 5-Branch Priority Tree
# ---------------------------------------------------------------------------
def evaluate_priority_tree(
    macro_details: dict[str, dict[str, Any]],
    tactical_cards: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Tier-1 `macro_status`, `macro_bottom_turn`, and strict 5-branch `tactical_action`."""
    group_a = [macro_details[k] for k in ("hy_spread", "move", "term_premium_10y") if k in macro_details]
    group_b = [macro_details[k] for k in ("nfci", "sahm", "inflation_cross") if k in macro_details]

    a_red = sum(1 for c in group_a if c["risk_level"] == "RED")
    a_yellow = sum(1 for c in group_a if c["risk_level"] == "YELLOW")
    b_red = sum(1 for c in group_b if c["risk_level"] == "RED")
    b_yellow = sum(1 for c in group_b if c["risk_level"] == "YELLOW")

    # ① Tier-1 Composite Macro Gate Verdict (`macro_status`)
    if a_red >= 1 or b_red >= 2:
        macro_status = "RED"
    elif a_yellow >= 1 or b_red == 1 or b_yellow >= 2:
        macro_status = "YELLOW"
    else:
        macro_status = "GREEN"

    # Tier-1 Bottom Turn Auxiliary Badge (`macro_bottom_turn`)
    a_bottoms = sum(1 for c in group_a if c.get("is_bottom_signal"))
    b_bottoms = sum(1 for c in group_b if c.get("is_bottom_signal"))
    macro_bottom_turn = bool((b_bottoms >= 2) or (b_bottoms >= 1 and a_bottoms >= 2))

    # Extract Tier-2 Tactical values safely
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
    cooldown_notice = "직전 매수 후 최소 1~2주 쿨타임 권장" if vix_peaked_out else ""

    sub_tags: list[str] = []

    # ② Strict 5-Priority Action Tree (`if / elif` order strictly enforced)
    # 1순위: BOTTOM_SCOUT (🟣 바닥 반등 탐색 — 예외 진입)
    if (
        macro_status == "RED"
        and macro_bottom_turn
        and ((vix_num >= 35.0 and vix_peaked_out) or (dd_num <= -20.0))
    ):
        tactical_action = "BOTTOM_SCOUT"
        position_scale = 0.35
        scale_label = "30~50%"
        action_badge = "🟣 바닥 반등 탐색 (예외 분할진입)"
        action_color = "PURPLE"
        one_line_guide = (
            "매크로 위험(RED) 구간이나 중기 바닥 전환 신호와 극단적 투매(VIX 35+ 피크아웃 또는 S&P500 -20%)가 동시 확인되어 "
            "평시 대비 30~50% 축소 비중으로 대바닥 선발대 분할 진입을 허용합니다."
        )
        sub_tags.append("🌟 매크로 바닥 전환 + 투매 극점 충족")
        if rsi_num <= 30.0:
            sub_tags.append("확신 강화(과매도 동반)")
        if vix_peaked_out:
            sub_tags.append(cooldown_notice)

    # 2순위: LOCK_DEFENSE (🔴 방어 모드 — 매수 잠금)
    elif macro_status == "RED":
        tactical_action = "LOCK_DEFENSE"
        position_scale = 0.0
        scale_label = "0% (신규 매수 잠금)"
        action_badge = "🔴 방어 모드 — 신규 매수 잠금"
        action_color = "RED"
        if macro_bottom_turn:
            one_line_guide = (
                "매크로 게이트 RED 경보 발령으로 일반 분할매수를 잠금(0%)하고 현금을 방어합니다. "
                "(중기 바닥 신호 감지 — 지수 -20% 또는 VIX 35 피크아웃 전까지 매수 잠금 유지)"
            )
            sub_tags.append("중기 바닥 신호 감지 — 지수 -20% 또는 VIX 35 피크아웃 대기")
        else:
            one_line_guide = (
                "1단계 매크로 게이트 RED(신용·채권 발작 또는 복합 경기침체 경보) 상태입니다. "
                "VIX 상승과 무관하게 신규 분할매수를 전면 잠금(권장 비중 0%)하고 현금 방어를 우선합니다."
            )
            sub_tags.append("🔒 매크로 경보로 매수 잠금 중")

    # 3순위: BUY_STEP_1~4 (🔵 분할매수 가동)
    elif (
        (macro_status == "GREEN" and (vix_num >= 20.0 or dd_num <= -10.0))
        or (macro_status == "YELLOW" and (vix_num >= 25.0 or dd_num <= -10.0))
    ):
        eff_stage = max(1, vix_buy_stage)
        vix_buy_stage = eff_stage
        tactical_action = f"BUY_STEP_{eff_stage}"
        if macro_status == "GREEN":
            position_scale = 1.0
            scale_label = "100% (정상 비중)"
            macro_ctx = "매크로 안정(GREEN)"
        else:
            position_scale = 0.5
            scale_label = "50% (주의 축소 비중)"
            macro_ctx = "매크로 주의(YELLOW, 투입규모 50% 축소)"

        action_badge = f"🔵 분할매수 {eff_stage}단 가동 ({scale_label})"
        action_color = "BLUE"
        if rsi_num <= 30.0:
            sub_tags.append("확신 강화(과매도 동반)")
        if vix_peaked_out:
            sub_tags.append(cooldown_notice)

        extra_txt = f" [{', '.join(sub_tags)}]" if sub_tags else ""
        one_line_guide = (
            f"{macro_ctx} 환경에서 시장 전술 {eff_stage}단 조건(VIX {vix_num:.1f} / S&P500 {dd_num:+.1f}%)이 충족되었습니다. "
            f"Tab 1 우량 저평가 타점 도달 종목을 권장 배수({scale_label})로 분할 집행하세요.{extra_txt}"
        )

    # 4순위: OVERHEATED_CAUTION (🟠 과열 경계 — 추격매수 금지)
    elif macro_status != "RED" and (rsi_num >= 75.0 or (vix_num < 15.0 and skew_num >= 150.0)):
        tactical_action = "OVERHEATED_CAUTION"
        position_scale = 0.0
        scale_label = "0% (추격매수 금지)"
        action_badge = "🟠 단기 과열 경계 — 추격매수 금지"
        action_color = "ORANGE"
        if rsi_num >= 75.0:
            sub_tags.append(f"S&P 500 RSI(14) 극단 과열({rsi_num:.1f}>=75)")
        if vix_num < 15.0 and skew_num >= 150.0:
            sub_tags.append(f"VIX 자만({vix_num:.1f}<15) + SKEW 꼬리위험({skew_num:.1f}>=150)")
        one_line_guide = (
            "시장 단기 과열 또는 옵션 꼬리위험 경보 구간입니다. 신규 추격매수를 금지(0%)하고 "
            "개별 종목이 기계적 대기 타점(200일선 & 볼린저 하단)에 내려올 때까지 인내하세요."
        )

    # 5순위: NORMAL_HOLD (🟢 정상 구간 — 평시 유지)
    else:
        tactical_action = "NORMAL_HOLD"
        if macro_status == "GREEN":
            position_scale = 1.0
            scale_label = "100% (개별 타점 종목 선별)"
            action_badge = "🟢 정상 구간 — 평시 보유·선별 대응"
        else:
            position_scale = 0.5
            scale_label = "50% (주의 감속 유지)"
            action_badge = "🟢/🟡 평시 유지 — 매크로 주의 감속"
        action_color = "GREEN"

        if macro_status == "YELLOW" and 20.0 <= vix_num < 25.0:
            sub_tags.append("🟡 매크로 주의 — VIX 1단(20~25) 스킵 대기")
        if -10.0 < dd_num <= -5.0:
            sub_tags.append("조정 초입 대기")
        if vix_peaked_out and vix_num >= 20.0:
            sub_tags.append(cooldown_notice)

        sub_txt = f" ({' · '.join(sub_tags)})" if sub_tags else ""
        one_line_guide = (
            f"지수 차원의 분할매수 대기 구간입니다{sub_txt}. "
            f"무리한 지수 베팅 대신 Tab 1에서 개별 이슈로 기계적 타점에 도달한 우량 저평가 종목만 선별 모니터링하세요."
        )

    # Collect active warning chips & bottom-signal chips across all 10 indicators
    active_warnings: list[str] = []
    active_bottom_signals: list[str] = []

    for card in list(macro_details.values()) + list(tactical_cards.values()):
        rl = card.get("risk_level", "GREEN")
        tone = card.get("display_tone", rl)
        # Skip marking VIX / Drawdown BLUE buy zones as warnings unless RED/YELLOW risk on Macro Gate or ORANGE overheat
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
        "one_line_guide": one_line_guide,
        "position_scale_label": scale_label,
        "sub_tags": sub_tags,
        "cooldown_notice": cooldown_notice,
        "is_buy_locked": tactical_action == "LOCK_DEFENSE",
    }

    return {
        "macro_status": macro_status,
        "macro_bottom_turn": macro_bottom_turn,
        "macro_details": macro_details,
        "tactical_action": tactical_action,
        "tactical_details": tactical_details,
        "position_scale": position_scale,
        "vix_buy_stage": vix_buy_stage,
        "vix_peaked_out": vix_peaked_out,
        "active_warnings": active_warnings,
        "active_bottom_signals": active_bottom_signals,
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
        fb["interpretation"] = f"데이터 일시 지연 ({exc})"
        return fb


def get_macro_dashboard(
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """Fetch (or load from 12h SQLite cache) the 10 official macro & market tactical indicators and evaluate priority tree."""
    cache_mgr = cache or default_cache

    if not force_refresh:
        cached = cache_mgr.get(MACRO_CACHE_KEY, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, dict) and "macro_status" in cached and "tactical_action" in cached:
            out = dict(cached)
            out["from_cache"] = True
            return out

    fred_map = _fetch_fred_series_map()
    yf_map = _fetch_yfinance_series_map()

    # Tier-1 Macro Gate (6 Indicators: Group A + Group B)
    macro_details: dict[str, dict[str, Any]] = {
        "hy_spread": _safe_eval(
            _eval_hy_spread,
            fred_map.get("hy_spread"),
            fallback_card=_delayed_card("hy_spread", "하이일드 스프레드", "[일간]", "FRED: BAMLH0A0HYM2", "A"),
        ),
        "move": _safe_eval(
            _eval_move,
            yf_map.get("^MOVE"),
            fallback_card=_delayed_card("move", "MOVE 국채변동성", "[일간]", "yfinance: ^MOVE", "A"),
        ),
        "term_premium_10y": _safe_eval(
            _eval_term_premium_10y,
            fred_map.get("term_premium_10y"),
            fallback_card=_delayed_card("term_premium_10y", "10년물 기간 프리미엄", "[일간]", "FRED: THREEFYTP10", "A"),
        ),
        "nfci": _safe_eval(
            _eval_nfci,
            fred_map.get("nfci"),
            fallback_card=_delayed_card("nfci", "시카고연준 금융상황(NFCI)", "[주간]", "FRED: NFCI", "B"),
        ),
        "sahm": _safe_eval(
            _eval_sahm_rule,
            fred_map.get("sahm_rule"),
            fallback_card=_delayed_card("sahm", "삼의 법칙 경기침체(Sahm)", "[월간]", "FRED: SAHMREALTIME", "B"),
        ),
        "inflation_cross": _safe_eval(
            _eval_inflation_cross,
            fred_map.get("ppi_final_demand"),
            fred_map.get("cpi_all"),
            fallback_card=_delayed_card("inflation_cross", "물가 압력 교차(PPI vs CPI)", "[월간]", "FRED: PPIFIS / CPIAUCSL", "B"),
        ),
    }

    # Tier-2 Market Tactical Timing (4 Indicators via yfinance)
    vix_card = _safe_eval(
        _eval_vix,
        yf_map.get("^VIX"),
        fallback_card={
            **_delayed_card("vix", "VIX 변동성 지수", "[일간]", "yfinance: ^VIX", "T"),
            "vix_stage": 0,
            "vix_peaked_out": False,
            "cooldown_note": "",
        },
    )
    dd_card = _safe_eval(
        _eval_sp500_drawdown,
        yf_map.get("^GSPC"),
        fallback_card={
            **_delayed_card("sp500_drawdown", "S&P 500 52주 고점 낙폭", "[일간]", "yfinance: ^GSPC", "T"),
            "dd_stage": 0,
        },
    )
    rsi_card = _safe_eval(
        _eval_sp500_rsi14,
        yf_map.get("^GSPC"),
        fallback_card=_delayed_card("sp500_rsi14", "S&P 500 심리 RSI(14)", "[일간]", "yfinance: ^GSPC (Wilder 14D)", "T"),
    )
    skew_card = _safe_eval(
        _eval_skew,
        yf_map.get("^SKEW"),
        vix_card.get("value"),
        fallback_card=_delayed_card("skew", "SKEW 꼬리위험 (VIX복합)", "[일간]", "yfinance: ^SKEW", "T"),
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
    """Return all 10 evaluated Tier-1 + Tier-2 indicators as a tidy DataFrame."""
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
    print("[US Value Screener] 3-Tier Official Macro Gate & Market Tactical Engine")
    print(f"Fetched At          : {live_res['fetched_at']}")
    print(f"Execution Time      : Live {dt_live:.2f}s | 12h SQLite Cache {dt_cached*1000:.1f}ms (from_cache={cached_res['from_cache']})")
    print(f"1단계 Macro Status  : {live_res['macro_status']} | 매크로 바닥 전환(macro_bottom_turn): {live_res['macro_bottom_turn']}")
    print(f"2단계 Tactical Act  : {live_res['tactical_action']} -> {td['action_badge']}")
    print(f"권장 투입 비중 배수 : position_scale={live_res['position_scale']} ({td['position_scale_label']})")
    print(f"VIX 매수 단계/피크  : stage={live_res['vix_buy_stage']} | vix_peaked_out={live_res['vix_peaked_out']}")
    print(f"한 줄 행동 지침     : {td['one_line_guide']}")
    print(f"활성 경고 칩        : {live_res['active_warnings']}")
    print(f"활성 바닥 신호 칩   : {live_res['active_bottom_signals']}")
    print("=" * 98)

    print("\n[Section 1] 1단계 매크로 게이트 (6개 공식 지표 — 그룹 A / 그룹 B):")
    for k, c in live_res["macro_details"].items():
        btm = " | 🔵 바닥신호 ON" if c["is_bottom_signal"] else ""
        print(
            f"  [그룹{c['group']}] {c['frequency']} {c['name']:<22} | {c['display_value']:<26} | "
            f"{c['delta_text']:<14} | risk={c['risk_level']:<6}{btm} ({c['as_of']})"
        )
        print(f"          └─ {c['source']} -> {c['interpretation']}")

    print("\n[Section 2] 2단계 시장 전술·타이밍 (4개 yfinance 공식 지표):")
    for k, c in td["cards"].items():
        btm = " | 🔵 매수/과매도 ON" if c["is_bottom_signal"] else ""
        print(
            f"  {c['frequency']} {c['name']:<24} | {c['display_value']:<14} | "
            f"{c['delta_text']:<12} | risk={c['risk_level']:<6} | badge={c['status_label']}{btm} ({c['as_of']})"
        )
        print(f"          └─ {c['interpretation']}")
