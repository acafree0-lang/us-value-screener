"""Macro Market Risk traffic-light engine, bottom-cross detector, and VIX split-buy guide."""

from __future__ import annotations

import io
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from curl_cffi import requests as creq
from fredapi import Fred

from config import (
    BOFA_SSI_DEFAULT,
    BOFA_SSI_WARNING,
    CASH_ALERT_HY_SPREAD_THRESHOLD,
    CASH_ALERT_VIX_THRESHOLD,
    FRED_SERIES_IDS,
    MACRO_YF_TICKERS,
    TTL_DAILY_DATA,
    VIX_SPLIT_BUY_STAGES,
    get_fred_api_key,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

MACRO_CACHE_KEY = "macro:raw_indicators_v1"

# Standardized 4-state status tags
STATUS_SAFE = "🟢 안정"
STATUS_CAUTION = "🟡 주의"
STATUS_DANGER = "🔴 위험"
STATUS_BOTTOM = "🔵 바닥신호"

CNN_FEAR_GREED_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
UMICH_ICC_ICE_CSV_URL = "https://www.sca.isr.umich.edu/files/tbmiccice.csv"
FINRA_DIRECT_XLSX_URL = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"
FINRA_STATS_PAGE_URL = "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"


# ---------------------------------------------------------------------------
# Small Formatting & Trend Helpers
# ---------------------------------------------------------------------------
def _trend_arrow(delta: float | None, eps: float = 1e-4) -> str:
    if delta is None or pd.isna(delta):
        return "→ 보합"
    if delta > eps:
        return f"▲ 상승 ({delta:+.2f})"
    if delta < -eps:
        return f"▼ 하락 ({delta:+.2f})"
    return "→ 보합 (0.00)"


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) or np.isinf(f) else f
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 1. yfinance Fetcher (^MOVE, ^VIX, ^SKEW, ^GSPC)
# ---------------------------------------------------------------------------
def _fetch_yfinance_macro() -> dict[str, Any]:
    """Fetch 2Y daily data for ^MOVE, ^VIX, ^SKEW, and ^GSPC (including 52W High drawdown %)."""
    result: dict[str, Any] = {}
    raw = yf.download(
        MACRO_YF_TICKERS,
        period="2y",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned empty macro DataFrame")

    has_multi = isinstance(raw.columns, pd.MultiIndex)

    def _extract_ticker_df(sym: str) -> pd.DataFrame:
        if has_multi:
            if sym in raw.columns.get_level_values(0):
                return raw[sym].dropna(how="all").copy()
            if sym in raw.columns.get_level_values(-1):
                return raw.xs(sym, axis=1, level=-1).dropna(how="all").copy()
            return pd.DataFrame()
        return raw.dropna(how="all").copy()

    for sym, key_prefix in [("^MOVE", "move"), ("^VIX", "vix"), ("^SKEW", "skew")]:
        df_t = _extract_ticker_df(sym)
        if df_t.empty or "Close" not in df_t.columns:
            result[key_prefix] = {"available": False}
            continue
        closes = df_t["Close"].dropna()
        if closes.empty:
            result[key_prefix] = {"available": False}
            continue
        curr = float(closes.iloc[-1])
        prev_1d = float(closes.iloc[-2]) if len(closes) >= 2 else curr
        prev_5d = float(closes.iloc[-6]) if len(closes) >= 6 else prev_1d
        high_20d = float(closes.tail(20).max())
        result[key_prefix] = {
            "available": True,
            "value": round(curr, 2),
            "prev_1d": round(prev_1d, 2),
            "delta_1d": round(curr - prev_1d, 2),
            "delta_5d": round(curr - prev_5d, 2),
            "high_20d": round(high_20d, 2),
            "as_of": str(closes.index[-1].date()),
        }

    # S&P 500 (^GSPC) 52-week high drawdown & 200-day SMA
    gspc_df = _extract_ticker_df("^GSPC")
    if not gspc_df.empty and "Close" in gspc_df.columns:
        closes = gspc_df["Close"].dropna()
        highs = (
            gspc_df["High"].dropna()
            if "High" in gspc_df.columns and not gspc_df["High"].dropna().empty
            else closes
        )
        curr_close = float(closes.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else curr_close
        high_52w = float(max(highs.tail(252).max(), closes.tail(252).max()))
        drawdown_pct = (curr_close / high_52w - 1.0) * 100.0 if high_52w > 0 else 0.0
        sma_200 = float(closes.rolling(200, min_periods=50).mean().iloc[-1])
        sma_200_diff_pct = (curr_close / sma_200 - 1.0) * 100.0 if sma_200 > 0 else 0.0
        result["sp500"] = {
            "available": True,
            "close": round(curr_close, 2),
            "delta_1d_pct": round((curr_close / prev_close - 1.0) * 100.0, 2) if prev_close else 0.0,
            "high_52w": round(high_52w, 2),
            "drawdown_pct": round(drawdown_pct, 2),
            "sma_200": round(sma_200, 2),
            "sma_200_diff_pct": round(sma_200_diff_pct, 2),
            "as_of": str(closes.index[-1].date()),
        }
    else:
        result["sp500"] = {"available": False}

    return result


# ---------------------------------------------------------------------------
# 2. FRED + University of Michigan Fetcher
# ---------------------------------------------------------------------------
def _fetch_umich_icc_ice() -> dict[str, Any]:
    """Fetch UMich Current Economic Conditions (ICC) vs Consumer Expectations (ICE) table."""
    try:
        resp = requests.get(UMICH_ICC_ICE_CSV_URL, timeout=12)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        for col in ("ICC", "ICE", "YYYY"):
            if col not in df.columns:
                return {"available": False}
        df["ICC"] = pd.to_numeric(df["ICC"], errors="coerce")
        df["ICE"] = pd.to_numeric(df["ICE"], errors="coerce")
        df = df.dropna(subset=["ICC", "ICE"]).reset_index(drop=True)
        if len(df) < 2:
            return {"available": False}

        curr_row = df.iloc[-1]
        prev_row = df.iloc[-2]
        icc_curr, ice_curr = float(curr_row["ICC"]), float(curr_row["ICE"])
        icc_prev, ice_prev = float(prev_row["ICC"]), float(prev_row["ICE"])
        spread_curr = ice_curr - icc_curr
        spread_prev = ice_prev - icc_prev

        if spread_prev <= 0 < spread_curr:
            cross_state = "기대지수 상향 골든크로스 (기대 > 현재)"
        elif spread_prev >= 0 > spread_curr:
            cross_state = "기대지수 하향 데드크로스 (기대 < 현재)"
        elif spread_curr > 0:
            cross_state = "기대지수 우위 유지 (기대 > 현재)"
        else:
            cross_state = "현재여건 우위 / 미래기대 부진 (기대 < 현재)"

        period_str = f"{int(curr_row['YYYY'])}-{str(curr_row['Month']).strip()}"
        return {
            "available": True,
            "icc_current": round(icc_curr, 1),
            "ice_expected": round(ice_curr, 1),
            "icc_prev": round(icc_prev, 1),
            "ice_prev": round(ice_prev, 1),
            "spread_ice_minus_icc": round(spread_curr, 2),
            "prev_spread": round(spread_prev, 2),
            "cross_state": cross_state,
            "period": period_str,
        }
    except Exception as exc:
        logger.warning("UMich ICC/ICE CSV fetch failed (%s). Falling back to FRED UMCSENT only.", exc)
        return {"available": False}


def _fetch_fred_macro() -> dict[str, Any]:
    """Fetch 10Y Term Premium, HY Spread, UMich Sentiment, and PPI YoY vs CPI YoY from FRED."""
    api_key = get_fred_api_key()
    if not api_key:
        logger.warning("FRED_API_KEY is missing; skipping FRED series fetch.")
        return {"available": False, "reason": "FRED_API_KEY 미설정"}

    fred = Fred(api_key=api_key)
    out: dict[str, Any] = {"available": True}

    # 2a. 10Y Term Premium (THREEFYTP10, daily %)
    try:
        tp = fred.get_series(FRED_SERIES_IDS["term_premium_10y"], observation_start="2023-01-01").dropna()
        curr = float(tp.iloc[-1])
        prev_1d = float(tp.iloc[-2]) if len(tp) >= 2 else curr
        prev_20d = float(tp.iloc[-21]) if len(tp) >= 21 else prev_1d
        out["term_premium"] = {
            "available": True,
            "series_id": FRED_SERIES_IDS["term_premium_10y"],
            "value": round(curr, 3),
            "delta_1d": round(curr - prev_1d, 3),
            "delta_20d": round(curr - prev_20d, 3),
            "as_of": str(tp.index[-1].date()),
        }
    except Exception as exc:
        logger.warning("FRED THREEFYTP10 fetch failed: %s", exc)
        out["term_premium"] = {"available": False, "error": str(exc)}

    # 2b. High Yield Spread (BAMLH0A0HYM2, daily %)
    try:
        hy = fred.get_series(FRED_SERIES_IDS["hy_spread"], observation_start="2023-01-01").dropna()
        curr = float(hy.iloc[-1])
        prev_1d = float(hy.iloc[-2]) if len(hy) >= 2 else curr
        prev_20d = float(hy.iloc[-21]) if len(hy) >= 21 else prev_1d
        high_20d = float(hy.tail(20).max())
        out["hy_spread"] = {
            "available": True,
            "series_id": FRED_SERIES_IDS["hy_spread"],
            "value": round(curr, 2),
            "delta_1d": round(curr - prev_1d, 2),
            "delta_20d": round(curr - prev_20d, 2),
            "high_20d": round(high_20d, 2),
            "as_of": str(hy.index[-1].date()),
        }
    except Exception as exc:
        logger.warning("FRED BAMLH0A0HYM2 fetch failed: %s", exc)
        out["hy_spread"] = {"available": False, "error": str(exc)}

    # 2c. Michigan Consumer Sentiment (UMCSENT + UMich ICC/ICE components)
    umich_components = _fetch_umich_icc_ice()
    try:
        um = fred.get_series(FRED_SERIES_IDS["umich_sentiment"], observation_start="2022-01-01").dropna()
        curr = float(um.iloc[-1])
        prev_1m = float(um.iloc[-2]) if len(um) >= 2 else curr
        prev_3m = float(um.iloc[-4]) if len(um) >= 4 else prev_1m
        prev_12m = float(um.iloc[-13]) if len(um) >= 13 else prev_3m
        out["consumer_sentiment"] = {
            "available": True,
            "series_id": FRED_SERIES_IDS["umich_sentiment"],
            "umcsent": round(curr, 1),
            "delta_1m": round(curr - prev_1m, 1),
            "delta_3m": round(curr - prev_3m, 1),
            "delta_12m": round(curr - prev_12m, 1),
            "as_of": str(um.index[-1].date()),
            "components": umich_components,
        }
    except Exception as exc:
        logger.warning("FRED UMCSENT fetch failed: %s", exc)
        out["consumer_sentiment"] = {
            "available": umich_components.get("available", False),
            "components": umich_components,
            "error": str(exc),
        }

    # 2d. PPI YoY vs CPI YoY (PPIFIS fallback PPIACO vs CPIAUCSL, calendar-month aligned)
    try:
        cpi_raw = fred.get_series(FRED_SERIES_IDS["cpi_all"], observation_start="2022-01-01")
        ppi_series_used = FRED_SERIES_IDS["ppi_final_demand"]
        try:
            ppi_raw = fred.get_series(ppi_series_used, observation_start="2022-01-01")
            if ppi_raw.dropna().shape[0] < 14:
                raise ValueError("Insufficient observations in primary PPI series")
        except Exception:
            ppi_series_used = FRED_SERIES_IDS["ppi_all"]
            ppi_raw = fred.get_series(ppi_series_used, observation_start="2022-01-01")

        # Align strictly on calendar month-start grid so a single missing BLS month never shifts YoY to 13M
        cpi_ms = cpi_raw.resample("MS").last().interpolate(method="linear", limit=1)
        ppi_ms = ppi_raw.resample("MS").last().interpolate(method="linear", limit=1)

        cpi_yoy = (cpi_ms.pct_change(12) * 100.0).dropna()
        ppi_yoy = (ppi_ms.pct_change(12) * 100.0).dropna()

        latest_cpi_yoy = float(cpi_yoy.iloc[-1])
        prev_cpi_yoy = float(cpi_yoy.iloc[-2]) if len(cpi_yoy) >= 2 else latest_cpi_yoy
        latest_ppi_yoy = float(ppi_yoy.iloc[-1])
        prev_ppi_yoy = float(ppi_yoy.iloc[-2]) if len(ppi_yoy) >= 2 else latest_ppi_yoy

        curr_diff = latest_ppi_yoy - latest_cpi_yoy
        prev_diff = prev_ppi_yoy - prev_cpi_yoy

        if prev_diff <= 0 < curr_diff:
            cross_label = "PPI YoY 상향 돌파 (PPI > CPI, 마진 압박 전환)"
        elif prev_diff >= 0 > curr_diff:
            cross_label = "PPI YoY 하향 교차 (PPI < CPI, 원가 압력 완화)"
        elif curr_diff > 0:
            cross_label = "PPI > CPI 상회 유지 (생산자 원가 부담)"
        else:
            cross_label = "PPI <= CPI 하회 유지 (기업 마진 우호적)"

        out["inflation_cross"] = {
            "available": True,
            "ppi_series": ppi_series_used,
            "cpi_series": FRED_SERIES_IDS["cpi_all"],
            "ppi_yoy": round(latest_ppi_yoy, 2),
            "prev_ppi_yoy": round(prev_ppi_yoy, 2),
            "ppi_delta_1m": round(latest_ppi_yoy - prev_ppi_yoy, 2),
            "ppi_as_of": str(ppi_yoy.index[-1].date()),
            "cpi_yoy": round(latest_cpi_yoy, 2),
            "prev_cpi_yoy": round(prev_cpi_yoy, 2),
            "cpi_delta_1m": round(latest_cpi_yoy - prev_cpi_yoy, 2),
            "cpi_as_of": str(cpi_yoy.index[-1].date()),
            "spread_ppi_minus_cpi": round(curr_diff, 2),
            "prev_spread": round(prev_diff, 2),
            "cross_state": cross_label,
        }
    except Exception as exc:
        logger.warning("FRED PPI/CPI YoY fetch failed: %s", exc)
        out["inflation_cross"] = {"available": False, "error": str(exc)}

    return out


# ---------------------------------------------------------------------------
# 3. CNN Fear & Greed Fetcher
# ---------------------------------------------------------------------------
def _fetch_cnn_fear_greed() -> dict[str, Any]:
    """Fetch CNN Fear & Greed Index via dataviz JSON endpoint with fear-greed package fallback."""
    # Primary: CNN dataviz JSON endpoint using browser TLS fingerprint
    try:
        resp = creq.get(
            CNN_FEAR_GREED_URL,
            impersonate="chrome",
            headers={
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://www.cnn.com/markets/fear-and-greed",
            },
            timeout=15,
        )
        if resp.status_code == 200:
            fg = resp.json().get("fear_and_greed", {})
            score = _safe_float(fg.get("score"))
            if score is not None:
                prev_close = _safe_float(fg.get("previous_close")) or score
                prev_1w = _safe_float(fg.get("previous_1_week")) or prev_close
                prev_1m = _safe_float(fg.get("previous_1_month")) or prev_1w
                return {
                    "available": True,
                    "source": "CNN_Dataviz_JSON",
                    "score": round(score, 1),
                    "rating": str(fg.get("rating", "")).strip(),
                    "previous_close": round(prev_close, 1),
                    "previous_1_week": round(prev_1w, 1),
                    "previous_1_month": round(prev_1m, 1),
                    "delta_1d": round(score - prev_close, 1),
                    "delta_1w": round(score - prev_1w, 1),
                    "as_of": str(fg.get("timestamp", ""))[:10],
                }
    except Exception as exc:
        logger.warning("CNN dataviz endpoint failed (%s). Trying fear-greed package fallback.", exc)

    # Secondary fallback: fear-greed Python package
    try:
        import fear_greed

        fg_obj = fear_greed.get()
        score = _safe_float(getattr(fg_obj, "value", None))
        if score is not None:
            return {
                "available": True,
                "source": "fear_greed_pkg",
                "score": round(score, 1),
                "rating": str(getattr(fg_obj, "description", "")).strip(),
                "previous_close": round(score, 1),
                "previous_1_week": round(score, 1),
                "previous_1_month": round(score, 1),
                "delta_1d": 0.0,
                "delta_1w": 0.0,
                "as_of": str(getattr(fg_obj, "last_update", ""))[:10],
            }
    except Exception as exc:
        logger.warning("fear-greed fallback failed: %s", exc)

    return {"available": False, "reason": "CNN Fear & Greed 네트워크 응답 없음"}


# ---------------------------------------------------------------------------
# 4. FINRA Margin Debt Fetcher (Official Excel + Dynamic Link Discovery + Safe Fallback)
# ---------------------------------------------------------------------------
def _download_finra_excel_bytes() -> bytes | None:
    """Download official FINRA margin statistics Excel bytes with dynamic URL discovery fallback."""
    try:
        resp = creq.get(FINRA_DIRECT_XLSX_URL, impersonate="chrome", timeout=15)
        if resp.status_code == 200 and len(resp.content) > 2000:
            return resp.content
    except Exception as exc:
        logger.debug("Direct FINRA xlsx URL failed: %s", exc)

    # Fallback: parse FINRA margin-statistics webpage for the latest .xlsx link
    try:
        page = creq.get(FINRA_STATS_PAGE_URL, impersonate="chrome", timeout=15)
        if page.status_code == 200:
            match = re.search(r'href=["\']([^"\']*margin-statistics[^"\']*\.xlsx)["\']', page.text, re.I)
            if match:
                xlsx_url = match.group(1)
                if xlsx_url.startswith("/"):
                    xlsx_url = f"https://www.finra.org{xlsx_url}"
                resp2 = creq.get(xlsx_url, impersonate="chrome", timeout=15)
                if resp2.status_code == 200 and len(resp2.content) > 2000:
                    return resp2.content
    except Exception as exc:
        logger.warning("Dynamic FINRA link discovery failed: %s", exc)

    return None


def _fetch_finra_margin_debt() -> dict[str, Any]:
    """Parse FINRA Margin Debt ($M), YoY % growth, and 12-month moving Z-Score with safe fallback."""
    try:
        content = _download_finra_excel_bytes()
        if not content:
            return {"available": False, "reason": "FINRA 엑셀 다운로드 차단/실패"}

        df = pd.read_excel(io.BytesIO(content), sheet_name=0)
        if df.empty or len(df.columns) < 2:
            return {"available": False, "reason": "FINRA 엑셀 포맷 변경"}

        # Identify Year-Month column and Debit Margin column dynamically
        ym_col = df.columns[0]
        debit_candidates = [c for c in df.columns if "debit" in str(c).lower() and "margin" in str(c).lower()]
        debit_col = debit_candidates[0] if debit_candidates else df.columns[1]

        work = pd.DataFrame(
            {
                "ym_raw": df[ym_col].astype(str).str.strip(),
                "debit_m": pd.to_numeric(df[debit_col], errors="coerce"),
            }
        )
        work["dt"] = pd.to_datetime(work["ym_raw"], format="%Y-%m", errors="coerce")
        # Fallback datetime parse if format differs slightly
        mask_nat = work["dt"].isna()
        if mask_nat.any():
            work.loc[mask_nat, "dt"] = pd.to_datetime(work.loc[mask_nat, "ym_raw"], errors="coerce")

        work = work.dropna(subset=["dt", "debit_m"]).sort_values("dt", ascending=True).reset_index(drop=True)
        if len(work) < 15:
            return {"available": False, "reason": "FINRA 시계열 관측치 부족"}

        work["yoy_pct"] = (work["debit_m"] / work["debit_m"].shift(12) - 1.0) * 100.0
        work["mom_pct"] = (work["debit_m"] / work["debit_m"].shift(1) - 1.0) * 100.0
        roll_mean = work["debit_m"].rolling(12, min_periods=12).mean()
        roll_std = work["debit_m"].rolling(12, min_periods=12).std(ddof=0).replace(0, np.nan)
        work["zscore_12m"] = ((work["debit_m"] - roll_mean) / roll_std).fillna(0.0)

        curr = work.iloc[-1]
        prev = work.iloc[-2]
        debit_b = float(curr["debit_m"]) / 1000.0  # Convert $M -> $B
        yoy_curr = float(curr["yoy_pct"])
        yoy_prev = float(prev["yoy_pct"]) if pd.notna(prev["yoy_pct"]) else yoy_curr
        z_curr = float(curr["zscore_12m"])
        z_prev = float(prev["zscore_12m"]) if pd.notna(prev["zscore_12m"]) else z_curr

        return {
            "available": True,
            "period": curr["dt"].strftime("%Y-%m"),
            "debit_billions": round(debit_b, 2),
            "mom_pct": round(float(curr["mom_pct"]), 2),
            "yoy_pct": round(yoy_curr, 2),
            "prev_yoy_pct": round(yoy_prev, 2),
            "yoy_delta": round(yoy_curr - yoy_prev, 2),
            "zscore_12m": round(z_curr, 2),
            "prev_zscore_12m": round(z_prev, 2),
        }
    except Exception as exc:
        logger.warning("FINRA Margin Debt parse error (%s). Returning safe fallback.", exc)
        return {"available": False, "reason": f"FINRA 파싱 예외 ({exc})"}


# ---------------------------------------------------------------------------
# 5. Status Tagging, 5:5 Cash Alert & 4-Stage VIX Split-Buy Guide
# ---------------------------------------------------------------------------
def _evaluate_indicators(raw: dict[str, Any], bofa_ssi: float) -> list[dict[str, Any]]:
    """Classify each macro indicator into [🟢 안정 / 🟡 주의 / 🔴 위험 / 🔵 바닥신호]."""
    yf_data = raw.get("yfinance", {})
    fred_data = raw.get("fred", {})
    cnn_data = raw.get("cnn_fear_greed", {})
    finra_data = raw.get("finra_margin", {})

    cards: list[dict[str, Any]] = []

    # 1. MOVE (^MOVE)
    mv = yf_data.get("move", {})
    if mv.get("available"):
        val = mv["value"]
        if val >= 120.0:
            st, note = STATUS_DANGER, "채권 변동성 급등 (금리·유동성 발작 구간 >=120)"
        elif val >= 100.0:
            st, note = STATUS_CAUTION, "채권 변동성 경계 구간 (100~120)"
        else:
            st, note = STATUS_SAFE, "국채 변동성 안정 (<100)"
        cards.append(
            {
                "id": "move",
                "name": "채권 변동성 (MOVE)",
                "display_value": f"{val:.2f}",
                "numeric_value": val,
                "trend": _trend_arrow(mv["delta_1d"]),
                "sub_info": f"5일 변화 {mv['delta_5d']:+.2f} | 20일 고점 {mv['high_20d']:.1f}",
                "status": st,
                "interpretation": note,
                "as_of": mv["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "move",
                "name": "채권 변동성 (MOVE)",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": "데이터 미수신",
                "status": STATUS_CAUTION,
                "interpretation": "yfinance ^MOVE 응답 없음",
                "as_of": "-",
            }
        )

    # 2. VIX (^VIX)
    vx = yf_data.get("vix", {})
    if vx.get("available"):
        val = vx["value"]
        if val >= 35.0 and val <= vx["high_20d"] * 0.93:
            st, note = STATUS_BOTTOM, "패닉 피크아웃 반전 (VIX 35+ 정점 통과 바닥신호)"
        elif val >= 40.0:
            st, note = STATUS_BOTTOM, "극단적 공포 패닉 (VIX 40+ 4차 분할매수 바닥권)"
        elif val >= 25.0:
            st, note = STATUS_DANGER, "고변동성 공포 확산 (VIX >= 25, 2~3차 분할매수 구간)"
        elif val >= 20.0:
            st, note = STATUS_CAUTION, "변동성 경계 진입 (VIX 20~25, 1차 분할매수 관찰)"
        else:
            st, note = STATUS_SAFE, "변동성 안정 구간 (VIX < 20)"
        cards.append(
            {
                "id": "vix",
                "name": "주식 변동성 (VIX)",
                "display_value": f"{val:.2f}",
                "numeric_value": val,
                "trend": _trend_arrow(vx["delta_1d"]),
                "sub_info": f"5일 변화 {vx['delta_5d']:+.2f} | 20일 고점 {vx['high_20d']:.1f}",
                "status": st,
                "interpretation": note,
                "as_of": vx["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "vix",
                "name": "주식 변동성 (VIX)",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": "데이터 미수신",
                "status": STATUS_CAUTION,
                "interpretation": "yfinance ^VIX 응답 없음",
                "as_of": "-",
            }
        )

    # 3. 10Y Term Premium (THREEFYTP10)
    tp = fred_data.get("term_premium", {})
    if tp.get("available"):
        val = tp["value"]
        d20 = tp["delta_20d"]
        if val >= 1.25 or (val >= 1.0 and d20 >= 0.25):
            st, note = STATUS_DANGER, "장기 국채 기간 프리미엄 급등 (밸류에이션 할인율 압박)"
        elif val >= 0.50:
            st, note = STATUS_CAUTION, "기간 프리미엄 플러스 확대 구간 (0.50%~1.25%)"
        else:
            st, note = STATUS_SAFE, "장기 금리 기간 프리미엄 안정 (<0.50%)"
        cards.append(
            {
                "id": "term_premium_10y",
                "name": "10년물 기간 프리미엄",
                "display_value": f"{val:+.2f}%",
                "numeric_value": val,
                "trend": _trend_arrow(tp["delta_1d"], eps=0.001),
                "sub_info": f"20영업일 변화 {d20:+.2f}%p (FRED THREEFYTP10)",
                "status": st,
                "interpretation": note,
                "as_of": tp["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "term_premium_10y",
                "name": "10년물 기간 프리미엄",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": tp.get("error", "FRED 미수신"),
                "status": STATUS_CAUTION,
                "interpretation": "FRED API 확인 필요",
                "as_of": "-",
            }
        )

    # 4. High Yield Spread (BAMLH0A0HYM2)
    hy = fred_data.get("hy_spread", {})
    if hy.get("available"):
        val = hy["value"]
        d20 = hy["delta_20d"]
        if val >= 6.0 and val <= hy["high_20d"] - 0.30:
            st, note = STATUS_BOTTOM, "신용경색 정점 통과 후 스프레드 축소 전환 (바닥신호)"
        elif val >= 4.50:
            st, note = STATUS_DANGER, "기업 신용위험 급등 (HY 스프레드 >= 4.5%)"
        elif val >= CASH_ALERT_HY_SPREAD_THRESHOLD:
            st, note = STATUS_CAUTION, f"경계 임계치({CASH_ALERT_HY_SPREAD_THRESHOLD:.1f}%) 상회 — 신용 스프레드 확대 주의"
        else:
            st, note = STATUS_SAFE, "기업 회사채 신용 스프레드 안정 (<3.5%)"
        cards.append(
            {
                "id": "hy_spread",
                "name": "하이일드 스프레드",
                "display_value": f"{val:.2f}%",
                "numeric_value": val,
                "trend": _trend_arrow(hy["delta_1d"], eps=0.005),
                "sub_info": f"20영업일 변화 {d20:+.2f}%p (임계치 3.50%)",
                "status": st,
                "interpretation": note,
                "as_of": hy["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "hy_spread",
                "name": "하이일드 스프레드",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": hy.get("error", "FRED 미수신"),
                "status": STATUS_CAUTION,
                "interpretation": "FRED API 확인 필요",
                "as_of": "-",
            }
        )

    # 5. SKEW (^SKEW)
    sk = yf_data.get("skew", {})
    if sk.get("available"):
        val = sk["value"]
        if val >= 150.0:
            st, note = STATUS_DANGER, "기관 OTM 풋옵션 꼬리위험 헤지 과열 (SKEW >= 150)"
        elif val >= 135.0:
            st, note = STATUS_CAUTION, "블랙스완 하방 헤지 수요 증가 (135~150)"
        elif val < 115.0:
            st, note = STATUS_BOTTOM, "하방 풋 헤지 수요 소진 / 투매 마무리 구간 (<115)"
        else:
            st, note = STATUS_SAFE, "옵션 꼬리위험 정상 범위 (115~135)"
        cards.append(
            {
                "id": "skew",
                "name": "블랙스완 지수 (SKEW)",
                "display_value": f"{val:.2f}",
                "numeric_value": val,
                "trend": _trend_arrow(sk["delta_1d"]),
                "sub_info": f"5일 변화 {sk['delta_5d']:+.2f}",
                "status": st,
                "interpretation": note,
                "as_of": sk["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "skew",
                "name": "블랙스완 지수 (SKEW)",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": "데이터 미수신",
                "status": STATUS_CAUTION,
                "interpretation": "yfinance ^SKEW 응답 없음",
                "as_of": "-",
            }
        )

    # 6. FINRA Margin Debt (YoY % & 12M Moving Z-Score)
    if finra_data.get("available"):
        yoy = finra_data["yoy_pct"]
        z12 = finra_data["zscore_12m"]
        deb_b = finra_data["debit_billions"]
        if yoy >= 35.0 or (yoy >= 25.0 and z12 >= 1.5):
            st, note = STATUS_DANGER, "신용융자 레버리지 과열 경보 (과거 고점 버블 패턴)"
        elif yoy <= -15.0 or z12 <= -1.5:
            st, note = STATUS_BOTTOM, "신용 반대매매·디레버리징 완료 구간 (바닥신호)"
        elif yoy >= 20.0 or z12 >= 1.2:
            st, note = STATUS_CAUTION, "신용 레버리지 증가세 높음 (YoY>=20% 또는 Z>=1.2)"
        else:
            st, note = STATUS_SAFE, "신용융자 레버리지 건전/중립 범위"
        cards.append(
            {
                "id": "margin_debt",
                "name": "FINRA 마진 부채",
                "display_value": f"YoY {yoy:+.1f}% (Z {z12:+.2f})",
                "numeric_value": yoy,
                "trend": _trend_arrow(finra_data["mom_pct"]),
                "sub_info": f"잔액 ${deb_b:,.0f}B | 전월비 {finra_data['mom_pct']:+.1f}%",
                "status": st,
                "interpretation": note,
                "as_of": finra_data["period"],
            }
        )
    else:
        cards.append(
            {
                "id": "margin_debt",
                "name": "FINRA 마진 부채",
                "display_value": "N/A (예외 폴백)",
                "numeric_value": None,
                "trend": "→ 네트워크 제한",
                "sub_info": finra_data.get("reason", "수집 보류"),
                "status": STATUS_CAUTION,
                "interpretation": "FINRA 외부 접근 제한으로 안전 폴백 처리됨",
                "as_of": "-",
            }
        )

    # 7. CNN Fear & Greed Index
    if cnn_data.get("available"):
        sc = cnn_data["score"]
        rating = cnn_data["rating"]
        if sc <= 25.0:
            st, note = STATUS_BOTTOM, f"극단적 공포 ({rating}) — 역발상 분할매수 우호 구간"
        elif sc >= 75.0:
            st, note = STATUS_DANGER, f"극단적 탐욕 ({rating}) — 추격매수 자제·차익실현 점검"
        elif sc < 40.0 or sc >= 60.0:
            st, note = STATUS_CAUTION, f"심리 쏠림 구간 ({rating}, {sc:.1f}pt)"
        else:
            st, note = STATUS_SAFE, f"투자심리 중립 ({rating})"
        cards.append(
            {
                "id": "fear_greed",
                "name": "CNN 공포·탐욕 지수",
                "display_value": f"{sc:.1f} / 100",
                "numeric_value": sc,
                "trend": _trend_arrow(cnn_data["delta_1d"]),
                "sub_info": f"등급: {rating.upper()} | 1주전 대비 {cnn_data['delta_1w']:+.1f}pt",
                "status": st,
                "interpretation": note,
                "as_of": cnn_data["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "fear_greed",
                "name": "CNN 공포·탐욕 지수",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": cnn_data.get("reason", "수집 실패"),
                "status": STATUS_CAUTION,
                "interpretation": "CNN 지수 응답 대기",
                "as_of": "-",
            }
        )

    # 8. S&P 500 Drawdown from 52W High (^GSPC)
    sp = yf_data.get("sp500", {})
    if sp.get("available"):
        dd = sp["drawdown_pct"]
        if dd <= -20.0:
            st, note = STATUS_BOTTOM, "52주 고점 대비 -20% 약세장 진입 (장기 역사적 바닥 매수권)"
        elif dd <= -10.0:
            st, note = STATUS_DANGER, "고점 대비 -10%~-20% 공식 조정장 구간"
        elif dd <= -5.0:
            st, note = STATUS_CAUTION, "고점 대비 -5%~-10% 단기 가격 조정"
        else:
            st, note = STATUS_SAFE, "52주 고점 부근 상승 추세 유지 (낙폭 5% 이내)"
        cards.append(
            {
                "id": "sp500_drawdown",
                "name": "S&P 500 고점 대비 낙폭",
                "display_value": f"{dd:+.2f}%",
                "numeric_value": dd,
                "trend": _trend_arrow(sp["delta_1d_pct"]),
                "sub_info": f"현재 {sp['close']:,.1f} / 52주고점 {sp['high_52w']:,.1f} (200일선 {sp['sma_200_diff_pct']:+.1f}%)",
                "status": st,
                "interpretation": note,
                "as_of": sp["as_of"],
            }
        )
    else:
        cards.append(
            {
                "id": "sp500_drawdown",
                "name": "S&P 500 고점 대비 낙폭",
                "display_value": "N/A",
                "numeric_value": None,
                "trend": "→ 수신대기",
                "sub_info": "데이터 미수신",
                "status": STATUS_CAUTION,
                "interpretation": "yfinance ^GSPC 응답 없음",
                "as_of": "-",
            }
        )

    # 9. Michigan Consumer Sentiment & Expectations vs Current Cross
    cs = fred_data.get("consumer_sentiment", {})
    if cs.get("available"):
        um_val = cs.get("umcsent")
        comp = cs.get("components", {})
        if comp.get("available"):
            icc = comp["icc_current"]
            ice = comp["ice_expected"]
            spread = comp["spread_ice_minus_icc"]
            cross_state = comp["cross_state"]
            low_sentiment = (um_val is not None and um_val < 65.0) or icc < 60.0

            if low_sentiment and spread > 0:
                st = STATUS_BOTTOM
                note = f"{cross_state} — 저점권에서 미래 기대가 현재여건 상회 (경기 바닥 반전 신호)"
            elif spread <= -12.0 or (cs.get("delta_3m") is not None and cs["delta_3m"] <= -10.0):
                st = STATUS_DANGER
                note = f"{cross_state} — 현재 대비 미래 기대 급락 (경기침체 선행 경보)"
            elif spread < 0 or low_sentiment:
                st = STATUS_CAUTION
                note = f"{cross_state} — 소비심리 위축 구간"
            else:
                st = STATUS_SAFE
                note = f"{cross_state} — 소비심리 양호"

            disp = f"{um_val:.1f} (기대 {ice:.1f}/현재 {icc:.1f})" if um_val is not None else f"기대 {ice:.1f} / 현재 {icc:.1f}"
            sub = f"기대-현재 스프레드 {spread:+.1f}pt | {comp['period']}"
        else:
            val = float(um_val or 0.0)
            d1m = float(cs.get("delta_1m") or 0.0)
            d3m = float(cs.get("delta_3m") or 0.0)
            if val < 58.0 and d1m > 0:
                st, note = STATUS_BOTTOM, "역사적 소비심리 침체권(<58)에서 반등 시도 (바닥신호)"
            elif d3m <= -10.0:
                st, note = STATUS_DANGER, "소비자심리 3개월 급락 (-10pt 이상)"
            elif val < 65.0:
                st, note = STATUS_CAUTION, "소비자심리 부진 구간 (<65)"
            else:
                st, note = STATUS_SAFE, "소비자심리 안정 (>=65)"
            disp = f"{val:.1f}"
            sub = f"전월비 {d1m:+.1f}pt | 3개월 {d3m:+.1f}pt"

        cards.append(
            {
                "id": "consumer_sentiment",
                "name": "미시간대 소비자심리·교차",
                "display_value": disp,
                "numeric_value": um_val,
                "trend": _trend_arrow(cs.get("delta_1m")),
                "sub_info": sub,
                "status": st,
                "interpretation": note,
                "as_of": cs.get("as_of", "-"),
            }
        )

    # 10. PPI YoY vs CPI YoY Cross
    inf = fred_data.get("inflation_cross", {})
    if inf.get("available"):
        ppi_yoy = inf["ppi_yoy"]
        cpi_yoy = inf["cpi_yoy"]
        diff = inf["spread_ppi_minus_cpi"]
        prev_diff = inf["prev_spread"]
        cross_state = inf["cross_state"]

        if diff > 1.0 and ppi_yoy > 3.5:
            st = STATUS_DANGER
            note = f"{cross_state} — 원가 인플레 급등으로 기업 영업이익률 훼손 위험"
        elif prev_diff >= 0 > diff or (diff <= -1.0 and inf["ppi_delta_1m"] <= 0):
            st = STATUS_BOTTOM
            note = f"{cross_state} — 투입원가 안정화로 기업 마진 개선 우호 신호"
        elif diff > 0 or cpi_yoy >= 3.5:
            st = STATUS_CAUTION
            note = f"{cross_state} — 물가/원가 압력 잔존 주의"
        else:
            st = STATUS_SAFE
            note = f"{cross_state} — 디스인플레이션 및 기업 마진 안정"

        cards.append(
            {
                "id": "ppi_cpi_cross",
                "name": "물가 교차 (PPI vs CPI YoY)",
                "display_value": f"PPI {ppi_yoy:+.2f}% / CPI {cpi_yoy:+.2f}%",
                "numeric_value": diff,
                "trend": _trend_arrow(inf["ppi_delta_1m"]),
                "sub_info": f"스프레드(PPI-CPI) {diff:+.2f}%p | {inf['ppi_series']} vs CPIAUCSL",
                "status": st,
                "interpretation": note,
                "as_of": inf["cpi_as_of"],
            }
        )

    # 11. BofA Sell Side Indicator (Sidebar adjustable, default 55.0%)
    ssi = float(bofa_ssi)
    if ssi >= 59.0:
        ssi_st, ssi_note = STATUS_DANGER, "월가 매도측 극단적 낙관 (>=59%) — 역발상 과열 경보"
    elif ssi >= BOFA_SSI_WARNING:
        ssi_st, ssi_note = STATUS_CAUTION, f"경고 임계치({BOFA_SSI_WARNING:.1f}%) 도달 — 낙관론 확산 주의"
    elif ssi <= 51.3:
        ssi_st, ssi_note = STATUS_BOTTOM, "월가 극단적 비관 (<=51.3%) — 역발상 매수 바닥신호"
    else:
        ssi_st, ssi_note = STATUS_SAFE, f"월가 셀사이드 주식 권고 비중 중립 (<{BOFA_SSI_WARNING:.1f}%)"

    cards.append(
        {
            "id": "bofa_ssi",
            "name": "BofA 셀사이드 지표 (수동)",
            "display_value": f"{ssi:.1f}%",
            "numeric_value": ssi,
            "trend": "→ 월간 수동입력",
            "sub_info": f"경고 기준 >= {BOFA_SSI_WARNING:.1f}% (사이드바에서 조정 가능)",
            "status": ssi_st,
            "interpretation": ssi_note,
            "as_of": "수동설정",
        }
    )

    return cards


def _build_split_buy_and_alerts(raw: dict[str, Any], cards: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate the 5:5 Stock:Cash alert and 4-stage VIX/S&P500 drawdown split-buy guide."""
    yf_data = raw.get("yfinance", {})
    fred_data = raw.get("fred", {})

    vix_val = _safe_float(yf_data.get("vix", {}).get("value"))
    hy_val = _safe_float(fred_data.get("hy_spread", {}).get("value"))
    dd_val = _safe_float(yf_data.get("sp500", {}).get("drawdown_pct"))

    # 1. VIX >= 20 AND HY Spread >= 3.5% -> '주식:현금 5:5 비중 점검' alert
    cash_alert_active = bool(
        vix_val is not None
        and hy_val is not None
        and vix_val >= CASH_ALERT_VIX_THRESHOLD
        and hy_val >= CASH_ALERT_HY_SPREAD_THRESHOLD
    )

    if cash_alert_active:
        cash_alert_title = "🚨 [경보 활성] 주식:현금 5:5 비중 점검"
        cash_alert_text = (
            f"현재 VIX({vix_val:.2f} >= {CASH_ALERT_VIX_THRESHOLD:.0f})와 하이일드 스프레드"
            f"({hy_val:.2f}% >= {CASH_ALERT_HY_SPREAD_THRESHOLD:.1f}%)가 동시에 경계선을 돌파했습니다. "
            "신용 스프레드 확대가 동반된 변동성 장세이므로 무리한 레버리지를 줄이고 "
            "'주식:현금 5:5 비중 점검' 후 확보된 현금으로만 단계적 분할매수에 대응하세요."
        )
    else:
        v_str = f"{vix_val:.2f}" if vix_val is not None else "N/A"
        h_str = f"{hy_val:.2f}%" if hy_val is not None else "N/A"
        cash_alert_title = "✅ 주식:현금 5:5 비중 점검 경보 비활성"
        cash_alert_text = (
            f"현재 VIX({v_str}) 및 하이일드 스프레드({h_str})가 동시 경보 조건"
            f"(VIX >= {CASH_ALERT_VIX_THRESHOLD:.0f} & HY >= {CASH_ALERT_HY_SPREAD_THRESHOLD:.1f}%) 미만입니다."
        )

    # 2. 4-Stage VIX & S&P 500 Drawdown Split-Buy Guide (대기 / VIX 20 1차 / 25 2차 / 30 3차 / 40 4차)
    dd_str = f"{dd_val:+.2f}%" if dd_val is not None else "N/A"
    if vix_val is None:
        stage = 0
        stage_badge = "데이터 확인 중"
        deploy_pct = 0
        guide_text = "VIX 데이터를 불러오지 못해 분할매수 단계를 판정할 수 없습니다."
    elif vix_val >= VIX_SPLIT_BUY_STAGES[3]:  # >= 40
        stage = 4
        stage_badge = "4차 분할매수 (VIX 40+ 패닉 바잉)"
        deploy_pct = 100
        guide_text = (
            f"[4차 최종단계 | 현재 VIX {vix_val:.2f}, S&P 500 고점 대비 {dd_str}] "
            "역사적 시스템 위기급 극단적 투매 구간(VIX 40+)입니다. 대기 현금의 잔여 물량(누적 100%)을 "
            "실적 하향 경고가 없는 최우량 저평가 종목(🟢 타점 도달)에 적극 집행하는 구간입니다."
        )
    elif vix_val >= VIX_SPLIT_BUY_STAGES[2]:  # >= 30
        stage = 3
        stage_badge = "3차 분할매수 (VIX 30~40 공포 심화)"
        deploy_pct = 75
        guide_text = (
            f"[3차 진입단계 | 현재 VIX {vix_val:.2f}, S&P 500 고점 대비 {dd_str}] "
            "시장 공포가 본격화된 투매 구간(VIX 30+)입니다. 대기 매수 자금의 3차분(누적 70~75%)을 투입하고, "
            "최종 4차 예비탄약(25%)은 VIX 40 이상 패닉 오버슈팅을 위해 남겨두세요."
        )
    elif vix_val >= VIX_SPLIT_BUY_STAGES[1]:  # >= 25
        stage = 2
        stage_badge = "2차 분할매수 (VIX 25~30 조정 확대)"
        deploy_pct = 50
        guide_text = (
            f"[2차 진입단계 | 현재 VIX {vix_val:.2f}, S&P 500 고점 대비 {dd_str}] "
            "변동성이 한 단계 격상된 조정 구간(VIX 25+)입니다. 200일선 및 볼린저밴드(40,2) 하단에 도달한 "
            "저평가 우량주를 중심으로 대기 현금의 2차분(누적 50%) 분할매수가 유효합니다. (다음 3차 기준: VIX 30)"
        )
    elif vix_val >= VIX_SPLIT_BUY_STAGES[0]:  # >= 20
        stage = 1
        stage_badge = "1차 분할매수 (VIX 20~25 경계 진입)"
        deploy_pct = 25
        dd_context = (
            " 지수 낙폭은 아직 제한적이므로 개별 종목 기술적 타점(200일선 & BB하단) 도달 종목만 선별 접근하세요."
            if (dd_val is not None and dd_val > -7.0)
            else " 지수 조정도 함께 진행 중이므로 우량 낙폭과대주 1차 정찰병 진입에 적합합니다."
        )
        guide_text = (
            f"[1차 진입단계 | 현재 VIX {vix_val:.2f}, S&P 500 고점 대비 {dd_str}] "
            "VIX 20선을 돌파해 1차 분할매수 조건이 켜졌습니다. 대기 현금의 20~25% 이내로만 1차 분할매수를 시작하고, "
            f"추가 현금은 2차(VIX 25) · 3차(VIX 30) · 4차(VIX 40) 단계를 위해 보유하세요.{dd_context}"
        )
    else:
        stage = 0
        stage_badge = "대기 (VIX 20 미만 평시 장세)"
        deploy_pct = 0
        guide_text = (
            f"[대기 구간 | 현재 VIX {vix_val:.2f}, S&P 500 고점 대비 {dd_str}] "
            "시장 전체 변동성이 평시 수준(VIX < 20)입니다. 지수 차원의 기계적 분할매수는 대기하고, "
            "개별 종목이 고유 이슈로 200일선 및 BB(40,2) 하단에 도달한 경우에만 선별 대응하세요. "
            "(단계별 기준: 1차 VIX 20 / 2차 VIX 25 / 3차 VIX 30 / 4차 VIX 40)"
        )

    # Count status distribution across all indicators
    counts = {
        STATUS_SAFE: sum(1 for c in cards if c["status"] == STATUS_SAFE),
        STATUS_CAUTION: sum(1 for c in cards if c["status"] == STATUS_CAUTION),
        STATUS_DANGER: sum(1 for c in cards if c["status"] == STATUS_DANGER),
        STATUS_BOTTOM: sum(1 for c in cards if c["status"] == STATUS_BOTTOM),
    }

    if counts[STATUS_DANGER] >= 3 or cash_alert_active:
        overall_regime = "🔴 리스크 경계 장세 (현금 비중 확보 및 보수적 분할 접근)"
    elif counts[STATUS_BOTTOM] >= 3:
        overall_regime = "🔵 다중 바닥신호 포착 (역발상 분할매수 우호 구간)"
    elif counts[STATUS_CAUTION] + counts[STATUS_DANGER] >= 4:
        overall_regime = "🟡 혼조·주의 장세 (추격매수 자제 및 타점 대기)"
    else:
        overall_regime = "🟢 매크로 안정 장세 (우량 저평가 종목 선별 투자)"

    return {
        "overall_regime": overall_regime,
        "status_counts": counts,
        "cash_50_50_alert": {
            "active": cash_alert_active,
            "title": cash_alert_title,
            "message": cash_alert_text,
            "vix": vix_val,
            "hy_spread": hy_val,
        },
        "split_buy_guide": {
            "stage": stage,
            "stage_badge": stage_badge,
            "stages_roadmap": "대기(<20) → 1차(VIX 20) → 2차(VIX 25) → 3차(VIX 30) → 4차(VIX 40)",
            "recommended_deploy_pct": deploy_pct,
            "vix": vix_val,
            "sp500_drawdown_pct": dd_val,
            "guide_text": guide_text,
        },
    }


# ---------------------------------------------------------------------------
# Public Entry Point (12h SQLite Cached)
# ---------------------------------------------------------------------------
def get_macro_dashboard(
    bofa_ssi: float = BOFA_SSI_DEFAULT,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """Fetch (or load from 12h SQLite cache) all macro indicators and return traffic-light analysis."""
    cache_mgr = cache or default_cache
    raw_bundle: dict[str, Any] | None = None
    from_cache = False

    if not force_refresh:
        cached = cache_mgr.get(MACRO_CACHE_KEY, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, dict) and cached.get("fetched_at"):
            raw_bundle = cached
            from_cache = True

    if raw_bundle is None:
        try:
            yf_macro = _fetch_yfinance_macro()
        except Exception as exc:
            logger.warning("yfinance macro fetch failed: %s", exc)
            yf_macro = {}

        fred_macro = _fetch_fred_macro()
        cnn_fg = _fetch_cnn_fear_greed()
        finra_md = _fetch_finra_margin_debt()

        raw_bundle = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "yfinance": yf_macro,
            "fred": fred_macro,
            "cnn_fear_greed": cnn_fg,
            "finra_margin": finra_md,
        }
        cache_mgr.set(MACRO_CACHE_KEY, raw_bundle, ttl_seconds=TTL_DAILY_DATA)

    cards = _evaluate_indicators(raw_bundle, bofa_ssi=bofa_ssi)
    judgment = _build_split_buy_and_alerts(raw_bundle, cards)

    return {
        "fetched_at": raw_bundle.get("fetched_at"),
        "from_cache": from_cache,
        "bofa_ssi_input": float(bofa_ssi),
        "indicators": cards,
        "indicators_by_id": {c["id"]: c for c in cards},
        "summary": judgment,
        "raw": raw_bundle,
    }


def get_macro_dataframe(
    bofa_ssi: float = BOFA_SSI_DEFAULT,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return the evaluated macro indicator cards as a tidy DataFrame."""
    dash = get_macro_dashboard(bofa_ssi=bofa_ssi, force_refresh=force_refresh)
    return pd.DataFrame(dash["indicators"])


if __name__ == "__main__":
    t0 = time.perf_counter()
    live_dash = get_macro_dashboard(force_refresh=True)
    dt_live = time.perf_counter() - t0

    t1 = time.perf_counter()
    cached_dash = get_macro_dashboard(force_refresh=False)
    dt_cached = time.perf_counter() - t1

    summary = live_dash["summary"]
    cash_alert = summary["cash_50_50_alert"]
    split_guide = summary["split_buy_guide"]

    print("=" * 92)
    print("[US Value Screener] Macro Market Risk & Bottom-Signal Dashboard")
    print(f"Fetched At       : {live_dash['fetched_at']}")
    print(f"Execution Time   : Live {dt_live:.2f}s | 12h SQLite Cache {dt_cached*1000:.1f}ms (from_cache={cached_dash['from_cache']})")
    print(f"Overall Regime   : {summary['overall_regime']}")
    print(
        "Status Breakdown : "
        + " | ".join(f"{k}: {v}개" for k, v in summary["status_counts"].items())
    )
    print("=" * 92)

    print("\n[1] Macro Traffic-Light Indicators:")
    df_out = pd.DataFrame(live_dash["indicators"])[
        ["status", "name", "display_value", "trend", "as_of", "sub_info", "interpretation"]
    ]
    for _, row in df_out.iterrows():
        print(f"  {row['status']} | {row['name']:<22} | {row['display_value']:<28} | {row['trend']:<15} | ({row['as_of']})")
        print(f"          └─ {row['sub_info']} -> {row['interpretation']}")

    print("\n" + "-" * 92)
    print(f"[2] Portfolio 5:5 Risk Alert -> {cash_alert['title']}")
    print(f"  {cash_alert['message']}")

    print("\n" + "-" * 92)
    print(f"[3] 4-Stage VIX Split-Buy Guide -> {split_guide['stage_badge']} (권장 집행률: 대기현금의 {split_guide['recommended_deploy_pct']}%)")
    print(f"  로드맵: {split_guide['stages_roadmap']}")
    print(f"  가이드: {split_guide['guide_text']}")
    print("=" * 92)
