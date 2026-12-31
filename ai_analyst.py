"""On-demand Gemini AI qualitative stock analyst using fixed `gemini-4-neon` with transient retry & 24h caching."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

from config import (
    GEMINI_MODEL_NAME,
    TTL_AI_REPORT,
    TTL_DAILY_DATA,
    get_gemini_api_key,
    normalize_ticker,
)
from db_cache import SQLiteCacheManager, default_cache
from scorer import evaluate_stock_sell_signal, evaluate_valuation_regime
from stock_engine import compute_conservative_1y_target

logger = logging.getLogger(__name__)

AI_CACHE_PREFIX = "ai_report:v8:"
NEWS_CACHE_PREFIX = "news:yf_v1:"


def get_ai_report_cache_key(ticker: str) -> str:
    """Canonical SQLite cache key helper shared across UI and any report generator."""
    return f"{AI_CACHE_PREFIX}{normalize_ticker(ticker)}"


def get_cached_ai_report(
    ticker: str,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any] | None:
    """Retrieve a valid 24h cached Gemini AI report for `ticker` if available."""
    cache_mgr = cache or default_cache
    cached = cache_mgr.get(get_ai_report_cache_key(ticker), max_age_seconds=TTL_AI_REPORT)
    if isinstance(cached, dict) and cached.get("markdown"):
        out = dict(cached)
        out["from_cache"] = True
        return out
    return None


# ---------------------------------------------------------------------------
# 1. Recent News Fetcher (yfinance v1.x nested `content` + legacy compatible)
# ---------------------------------------------------------------------------
def fetch_ticker_news(
    ticker: str,
    max_items: int = 8,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> list[dict[str, str]]:
    """Fetch recent news headlines, summaries, publishers, dates, and URLs for `ticker` (12h cached)."""
    cache_mgr = cache or default_cache
    sym = normalize_ticker(ticker)
    cache_key = f"{NEWS_CACHE_PREFIX}{sym}"

    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, list) and cached:
            return cached[:max_items]

    parsed: list[dict[str, str]] = []
    try:
        raw_news = yf.Ticker(sym).news or []
        for item in raw_news:
            if not isinstance(item, dict):
                continue
            content = item.get("content") if isinstance(item.get("content"), dict) else item

            title = str(content.get("title") or item.get("title") or "").strip()
            if not title:
                continue

            summary = str(content.get("summary") or content.get("description") or "").strip()

            provider = content.get("provider")
            if isinstance(provider, dict):
                publisher = str(provider.get("displayName") or "").strip()
            else:
                publisher = str(item.get("publisher") or "Yahoo Finance").strip()

            url = ""
            for url_key in ("canonicalUrl", "clickThroughUrl"):
                u_obj = content.get(url_key)
                if isinstance(u_obj, dict) and u_obj.get("url"):
                    url = str(u_obj["url"]).strip()
                    break
            if not url:
                url = str(item.get("link") or "").strip()

            pub_date = str(content.get("pubDate") or content.get("displayTime") or "").strip()
            if pub_date:
                pub_date = pub_date[:16].replace("T", " ")
            elif item.get("providerPublishTime"):
                try:
                    ts = int(item["providerPublishTime"])
                    pub_date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pub_date = ""

            parsed.append(
                {
                    "title": title,
                    "summary": summary,
                    "publisher": publisher or "Market News",
                    "published_at": pub_date,
                    "url": url,
                }
            )
            if len(parsed) >= max(max_items, 10):
                break
    except Exception as exc:
        logger.warning("Failed to fetch yfinance news for %s: %s", sym, exc)

    if parsed:
        cache_mgr.set(cache_key, parsed, ttl_seconds=TTL_DAILY_DATA)
    return parsed[:max_items]


# ---------------------------------------------------------------------------
# 2. Gemini Client & Fixed Model Status Summary (`gemini-4-neon`)
# ---------------------------------------------------------------------------
def _build_genai_client(api_key: str, timeout_ms: int = 60_000) -> genai.Client:
    """Create a Google GenAI client with explicit timeout settings."""
    try:
        if hasattr(types, "HttpOptions") and hasattr(types, "HttpRetryOptions"):
            http_opts = types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            return genai.Client(api_key=api_key, http_options=http_opts)
    except Exception:
        pass
    return genai.Client(api_key=api_key)


def get_gemini_status_summary(cache: SQLiteCacheManager | None = None) -> dict[str, Any]:
    """Return lightweight status metadata for Streamlit UI display."""
    _ = cache
    api_key = get_gemini_api_key()
    if not api_key:
        return {
            "configured": False,
            "mode": "missing_key",
            "primary_model": None,
            "candidates": [],
        }

    return {
        "configured": True,
        "mode": "fixed",
        "primary_model": GEMINI_MODEL_NAME,
        "candidates": [GEMINI_MODEL_NAME],
    }


# ---------------------------------------------------------------------------
# 3. Prompt Builder & Resilient Resilient Generation with Exponential Backoff
# ---------------------------------------------------------------------------
def _fmt_val(val: Any, suffix: str = "", decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        return f"{float(val):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _build_analyst_prompt(
    stock_row: dict[str, Any],
    news_items: list[dict[str, str]],
    macro_context: dict[str, Any] | None = None,
    short_term_timing: dict[str, Any] | None = None,
    estimate_revision: dict[str, Any] | None = None,
) -> str:
    ticker = stock_row.get("Ticker", "")
    company = stock_row.get("Company", ticker)
    sector = stock_row.get("Sector", "")
    industry = stock_row.get("Industry", "")
    track = stock_row.get("Track", "Standard")
    raw_sig = str(stock_row.get("Action_Signal", "") or "").replace("타점 도달", "목표 매수가 도달").replace("타점 대기", "목표 매수가 대기")

    if news_items:
        news_lines = []
        for idx, n in enumerate(news_items[:7], start=1):
            line = f"{idx}. [{n.get('published_at', '')} | {n.get('publisher', '')}] {n.get('title', '')}"
            if n.get("summary"):
                line += f" — 요약: {n['summary'][:180]}"
            news_lines.append(line)
        news_block = "\n".join(news_lines)
    else:
        news_block = "- 최근 수집된 뉴스 헤드라인 없음 (재무/밸류에이션 지표 중심으로 분석할 것)"

    val_extra = (
        f"- 현재 PBR: {_fmt_val(stock_row.get('Current_PBR'), 'x')} "
        f"(5년 중앙값 {_fmt_val(stock_row.get('PBR_5Y_Median'), 'x')}, 5년 대비 할인율 {_fmt_val(stock_row.get('PBR_5Y_Discount_Pct'), '%')})"
        if track == "Financial"
        else f"- 현재 EV/EBITDA: {_fmt_val(stock_row.get('Current_EV_EBITDA'), 'x')} "
        f"(5년 중앙값 {_fmt_val(stock_row.get('EV_EBITDA_5Y_Median'), 'x')}, 5년 대비 할인율 {_fmt_val(stock_row.get('EV_EBITDA_5Y_Discount_Pct'), '%')})\n"
        f"- 현재 P/FCF: {_fmt_val(stock_row.get('Current_PFCF'), 'x')} (5년 중앙값 {_fmt_val(stock_row.get('PFCF_5Y_Median'), 'x')})"
    )

    # Top-down Stages 1~2 macro & market timing context
    if isinstance(macro_context, dict) and macro_context:
        td = macro_context.get("tactical_details") or {}
        macro_status_raw = str(macro_context.get("macro_status", "GREEN")).upper()
        caution_tier = str(macro_context.get("macro_caution_tier") or td.get("macro_caution_tier") or "NONE").upper()
        scout_mode = str(macro_context.get("bottom_scout_mode") or td.get("bottom_scout_mode") or "NONE").upper()
        overheat_mode = str(macro_context.get("overheated_submode") or td.get("overheated_submode") or "NONE").upper()
        t_act = str(macro_context.get("tactical_action", "NORMAL_HOLD")).upper()

        pos_scale = macro_context.get("position_scale", 1.0)
        try:
            pos_scale_f = float(pos_scale)
            scale_pct = f"{pos_scale_f * 100:.0f}%"
        except (TypeError, ValueError):
            pos_scale_f = 1.0
            scale_pct = "N/A"

        if macro_status_raw == "GREEN":
            macro_kr = "안정(양호 · 기본 비중 100%)"
        elif macro_status_raw == "YELLOW":
            if caution_tier == "MILD":
                macro_kr = "경미 주의(단일·완만 경보 · 기본 비중 85%)"
            else:
                macro_kr = "복합 주의(다중·강한 경보 · 기본 비중 60% 조절)"
        elif macro_status_raw == "RED":
            if t_act == "BOTTOM_SCOUT" and scout_mode.startswith("CONFIRMED"):
                macro_kr = "위험 구간 내 매크로 바닥 전환 확인(대바닥 분할매수 100% 개방)"
            elif t_act == "BOTTOM_SCOUT":
                macro_kr = "위험 구간 내 선행 바닥 정찰(일간 투매·피크아웃 기반 60% 선행 개방)"
            else:
                macro_kr = "위험(신규 매수 전면 중단 0%)"
        else:
            macro_kr = macro_status_raw

        tactical_extra = ""
        if t_act == "OVERHEATED_CAUTION":
            if overheat_mode == "SKEW_PARTIAL" or pos_scale_f > 0.0:
                tactical_extra = f"\n- 2단계 세부 조건: 옵션 SKEW 단독 경계(지수·과열주 추격 자제, 3단계 목표 매수가 도달 소외 우량주만 {scale_pct} 선별 허용)"
            else:
                tactical_extra = "\n- 2단계 세부 조건: S&P 500 RSI(14) 75 이상 단기 과열(신규 매수 전면 보류 0%)"
        elif t_act == "BOTTOM_SCOUT":
            if scout_mode.startswith("CONFIRMED"):
                tactical_extra = f"\n- 2단계 세부 조건: 매크로 바닥 전환 확인 동반 대바닥 분할매수(평소 예산의 {scale_pct})"
            else:
                tactical_extra = f"\n- 2단계 세부 조건: 후행 월간 지표 전환 전 선행 바닥 정찰(평소 예산의 {scale_pct} 한도)"
        elif t_act.startswith("BUY_STEP_") and pos_scale_f > 1.0:
            tactical_extra = f"\n- 2단계 세부 조건: 조정 분할매수 가속 구간(100% 초과분은 보유 대기 현금 여유분 한도 내에서만 가속 집행)"

        mkt_sell_guide = str(
            macro_context.get("market_sell_pct_guide")
            or td.get("market_sell_pct_guide")
            or "0% 매도 · 우량주 보유 유지"
        ).strip()

        action_badge = str(td.get("action_badge", "🟢 정상 구간 — 기존 보유 및 적립 유지 (100%)"))
        scale_label = str(td.get("position_scale_label", f"평소 예산의 {scale_pct}"))
        macro_block = (
            f"- 오늘의 투자 전략(1·2단계): {action_badge}\n"
            f"- 권장 매수 규모: {scale_label} (비율 {scale_pct})\n"
            f"- 시장 보유·매도 원칙: {mkt_sell_guide}\n"
            f"- 1단계 거시경제 상태: {macro_kr} | 한 줄 안내: {td.get('one_line_guide', '')}"
            f"{tactical_extra}"
        )
    else:
        macro_block = "- 1·2단계 거시·시장 전략: 별도 상위 제약 없음 (기본 매수 기준 적용)"

    # Short-term chart timing metrics & earnings D-Day
    if isinstance(short_term_timing, dict) and short_term_timing:
        ind = short_term_timing.get("indicators") or {}
        earn = short_term_timing.get("earnings") or {}
        verdict_badge = short_term_timing.get("verdict_badge", "⚪ 중립 · 대기")
        verdict_msg = short_term_timing.get("verdict_message", "")
        if earn.get("earnings_date"):
            earn_line = earn.get("short_label", str(earn.get("earnings_date")))
            if earn.get("is_imminent") and earn.get("badge_text"):
                earn_line = f"{earn_line} — {earn['badge_text']}"
        else:
            earn_line = "조회 정보 없음"

        short_block = (
            f"- 단기 시점 요약 판정: {verdict_badge} — {verdict_msg}\n"
            f"- 단기 볼린저밴드(20,2) %B: {_fmt_val(ind.get('bb20_pct_b'))} ({ind.get('bb20_zone_label', 'N/A')})\n"
            f"- 종목 RSI(14) 및 방향: {_fmt_val(ind.get('rsi14'), decimals=1)} ({ind.get('rsi_dir_label', 'N/A')})\n"
            f"- MACD(12,26,9) 히스토그램 모멘텀: {_fmt_val(ind.get('macd_hist'), decimals=4)} ({ind.get('macd_label', 'N/A')})\n"
            f"- 거래량 배수(20일 평균 대비) 및 캔들: {ind.get('vol_label', 'N/A')}\n"
            f"- 단기 이평선 위치: 5일선(${_fmt_val(ind.get('sma5'))}) · 20일선(${_fmt_val(ind.get('sma20'))}) — {ind.get('ma_position_label', 'N/A')}\n"
            f"- 다음 실적 발표 일정(D-Day): {earn_line}"
        )
    else:
        short_block = "- 단기 차트 수치: 별도 제공되지 않음"

    # Both 30-day & 90-day Price vs Consensus EPS Revision Divergence Context
    if isinstance(estimate_revision, dict) and estimate_revision.get("available"):
        v30 = estimate_revision.get("verdict_30d") or {}
        v90 = estimate_revision.get("verdict_90d") or {}
        rev_counts = estimate_revision.get("revisions_summary") or {}
        lag_warn = bool(estimate_revision.get("lag_warning", False))
        dp5 = estimate_revision.get("delta_p_5d_pct")
        p_horizon = estimate_revision.get("primary_period_label", "FY2(내년, +1y)")

        ud_list = estimate_revision.get("upgrades_downgrades") or []
        if ud_list:
            ud_lines = [
                f"  · [{u.get('date', '')}] {u.get('firm', '')}: {u.get('action', '')} ({u.get('from_grade', '-')} → {u.get('to_grade', '-')}"
                + (f", 목표가 ${u['prior_pt']:.0f}→${u['current_pt']:.0f}" if u.get("current_pt") and u.get("prior_pt") else (f", 목표가 ${u['current_pt']:.0f}" if u.get("current_pt") else ""))
                + ")"
                for u in ud_list[:5]
            ]
            ud_text = "\n" + "\n".join(ud_lines)
        else:
            ud_text = " 최근 30일 내 주요 증권사 투자의견 변경 없음"

        lag_line = (
            f"⚠️ 최근 5거래일 주가 급변동({_fmt_val(dp5, '%', 1)}) 발생 — 애널리스트 추정치 반영 시차(Lag) 주의 필요"
            if lag_warn
            else f"정상 (최근 5거래일 주가 등락 {_fmt_val(dp5, '%', 1)})"
        )
        rev_block = (
            f"- 기준 추정치 연도: {p_horizon}\n"
            f"- [30일 기준] 주가 변화율: {_fmt_val(v30.get('delta_price_pct'), '%', 1)} | 추정 EPS 변화율: {v30.get('delta_eps_display', 'N/A')} → 판정: {v30.get('label', 'N/A')}\n"
            f"- [90일 기준] 주가 변화율: {_fmt_val(v90.get('delta_price_pct'), '%', 1)} | 추정 EPS 변화율: {v90.get('delta_eps_display', 'N/A')} → 판정: {v90.get('label', 'N/A')}\n"
            f"- 최근 30일 애널리스트 EPS 수정 건수: 상향 {rev_counts.get('up30', 0)}건 / 하향 {rev_counts.get('down30', 0)}건 "
            f"(총 {rev_counts.get('tot30', 0)}건, 하향 비율 {rev_counts.get('down_ratio_pct_str', '0.0%')})\n"
            f"- 주가 급변동 반영 시차(Lag) 여부: {lag_line}\n"
            f"- 최근 30일 증권사 투자의견·목표주가 변동:{ud_text}"
        )
    elif isinstance(estimate_revision, dict) and estimate_revision.get("unit_mismatch"):
        rev_block = f"- 컨센서스 수정 추이: {estimate_revision.get('skip_reason', '듀얼 클래스 단위 불일치/미제공으로 생략')}"
    else:
        rev_block = "- 컨센서스 수정 추이: 별도 추정치 변화 데이터 미제공"

    ytd_for_prompt = stock_row.get("YTD_Return_Pct")
    if ytd_for_prompt is None or pd.isna(ytd_for_prompt):
        ytd_for_prompt = stock_row.get("Display_YTD_Pct")
    if ytd_for_prompt is None or pd.isna(ytd_for_prompt):
        ytd_for_prompt = stock_row.get("Perf_YTD_Pct")

    q_max_p = stock_row.get("Quality_Max", 40)
    v_max_p = stock_row.get("Valuation_Max", 40)
    t_max_p = stock_row.get("Timing_Max", 20)
    w_note_p = " [사용자 가중치 환산 적용]" if bool(stock_row.get("Is_Custom_Weights", False)) else ""

    dd_52w_p = stock_row.get("High_52W_Drawdown_Pct")
    if dd_52w_p is None or pd.isna(dd_52w_p):
        dd_52w_p = stock_row.get("High_52W_DD_Pct")

    # Phase 3-1: Valuation Regime & Conservative 1Y Median PER reference
    val_reg_code = str(stock_row.get("Valuation_Regime") or "").strip().upper()
    val_reg_lbl = str(stock_row.get("Valuation_Regime_Label") or "").strip()
    val_reg_rsn = str(stock_row.get("Valuation_Regime_Reason") or "").strip()
    if not val_reg_code:
        reg_eval = evaluate_valuation_regime(stock_row)
        val_reg_code = str(reg_eval.get("regime", "NORMAL")).upper()
        val_reg_lbl = str(reg_eval.get("label", "")).strip()
        val_reg_rsn = str(reg_eval.get("reason", "")).strip()

    if val_reg_code == "DERATING_CAUTION":
        regime_line = f"성장 둔화 · 멀티플 재조정 주의 — {val_reg_rsn or '과거 5년 고성장기 멀티플 착시 방지를 위해 5Y 멀티플 배점 60% 상한 적용'}"
    elif val_reg_code == "RERATING_GROWTH":
        regime_line = f"이익 고성장 · 멀티플 재평가 — {val_reg_rsn or '우량도와 이익 성장성이 뒷받침된 체질 개선 재평가 구간'}"
    else:
        regime_line = "특이 체제 변화 없음 (과거 5년·1년 멀티플 정상 비교 구간)"

    cons_target_obj = (estimate_revision or {}).get("consensus_target") if isinstance(estimate_revision, dict) else None
    cons_1y_info = compute_conservative_1y_target(cons_target_obj, stock_row)
    per_1y_txt = _fmt_val(stock_row.get("PER_1Y_Median"), "x")
    per_1y_disc_txt = _fmt_val(stock_row.get("PER_1Y_Discount_Pct"), "%")
    if cons_1y_info.get("show") and cons_1y_info.get("summary_text"):
        cons_1y_line = f"최근 1년 중앙값 PER {per_1y_txt} (1년 대비 할인율 {per_1y_disc_txt}) | {cons_1y_info['summary_text']}"
    elif cons_1y_info.get("triggered") and cons_1y_info.get("multiple_1y_applied") is not None:
        gap_1y_txt = _fmt_val(cons_1y_info.get("per_1y_gap_vs_5y_pct"), "%", 1)
        cons_1y_line = (
            f"최근 1년 중앙값 PER {per_1y_txt} (1년 대비 할인율 {per_1y_disc_txt}, 5년 중앙값 대비 {gap_1y_txt} 하락 — "
            f"보수적 참고 기준 배수 {cons_1y_info['multiple_1y_applied']:.1f}x)"
        )
    else:
        cons_1y_line = f"최근 1년 중앙값 PER {per_1y_txt} (1년 대비 할인율 {per_1y_disc_txt})"

    # Phase 3-2: Idiosyncratic Crash vs Market status
    idio_flag = bool(stock_row.get("Idiosyncratic_Shock", False))
    idio_sum_txt = str(stock_row.get("Idiosyncratic_Shock_Summary") or "").strip()
    if idio_flag:
        idio_line = (
            f"단독 급락 · 악재 확인 우선 ({idio_sum_txt or 'S&P 500 대비 개별 종목 단기 급락 감지'}) — "
            "애널리스트 실적 추정치 하향 반영까지 3~10일 시차가 있을 수 있으므로 최신 뉴스 원인과 실적 훼손 여부를 최우선 점검할 것"
        )
    else:
        idio_line = "해당 없음 (시장 지수 대비 비정상 단독 급락 미감지)"

    # Phase 4: Individual Stock 4-Stage Hold/Sell Verdict (plain Korean, zero raw enum codes)
    sell_eval = evaluate_stock_sell_signal(
        stock_row,
        macro_dash=macro_context,
        rev_data=estimate_revision,
    )
    sell_lbl_kr = str(stock_row.get("Sell_Signal_Label") or sell_eval["Sell_Signal_Label"]).strip()
    sell_pct_kr = str(stock_row.get("Sell_Pct_Guide") or sell_eval["Sell_Pct_Guide"]).strip()
    sell_rsn_kr = str(stock_row.get("Sell_Reason") or sell_eval["Sell_Reason"]).strip()
    if isinstance(estimate_revision, dict) and estimate_revision.get("available"):
        # Prefer live revision-aware evaluation when fresh `estimate_revision` is passed
        sell_lbl_kr = sell_eval["Sell_Signal_Label"]
        sell_pct_kr = sell_eval["Sell_Pct_Guide"]
        sell_rsn_kr = sell_eval["Sell_Reason"]
    sell_verdict_line = f"{sell_lbl_kr} (권장 대응: {sell_pct_kr}) — {sell_rsn_kr}"

    return f"""당신은 월스트리트 기관급 미국 대형주 가치·퀄리티 전문 애널리스트입니다.
아래 제공된 **{company} ({ticker})**의 1·2단계 거시·시장 전략, 3단계 정량 스코어카드, 단기 차트 시점 수치, 30일·90일 미래 실적 추정치 괴리 데이터 및 최신 뉴스 헤드라인을 종합해 투자자를 위한 핵심 정성 진단 리포트를 **간결하고 명확한 한국어 마크다운**으로 작성하세요.
단, 응답 문장 안에 영문 내부 코드명(`NORMAL_HOLD`, `LOCK_DEFENSE` 등)은 절대 사용하지 말고, 금융 고유명사(`Forward PER`, `EV/EBITDA`, `FCF`, `ROIC`, `ROE`, `PEG`, `RSI`, `TTM` 등)는 괄호 번역 없이 영문 그대로 표기하며, 진입 가격 기준은 항상 `목표 매수가`로 통일하여 쉬운 한국어 투자 문장으로 작성하세요.

### [1·2단계 거시경제 · 시장 타이밍 전략]
{macro_block}

### [3단계 종목 가치평가 및 목표 매수가]
- 섹터 / 산업 / 평가 기준: {sector} / {industry} ({track})
- 종합 점수: {_fmt_val(stock_row.get('Total_Score'), '점')} / 100점{w_note_p} (우량도 {_fmt_val(stock_row.get('Quality_Score'))}/{_fmt_val(q_max_p, decimals=0)} | 저평가 {_fmt_val(stock_row.get('Valuation_Score'))}/{_fmt_val(v_max_p, decimals=0)} | 목표 매수가 근접도 {_fmt_val(stock_row.get('Timing_Score'))}/{_fmt_val(t_max_p, decimals=0)})
- 3단계 종목 매수 분류: {raw_sig}
- 보유자 매도·익절 판정(4단계): {sell_verdict_line}
- 현재 주가: ${_fmt_val(stock_row.get('Close'))} (올해 수익률 {_fmt_val(ytd_for_prompt, '%')} | 52주 고점 대비 낙폭 {_fmt_val(dd_52w_p, '%')})
- 시장 대비 단독 급락 여부: {idio_line}
- 목표 매수가 기준: 200일 이동평균선(${_fmt_val(stock_row.get('Target_SMA200') or stock_row.get('SMA_200'))}, 이격도 {_fmt_val(stock_row.get('SMA_200_diff_pct'), '%')}) | 볼린저밴드(40,2) 하단(${_fmt_val(stock_row.get('Target_BB40_Lower') or stock_row.get('BB40_lower'))}, %B={_fmt_val(stock_row.get('BB40_pct_b'))})
- 수익성/성장성: 매출 YoY {_fmt_val(stock_row.get('Rev_YoY_Pct'), '%')} | 영업이익률 {_fmt_val(stock_row.get('Oper_Margin_Pct'), '%')} (YoY {_fmt_val(stock_row.get('OM_YoY_Diff_Pct'), '%p')}) | ROE {_fmt_val(stock_row.get('ROE_Pct'), '%')} | ROIC {_fmt_val(stock_row.get('ROIC_Pct'), '%')} | 향후 5년 EPS 성장률 추정 {_fmt_val(stock_row.get('EPS_Next_5Y_Pct'), '%')}
- 밸류에이션: 현재 PER {_fmt_val(stock_row.get('Current_PER'), 'x')} (5년 중앙값 {_fmt_val(stock_row.get('PER_5Y_Median'), 'x')}, 5년 대비 할인율 {_fmt_val(stock_row.get('PER_5Y_Discount_Pct'), '%')}) | Forward PER {_fmt_val(stock_row.get('Fwd_PER'), 'x')} | PEG {_fmt_val(stock_row.get('Fwd_PEG'))}
- 멀티플 체제 진단: {regime_line}
- 보수적 1년 중앙 PER 참고치: {cons_1y_line}
{val_extra}

### [단기 차트 시점 지표 및 실적 발표 일정]
{short_block}

### [30일 · 90일 주가 vs 미래 실적 추정치(EPS·투자의견) 변동]
{rev_block}

### [최신 뉴스 헤드라인]
{news_block}

### [뉴스 공포 편향 방지 — 역발상 균형 대조 원칙 (필수 준수)]
- 주가 하락·조정 구간에서는 언론 헤드라인 대부분이 자극적인 비관론으로 채워지는 특성이 있다. 뉴스의 부정적 어조를 그대로 따라가 기계적인 '관망/보류' 결론을 내리지 말 것.
- 2번(일시적 노이즈 vs 본업 경쟁력 훼손 판별)과 5번(최종 매매 시점 의견) 작성 시 반드시 **[비관 근거: 해당 악재가 향후 2~3년 FCF와 경제적 해자를 구조적으로 훼손하는 논리]**와 **[역발상·선반영 근거: 현재 52주 고점 대비 낙폭, 5Y/1Y 멀티플 할인율, 추정 EPS 유지 여부에 비추어 악재가 이미 주가에 과도하게 반영되었을 논리]**를 1:1로 균형 있게 대조한 뒤, 1·2단계 권장 예산 및 단기 차트 지표와 결합해 구체적인 행동 의견을 제시할 것.

### [작성 형식 지침 — 반드시 아래 5개 소제목으로만 간결하게 작성]
#### ① 최근 주가 조정 또는 밸류에이션 할인(할증) 핵심 원인
- 현재 주가 위치와 역사적 멀티플 대비 할인(또는 프리미엄)을 유발한 핵심 배경을 뉴스와 실적 수치·멀티플 체제 진단 기반으로 2~3문장(불릿)으로 요약하세요.

#### ② 일시적 노이즈 vs 본업 경쟁력(경제적 해자) 훼손 여부 판별
- **[판정: 일시적 노이즈 / 중립 관찰 / 해자 훼손 우려 중 택1]** 을 첫 줄에 굵게 명시하세요.
- 이어서 **[비관 근거]**(향후 2~3년 FCF 및 경제적 해자의 구조적 훼손 가능성)와 **[역발상·선반영 근거]**(현재 52주 고점 대비 낙폭, 5Y·1Y 멀티플 할인율, 추정 EPS 유지 여부에 비추어 악재가 이미 주가에 과도하게 반영되었을 논리)를 1:1로 균형 있게 대조해 제시하세요.

#### ③ 📉 주가 급등락 vs 미래 실적 추정치 정합성 진단
- **30일 및 90일** 두 기간의 주가 등락률과 애널리스트 EPS 추정치 변화율·상하향 건수·최근 증권사 투자의견(및 단독 급락·반영 시차 여부)을 함께 아울러, 현재 주가 움직임이 실적 추정치와 부합하는지 과도한 괴리(과매도 기회 또는 멀티플 과열/컨센서스 악화)인지 2~3줄로 명확히 진단하세요.

#### ④ 다음 실적 발표 핵심 체크포인트
- 분할매수 전 또는 다음 분기 어닝콜에서 반드시 확인해야 할 정량/정성 지표 3가지를 구체적으로 제시하세요.

#### ⑤ 단기 차트 기준 최종 매매 시점 의견
- **[최종 시점 의견: 오늘 분할 진입 검토 / 며칠 대기 / 추격 자제·일부 익절 참고 중 택1]** 을 첫 줄에 굵게 명시하세요.
- 앞서 대조한 **[비관 근거] vs [역발상·선반영 근거]**의 경중을 1·2단계 권장 매수 금액·3단계 목표 매수가 도달 여부·보수적 1년 중앙 PER 눈높이·단기 차트 수치 5종 및 다음 실적 발표 일정과 결합하여 기계적 보류가 아닌 구체적인 행동 의견을 2~3줄로 결론 내리세요.

※ 필수 작성 원칙: ①~⑤번 모든 섹션을 빠짐없이 끝까지 작성하되 각 항목은 핵심 위주(2~4줄)로 간결하게 완결할 것 (중간 문장 끊김이나 섹션 생략 절대 금지).
"""


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Return True if a Gemini SDK exception represents a transient rate-limit (429) or server/timeout (5xx) error."""
    msg = str(exc).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    is_429 = (
        code == 429
        or "429" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate" in msg
    )
    is_5xx = (isinstance(code, int) and 500 <= code < 600) or any(
        s in msg
        for s in ("500", "502", "503", "504", "unavailable", "overloaded", "high demand", "deadline", "timeout")
    )
    return bool(is_429 or is_5xx)


def analyze_stock_with_gemini(
    stock_row: dict[str, Any] | pd.Series,
    news_items: list[dict[str, str]] | None = None,
    force_refresh: bool = False,
    max_retries: int = 2,
    cache: SQLiteCacheManager | None = None,
    macro_context: dict[str, Any] | None = None,
    short_term_timing: dict[str, Any] | None = None,
    estimate_revision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate on-demand Korean qualitative diagnosis using fixed `gemini-4-neon` with transient retry & 24h caching."""
    cache_mgr = cache or default_cache
    row_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row)
    sym = normalize_ticker(str(row_dict.get("Ticker", "")))
    cache_key = get_ai_report_cache_key(sym)

    if not force_refresh:
        cached = get_cached_ai_report(sym, cache=cache_mgr)
        if cached is not None:
            return cached

    api_key = get_gemini_api_key()
    if not api_key:
        return {
            "ok": False,
            "ticker": sym,
            "model_used": None,
            "from_cache": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "markdown": "⚠️ **GEMINI_API_KEY가 설정되지 않았습니다.** `.env` 파일 또는 Streamlit `secrets`에 `GEMINI_API_KEY`를 입력한 뒤 다시 시도해 주세요.",
            "error": "Missing GEMINI_API_KEY",
        }

    if news_items is None:
        news_items = fetch_ticker_news(sym, max_items=7, force_refresh=force_refresh, cache=cache_mgr)

    prompt = _build_analyst_prompt(
        row_dict,
        news_items,
        macro_context=macro_context,
        short_term_timing=short_term_timing,
        estimate_revision=estimate_revision,
    )

    try:
        client = _build_genai_client(api_key=api_key, timeout_ms=90_000)
    except Exception as exc:
        return {
            "ok": False,
            "ticker": sym,
            "model_used": GEMINI_MODEL_NAME,
            "from_cache": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "markdown": f"⚠️ **Gemini 클라이언트 초기화 실패**: `{exc}`",
            "error": str(exc),
        }

    model_name = GEMINI_MODEL_NAME
    last_error = ""

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.25,
                    max_output_tokens=8192,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                payload = {
                    "ok": True,
                    "ticker": sym,
                    "model_used": model_name,
                    "from_cache": False,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "news_count": len(news_items),
                    "markdown": text,
                }
                cache_mgr.set(cache_key, payload, ttl_seconds=TTL_AI_REPORT)
                return payload
            last_error = f"{model_name}: empty response text"
            break
        except Exception as exc:
            last_error = f"{model_name} (attempt {attempt + 1}): {type(exc).__name__} - {exc}"
            logger.warning("Gemini API call issue -> %s", last_error)
            if _is_transient_gemini_error(exc) and attempt < max_retries:
                backoff_sec = 1.0 * (2 ** attempt)
                time.sleep(backoff_sec)
                continue
            break

    return {
        "ok": False,
        "ticker": sym,
        "model_used": model_name,
        "from_cache": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "markdown": (
            "⚠️ **Gemini AI 분석 호출에 실패했습니다.**\n\n"
            f"- 사용 모델: `{model_name}`\n"
            f"- 오류 요약: `{last_error}`"
        ),
        "error": last_error,
    }


if __name__ == "__main__":
    from scorer import score_universe
    from stock_engine import build_universe_dataset
    from universe import build_universe

    _, u_df = build_universe(force_refresh=False)
    m_df, _ = build_universe_dataset(u_df, force_refresh=False)
    s_df = score_universe(m_df)

    sample_row = s_df.iloc[0]
    sym_test = sample_row["Ticker"]
    news_list = fetch_ticker_news(sym_test, max_items=5)
    print(f"[ai_analyst] News fetched for {sym_test}: {len(news_list)} items")
    for n in news_list[:3]:
        print(f"  - ({n['published_at']} | {n['publisher']}) {n['title']}")

    t0 = time.perf_counter()
    res_live = analyze_stock_with_gemini(sample_row, news_items=news_list, force_refresh=True)
    dt_live = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_cached = analyze_stock_with_gemini(sample_row, force_refresh=False)
    dt_cached = time.perf_counter() - t1

    print(
        f"\n[ai_analyst] ok={res_live['ok']} | model={res_live['model_used']} | "
        f"Live={dt_live:.2f}s | 24h Cache={dt_cached*1000:.1f}ms (from_cache={res_cached['from_cache']})"
    )
    print("-" * 88)
    print(res_live["markdown"])
