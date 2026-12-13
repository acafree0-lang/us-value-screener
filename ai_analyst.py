"""On-demand Gemini AI qualitative stock analyst with dynamic Flash model discovery & fallback."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

from config import TTL_AI_REPORT, TTL_DAILY_DATA, get_gemini_api_key, normalize_ticker
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

AI_CACHE_PREFIX = "ai_report:v1:"
NEWS_CACHE_PREFIX = "news:yf_v1:"

EXCLUDED_MODEL_KEYWORDS = (
    "image",
    "banana",
    "embedding",
    "tts",
    "audio",
    "veo",
    "imagen",
    "aqa",
    "vision",
    "robotics",
    "computer-use",
)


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
# 2. Dynamic Gemini Flash Model Discovery & Priority Ranking
# ---------------------------------------------------------------------------
def _extract_version_tuple(model_name: str) -> tuple[int, int]:
    """Extract major.minor version numbers from a model identifier for sorting (e.g. '3.8' -> (3, 8))."""
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_name.lower())
    if not m:
        return (0, 0)
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    return (major, minor)


def discover_candidate_models(client: genai.Client) -> list[str]:
    """Dynamically inspect `client.models.list()` and order text-capable Flash -> Flash-Lite -> Pro models."""
    tier_standard_flash: list[tuple[tuple[int, int], str]] = []
    tier_flash_lite: list[tuple[tuple[int, int], str]] = []
    tier_preview_flash: list[tuple[tuple[int, int], str]] = []
    tier_other_gemini: list[tuple[tuple[int, int], str]] = []

    try:
        for m in client.models.list():
            raw_name = str(getattr(m, "name", "") or "").strip()
            if not raw_name:
                continue
            low = raw_name.lower()
            if "gemini" not in low:
                continue
            if any(bad in low for bad in EXCLUDED_MODEL_KEYWORDS):
                continue

            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue

            short_name = raw_name.split("models/", 1)[-1]
            ver = _extract_version_tuple(short_name)
            is_flash = "flash" in low
            is_lite = "lite" in low
            is_preview = "preview" in low or "exp" in low

            if is_flash and not is_lite and not is_preview:
                tier_standard_flash.append((ver, short_name))
            elif is_flash and is_lite and not is_preview:
                tier_flash_lite.append((ver, short_name))
            elif is_flash:
                tier_preview_flash.append((ver, short_name))
            else:
                tier_other_gemini.append((ver, short_name))
    except Exception as exc:
        logger.warning("client.models.list() failed (%s); using safe fallback model candidates.", exc)

    # Sort each tier newest version first
    ordered: list[str] = []
    for bucket in (tier_standard_flash, tier_flash_lite, tier_preview_flash, tier_other_gemini):
        bucket.sort(key=lambda item: item[0], reverse=True)
        for _, name in bucket:
            if name not in ordered:
                ordered.append(name)

    # Guarantee sensible emergency fallbacks if list() failed
    for fallback_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"):
        if fallback_name not in ordered:
            ordered.append(fallback_name)

    return ordered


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
) -> str:
    ticker = stock_row.get("Ticker", "")
    company = stock_row.get("Company", ticker)
    sector = stock_row.get("Sector", "")
    industry = stock_row.get("Industry", "")
    track = stock_row.get("Track", "Standard")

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
        f"(5년 중앙값 {_fmt_val(stock_row.get('PBR_5Y_Median'), 'x')}, 할인율 {_fmt_val(stock_row.get('PBR_5Y_Discount_Pct'), '%')})"
        if track == "Financial"
        else f"- 현재 EV/EBITDA: {_fmt_val(stock_row.get('Current_EV_EBITDA'), 'x')} "
        f"(5년 중앙값 {_fmt_val(stock_row.get('EV_EBITDA_5Y_Median'), 'x')}, 할인율 {_fmt_val(stock_row.get('EV_EBITDA_5Y_Discount_Pct'), '%')})\n"
        f"- 현재 P/FCF: {_fmt_val(stock_row.get('Current_PFCF'), 'x')} (5년 중앙값 {_fmt_val(stock_row.get('PFCF_5Y_Median'), 'x')})"
    )

    return f"""당신은 월스트리트 기관급 미국 대형주 가치·퀄리티 전문 애널리스트입니다.
아래 제공된 **{company} ({ticker})**의 정량 스코어카드와 최신 뉴스 헤드라인을 바탕으로 투자자를 위한 핵심 정성 진단 리포트를 **간결하고 명확한 한국어 마크다운**으로 작성하세요.

### [종목 핵심 정량 데이터]
- 섹터 / 산업 / 트랙: {sector} / {industry} ({track} Track)
- 종합 점수: {_fmt_val(stock_row.get('Total_Score'), '점')} / 100점 (우량도 {_fmt_val(stock_row.get('Quality_Score'))}/40 | 저평가 {_fmt_val(stock_row.get('Valuation_Score'))}/40 | 차트타점 {_fmt_val(stock_row.get('Timing_Score'))}/20)
- 현재 시그널: {stock_row.get('Action_Signal', '')}
- 현재 주가: ${_fmt_val(stock_row.get('Close'))} (YTD {_fmt_val(stock_row.get('Perf_YTD_Pct'), '%')})
- 기술적 위치: 200일선(${_fmt_val(stock_row.get('SMA_200'))}, 이격도 {_fmt_val(stock_row.get('SMA_200_diff_pct'), '%')}) | 볼린저밴드(40,2) 하단(${_fmt_val(stock_row.get('BB40_lower'))}, %B={_fmt_val(stock_row.get('BB40_pct_b'))})
- 수익성/성장성: 매출 YoY {_fmt_val(stock_row.get('Rev_YoY_Pct'), '%')} | 영업이익률 {_fmt_val(stock_row.get('Oper_Margin_Pct'), '%')} (YoY {_fmt_val(stock_row.get('OM_YoY_Diff_Pct'), '%p')}) | ROE {_fmt_val(stock_row.get('ROE_Pct'), '%')} | ROIC {_fmt_val(stock_row.get('ROIC_Pct'), '%')} | 향후 5년 EPS 성장률 추정 {_fmt_val(stock_row.get('EPS_Next_5Y_Pct'), '%')}
- 밸류에이션: 현재 PER {_fmt_val(stock_row.get('Current_PER'), 'x')} (5년 중앙값 {_fmt_val(stock_row.get('PER_5Y_Median'), 'x')}, 5년 대비 할인율 {_fmt_val(stock_row.get('PER_5Y_Discount_Pct'), '%')}) | Fwd PER {_fmt_val(stock_row.get('Fwd_PER'), 'x')} | Fwd PEG {_fmt_val(stock_row.get('Fwd_PEG'))}
{val_extra}

### [최신 뉴스 헤드라인]
{news_block}

### [작성 형식 지침 — 반드시 아래 3개 소제목으로만 간결하게 작성]
#### ① 최근 주가 조정 또는 밸류에이션 할인(할증) 핵심 원인
- 현재 주가 위치와 역사적 멀티플 대비 할인(또는 프리미엄)을 유발한 핵심 배경을 뉴스와 실적 수치 기반으로 2~3문장(불릿)으로 요약하세요.

#### ② 일시적 노이즈 vs 본업 경쟁력(경제적 해자) 훼손 여부 판별
- **[판정: 일시적 노이즈 / 중립 관찰 / 해자 훼손 우려 중 택1]** 을 첫 줄에 굵게 명시하고, 마진율·ROIC·현금흐름·산업 구조 관점에서 근거를 2~3개 불릿으로 제시하세요.

#### ③ 다음 실적 발표 핵심 체크포인트
- 분할매수 전 또는 다음 분기 어닝콜에서 반드시 확인해야 할 정량/정성 지표 3가지를 구체적으로 제시하세요.
"""


def _is_retryable_or_fallback_error(exc: Exception) -> tuple[bool, bool]:
    """Return (should_retry_same_model, should_fallback_next_model) for Gemini SDK errors."""
    msg = str(exc).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    is_404 = code == 404 or "404" in msg or "not found" in msg or "not supported" in msg
    is_429 = code == 429 or "429" in msg or "resource_exhausted" in msg or "quota" in msg or "rate" in msg
    is_5xx = (isinstance(code, int) and 500 <= code < 600) or any(s in msg for s in ("500", "502", "503", "504", "unavailable", "overloaded", "deadline", "timeout"))

    if is_404:
        return (False, True)   # Immediately switch to next discovered model
    if is_429 or is_5xx:
        return (True, True)    # Exponential backoff retry, then switch to next model
    return (False, True)


def analyze_stock_with_gemini(
    stock_row: dict[str, Any] | pd.Series,
    news_items: list[dict[str, str]] | None = None,
    force_refresh: bool = False,
    max_retries_per_model: int = 2,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """Generate on-demand Korean qualitative diagnosis with dynamic model fallback and 24h SQLite caching."""
    cache_mgr = cache or default_cache
    row_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row)
    sym = normalize_ticker(str(row_dict.get("Ticker", "")))
    cache_key = f"{AI_CACHE_PREFIX}{sym}"

    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_AI_REPORT)
        if isinstance(cached, dict) and cached.get("markdown"):
            out = dict(cached)
            out["from_cache"] = True
            return out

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

    prompt = _build_analyst_prompt(row_dict, news_items)

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        return {
            "ok": False,
            "ticker": sym,
            "model_used": None,
            "from_cache": False,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "markdown": f"⚠️ **Gemini 클라이언트 초기화 실패**: `{exc}`",
            "error": str(exc),
        }

    candidates = discover_candidate_models(client)
    errors_log: list[str] = []

    for model_name in candidates[:6]:
        for attempt in range(max_retries_per_model):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.25,
                        max_output_tokens=4096,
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
                errors_log.append(f"{model_name}: empty response text")
                break
            except Exception as exc:
                err_summary = f"{model_name} (attempt {attempt + 1}): {type(exc).__name__} - {exc}"
                logger.warning("Gemini API call issue -> %s", err_summary)
                errors_log.append(err_summary)
                should_retry, should_fallback = _is_retryable_or_fallback_error(exc)
                if should_retry and attempt + 1 < max_retries_per_model:
                    backoff_sec = 1.2 * (2 ** attempt)
                    time.sleep(backoff_sec)
                    continue
                if should_fallback:
                    break
                break

    joined_errors = " | ".join(errors_log[-3:])
    return {
        "ok": False,
        "ticker": sym,
        "model_used": None,
        "from_cache": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "markdown": (
            "⚠️ **Gemini AI 분석 호출에 일시적으로 실패했습니다.**\n\n"
            f"- 시도된 모델: `{', '.join(candidates[:6])}`\n"
            f"- 오류 요약: `{joined_errors}`"
        ),
        "error": joined_errors,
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
