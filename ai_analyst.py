"""On-demand Gemini AI qualitative stock analyst with Stable-first dynamic model discovery, caching & fast fallback."""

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

from config import (
    FALLBACK_GEMINI_MODELS,
    TTL_AI_REPORT,
    TTL_DAILY_DATA,
    TTL_GEMINI_MODEL_LIST,
    get_gemini_api_key,
    get_gemini_model_override,
    normalize_ticker,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

MODEL_DISCOVERY_VERSION: int = 2
PROMPT_SCHEMA_VERSION: int = 3
AI_CACHE_PREFIX = "ai_report:v3:"
NEWS_CACHE_PREFIX = "news:yf_v1:"
MODEL_LIST_CACHE_KEY = "gemini:candidate_models:v2"

# Process-local temporary cooldown registry: model_name -> unix timestamp until which it should be skipped
_UNAVAILABLE_MODELS: dict[str, float] = {}
_COOLDOWN_PERMANENT_ERROR_SEC = 6 * 3600   # 6h skip for 404 retired models or Free-Tier `limit: 0` models
_COOLDOWN_TRANSIENT_ERROR_SEC = 5 * 60     # 5m skip for models experiencing 503 high-demand spikes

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
    "live",
    "thinking",
    "tuning",
    "customtools",
    "decision",
    "lyria",
    "gemma",
    "antigravity",
    "deep-research",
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
# 2. Stable-First Dynamic Gemini Model Discovery, Caching & Cooldown Management
# ---------------------------------------------------------------------------
def _build_genai_client(api_key: str, timeout_ms: int = 30_000) -> genai.Client:
    """Create a Google GenAI client with bounded single-attempt HTTP settings so fallback switches quickly."""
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


def _extract_version_tuple(model_name: str) -> tuple[int, int]:
    """Extract major.minor version numbers from a model identifier for sorting (e.g. '4-hydrogen' -> (4, 0), '3.8' -> (3, 8))."""
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_name.lower())
    if not m:
        return (0, 0)
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    return (major, minor)


def _mark_model_cooldown(model_name: str, duration_sec: int) -> None:
    """Temporarily mark a model as unavailable so subsequent requests skip dead/zero-quota endpoints immediately."""
    _UNAVAILABLE_MODELS[model_name] = max(
        _UNAVAILABLE_MODELS.get(model_name, 0.0),
        time.time() + duration_sec,
    )


def reset_unavailable_models() -> None:
    """Clear in-memory model cooldown registry (invoked on manual Streamlit hard refresh)."""
    _UNAVAILABLE_MODELS.clear()


def _filter_available_models(models: list[str]) -> list[str]:
    """Filter out models currently in cooldown; if all are in cooldown, return original list as safety valve."""
    now = time.time()
    expired = [m for m, until in _UNAVAILABLE_MODELS.items() if now >= until]
    for m in expired:
        _UNAVAILABLE_MODELS.pop(m, None)

    available = [m for m in models if m not in _UNAVAILABLE_MODELS]
    return available if available else list(models)


def discover_candidate_models(client: genai.Client) -> list[str]:
    """
    Dynamically inspect `client.models.list()` and rank text-capable Gemini models with a Stable-first policy:
      1. Modern Stable high-speed workhorses (`hydrogen`, standard `flash`, major >= 3) — newest version first
      2. Modern Stable `flash-lite` models (major >= 3) — newest version first
      3. Modern Stable frontier/pro models (`neon`, `carbon`, `pro`, major >= 3)
      4. Other Stable `gemini-*` text models (including legacy 2.x)
      5. Preview / Experimental / `-latest` alias models (strictly last-resort fallback)
    """
    tier_stable_fast: list[tuple[tuple[int, int, int], str]] = []
    tier_stable_lite: list[tuple[tuple[int, int, int], str]] = []
    tier_stable_pro: list[tuple[tuple[int, int, int], str]] = []
    tier_stable_other: list[tuple[tuple[int, int, int], str]] = []
    tier_preview_or_alias: list[tuple[tuple[int, int, int], str]] = []

    try:
        for m in client.models.list():
            raw_name = str(getattr(m, "name", "") or "").strip()
            if not raw_name:
                continue
            short_name = raw_name.split("models/", 1)[-1]
            low = short_name.lower()
            if not low.startswith("gemini"):
                continue
            if any(bad in low for bad in EXCLUDED_MODEL_KEYWORDS):
                continue

            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
            if actions and "generateContent" not in actions:
                continue

            major, minor = _extract_version_tuple(short_name)
            is_unstable_or_alias = any(tag in low for tag in ("preview", "exp", "latest"))
            is_lite = "lite" in low
            is_fast_workhorse = ("hydrogen" in low) or ("flash" in low and not is_lite)
            is_pro_tier = any(tag in low for tag in ("neon", "carbon", "pro"))

            if is_unstable_or_alias:
                sub_bonus = 1 if is_fast_workhorse else 0
                tier_preview_or_alias.append(((major, minor, sub_bonus), short_name))
            elif major >= 3 and is_fast_workhorse:
                # Prefer hydrogen slightly over flash only on identical (major, minor)
                sub_bonus = 1 if "hydrogen" in low else 0
                tier_stable_fast.append(((major, minor, sub_bonus), short_name))
            elif major >= 3 and is_lite:
                tier_stable_lite.append(((major, minor, 0), short_name))
            elif major >= 3 and is_pro_tier:
                sub_bonus = 2 if "neon" in low else (1 if "carbon" in low else 0)
                tier_stable_pro.append(((major, minor, sub_bonus), short_name))
            else:
                sub_bonus = 1 if (is_fast_workhorse or is_lite) else 0
                tier_stable_other.append(((major, minor, sub_bonus), short_name))
    except Exception as exc:
        logger.warning("client.models.list() failed (%s); using curated Stable fallback models.", exc)

    ordered: list[str] = []
    for bucket in (
        tier_stable_fast,
        tier_stable_lite,
        tier_stable_pro,
        tier_stable_other,
        tier_preview_or_alias,
    ):
        bucket.sort(key=lambda item: item[0], reverse=True)
        for _, name in bucket:
            if name not in ordered:
                ordered.append(name)

    # Guarantee curated Stable fallbacks if list() failed or returned partial results
    for fallback_name in FALLBACK_GEMINI_MODELS:
        if fallback_name not in ordered:
            ordered.append(fallback_name)

    return ordered


def get_candidate_models(
    client: genai.Client | None = None,
    cache: SQLiteCacheManager | None = None,
    force_refresh: bool = False,
) -> list[str]:
    """Return ordered Gemini candidate models using 12h SQLite cache, optional `GEMINI_MODEL` override, and cooldown filtering."""
    cache_mgr = cache or default_cache
    discovered: list[str] = []

    if not force_refresh:
        cached = cache_mgr.get(MODEL_LIST_CACHE_KEY, max_age_seconds=TTL_GEMINI_MODEL_LIST)
        if isinstance(cached, list) and cached:
            discovered = [str(x) for x in cached if str(x).strip()]

    if not discovered:
        if client is None:
            api_key = get_gemini_api_key()
            if api_key:
                try:
                    client = _build_genai_client(api_key, timeout_ms=10_000)
                except Exception:
                    client = None
        if client is not None:
            discovered = discover_candidate_models(client)
            if discovered:
                cache_mgr.set(MODEL_LIST_CACHE_KEY, discovered, ttl_seconds=TTL_GEMINI_MODEL_LIST)
        else:
            discovered = list(FALLBACK_GEMINI_MODELS)

    override = get_gemini_model_override()
    if override:
        merged = [override] + [m for m in discovered if m != override]
    else:
        merged = discovered

    return _filter_available_models(merged)


def get_gemini_status_summary(cache: SQLiteCacheManager | None = None) -> dict[str, Any]:
    """Return lightweight status metadata for Streamlit UI display (active primary model, mode, key status)."""
    api_key = get_gemini_api_key()
    override = get_gemini_model_override()
    if not api_key:
        return {
            "configured": False,
            "mode": "missing_key",
            "primary_model": None,
            "candidates": [],
        }

    candidates = get_candidate_models(client=None, cache=cache, force_refresh=False)
    primary = candidates[0] if candidates else (override or FALLBACK_GEMINI_MODELS[0])
    return {
        "configured": True,
        "mode": "pinned" if override else "auto_stable",
        "primary_model": primary,
        "candidates": candidates[:6],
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
        macro_status_raw = str(macro_context.get("macro_status", "GREEN"))
        macro_kr_map = {"GREEN": "안정(양호)", "YELLOW": "주의(50% 축소)", "RED": "위험(신규 매수 중단)"}
        macro_kr = macro_kr_map.get(macro_status_raw, macro_status_raw)
        action_badge = str(td.get("action_badge", "🟢 정상 구간 — 기존 보유 및 적립 유지"))
        scale_label = str(td.get("position_scale_label", "평소 예산의 100%"))
        pos_scale = macro_context.get("position_scale", 1.0)
        try:
            scale_pct = f"{float(pos_scale) * 100:.0f}%"
        except (TypeError, ValueError):
            scale_pct = "N/A"
        macro_block = (
            f"- 오늘의 투자 전략(1·2단계): {action_badge}\n"
            f"- 권장 매수 규모: {scale_label} (비율 {scale_pct})\n"
            f"- 1단계 거시경제 상태: {macro_kr} | 한 줄 안내: {td.get('one_line_guide', '')}"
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

    return f"""당신은 월스트리트 기관급 미국 대형주 가치·퀄리티 전문 애널리스트입니다.
아래 제공된 **{company} ({ticker})**의 1·2단계 거시·시장 전략, 3단계 정량 스코어카드, 단기 차트 시점 수치 및 최신 뉴스 헤드라인을 종합해 투자자를 위한 핵심 정성 진단 리포트를 **간결하고 명확한 한국어 마크다운**으로 작성하세요.
단, 응답 문장 안에 영문 내부 코드명(`NORMAL_HOLD`, `LOCK_DEFENSE` 등)은 절대 사용하지 말고, 진입 가격 기준은 항상 `목표 매수가`로 통일하여 쉬운 한국어 투자 문장으로 작성하세요.

### [1·2단계 거시경제 · 시장 타이밍 전략]
{macro_block}

### [3단계 종목 가치평가 및 목표 매수가]
- 섹터 / 산업 / 평가 기준: {sector} / {industry} ({track})
- 종합 점수: {_fmt_val(stock_row.get('Total_Score'), '점')} / 100점 (우량도 {_fmt_val(stock_row.get('Quality_Score'))}/40 | 저평가 {_fmt_val(stock_row.get('Valuation_Score'))}/40 | 목표 매수가 근접도 {_fmt_val(stock_row.get('Timing_Score'))}/20)
- 3단계 종목 분류: {raw_sig}
- 현재 주가: ${_fmt_val(stock_row.get('Close'))} (올해 수익률 {_fmt_val(stock_row.get('Perf_YTD_Pct'), '%')})
- 목표 매수가 기준: 200일 이동평균선(${_fmt_val(stock_row.get('Target_SMA200') or stock_row.get('SMA_200'))}, 이격도 {_fmt_val(stock_row.get('SMA_200_diff_pct'), '%')}) | 볼린저밴드(40,2) 하단(${_fmt_val(stock_row.get('Target_BB40_Lower') or stock_row.get('BB40_lower'))}, %B={_fmt_val(stock_row.get('BB40_pct_b'))})
- 수익성/성장성: 매출 YoY {_fmt_val(stock_row.get('Rev_YoY_Pct'), '%')} | 영업이익률 {_fmt_val(stock_row.get('Oper_Margin_Pct'), '%')} (YoY {_fmt_val(stock_row.get('OM_YoY_Diff_Pct'), '%p')}) | ROE {_fmt_val(stock_row.get('ROE_Pct'), '%')} | ROIC {_fmt_val(stock_row.get('ROIC_Pct'), '%')} | 향후 5년 EPS 성장률 추정 {_fmt_val(stock_row.get('EPS_Next_5Y_Pct'), '%')}
- 밸류에이션: 현재 PER {_fmt_val(stock_row.get('Current_PER'), 'x')} (5년 중앙값 {_fmt_val(stock_row.get('PER_5Y_Median'), 'x')}, 5년 대비 할인율 {_fmt_val(stock_row.get('PER_5Y_Discount_Pct'), '%')}) | Fwd PER {_fmt_val(stock_row.get('Fwd_PER'), 'x')} | Fwd PEG {_fmt_val(stock_row.get('Fwd_PEG'))}
{val_extra}

### [단기 차트 시점 지표 및 실적 발표 일정]
{short_block}

### [최신 뉴스 헤드라인]
{news_block}

### [작성 형식 지침 — 반드시 아래 4개 소제목으로만 간결하게 작성]
#### ① 최근 주가 조정 또는 밸류에이션 할인(할증) 핵심 원인
- 현재 주가 위치와 역사적 멀티플 대비 할인(또는 프리미엄)을 유발한 핵심 배경을 뉴스와 실적 수치 기반으로 2~3문장(불릿)으로 요약하세요.

#### ② 일시적 노이즈 vs 본업 경쟁력(경제적 해자) 훼손 여부 판별
- **[판정: 일시적 노이즈 / 중립 관찰 / 해자 훼손 우려 중 택1]** 을 첫 줄에 굵게 명시하고, 마진율·ROIC·현금흐름·산업 구조 관점에서 근거를 2~3개 불릿으로 제시하세요.

#### ③ 다음 실적 발표 핵심 체크포인트
- 분할매수 전 또는 다음 분기 어닝콜에서 반드시 확인해야 할 정량/정성 지표 3가지를 구체적으로 제시하세요.

#### ④ 단기 차트 기준 최종 매매 시점 의견
- **[최종 시점 의견: 오늘 분할 진입 검토 / 며칠 대기 / 추격 자제·일부 익절 참고 중 택1]** 을 첫 줄에 굵게 명시하고, 1·2단계 권장 매수 금액·3단계 목표 매수가 도달 여부·단기 차트 수치 5종(BB 20,2 %B, 종목 RSI, MACD, 거래량·캔들, 5·20일선)과 다음 실적 발표 일정을 근거로 2~3줄로 명확히 결론 내리세요.
"""


def _classify_gemini_error(exc: Exception) -> tuple[bool, bool, int]:
    """
    Classify a Gemini SDK exception into:
      (should_retry_same_model, should_fallback_next_model, cooldown_seconds)
    """
    msg = str(exc).lower()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    is_404 = (
        code == 404
        or "404" in msg
        or "not found" in msg
        or "no longer available" in msg
        or "not supported" in msg
    )
    is_zero_quota = "limit: 0" in msg or "limit:0" in msg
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

    if is_404 or is_zero_quota:
        # Retired model or plan-unsupported model (`limit: 0`): skip immediately and cache 6h cooldown
        return (False, True, _COOLDOWN_PERMANENT_ERROR_SEC)
    if is_429 or is_5xx:
        # Transient rate-limit or demand spike: allow brief retry, then 5m cooldown & switch model
        return (True, True, _COOLDOWN_TRANSIENT_ERROR_SEC)
    return (False, True, 0)


def analyze_stock_with_gemini(
    stock_row: dict[str, Any] | pd.Series,
    news_items: list[dict[str, str]] | None = None,
    force_refresh: bool = False,
    max_retries_per_model: int = 2,
    cache: SQLiteCacheManager | None = None,
    macro_context: dict[str, Any] | None = None,
    short_term_timing: dict[str, Any] | None = None,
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

    prompt = _build_analyst_prompt(
        row_dict,
        news_items,
        macro_context=macro_context,
        short_term_timing=short_term_timing,
    )

    try:
        client = _build_genai_client(api_key=api_key, timeout_ms=30_000)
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

    candidates = get_candidate_models(client=client, cache=cache_mgr, force_refresh=False)
    errors_log: list[str] = []
    refreshed_model_list_on_404 = False

    idx = 0
    tried_models: list[str] = []
    while idx < len(candidates) and len(tried_models) < 8:
        model_name = candidates[idx]
        idx += 1
        if model_name in tried_models:
            continue
        tried_models.append(model_name)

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
                should_retry, should_fallback, cooldown_sec = _classify_gemini_error(exc)

                if should_retry and attempt + 1 < max_retries_per_model:
                    backoff_sec = 1.0 * (2 ** attempt)
                    time.sleep(backoff_sec)
                    continue

                if cooldown_sec > 0:
                    _mark_model_cooldown(model_name, cooldown_sec)

                # If a cached model returned 404 (deprecated since last 12h cache), refresh candidate list once
                if cooldown_sec == _COOLDOWN_PERMANENT_ERROR_SEC and "404" in str(exc).lower() and not refreshed_model_list_on_404:
                    refreshed_model_list_on_404 = True
                    fresh_candidates = get_candidate_models(client=client, cache=cache_mgr, force_refresh=True)
                    for fc in fresh_candidates:
                        if fc not in candidates:
                            candidates.append(fc)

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
            f"- 시도된 모델: `{', '.join(tried_models)}`\n"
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
