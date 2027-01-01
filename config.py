"""Central configuration, constants, environment loader, and fallback universe definitions."""

from __future__ import annotations

import functools
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths & Environment Loading (.env + Streamlit st.secrets compatible)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
ENV_PATH: Path = BASE_DIR / ".env"
CACHE_DB_PATH: Path = BASE_DIR / "screener_cache.db"

if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)


_PLACEHOLDER_EXACT: set[str] = {
    "your_fred_api_key_here",
    "your_gemini_api_key_here",
    "your_email@example.com",
    "your name your_email@example.com",
    "ghp_your_github_personal_access_token_here",
}


def _clean_secret_value(raw_val: Any) -> str | None:
    """Strip quotes/whitespace and reject `.env.example` placeholder strings."""
    if raw_val is None or isinstance(raw_val, Mapping):
        return None
    cleaned = str(raw_val).strip().strip("\"'").strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if (
        low in _PLACEHOLDER_EXACT
        or low.startswith("your_")
        or low.startswith("ghp_your_")
        or "your_email@example.com" in low
        or (low.startswith("your ") and "example.com" in low)
        or (low.endswith("_here") and "your_" in low)
    ):
        return None
    return cleaned


def get_secret(key: str, default: str | None = None) -> str | None:
    """Retrieve secret from environment variables (.env) first, then Streamlit st.secrets (top-level or nested)."""
    env_clean = _clean_secret_value(os.getenv(key))
    if env_clean is not None:
        return env_clean

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None:
            # 1) Top-level key in Streamlit Cloud Secrets (recommended)
            if key in secrets:
                top_clean = _clean_secret_value(secrets[key])
                if top_clean is not None:
                    return top_clean
            # 2) Nested TOML section fallback (e.g., [api_keys] / [secrets])
            for section_val in secrets.values():
                if isinstance(section_val, Mapping) and key in section_val:
                    nested_clean = _clean_secret_value(section_val[key])
                    if nested_clean is not None:
                        return nested_clean
    except Exception:
        # Outside `streamlit run` or when secrets.toml does not exist
        pass

    return default


def get_fred_api_key() -> str | None:
    return get_secret("FRED_API_KEY")


def get_gemini_api_key() -> str | None:
    return get_secret("GEMINI_API_KEY")


def get_edgar_identity() -> str | None:
    return get_secret("EDGAR_IDENTITY")


DEFAULT_GITHUB_REPO: str = "acafree0-lang/us-value-screener"
ESTIMATE_HISTORY_BRANCH: str = "data-history"
ESTIMATE_HISTORY_CSV_RELPATH: str = "data/estimate_snapshots.csv"
WATCHLIST_JSON_RELPATH: str = "data/watchlist.json"
MAX_WATCHLIST_MEMO_LEN: int = 120

# Built-in zero-PIN family profiles: (user_id, display_label)
DEFAULT_FAMILY_PROFILES: list[tuple[str, str]] = [
    ("default", "본인"),
    ("bg", "BG"),
    ("sm", "SM"),
]


def sanitize_profile_id(raw_id: Any, fallback: str = "default") -> str:
    """Normalize profile `user_id` to lowercase `[a-z0-9_-]` (case-insensitive: `'BG'` -> `'bg'`)."""
    if raw_id is None:
        return fallback
    cleaned = re.sub(r"[^a-z0-9_-]", "", str(raw_id).strip().strip("\"'").lower())
    return cleaned if cleaned else fallback


def _parse_family_profiles_raw(raw_obj: Any) -> list[tuple[str, str]]:
    """Parse `FAMILY_PROFILES` from string `'default:본인,bg:BG,sm:SM'`, Mapping, or list."""
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()

    if isinstance(raw_obj, Mapping):
        items = [(str(k), str(v)) for k, v in raw_obj.items()]
    elif isinstance(raw_obj, (list, tuple)):
        items = []
        for entry in raw_obj:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                items.append((str(entry[0]), str(entry[1])))
            elif isinstance(entry, str) and ":" in entry:
                uid_part, lbl_part = entry.split(":", 1)
                items.append((uid_part, lbl_part))
    elif isinstance(raw_obj, str):
        items = []
        for token in raw_obj.split(","):
            tok = token.strip()
            if not tok:
                continue
            if ":" in tok:
                uid_part, lbl_part = tok.split(":", 1)
                items.append((uid_part, lbl_part))
            else:
                items.append((tok, tok))
    else:
        items = []

    for raw_uid, raw_lbl in items:
        uid = sanitize_profile_id(raw_uid, fallback="")
        lbl = str(raw_lbl or "").strip() or uid.upper()
        if uid and uid not in seen:
            seen.add(uid)
            parsed.append((uid, lbl))
    return parsed


def get_family_profiles() -> list[tuple[str, str]]:
    """Return configured `(user_id, label)` family profiles, defaulting to `본인 / BG / SM`."""
    env_raw = _clean_secret_value(os.getenv("FAMILY_PROFILES"))
    if env_raw:
        parsed_env = _parse_family_profiles_raw(env_raw)
        if parsed_env:
            return parsed_env

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and "FAMILY_PROFILES" in secrets:
            sec_obj = secrets["FAMILY_PROFILES"]
            if isinstance(sec_obj, Mapping) or isinstance(sec_obj, (list, tuple)):
                parsed_sec = _parse_family_profiles_raw(sec_obj)
                if parsed_sec:
                    return parsed_sec
            else:
                sec_str = _clean_secret_value(sec_obj)
                if sec_str:
                    parsed_sec = _parse_family_profiles_raw(sec_str)
                    if parsed_sec:
                        return parsed_sec
    except Exception:
        pass

    return list(DEFAULT_FAMILY_PROFILES)


def resolve_profile(
    raw_user: Any,
    profiles: list[tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Match `raw_user` case-insensitively to `(user_id, label)`, falling back to `('default', '본인')`."""
    prof_list = profiles if profiles else get_family_profiles()
    if not prof_list:
        prof_list = list(DEFAULT_FAMILY_PROFILES)

    cand_raw = str(raw_user or "").strip()
    if cand_raw:
        cand_uid = sanitize_profile_id(cand_raw, fallback="")
        for pid, plabel in prof_list:
            if cand_uid and pid == cand_uid:
                return pid, plabel
        cand_low = cand_raw.lower()
        for pid, plabel in prof_list:
            if plabel.strip().lower() == cand_low:
                return pid, plabel

    for pid, plabel in prof_list:
        if pid == "default":
            return pid, plabel
    return prof_list[0]


def normalize_github_repo(raw_repo: str | None) -> str:
    """Normalize `owner/repo` from full HTTPS/SSH GitHub URLs, `.git` suffixes, or surrounding whitespace."""
    if not raw_repo:
        return ""
    s = str(raw_repo).strip().strip("\"'").strip()
    if not s:
        return ""

    # Handle SSH remotes like `git@github.com:owner/repo.git`
    ssh_match = re.match(r"^git@[^:]+:([^\s]+)$", s, flags=re.IGNORECASE)
    if ssh_match:
        s = ssh_match.group(1)
    else:
        # Handle HTTPS/HTTP or bare domain prefixes like `https://github.com/owner/repo.git`
        s = re.sub(r"^https?://[^/]+/", "", s, flags=re.IGNORECASE)
        s = re.sub(r"^github\.com[:/]", "", s, flags=re.IGNORECASE)

    s = s.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    if s.lower().endswith(".git"):
        s = s[:-4].strip("/")

    parts = [p.strip() for p in s.split("/") if p.strip()]
    if len(parts) >= 2:
        owner, repo = parts[0], parts[1]
        if re.fullmatch(r"[A-Za-z0-9_.-]+", owner) and re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
            return f"{owner}/{repo}"
    return ""


@functools.lru_cache(maxsize=1)
def _detect_git_origin_repo() -> str:
    """Attempt to infer `owner/repo` from local `git remote get-url origin`."""
    try:
        res = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            parsed = normalize_github_repo(res.stdout)
            if parsed:
                return parsed
    except Exception:
        pass
    return ""


def get_github_repo() -> str:
    """Retrieve normalized target GitHub repository ('owner/repo') from `.env` / `st.secrets` or git origin."""
    configured = normalize_github_repo(get_secret("GITHUB_REPO"))
    if configured:
        return configured
    detected = _detect_git_origin_repo()
    if detected:
        return detected
    return DEFAULT_GITHUB_REPO


def get_github_token() -> str | None:
    """Retrieve optional GitHub Personal Access Token from `.env` or `st.secrets`."""
    tok = get_secret("GITHUB_TOKEN")
    if not tok:
        return None
    cleaned = tok.strip().strip("\"'").strip()
    if not cleaned or cleaned.lower().startswith("your_") or cleaned.lower().startswith("ghp_your_"):
        return None
    return cleaned


# ---------------------------------------------------------------------------
# SQLite Cache TTLs (in seconds)
# ---------------------------------------------------------------------------
TTL_QUARTERLY_FINANCIALS: int = 7 * 24 * 3600  # 7 days (SEC EDGAR / yfinance quarterly statements)
TTL_DAILY_DATA: int = 12 * 3600                # 12 hours (Prices, Finviz snapshots, Universe, Macro)
TTL_AI_REPORT: int = 24 * 3600                 # 24 hours (On-demand Gemini qualitative diagnosis)

# Fixed Gemini model for qualitative analysis
GEMINI_MODEL_NAME: str = "gemini-4-neon"

# ---------------------------------------------------------------------------
# Ticker Normalization & Track Classification Rules
# ---------------------------------------------------------------------------
# Consolidate dual-class shares of the same company into a single liquid primary ticker
DUAL_CLASS_TICKER_MAP: dict[str, str] = {
    "GOOG": "GOOGL",
}

# Payment networks sit in Financial/Credit Services in Finviz/GICS,
# but SPEC.md explicitly forces them into the Standard Track.
STANDARD_TRACK_EXCEPTIONS: set[str] = {
    "V",
    "MA",
}

PURE_FINANCIAL_TICKERS: set[str] = {
    "JPM",
    "BAC",
    "WFC",
    "BRK-B",
    "MS",
    "GS",
    "AXP",
    "BLK",
    "SPGI",
    "C",
    "SCHW",
    "CB",
    "PGR",
    "MMC",
    "ICE",
    "CME",
    "BX",
    "KKR",
    "USB",
    "PNC",
    "MCO",
    "AON",
    "AJG",
}

PURE_FINANCIAL_SECTORS: set[str] = {
    "Financial",
    "Financial Services",
    "Financials",
}

PURE_FINANCIAL_INDUSTRY_KEYWORDS: tuple[str, ...] = (
    "bank",
    "insurance",
    "asset management",
    "capital markets",
    "credit services",
    "diversified financial",
    "financial conglomerates",
    "financial data",
    "brokerage",
)

# Common ADR / foreign filers that may lack standard US 10-Q/10-K XBRL rows in edgartools
ADR_FOREIGN_FALLBACK_TICKERS: set[str] = {
    "ASML",
    "AZN",
    "ARM",
    "PDD",
    "LIN",
    "TSM",
    "NVO",
    "SAP",
    "SHEL",
    "SHOP",
    "MELI",
    "SPOT",
}


def normalize_ticker(ticker: str) -> str:
    """Normalize ticker symbol across Finviz, SEC EDGAR, and yfinance (e.g. BRK.B -> BRK-B, GOOG -> GOOGL)."""
    if not ticker:
        return ""
    cleaned = str(ticker).strip().upper().replace(".", "-").replace("/", "-")
    return DUAL_CLASS_TICKER_MAP.get(cleaned, cleaned)


def is_financial_track(ticker: str, sector: str | None = None, industry: str | None = None) -> bool:
    """Determine whether a stock belongs to the Pure Financial Track (False -> Standard Track)."""
    norm_ticker = normalize_ticker(ticker)
    if norm_ticker in STANDARD_TRACK_EXCEPTIONS:
        return False
    if norm_ticker in PURE_FINANCIAL_TICKERS:
        return True

    sec = (sector or "").strip()
    ind = (industry or "").strip().lower()
    if sec in PURE_FINANCIAL_SECTORS:
        if not ind:
            return True
        return any(keyword in ind for keyword in PURE_FINANCIAL_INDUSTRY_KEYWORDS)
    return False


# ---------------------------------------------------------------------------
# 100-Point Two-Track Scoring Weights & Thresholds (SPEC.md Section 4)
# ---------------------------------------------------------------------------
DEFAULT_CATEGORY_WEIGHTS: dict[str, int] = {
    "quality": 40,
    "valuation": 40,
    "timing": 20,
}

# NOTE: The sub-weight dictionaries below serve as the canonical specification reference
# matching the continuous piecewise interpolation caps implemented in `scorer.py` (SPEC.md Section 4).
# Update `scorer.py` interpolation functions in tandem if sub-item point allocations ever change.
# 1. Quality & Earnings Trend (40 pts total)
STANDARD_QUALITY_WEIGHTS: dict[str, int] = {
    "sector_margin_advantage": 6,   # Sector-relative Gross & Operating Margin advantage
    "roic_roe": 6,                  # ROIC >= 12% & ROE >= 15%
    "revenue_yoy": 4,               # TTM Revenue YoY > 0
    "margin_expansion": 4,          # Gross/Operating Margin YoY stable or expanding
    "fcf_ebitda_growth": 4,         # FCF > 0 & EBITDA/FCF YoY growing
    "eps_next_5y": 5,               # Next 5Y EPS Est Growth >= 10%
    "fwd_eps_trend": 5,             # Forward EPS estimate trend / Fwd EPS > TTM EPS
    "debt_liquidity": 3,            # LT Debt/Eq <= 0.5, Total Debt/Eq <= 1.0, Quick >= 1.0
    "share_reduction_3y": 3,        # 3-Year Shares Outstanding net reduction
}

FINANCIAL_QUALITY_WEIGHTS: dict[str, int] = {
    "roe": 8,                       # ROE >= 12~15%
    "roa_net_margin": 6,            # ROA >= 1.0% & Net Margin
    "rev_ni_yoy": 10,               # TTM Revenue & Net Income YoY growth
    "eps_next_5y": 5,               # Next 5Y EPS Growth
    "fwd_eps_trend": 5,             # Forward EPS growth
    "buyback_dividend_3y": 6,       # 3-Year Share Buyback & Dividend stability
}

# 2. Historical Undervaluation (40 pts total)
STANDARD_VALUATION_WEIGHTS: dict[str, int] = {
    "per_5y_discount": 8,           # Discount vs 5Y Median PER
    "per_1y_discount": 4,           # Discount vs 1Y Median PER
    "ev_ebitda_5y_discount": 10,    # Discount vs 5Y Median EV/EBITDA
    "pfcf_and_ebitda_bonus": 6,     # P/FCF attractiveness & bonus when PER > 5Y Med but EV/EBITDA < 5Y Med
    "fwd_per_vs_ttm": 4,            # Fwd PER < TTM PER
    "fwd_peg": 8,                   # Fwd PEG <= 1.5 ~ 2.0
}

FINANCIAL_VALUATION_WEIGHTS: dict[str, int] = {
    "per_5y_1y_discount": 12,       # Discount vs 5Y / 1Y Median PER
    "pbr_5y_discount": 16,          # Discount vs 5Y Median PBR
    "fwd_per_peg": 12,              # Fwd PER & Fwd PEG
}

# 3. Technical Entry Timing (20 pts total)
TIMING_WEIGHTS: dict[str, int] = {
    "sma_200_proximity": 10,
    "bb40_pct_b": 10,
}

assert sum(DEFAULT_CATEGORY_WEIGHTS.values()) == 100
assert sum(STANDARD_QUALITY_WEIGHTS.values()) == DEFAULT_CATEGORY_WEIGHTS["quality"]
assert sum(FINANCIAL_QUALITY_WEIGHTS.values()) == DEFAULT_CATEGORY_WEIGHTS["quality"]
assert sum(STANDARD_VALUATION_WEIGHTS.values()) == DEFAULT_CATEGORY_WEIGHTS["valuation"]
assert sum(FINANCIAL_VALUATION_WEIGHTS.values()) == DEFAULT_CATEGORY_WEIGHTS["valuation"]
assert sum(TIMING_WEIGHTS.values()) == DEFAULT_CATEGORY_WEIGHTS["timing"]

# Technical Indicator Parameters
SMA_WINDOW: int = 200
BB_WINDOW: int = 40
BB_NUM_STD: float = 2.0
SEC_FILING_LAG_DAYS: int = 45

# Fundamental & Signal Classification Thresholds
QUALITY_THRESHOLDS: dict[str, float] = {
    "std_roic_min": 12.0,
    "std_roe_min": 15.0,
    "fin_roe_good": 12.0,
    "fin_roe_great": 15.0,
    "fin_roa_min": 1.0,
    "eps_next_5y_min": 10.0,
    "lt_debt_eq_max": 0.5,
    "total_debt_eq_max": 1.0,
    "quick_ratio_min": 1.0,
    "fwd_peg_great": 1.5,
    "fwd_peg_ok": 2.0,
}

SIGNAL_THRESHOLDS: dict[str, float] = {
    "strong_buy_min_fundamental": 55.0,   # Out of 80 (Quality + Valuation)
    "strong_buy_max_pct_b": 0.20,         # Path 1: Close < SMA_200 & BB(40, 2) %B <= 0.20
    "strong_buy_rebound_sma200_max": -8.0,
    "strong_buy_rebound_dd52w_max": -25.0,
    "strong_buy_rebound_max_pct_b": 0.45,
    "first_buy_min_fundamental": 60.0,    # Out of 80 (Ultra-quality undervalued pullback)
    "first_buy_sma200_min": -3.0,
    "first_buy_sma200_max": 4.0,
    "first_buy_max_bb20_pct_b": 0.20,
    "watchlist_top_n": 5,
}

# Valuation Baseline Caps (prevents inflated post-turnaround 5Y medians from creating optical discount illusions)
VALUATION_BASELINE_CAP_STD_PER: float = 45.0
VALUATION_BASELINE_CAP_STD_EV_EBITDA: float = 35.0
VALUATION_BASELINE_CAP_STD_PFCF: float = 45.0
VALUATION_BASELINE_CAP_FIN_PER: float = 25.0
VALUATION_BASELINE_CAP_FIN_PBR: float = 3.5

# Extreme High-Multiple Guard Thresholds (prevents hyper-multiple stocks like PLTR 146x PER from entering Top 5)
EXTREME_VAL_CURR_PER_MIN: float = 80.0
EXTREME_VAL_FWD_PER_MIN: float = 45.0
EXTREME_VAL_EV_EBITDA_MIN: float = 60.0
EXTREME_VAL_HOT_BB_MIN: float = 0.85
EXTREME_VAL_HOT_SMA200_DIFF_MIN: float = 25.0

ACTION_SIGNAL_LABELS: dict[str, str] = {
    "WARNING": "⚠️ 실적 하향 주의",
    "STRONG_BUY": "🟢 강력 분할매수 — 핵심 매수 구간",
    "FIRST_BUY": "🔵 1차 분할매수 — 우량 주도주 눌림목",
    "WATCHLIST_TOP5": "👀 저평가 우량 Top 5 (목표 매수가 대기)",
    "HOLD": "⚪ 보유/관망",
}

SELL_SIGNAL_LABELS: dict[str, str] = {
    "SELL_FUNDAMENTAL_EXIT": "실적 훼손 · 비중 축소/교체 50%+",
    "SELL_TRIM_10_20": "분할 익절 · 비중 축소 10~20%",
    "SELL_MINOR_5_10": "소폭 익절 · 현금 충전 5~10% 이내",
    "HOLD_KEEP_0": "보유 유지 · 0% 매도",
}

# ---------------------------------------------------------------------------
# 3-Tier Official Macro & Market Tactical Constants (SPEC.md Section 3.5)
# ---------------------------------------------------------------------------
# Tier-2 + Group A yfinance standard indices (no scraping, no unofficial endpoints)
MACRO_YF_TICKERS: list[str] = ["^MOVE", "^VIX", "^GSPC", "^SKEW"]
TREASURY_CURVE_YF_TICKERS: list[str] = ["^IRX", "^FVX", "^TNX"]

TERM_PREMIUM_BRIDGE_MAX_GAP_DAYS: int = 15
TERM_PREMIUM_BRIDGE_LOOKBACK_DAYS: int = 252
TERM_PREMIUM_BRIDGE_MIN_OBS: int = 60
TERM_PREMIUM_BRIDGE_DAILY_CLAMP: float = 0.25

# Tier-1 100% Official FRED API Series (6 series total across Group A & Group B)
FRED_SERIES_IDS: dict[str, str] = {
    "hy_spread": "BAMLH0A0HYM2",        # Group A-1: ICE BofA US High Yield OAS (Daily, %)
    "term_premium_10y": "THREEFYTP10",  # Group A-3: ACM 10-Year Treasury Term Premium (Daily, %)
    "nfci": "NFCI",                     # Group B-4: Chicago Fed National Financial Conditions Index (Weekly)
    "sahm_rule": "SAHMREALTIME",        # Group B-5: Real-time Sahm Rule Recession Indicator (Monthly, %p)
    "ppi_final_demand": "PPIFIS",       # Group B-6a: Producer Price Index: Final Demand (Monthly Index)
    "cpi_all": "CPIAUCSL",              # Group B-6b: Consumer Price Index: All Urban Consumers (Monthly Index)
}

VIX_SPLIT_BUY_STAGES: list[int] = [20, 25, 30, 40]
SP500_DRAWDOWN_BUY_STAGES: list[float] = [-10.0, -15.0, -20.0, -30.0]
RSI_PERIOD: int = 14

# Phase 2/4 Calibrated Macro & Market Timing Thresholds (16Y Two-Way Backtest Validated)
HY_SPREAD_GREEN_MAX: float = 4.50
HY_SPREAD_HEALING_MIN: float = 5.50
HY_SPREAD_EXTREME_RED: float = 7.50
HY_SPREAD_BOTTOM_PEAK_MIN: float = 6.00
HY_SPREAD_BOTTOM_DROP_MIN: float = 0.50

NFCI_GREEN_MAX: float = -0.10
NFCI_RED_MIN: float = 0.20
NFCI_BOTTOM_PEAK_MIN: float = 0.15
NFCI_BOTTOM_DROP_MIN: float = 0.05

TERM_PREMIUM_YELLOW_MIN: float = 0.50
TERM_PREMIUM_RED_MIN: float = 1.00
TERM_PREMIUM_21D_YELLOW_JUMP: float = 0.30
TERM_PREMIUM_21D_SURGE_WARN: float = 0.40

# Active Buy Multipliers (`Active_BuyOnly` 16Y Validated)
MACRO_SCALE_GREEN: float = 1.00
MACRO_SCALE_YELLOW_MILD: float = 0.85
MACRO_SCALE_YELLOW_STRICT: float = 0.60
MACRO_SCALE_RED: float = 0.00

BUY_STEP_BASE_SCALES: dict[int, float] = {
    1: 1.00,
    2: 1.20,
    3: 1.40,
    4: 1.60,
}
BUY_STEP_STRICT_MULTIPLIER: float = 0.75

BOTTOM_SCOUT_DRAWDOWN_MAX: float = -18.5
BOTTOM_SCOUT_VIX_MIN: float = 35.0
BOTTOM_SCOUT_EARLY_SCALE: float = 0.60
BOTTOM_SCOUT_CONFIRMED_SCALE: float = 1.00
SKEW_PARTIAL_CAP_SCALE: float = 0.40

# Market-Level Selective Sell Briefing Thresholds (`TwoWay_Conservative` -12% Panic Block Validated)
MARKET_PANIC_SELL_BLOCK_DD_MAX: float = -12.0
MARKET_TREND_OVERHEAT_SMA200_MIN: float = 12.0
MARKET_TREND_OVERHEAT_RSI_MIN: float = 70.0
MARKET_STRICT_OVERHEAT_RSI_MIN: float = 68.0

# ---------------------------------------------------------------------------
# Method B 70-Stock Sector-Balanced Universe Configuration & Static Fallback
# ---------------------------------------------------------------------------
TARGET_UNIVERSE_SIZE: int = 70
CORE_SP500_TOP_N: int = 42
CORE_NDX100_TOP_N: int = 30
MAJOR_SECTOR_MIN_QUOTA: int = 5
MINOR_SECTOR_MIN_QUOTA: int = 3

SECTOR_CANONICAL_ALIASES: dict[str, str] = {
    "technology": "Technology",
    "information technology": "Technology",
    "healthcare": "Healthcare",
    "health care": "Healthcare",
    "financial": "Financial",
    "financials": "Financial",
    "financial services": "Financial",
    "industrials": "Industrials",
    "consumer cyclical": "Consumer Cyclical",
    "consumer discretionary": "Consumer Cyclical",
    "consumer defensive": "Consumer Defensive",
    "consumer staples": "Consumer Defensive",
    "communication services": "Communication Services",
    "energy": "Energy",
    "utilities": "Utilities",
    "real estate": "Real Estate",
    "basic materials": "Basic Materials",
    "materials": "Basic Materials",
}

SECTOR_MIN_QUOTAS: dict[str, int] = {
    "Technology": MAJOR_SECTOR_MIN_QUOTA,
    "Healthcare": MAJOR_SECTOR_MIN_QUOTA,
    "Financial": MAJOR_SECTOR_MIN_QUOTA,
    "Industrials": MAJOR_SECTOR_MIN_QUOTA,
    "Consumer Cyclical": MAJOR_SECTOR_MIN_QUOTA,
    "Consumer Defensive": MAJOR_SECTOR_MIN_QUOTA,
    "Communication Services": MAJOR_SECTOR_MIN_QUOTA,
    "Energy": MINOR_SECTOR_MIN_QUOTA,
    "Utilities": MINOR_SECTOR_MIN_QUOTA,
    "Real Estate": MINOR_SECTOR_MIN_QUOTA,
    "Basic Materials": MINOR_SECTOR_MIN_QUOTA,
}


def canonical_sector_for_quota(raw_sector: Any) -> str:
    """Normalize Finviz / GICS sector labels (e.g. `Financials` -> `Financial`) for Method B quota checks."""
    s = str(raw_sector or "").strip()
    if not s:
        return "Unknown"
    return SECTOR_CANONICAL_ALIASES.get(s.lower(), s)


# Legacy Top-30 index anchors kept for backward compatibility
FALLBACK_SP500_TOP30: list[str] = [
    "AAPL", "NVDA", "MSFT", "AMZN", "GOOGL",
    "META", "TSLA", "BRK-B", "AVGO", "LLY",
    "WMT", "JPM", "V", "XOM", "MA",
    "ORCL", "UNH", "COST", "NFLX", "PG",
    "JNJ", "HD", "ABBV", "BAC", "KO",
    "CRM", "CVX", "TMUS", "CSCO", "AMD",
]

FALLBACK_NDX100_TOP30: list[str] = [
    "AAPL", "NVDA", "MSFT", "AMZN", "AVGO",
    "GOOGL", "META", "TSLA", "COST", "NFLX",
    "TMUS", "ASML", "CSCO", "AMD", "LIN",
    "AZN", "PEP", "ISRG", "QCOM", "INTU",
    "TXN", "AMGN", "BKNG", "ADBE", "AMAT",
    "HON", "PDD", "PANW", "CMCSA", "GILD",
]

# Static 70-stock sector-balanced US mega/large-cap fallback universe (11 sectors >= minimum quotas)
FALLBACK_UNIVERSE: list[str] = [
    # 1. Technology (16 >= 5)
    "AAPL", "NVDA", "MSFT", "AVGO", "ORCL", "CRM", "CSCO", "AMD",
    "ASML", "MU", "ADBE", "QCOM", "TXN", "INTU", "AMAT", "PANW",
    # 2. Healthcare (8 >= 5)
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "ISRG",
    # 3. Financial (8 >= 5; includes V/MA payment networks + 6 pure financials)
    "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS",
    # 4. Consumer Cyclical (7 >= 5)
    "AMZN", "TSLA", "HD", "MCD", "BKNG", "TJX", "LOW",
    # 5. Communication Services (6 >= 5; GOOG consolidated into GOOGL)
    "GOOGL", "META", "NFLX", "TMUS", "DIS", "CMCSA",
    # 6. Consumer Defensive (6 >= 5)
    "WMT", "COST", "PG", "KO", "PEP", "PM",
    # 7. Industrials (6 >= 5)
    "GE", "CAT", "RTX", "HON", "UNP", "DE",
    # 8. Energy (4 >= 3)
    "XOM", "CVX", "COP", "EOG",
    # 9. Utilities (3 >= 3)
    "NEE", "SO", "DUK",
    # 10. Real Estate (3 >= 3)
    "PLD", "AMT", "EQIX",
    # 11. Basic Materials (3 >= 3)
    "LIN", "SHW", "APD",
]

assert len(FALLBACK_UNIVERSE) == TARGET_UNIVERSE_SIZE == 70
assert len(set(FALLBACK_UNIVERSE)) == TARGET_UNIVERSE_SIZE

# Metadata map (Company, Sector, Industry, Index_Tag) used if Finviz is completely unreachable
FALLBACK_TICKER_METADATA: dict[str, dict[str, Any]] = {
    # Technology (16)
    "AAPL": {"Company": "Apple Inc", "Sector": "Technology", "Industry": "Consumer Electronics", "Index_Tag": "BOTH"},
    "NVDA": {"Company": "NVIDIA Corp", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "MSFT": {"Company": "Microsoft Corp", "Sector": "Technology", "Industry": "Software - Infrastructure", "Index_Tag": "BOTH"},
    "AVGO": {"Company": "Broadcom Inc", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "ORCL": {"Company": "Oracle Corp", "Sector": "Technology", "Industry": "Software - Infrastructure", "Index_Tag": "SP500"},
    "CRM": {"Company": "Salesforce Inc", "Sector": "Technology", "Industry": "Software - Application", "Index_Tag": "SP500"},
    "CSCO": {"Company": "Cisco Systems Inc", "Sector": "Technology", "Industry": "Communication Equipment", "Index_Tag": "BOTH"},
    "AMD": {"Company": "Advanced Micro Devices Inc", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "ASML": {"Company": "ASML Holding NV", "Sector": "Technology", "Industry": "Semiconductor Equipment & Materials", "Index_Tag": "NDX100"},
    "MU": {"Company": "Micron Technology Inc", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "ADBE": {"Company": "Adobe Inc", "Sector": "Technology", "Industry": "Software - Application", "Index_Tag": "BOTH"},
    "QCOM": {"Company": "Qualcomm Inc", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "TXN": {"Company": "Texas Instruments Inc", "Sector": "Technology", "Industry": "Semiconductors", "Index_Tag": "BOTH"},
    "INTU": {"Company": "Intuit Inc", "Sector": "Technology", "Industry": "Software - Application", "Index_Tag": "BOTH"},
    "AMAT": {"Company": "Applied Materials Inc", "Sector": "Technology", "Industry": "Semiconductor Equipment & Materials", "Index_Tag": "BOTH"},
    "PANW": {"Company": "Palo Alto Networks Inc", "Sector": "Technology", "Industry": "Software - Infrastructure", "Index_Tag": "BOTH"},
    # Healthcare (8) + extras
    "LLY": {"Company": "Eli Lilly and Co", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "SP500"},
    "UNH": {"Company": "UnitedHealth Group Inc", "Sector": "Healthcare", "Industry": "Healthcare Plans", "Index_Tag": "SP500"},
    "JNJ": {"Company": "Johnson & Johnson", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "SP500"},
    "ABBV": {"Company": "AbbVie Inc", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "SP500"},
    "MRK": {"Company": "Merck & Co Inc", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "SP500"},
    "TMO": {"Company": "Thermo Fisher Scientific Inc", "Sector": "Healthcare", "Industry": "Diagnostics & Research", "Index_Tag": "SP500"},
    "ABT": {"Company": "Abbott Laboratories", "Sector": "Healthcare", "Industry": "Medical Devices", "Index_Tag": "SP500"},
    "ISRG": {"Company": "Intuitive Surgical Inc", "Sector": "Healthcare", "Industry": "Medical Instruments & Supplies", "Index_Tag": "BOTH"},
    "AZN": {"Company": "AstraZeneca Plc", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "NDX100"},
    "AMGN": {"Company": "Amgen Inc", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "BOTH"},
    "GILD": {"Company": "Gilead Sciences Inc", "Sector": "Healthcare", "Industry": "Drug Manufacturers - General", "Index_Tag": "BOTH"},
    # Financial (8)
    "BRK-B": {"Company": "Berkshire Hathaway Inc", "Sector": "Financial", "Industry": "Insurance - Diversified", "Index_Tag": "SP500"},
    "JPM": {"Company": "JPMorgan Chase & Co", "Sector": "Financial", "Industry": "Banks - Diversified", "Index_Tag": "SP500"},
    "V": {"Company": "Visa Inc", "Sector": "Financial", "Industry": "Credit Services", "Index_Tag": "SP500"},
    "MA": {"Company": "Mastercard Inc", "Sector": "Financial", "Industry": "Credit Services", "Index_Tag": "SP500"},
    "BAC": {"Company": "Bank of America Corp", "Sector": "Financial", "Industry": "Banks - Diversified", "Index_Tag": "SP500"},
    "WFC": {"Company": "Wells Fargo & Co", "Sector": "Financial", "Industry": "Banks - Diversified", "Index_Tag": "SP500"},
    "GS": {"Company": "Goldman Sachs Group Inc", "Sector": "Financial", "Industry": "Capital Markets", "Index_Tag": "SP500"},
    "MS": {"Company": "Morgan Stanley", "Sector": "Financial", "Industry": "Capital Markets", "Index_Tag": "SP500"},
    # Consumer Cyclical (7) + extras
    "AMZN": {"Company": "Amazon.com Inc", "Sector": "Consumer Cyclical", "Industry": "Internet Retail", "Index_Tag": "BOTH"},
    "TSLA": {"Company": "Tesla Inc", "Sector": "Consumer Cyclical", "Industry": "Auto Manufacturers", "Index_Tag": "BOTH"},
    "HD": {"Company": "Home Depot Inc", "Sector": "Consumer Cyclical", "Industry": "Home Improvement Retail", "Index_Tag": "SP500"},
    "MCD": {"Company": "McDonald's Corp", "Sector": "Consumer Cyclical", "Industry": "Restaurants", "Index_Tag": "SP500"},
    "BKNG": {"Company": "Booking Holdings Inc", "Sector": "Consumer Cyclical", "Industry": "Travel Services", "Index_Tag": "BOTH"},
    "TJX": {"Company": "TJX Companies Inc", "Sector": "Consumer Cyclical", "Industry": "Apparel Retail", "Index_Tag": "SP500"},
    "LOW": {"Company": "Lowe's Companies Inc", "Sector": "Consumer Cyclical", "Industry": "Home Improvement Retail", "Index_Tag": "SP500"},
    "PDD": {"Company": "PDD Holdings Inc", "Sector": "Consumer Cyclical", "Industry": "Internet Retail", "Index_Tag": "NDX100"},
    # Communication Services (6)
    "GOOGL": {"Company": "Alphabet Inc", "Sector": "Communication Services", "Industry": "Internet Content & Information", "Index_Tag": "BOTH"},
    "META": {"Company": "Meta Platforms Inc", "Sector": "Communication Services", "Industry": "Internet Content & Information", "Index_Tag": "BOTH"},
    "NFLX": {"Company": "Netflix Inc", "Sector": "Communication Services", "Industry": "Entertainment", "Index_Tag": "BOTH"},
    "TMUS": {"Company": "T-Mobile US Inc", "Sector": "Communication Services", "Industry": "Telecom Services", "Index_Tag": "BOTH"},
    "DIS": {"Company": "Walt Disney Co", "Sector": "Communication Services", "Industry": "Entertainment", "Index_Tag": "SP500"},
    "CMCSA": {"Company": "Comcast Corp", "Sector": "Communication Services", "Industry": "Telecom Services", "Index_Tag": "BOTH"},
    # Consumer Defensive (6)
    "WMT": {"Company": "Walmart Inc", "Sector": "Consumer Defensive", "Industry": "Discount Stores", "Index_Tag": "SP500"},
    "COST": {"Company": "Costco Wholesale Corp", "Sector": "Consumer Defensive", "Industry": "Discount Stores", "Index_Tag": "BOTH"},
    "PG": {"Company": "Procter & Gamble Co", "Sector": "Consumer Defensive", "Industry": "Household & Personal Products", "Index_Tag": "SP500"},
    "KO": {"Company": "Coca-Cola Co", "Sector": "Consumer Defensive", "Industry": "Beverages - Non-Alcoholic", "Index_Tag": "SP500"},
    "PEP": {"Company": "PepsiCo Inc", "Sector": "Consumer Defensive", "Industry": "Beverages - Non-Alcoholic", "Index_Tag": "BOTH"},
    "PM": {"Company": "Philip Morris International Inc", "Sector": "Consumer Defensive", "Industry": "Tobacco", "Index_Tag": "SP500"},
    # Industrials (6)
    "GE": {"Company": "GE Aerospace", "Sector": "Industrials", "Industry": "Aerospace & Defense", "Index_Tag": "SP500"},
    "CAT": {"Company": "Caterpillar Inc", "Sector": "Industrials", "Industry": "Farm & Heavy Construction Machinery", "Index_Tag": "SP500"},
    "RTX": {"Company": "RTX Corp", "Sector": "Industrials", "Industry": "Aerospace & Defense", "Index_Tag": "SP500"},
    "HON": {"Company": "Honeywell International Inc", "Sector": "Industrials", "Industry": "Conglomerates", "Index_Tag": "BOTH"},
    "UNP": {"Company": "Union Pacific Corp", "Sector": "Industrials", "Industry": "Railroads", "Index_Tag": "SP500"},
    "DE": {"Company": "Deere & Co", "Sector": "Industrials", "Industry": "Farm & Heavy Construction Machinery", "Index_Tag": "SP500"},
    # Energy (4)
    "XOM": {"Company": "Exxon Mobil Corp", "Sector": "Energy", "Industry": "Oil & Gas Integrated", "Index_Tag": "SP500"},
    "CVX": {"Company": "Chevron Corp", "Sector": "Energy", "Industry": "Oil & Gas Integrated", "Index_Tag": "SP500"},
    "COP": {"Company": "ConocoPhillips", "Sector": "Energy", "Industry": "Oil & Gas E&P", "Index_Tag": "SP500"},
    "EOG": {"Company": "EOG Resources Inc", "Sector": "Energy", "Industry": "Oil & Gas E&P", "Index_Tag": "SP500"},
    # Utilities (3)
    "NEE": {"Company": "NextEra Energy Inc", "Sector": "Utilities", "Industry": "Utilities - Regulated Electric", "Index_Tag": "SP500"},
    "SO": {"Company": "Southern Co", "Sector": "Utilities", "Industry": "Utilities - Regulated Electric", "Index_Tag": "SP500"},
    "DUK": {"Company": "Duke Energy Corp", "Sector": "Utilities", "Industry": "Utilities - Regulated Electric", "Index_Tag": "SP500"},
    # Real Estate (3)
    "PLD": {"Company": "Prologis Inc", "Sector": "Real Estate", "Industry": "REIT - Industrial", "Index_Tag": "SP500"},
    "AMT": {"Company": "American Tower Corp", "Sector": "Real Estate", "Industry": "REIT - Specialty", "Index_Tag": "SP500"},
    "EQIX": {"Company": "Equinix Inc", "Sector": "Real Estate", "Industry": "REIT - Specialty", "Index_Tag": "SP500"},
    # Basic Materials (3)
    "LIN": {"Company": "Linde Plc", "Sector": "Basic Materials", "Industry": "Specialty Chemicals", "Index_Tag": "BOTH"},
    "SHW": {"Company": "Sherwin-Williams Co", "Sector": "Basic Materials", "Industry": "Specialty Chemicals", "Index_Tag": "SP500"},
    "APD": {"Company": "Air Products and Chemicals Inc", "Sector": "Basic Materials", "Industry": "Specialty Chemicals", "Index_Tag": "SP500"},
}


def get_fallback_universe_tickers(target_size: int = TARGET_UNIVERSE_SIZE) -> list[str]:
    """Return deduplicated normalized backup universe tickers (70-stock sector-balanced `FALLBACK_UNIVERSE`)."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in FALLBACK_UNIVERSE:
        norm = normalize_ticker(raw)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
            if target_size > 0 and len(out) >= target_size:
                break
    return out
