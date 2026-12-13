"""Dynamic S&P 500 Top 30 + Nasdaq-100 Top 30 universe builder and Finviz snapshot fetcher."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from finvizfinance.screener.financial import Financial
from finvizfinance.screener.overview import Overview
from finvizfinance.screener.performance import Performance
from finvizfinance.screener.valuation import Valuation

from config import (
    FALLBACK_NDX100_TOP30,
    FALLBACK_SP500_TOP30,
    FALLBACK_TICKER_METADATA,
    TTL_DAILY_DATA,
    is_financial_track,
    normalize_ticker,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

BASE_UNIVERSE_CACHE_KEY = "universe:base_snapshot_v1"


# ---------------------------------------------------------------------------
# Numeric & Percentage Parsing Helpers
# ---------------------------------------------------------------------------
def _parse_float(val: Any) -> float:
    """Convert raw Finviz scalar/string into float (NaN if missing or '-')."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    s = str(val).strip()
    if not s or s == "-":
        return np.nan

    multiplier = 1.0
    if s.endswith("%"):
        s = s[:-1].strip()
    elif s[-1] in {"T", "B", "M", "K"}:
        mult_map = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}
        multiplier = mult_map[s[-1]]
        s = s[:-1].strip()

    try:
        return float(s.replace(",", "")) * multiplier
    except ValueError:
        return np.nan


def _parse_pct(val: Any) -> float:
    """Normalize Finviz percentage fields into percentage points (e.g. 0.4879 -> 48.79, '71.95%' -> 71.95)."""
    if val is None:
        return np.nan
    try:
        if pd.isna(val):
            return np.nan
    except Exception:
        pass

    if isinstance(val, str):
        s = val.strip()
        if not s or s == "-":
            return np.nan
        if s.endswith("%"):
            try:
                return float(s[:-1].replace(",", "").strip())
            except ValueError:
                return np.nan
        try:
            return float(s.replace(",", "")) * 100.0
        except ValueError:
            return np.nan

    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return np.nan if np.isnan(fval) else fval * 100.0

    return np.nan


def parse_custom_tickers(custom_tickers: list[str] | str | None) -> list[str]:
    """Parse comma/whitespace-separated custom ticker input into normalized unique symbols."""
    if not custom_tickers:
        return []
    if isinstance(custom_tickers, str):
        raw_items = re.split(r"[,;\s]+", custom_tickers.strip())
    else:
        raw_items = [str(item) for item in custom_tickers]

    seen: set[str] = set()
    result: list[str] = []
    for raw in raw_items:
        norm = normalize_ticker(raw)
        if norm and re.fullmatch(r"[A-Z0-9\-]{1,10}", norm) and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


# ---------------------------------------------------------------------------
# Finviz Screener Batch Fetchers
# ---------------------------------------------------------------------------
def _fetch_index_top_overview(index_name: str, top_n: int = 30) -> pd.DataFrame:
    """Fetch top `top_n` unique companies (after dual-class consolidation) from Finviz Overview."""
    # Request slightly more rows (e.g., 38 -> 2 Finviz pages) so dual-class consolidation
    # (GOOGL + GOOG -> GOOGL) never leaves us short of `top_n` unique companies.
    fetch_limit = max(top_n + 8, 38)
    screener = Overview()
    screener.set_filter(filters_dict={"Index": index_name})
    raw_df = screener.screener_view(
        order="Market Cap.",
        limit=fetch_limit,
        ascend=False,
        verbose=0,
        sleep_sec=0,
    )
    if raw_df is None or raw_df.empty:
        raise RuntimeError(f"Finviz Overview returned empty DataFrame for {index_name}")

    df = raw_df.copy()
    df["Raw_Ticker"] = df["Ticker"].astype(str)
    df["Ticker"] = df["Ticker"].map(normalize_ticker)
    df["Market Cap"] = df["Market Cap"].map(_parse_float)

    # Sort by Market Cap descending; when consolidating GOOG/GOOGL, prefer GOOGL's metadata row
    df["_is_preferred_class"] = (df["Raw_Ticker"].str.upper() == df["Ticker"]).astype(int)
    df = df.sort_values(
        by=["Market Cap", "_is_preferred_class"],
        ascending=[False, False],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["Ticker"], keep="first").head(top_n).reset_index(drop=True)
    df["Rank"] = np.arange(1, len(df) + 1)
    return df.drop(columns=["Raw_Ticker", "_is_preferred_class"], errors="ignore")


def _fetch_screener_for_tickers(
    screener_cls: type,
    tickers: list[str],
    chunk_size: int = 40,
) -> pd.DataFrame:
    """Batch-fetch a Finviz screener tab (Overview / Valuation / Financial / Performance) for a ticker list."""
    if not tickers:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        ticker_query = ",".join(chunk)
        screener = screener_cls()
        screener.set_filter(ticker=ticker_query)
        part = screener.screener_view(
            order="Market Cap.",
            limit=len(chunk) + 5,
            ascend=False,
            verbose=0,
            sleep_sec=0,
        )
        if part is not None and not part.empty:
            part = part.copy()
            part["Ticker"] = part["Ticker"].map(normalize_ticker)
            part = part.drop_duplicates(subset=["Ticker"], keep="first")
            frames.append(part)
        if start + chunk_size < len(tickers):
            time.sleep(0.25)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=["Ticker"], keep="first")


def _standardize_snapshot_dataframe(
    overview_df: pd.DataFrame,
    valuation_df: pd.DataFrame,
    financial_df: pd.DataFrame,
    performance_df: pd.DataFrame,
    sp500_ranks: dict[str, int],
    ndx100_ranks: dict[str, int],
    source_label: str = "Finviz_Live",
) -> pd.DataFrame:
    """Merge Finviz screener views and standardize all numeric/percentage units."""
    df = overview_df[
        [c for c in ["Ticker", "Company", "Sector", "Industry", "Country", "Market Cap", "P/E", "Price", "Change", "Volume"] if c in overview_df.columns]
    ].copy()

    if not valuation_df.empty:
        val_cols = [
            c
            for c in [
                "Ticker",
                "Fwd P/E",
                "PEG",
                "P/S",
                "P/B",
                "P/C",
                "P/FCF",
                "EPS This Y",
                "EPS Next Y",
                "EPS Past 5Y",
                "EPS Next 5Y",
                "Sales Past 5Y",
            ]
            if c in valuation_df.columns
        ]
        df = df.merge(valuation_df[val_cols], on="Ticker", how="left")

    if not financial_df.empty:
        fin_cols = [
            c
            for c in [
                "Ticker",
                "Dividend",
                "ROA",
                "ROE",
                "ROIC",
                "Curr R",
                "Quick R",
                "LTDebt/Eq",
                "Debt/Eq",
                "Gross M",
                "Oper M",
                "Profit M",
                "Earnings",
            ]
            if c in financial_df.columns
        ]
        df = df.merge(financial_df[fin_cols], on="Ticker", how="left")

    if not performance_df.empty:
        perf_cols = [
            c
            for c in ["Ticker", "Perf YTD", "Perf Year", "Perf Quart", "Perf Month"]
            if c in performance_df.columns
        ]
        df = df.merge(performance_df[perf_cols], on="Ticker", how="left")

    def _resolve_index_tag(ticker: str) -> str:
        in_sp = ticker in sp500_ranks
        in_ndx = ticker in ndx100_ranks
        if in_sp and in_ndx:
            return "BOTH"
        if in_sp:
            return "SP500"
        if in_ndx:
            return "NDX100"
        return "CUSTOM"

    out = pd.DataFrame()
    out["Ticker"] = df["Ticker"].astype(str)
    out["Company"] = df.get("Company", pd.Series("", index=df.index)).fillna("").astype(str)
    out["Sector"] = df.get("Sector", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    out["Industry"] = df.get("Industry", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    out["Country"] = df.get("Country", pd.Series("", index=df.index)).fillna("").astype(str)
    out["Index_Tag"] = out["Ticker"].map(_resolve_index_tag)
    out["SP500_Rank"] = out["Ticker"].map(sp500_ranks).astype("Int64")
    out["NDX100_Rank"] = out["Ticker"].map(ndx100_ranks).astype("Int64")
    out["Track"] = [
        "Financial" if is_financial_track(t, s, i) else "Standard"
        for t, s, i in zip(out["Ticker"], out["Sector"], out["Industry"])
    ]

    # Market & Price metrics
    out["Market_Cap"] = df.get("Market Cap", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Market_Cap_B"] = (out["Market_Cap"] / 1e9).round(2)
    out["Price"] = df.get("Price", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Change_Pct"] = df.get("Change", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Perf_YTD_Pct"] = df.get("Perf YTD", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Perf_Year_Pct"] = df.get("Perf Year", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Volume"] = df.get("Volume", pd.Series(np.nan, index=df.index)).map(_parse_float)

    # Valuation multiples & consensus growth (percentage points for *_Pct)
    out["PE"] = df.get("P/E", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Fwd_PE"] = df.get("Fwd P/E", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["PEG"] = df.get("PEG", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["PS"] = df.get("P/S", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["PB"] = df.get("P/B", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["PFCF"] = df.get("P/FCF", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["EPS_This_Y_Pct"] = df.get("EPS This Y", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["EPS_Next_Y_Pct"] = df.get("EPS Next Y", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["EPS_Past_5Y_Pct"] = df.get("EPS Past 5Y", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["EPS_Next_5Y_Pct"] = df.get("EPS Next 5Y", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Sales_Past_5Y_Pct"] = df.get("Sales Past 5Y", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)

    # Profitability, Returns & Balance-sheet ratios
    out["Dividend_Pct"] = df.get("Dividend", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["ROA_Pct"] = df.get("ROA", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["ROE_Pct"] = df.get("ROE", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["ROIC_Pct"] = df.get("ROIC", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Curr_Ratio"] = df.get("Curr R", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Quick_Ratio"] = df.get("Quick R", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["LT_Debt_Eq"] = df.get("LTDebt/Eq", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Debt_Eq"] = df.get("Debt/Eq", pd.Series(np.nan, index=df.index)).map(_parse_float)
    out["Gross_Margin_Pct"] = df.get("Gross M", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Oper_Margin_Pct"] = df.get("Oper M", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Profit_Margin_Pct"] = df.get("Profit M", pd.Series(np.nan, index=df.index)).map(_parse_pct).round(2)
    out["Earnings_Date"] = df.get("Earnings", pd.Series("", index=df.index)).fillna("").astype(str)
    out["Universe_Source"] = source_label

    out = out.sort_values(by="Market_Cap", ascending=False, na_position="last").reset_index(drop=True)
    return out


def _build_fallback_dataframe(top_n: int = 30) -> pd.DataFrame:
    """Construct a valid universe DataFrame from config.py backup lists when Finviz is unavailable."""
    sp_list = [normalize_ticker(t) for t in FALLBACK_SP500_TOP30][:top_n]
    ndx_list = [normalize_ticker(t) for t in FALLBACK_NDX100_TOP30][:top_n]

    sp500_ranks = {t: idx + 1 for idx, t in enumerate(sp_list)}
    ndx100_ranks = {t: idx + 1 for idx, t in enumerate(ndx_list)}

    seen: set[str] = set()
    ordered_tickers: list[str] = []
    for t in sp_list + ndx_list:
        if t and t not in seen:
            seen.add(t)
            ordered_tickers.append(t)

    rows: list[dict[str, Any]] = []
    for t in ordered_tickers:
        meta = FALLBACK_TICKER_METADATA.get(t, {})
        rows.append(
            {
                "Ticker": t,
                "Company": meta.get("Company", t),
                "Sector": meta.get("Sector", "Unknown"),
                "Industry": meta.get("Industry", "Unknown"),
                "Country": "USA",
                "Market Cap": np.nan,
                "P/E": np.nan,
                "Price": np.nan,
                "Change": np.nan,
                "Volume": np.nan,
            }
        )

    overview_fallback = pd.DataFrame(rows)
    empty_df = pd.DataFrame()
    return _standardize_snapshot_dataframe(
        overview_df=overview_fallback,
        valuation_df=empty_df,
        financial_df=empty_df,
        performance_df=empty_df,
        sp500_ranks=sp500_ranks,
        ndx100_ranks=ndx100_ranks,
        source_label="Config_Fallback",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_universe(
    custom_tickers: list[str] | str | None = None,
    top_n: int = 30,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Build the deduplicated S&P 500 Top `top_n` + Nasdaq-100 Top `top_n` universe (+ optional custom tickers).

    Returns:
        tuple[list[str], pd.DataFrame]:
            - Final ordered list of unique normalized tickers (e.g. ~42-46 base tickers).
            - Cleaned Finviz snapshot DataFrame containing Sector, Industry, Index_Tag, Track,
              valuation multiples, profitability margins, and balance-sheet metrics.
    """
    cache_mgr = cache or default_cache
    cache_key = f"{BASE_UNIVERSE_CACHE_KEY}:top{top_n}"

    base_df: pd.DataFrame | None = None
    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, pd.DataFrame) and not cached.empty:
            base_df = cached.copy()
            # Ensure nullable integer rank dtypes survive JSON round-trip cleanly
            for rank_col in ("SP500_Rank", "NDX100_Rank"):
                if rank_col in base_df.columns:
                    base_df[rank_col] = pd.to_numeric(base_df[rank_col], errors="coerce").astype("Int64")

    if base_df is None:
        try:
            sp_overview = _fetch_index_top_overview("S&P 500", top_n=top_n)
            ndx_overview = _fetch_index_top_overview("NASDAQ 100", top_n=top_n)

            sp500_ranks = dict(zip(sp_overview["Ticker"], sp_overview["Rank"].astype(int)))
            ndx100_ranks = dict(zip(ndx_overview["Ticker"], ndx_overview["Rank"].astype(int)))

            merged_overview = (
                pd.concat([sp_overview, ndx_overview], ignore_index=True)
                .sort_values(by="Market Cap", ascending=False)
                .drop_duplicates(subset=["Ticker"], keep="first")
                .reset_index(drop=True)
            )
            base_tickers = merged_overview["Ticker"].tolist()

            valuation_df = _fetch_screener_for_tickers(Valuation, base_tickers)
            financial_df = _fetch_screener_for_tickers(Financial, base_tickers)
            performance_df = _fetch_screener_for_tickers(Performance, base_tickers)

            base_df = _standardize_snapshot_dataframe(
                overview_df=merged_overview,
                valuation_df=valuation_df,
                financial_df=financial_df,
                performance_df=performance_df,
                sp500_ranks=sp500_ranks,
                ndx100_ranks=ndx100_ranks,
                source_label="Finviz_Live",
            )
            cache_mgr.set(cache_key, base_df, ttl_seconds=TTL_DAILY_DATA)
        except Exception as exc:
            logger.warning("Finviz universe fetch failed (%s). Attempting stale cache / config fallback.", exc)
            stale_df = cache_mgr.get(cache_key, allow_stale=True)
            if isinstance(stale_df, pd.DataFrame) and not stale_df.empty:
                base_df = stale_df.copy()
                base_df["Universe_Source"] = "Finviz_StaleCache"
            else:
                base_df = _build_fallback_dataframe(top_n=top_n)

    # Append user-specified custom watchlist tickers if provided
    extra_custom = [
        t for t in parse_custom_tickers(custom_tickers) if t not in set(base_df["Ticker"])
    ]
    if extra_custom:
        custom_cache_key = f"universe:custom_v1:{','.join(sorted(extra_custom))}"
        custom_df: pd.DataFrame | None = None
        if not force_refresh:
            cached_custom = cache_mgr.get(custom_cache_key, max_age_seconds=TTL_DAILY_DATA)
            if isinstance(cached_custom, pd.DataFrame) and not cached_custom.empty:
                custom_df = cached_custom.copy()

        if custom_df is None:
            try:
                ov_c = _fetch_screener_for_tickers(Overview, extra_custom)
                if not ov_c.empty:
                    val_c = _fetch_screener_for_tickers(Valuation, extra_custom)
                    fin_c = _fetch_screener_for_tickers(Financial, extra_custom)
                    perf_c = _fetch_screener_for_tickers(Performance, extra_custom)
                    custom_df = _standardize_snapshot_dataframe(
                        overview_df=ov_c,
                        valuation_df=val_c,
                        financial_df=fin_c,
                        performance_df=perf_c,
                        sp500_ranks={},
                        ndx100_ranks={},
                        source_label="Finviz_Custom",
                    )
                    cache_mgr.set(custom_cache_key, custom_df, ttl_seconds=TTL_DAILY_DATA)
            except Exception as exc:
                logger.warning("Custom ticker Finviz fetch failed (%s). Adding bare custom rows.", exc)

        if custom_df is None or custom_df.empty:
            fallback_rows = []
            for t in extra_custom:
                meta = FALLBACK_TICKER_METADATA.get(t, {})
                fallback_rows.append(
                    {
                        "Ticker": t,
                        "Company": meta.get("Company", t),
                        "Sector": meta.get("Sector", "Unknown"),
                        "Industry": meta.get("Industry", "Unknown"),
                        "Country": "",
                        "Market Cap": np.nan,
                        "P/E": np.nan,
                        "Price": np.nan,
                        "Change": np.nan,
                        "Volume": np.nan,
                    }
                )
            custom_df = _standardize_snapshot_dataframe(
                overview_df=pd.DataFrame(fallback_rows),
                valuation_df=pd.DataFrame(),
                financial_df=pd.DataFrame(),
                performance_df=pd.DataFrame(),
                sp500_ranks={},
                ndx100_ranks={},
                source_label="Custom_Fallback",
            )
        else:
            # Ensure any custom ticker unrecognized by Finviz is still preserved
            found_set = set(custom_df["Ticker"])
            missing_custom = [t for t in extra_custom if t not in found_set]
            if missing_custom:
                extra_rows = pd.DataFrame(
                    [
                        {
                            "Ticker": t,
                            "Company": t,
                            "Sector": "Unknown",
                            "Industry": "Unknown",
                            "Country": "",
                            "Index_Tag": "CUSTOM",
                            "Track": "Financial" if is_financial_track(t) else "Standard",
                            "Universe_Source": "Custom_Unmatched",
                        }
                        for t in missing_custom
                    ]
                )
                custom_df = pd.concat([custom_df, extra_rows], ignore_index=True)

        final_df = pd.concat([base_df, custom_df], ignore_index=True)
        final_df = final_df.drop_duplicates(subset=["Ticker"], keep="first").reset_index(drop=True)
    else:
        final_df = base_df.reset_index(drop=True)

    for rank_col in ("SP500_Rank", "NDX100_Rank"):
        if rank_col in final_df.columns:
            final_df[rank_col] = pd.to_numeric(final_df[rank_col], errors="coerce").astype("Int64")

    tickers = final_df["Ticker"].tolist()
    return tickers, final_df


def get_universe_dataframe(
    custom_tickers: list[str] | str | None = None,
    top_n: int = 30,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Convenience wrapper returning only the snapshot DataFrame."""
    _, df = build_universe(custom_tickers=custom_tickers, top_n=top_n, force_refresh=force_refresh)
    return df


def get_universe_tickers(
    custom_tickers: list[str] | str | None = None,
    top_n: int = 30,
    force_refresh: bool = False,
) -> list[str]:
    """Convenience wrapper returning only the normalized unique ticker list."""
    tickers, _ = build_universe(custom_tickers=custom_tickers, top_n=top_n, force_refresh=force_refresh)
    return tickers


if __name__ == "__main__":
    t0 = time.perf_counter()
    tickers_list, snap_df = build_universe(force_refresh=True)
    elapsed_live = time.perf_counter() - t0

    t1 = time.perf_counter()
    cached_tickers, cached_df = build_universe(force_refresh=False)
    elapsed_cached = time.perf_counter() - t1

    print("=" * 78)
    print(f"[US Value Screener] Universe Extraction Complete")
    print(f"Source           : {snap_df['Universe_Source'].iloc[0]}")
    print(f"Unique Tickers   : {len(tickers_list)} stocks (Live: {elapsed_live:.2f}s | SQLite Cache: {elapsed_cached*1000:.1f}ms)")
    print(f"Cache Match Check: {tickers_list == cached_tickers and len(snap_df) == len(cached_df)}")
    print(f"GOOGL in / GOOG out: {'GOOGL' in tickers_list} / {'GOOG' not in tickers_list}")
    print(f"BRK-B normalized : {'BRK-B' in tickers_list} (BRK.B present: {'BRK.B' in tickers_list})")
    print("=" * 78)

    print("\n[1] Index Membership Breakdown (SP500 / NDX100 / BOTH):")
    idx_counts = snap_df["Index_Tag"].value_counts()
    for tag in ("BOTH", "SP500", "NDX100"):
        if tag in idx_counts:
            members = snap_df.loc[snap_df["Index_Tag"] == tag, "Ticker"].tolist()
            print(f"  - {tag:<6}: {idx_counts[tag]:>2} stocks -> {', '.join(members)}")

    print("\n[2] Scoring Track Breakdown (Standard vs Financial):")
    for track, count in snap_df["Track"].value_counts().items():
        sample_members = snap_df.loc[snap_df["Track"] == track, "Ticker"].tolist()
        preview = ", ".join(sample_members[:12]) + (" ..." if len(sample_members) > 12 else "")
        print(f"  - {track:<9}: {count:>2} stocks ({preview})")

    print("\n[3] Sector Distribution:")
    for sector, count in snap_df["Sector"].value_counts().items():
        pct = count / len(snap_df) * 100
        print(f"  - {sector:<24}: {count:>2} ({pct:5.1f}%)")

    print("\n[4] Top 15 Universe Snapshot Preview:")
    preview_cols = [
        "Ticker",
        "Index_Tag",
        "Track",
        "Sector",
        "Market_Cap_B",
        "Price",
        "PE",
        "Fwd_PE",
        "PEG",
        "ROE_Pct",
        "ROIC_Pct",
        "Oper_Margin_Pct",
        "Perf_YTD_Pct",
    ]
    print(snap_df[preview_cols].head(15).to_string(index=False))
