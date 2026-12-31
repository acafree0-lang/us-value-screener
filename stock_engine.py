"""Stock price technicals, 5Y SEC XBRL / yfinance quarterly financials, and historical valuation engine."""

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from edgar import Company, set_identity

from config import (
    ACTION_SIGNAL_LABELS,
    ADR_FOREIGN_FALLBACK_TICKERS,
    BASE_DIR,
    BB_NUM_STD,
    BB_WINDOW,
    ESTIMATE_HISTORY_BRANCH,
    ESTIMATE_HISTORY_CSV_RELPATH,
    SEC_FILING_LAG_DAYS,
    SMA_WINDOW,
    TTL_DAILY_DATA,
    TTL_QUARTERLY_FINANCIALS,
    get_edgar_identity,
    get_github_repo,
    get_github_token,
    is_financial_track,
    normalize_ticker,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

PRICE_CACHE_PREFIX = "prices:daily_5y_v1:"
FIN_CACHE_PREFIX = "financials:quarterly_5y_v1:"
FX_CACHE_PREFIX = "fx:daily_5y_v1:"
EARNINGS_CACHE_PREFIX = "earnings:next_v1:"
ESTIMATE_REV_CACHE_PREFIX = "estimates:rev_v2:"
ESTIMATE_HISTORY_CACHE_KEY = "estimates:history_csv_v1"
CONSENSUS_PER_CAP = 45.0
MIN_REV_HISTORY_TRADING_DAYS = 14

_EDGAR_INITIALIZED = False


def _ensure_edgar_identity() -> None:
    """Configure SEC EDGAR User-Agent identity once per process."""
    global _EDGAR_INITIALIZED
    if not _EDGAR_INITIALIZED:
        identity = get_edgar_identity() or "USValueScreener research@example.com"
        set_identity(identity)
        _EDGAR_INITIALIZED = True


# ---------------------------------------------------------------------------
# 1. Batch 5-Year Daily OHLCV & Technical Indicators (SMA 200 & BB(40, 2))
# ---------------------------------------------------------------------------
def compute_technical_indicators(price_df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA_200, SMA_200_diff_pct, and Bollinger Bands (40, 2) + %B to a daily OHLCV DataFrame."""
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return pd.DataFrame()

    df = price_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"])
    if df.empty:
        return df

    for col in ("Open", "High", "Low", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["SMA_200"] = df["Close"].rolling(SMA_WINDOW, min_periods=min(50, len(df))).mean()
    df["SMA_200_diff_pct"] = (df["Close"] / df["SMA_200"] - 1.0) * 100.0

    min_bb = min(20, len(df))
    df["BB40_mid"] = df["Close"].rolling(BB_WINDOW, min_periods=min_bb).mean()
    bb_std = df["Close"].rolling(BB_WINDOW, min_periods=min_bb).std(ddof=0)
    df["BB40_upper"] = df["BB40_mid"] + BB_NUM_STD * bb_std
    df["BB40_lower"] = df["BB40_mid"] - BB_NUM_STD * bb_std

    band_width = (df["BB40_upper"] - df["BB40_lower"]).replace(0.0, np.nan)
    df["BB40_pct_b"] = (df["Close"] - df["BB40_lower"]) / band_width
    df.index.name = "Date"
    return df


def fetch_batch_prices(
    tickers: list[str],
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
    chunk_size: int = 35,
) -> dict[str, pd.DataFrame]:
    """Fetch 5-year daily OHLCV + technicals for all tickers using chunked batch yf.download and 12h SQLite cache."""
    cache_mgr = cache or default_cache
    norm_tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers if normalize_ticker(t)))
    results: dict[str, pd.DataFrame] = {}
    missing: list[str] = []

    if not force_refresh:
        for sym in norm_tickers:
            cached = cache_mgr.get(f"{PRICE_CACHE_PREFIX}{sym}", max_age_seconds=TTL_DAILY_DATA)
            if isinstance(cached, pd.DataFrame) and not cached.empty and "Close" in cached.columns:
                results[sym] = compute_technical_indicators(cached)
            else:
                missing.append(sym)
    else:
        missing = list(norm_tickers)

    if missing:
        eff_chunk = max(1, int(chunk_size or 35))
        for start in range(0, len(missing), eff_chunk):
            chunk_syms = missing[start : start + eff_chunk]
            try:
                raw = yf.download(
                    chunk_syms,
                    period="5y",
                    group_by="ticker",
                    auto_adjust=False,
                    progress=False,
                    threads=True,
                )
            except Exception as exc:
                logger.warning("Batch yf.download chunk failed (%s); falling back to per-ticker download.", exc)
                raw = pd.DataFrame()

            has_multi = isinstance(raw.columns, pd.MultiIndex) if raw is not None and not raw.empty else False

            for sym in chunk_syms:
                sub = pd.DataFrame()
                if raw is not None and not raw.empty:
                    if has_multi:
                        lvl0 = raw.columns.get_level_values(0)
                        lvl_last = raw.columns.get_level_values(-1)
                        if sym in lvl0:
                            sub = raw[sym].dropna(how="all").copy()
                        elif sym in lvl_last:
                            sub = raw.xs(sym, axis=1, level=-1).dropna(how="all").copy()
                    elif len(chunk_syms) == 1:
                        sub = raw.dropna(how="all").copy()

                # Single-ticker retry if batch missed one symbol
                if sub.empty or "Close" not in sub.columns or sub["Close"].dropna().empty:
                    try:
                        sub = yf.Ticker(sym).history(period="5y", auto_adjust=False)
                    except Exception as exc:
                        logger.warning("Single-ticker price retry failed for %s: %s", sym, exc)
                        sub = pd.DataFrame()

                if not sub.empty and "Close" in sub.columns and not sub["Close"].dropna().empty:
                    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                    clean_ohlcv = sub[keep_cols].copy()
                    if isinstance(clean_ohlcv.index, pd.DatetimeIndex) and clean_ohlcv.index.tz is not None:
                        clean_ohlcv.index = clean_ohlcv.index.tz_localize(None)
                    clean_ohlcv.index.name = "Date"
                    cache_mgr.set(f"{PRICE_CACHE_PREFIX}{sym}", clean_ohlcv, ttl_seconds=TTL_DAILY_DATA)
                    results[sym] = compute_technical_indicators(clean_ohlcv)
                else:
                    stale = cache_mgr.get(f"{PRICE_CACHE_PREFIX}{sym}", allow_stale=True)
                    if isinstance(stale, pd.DataFrame) and not stale.empty:
                        results[sym] = compute_technical_indicators(stale)

            if start + eff_chunk < len(missing):
                time.sleep(0.35)

    return results


# ---------------------------------------------------------------------------
# 2. SEC EDGAR (edgartools v6+) 20-Quarter XBRL Extractor
# ---------------------------------------------------------------------------
def _pick_concept_series(
    stmt_df: pd.DataFrame | None,
    q_cols: list[str],
    concepts: list[str],
    label_keywords: tuple[str, ...] = (),
) -> pd.Series:
    """Extract the best matching numeric row across `q_cols` from an edgartools statement DataFrame."""
    empty = pd.Series(np.nan, index=q_cols, dtype="float64")
    if stmt_df is None or stmt_df.empty or not q_cols:
        return empty

    valid_qcols = [c for c in q_cols if c in stmt_df.columns]
    if not valid_qcols:
        return empty

    # Normalize index names by stripping namespace prefixes like 'us-gaap_' or 'us-gaap:'
    idx_clean = pd.Index([str(i).split(":")[-1].split("_", 1)[-1] if str(i).startswith(("us-gaap_", "ifrs-full_", "dei_")) else str(i).split(":")[-1] for i in stmt_df.index])

    for concept in concepts:
        matches = np.where(idx_clean == concept)[0]
        for pos in matches:
            row = pd.to_numeric(stmt_df.iloc[pos][valid_qcols], errors="coerce")
            if row.notna().sum() >= 2:
                return row.reindex(q_cols)

    # Fallback: case-insensitive label match on non-abstract rows
    if label_keywords and "label" in stmt_df.columns:
        is_abs = stmt_df["is_abstract"].fillna(False) if "is_abstract" in stmt_df.columns else pd.Series(False, index=stmt_df.index)
        labels = stmt_df["label"].fillna("").astype(str).str.lower()
        for kw in label_keywords:
            mask = (~is_abs) & labels.str.contains(kw.lower(), regex=False)
            for pos in np.where(mask)[0]:
                row = pd.to_numeric(stmt_df.iloc[pos][valid_qcols], errors="coerce")
                if row.notna().sum() >= 2:
                    return row.reindex(q_cols)

    return empty


def _resolve_edgar_period_dates(facts: Any, q_cols: list[str]) -> dict[str, pd.Timestamp]:
    """Map edgartools fiscal column labels ('Q4 2026', 'Q2 2027') to exact SEC calendar period_end dates."""
    fdf = facts.to_dataframe()
    mapping: dict[str, pd.Timestamp] = {}
    if fdf is not None and not fdf.empty and {"fiscal_year", "fiscal_period", "period_end"}.issubset(fdf.columns):
        work = fdf.dropna(subset=["fiscal_year", "fiscal_period", "period_end"]).copy()
        work["period_end_dt"] = pd.to_datetime(work["period_end"], errors="coerce")
        work = work.dropna(subset=["period_end_dt"])
        # Filter out bogus far-future dates
        max_reasonable = pd.Timestamp.now().normalize() + pd.Timedelta(days=30)
        work = work[work["period_end_dt"] <= max_reasonable]

        for qc in q_cols:
            parts = qc.strip().split()
            if len(parts) != 2:
                continue
            fp, fy_str = parts[0], parts[1]
            try:
                fy = int(fy_str)
            except ValueError:
                continue

            sub = work[(work["fiscal_year"] == fy) & (work["fiscal_period"] == fp)]
            if sub.empty and fp == "Q4":
                sub = work[(work["fiscal_year"] == fy) & (work["fiscal_period"] == "FY")]
            if not sub.empty:
                modes = sub["period_end_dt"].mode()
                mapping[qc] = pd.Timestamp(modes.iloc[0]).normalize()

    # Fill any unmapped fiscal period by stepping 91 days from neighboring quarters of the same company
    for idx, qc in enumerate(q_cols):
        if qc in mapping:
            continue
        # q_cols in edgartools are ordered newest -> oldest
        if idx > 0 and q_cols[idx - 1] in mapping:
            mapping[qc] = mapping[q_cols[idx - 1]] - pd.Timedelta(days=91)
        elif idx + 1 < len(q_cols) and q_cols[idx + 1] in mapping:
            mapping[qc] = mapping[q_cols[idx + 1]] + pd.Timedelta(days=91)

    return mapping


def _extract_edgar_quarterly(ticker: str) -> pd.DataFrame:
    """Extract up to 22 quarters of standardized fundamentals from edgartools v6+."""
    _ensure_edgar_identity()
    company = Company(ticker)
    facts = company.get_facts()
    if facts is None:
        return pd.DataFrame()

    inc_df = facts.income_statement(periods=22, period="quarterly", as_dataframe=True)
    bs_df = facts.balance_sheet(periods=22, period="quarterly", as_dataframe=True)
    # Important SPEC.md v6+ rule: use cash_flow_statement() (NOT cashflow_statement())
    cf_df = facts.cash_flow_statement(periods=22, period="quarterly", as_dataframe=True)

    if not isinstance(inc_df, pd.DataFrame) or inc_df.empty:
        return pd.DataFrame()

    # Collect union of 'Q# YYYY' columns in chronological order
    all_q_cols: list[str] = []
    for df_part in (inc_df, bs_df, cf_df):
        if isinstance(df_part, pd.DataFrame):
            for c in df_part.columns:
                if isinstance(c, str) and c.startswith("Q") and " " in c and c not in all_q_cols:
                    all_q_cols.append(c)

    if len(all_q_cols) < 4:
        return pd.DataFrame()

    period_map = _resolve_edgar_period_dates(facts, all_q_cols)
    valid_q_cols = [c for c in all_q_cols if c in period_map]
    if len(valid_q_cols) < 4:
        return pd.DataFrame()

    # Revenue (Standard + Bank Net Interest + Noninterest fallback)
    rev = _pick_concept_series(
        inc_df,
        valid_q_cols,
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
            "RevenuesNetOfInterestExpense",
            "OperatingRevenue",
            "TotalRevenuesAndOtherIncome",
        ],
        label_keywords=("total revenue", "net sales", "total net revenue", "operating revenue"),
    )
    nii = _pick_concept_series(
        inc_df,
        valid_q_cols,
        ["InterestIncomeExpenseNet", "InterestIncomeExpenseAfterProvisionForLoanLoss"],
        label_keywords=("net interest income",),
    )
    non_ii = _pick_concept_series(
        inc_df,
        valid_q_cols,
        ["NoninterestIncome", "NoninterestIncomeOtherOperatingIncome"],
        label_keywords=("noninterest income",),
    )
    if rev.notna().sum() < 4 and (nii.notna().sum() >= 4 or non_ii.notna().sum() >= 4):
        rev = nii.fillna(0.0) + non_ii.fillna(0.0)
        rev = rev.where(nii.notna() | non_ii.notna(), np.nan)

    # Also query direct EntityFacts concept table if bank NoninterestIncome wasn't surfaced in inc_df
    if rev.notna().sum() < 4:
        fdf = facts.to_dataframe()
        if fdf is not None and not fdf.empty:
            rev_fallback_concepts = [
                "us-gaap:RevenuesNetOfInterestExpense",
                "us-gaap:Revenues",
                "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            ]
            for rc in rev_fallback_concepts:
                sub = fdf[(fdf["concept"] == rc) & (fdf["period_type"] == "duration")].copy()
                if not sub.empty:
                    sub["pe"] = pd.to_datetime(sub["period_end"], errors="coerce")
                    sub["ps"] = pd.to_datetime(sub["period_start"], errors="coerce")
                    sub["days"] = (sub["pe"] - sub["ps"]).dt.days
                    q_sub = sub[(sub["days"] >= 75) & (sub["days"] <= 105)]
                    if len(q_sub) >= 4:
                        by_pe = q_sub.groupby(q_sub["pe"].dt.normalize())["numeric_value"].last()
                        mapped_vals = {
                            qc: by_pe.loc[period_map[qc]]
                            for qc in valid_q_cols
                            if period_map[qc] in by_pe.index
                        }
                        if len(mapped_vals) >= 4:
                            rev = pd.Series(mapped_vals).reindex(valid_q_cols)
                            break

            if rev.notna().sum() < 4 and nii.notna().sum() >= 4:
                sub_ni = fdf[(fdf["concept"] == "us-gaap:NoninterestIncome") & (fdf["period_type"] == "duration")].copy()
                if not sub_ni.empty:
                    sub_ni["pe"] = pd.to_datetime(sub_ni["period_end"], errors="coerce")
                    sub_ni["ps"] = pd.to_datetime(sub_ni["period_start"], errors="coerce")
                    sub_ni["days"] = (sub_ni["pe"] - sub_ni["ps"]).dt.days
                    q_ni = sub_ni[(sub_ni["days"] >= 75) & (sub_ni["days"] <= 105)]
                    by_pe = q_ni.groupby(q_ni["pe"].dt.normalize())["numeric_value"].last()
                    non_ii_mapped = pd.Series(
                        {qc: by_pe.get(period_map[qc], np.nan) for qc in valid_q_cols}
                    ).reindex(valid_q_cols)
                    rev = nii.fillna(0.0) + non_ii_mapped.fillna(0.0)
                    rev = rev.where(nii.notna() | non_ii_mapped.notna(), np.nan)

    cost_rev = _pick_concept_series(
        inc_df,
        valid_q_cols,
        ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices"],
        label_keywords=("cost of revenue", "cost of sales", "cost of goods"),
    )
    gross_profit = _pick_concept_series(
        inc_df,
        valid_q_cols,
        ["GrossProfit", "GrossProfit_Calculated"],
        label_keywords=("gross profit", "gross margin"),
    )
    calc_gp = rev - cost_rev
    gross_profit = gross_profit.combine_first(calc_gp)

    op_inc = _pick_concept_series(
        inc_df,
        valid_q_cols,
        [
            "OperatingIncomeLoss",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        ],
        label_keywords=("operating income", "operating profit", "income before income tax"),
    )

    net_inc = _pick_concept_series(
        inc_df,
        valid_q_cols,
        [
            "NetIncomeLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "ProfitLoss",
        ],
        label_keywords=("net income",),
    )

    da_cf = _pick_concept_series(
        cf_df if isinstance(cf_df, pd.DataFrame) else None,
        valid_q_cols,
        [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "Depreciation",
            "DepreciationAmortizationAndAccretionNet",
        ],
        label_keywords=("depreciation",),
    )
    da_inc = _pick_concept_series(
        inc_df,
        valid_q_cols,
        [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "AmortizationOfIntangibleAssets",
        ],
        label_keywords=("depreciation",),
    )
    da = da_cf.abs().combine_first(da_inc.abs())
    ebitda = op_inc + da.fillna(0.0)
    ebitda = ebitda.where(op_inc.notna(), np.nan)

    ocf = _pick_concept_series(
        cf_df if isinstance(cf_df, pd.DataFrame) else None,
        valid_q_cols,
        [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        label_keywords=("operating activities",),
    )
    capex = _pick_concept_series(
        cf_df if isinstance(cf_df, pd.DataFrame) else None,
        valid_q_cols,
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "PaymentsToAcquirePropertyPlantAndEquipmentAndIntangibleAssets",
        ],
        label_keywords=("property, plant", "capital expenditure", "additions to property"),
    ).abs()
    fcf = (ocf - capex.fillna(0.0)).where(ocf.notna(), np.nan)

    buybacks = _pick_concept_series(
        cf_df if isinstance(cf_df, pd.DataFrame) else None,
        valid_q_cols,
        ["PaymentsForRepurchaseOfCommonStock", "StockRepurchasedAndRetiredDuringPeriodValue"],
        label_keywords=("repurchase of common stock",),
    ).abs()
    dividends = _pick_concept_series(
        cf_df if isinstance(cf_df, pd.DataFrame) else None,
        valid_q_cols,
        ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
        label_keywords=("dividends paid", "payment of dividends"),
    ).abs()

    # Balance sheet items
    bs_valid = bs_df if isinstance(bs_df, pd.DataFrame) else None
    assets = _pick_concept_series(bs_valid, valid_q_cols, ["Assets"], label_keywords=("total assets", "assets"))
    liabilities = _pick_concept_series(bs_valid, valid_q_cols, ["Liabilities"], label_keywords=("total liabilities",))
    equity = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "PartnersCapital",
        ],
        label_keywords=("stockholders' equity", "shareholders' equity", "total equity"),
    )
    equity = equity.combine_first(assets - liabilities)

    cash_only = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        [
            "CashCashEquivalentsAndShortTermInvestments",
            "CashAndCashEquivalentsAtCarryingValue",
            "CashAndDueFromBanks",
        ],
        label_keywords=("cash and cash equivalents",),
    )
    st_inv = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        ["MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "ShortTermInvestments"],
        label_keywords=("marketable securities", "short-term investments"),
    )
    # Only add st_inv if cash_only wasn't already CashCashEquivalentsAndShortTermInvestments
    cash_combined = cash_only.fillna(0.0) + st_inv.fillna(0.0)
    cash = cash_combined.where(cash_only.notna() | st_inv.notna(), 0.0)

    total_debt_all = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        [
            "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
            "DebtAndCapitalLeaseObligations",
        ],
    )
    lt_debt = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
        label_keywords=("long-term debt",),
    )
    st_debt = _pick_concept_series(
        bs_valid,
        valid_q_cols,
        ["LongTermDebtCurrent", "ShortTermBorrowings", "DebtCurrent", "CommercialPaper"],
        label_keywords=("short-term debt", "current maturities", "current portion of long-term debt"),
    )
    summed_debt = (lt_debt.fillna(0.0) + st_debt.fillna(0.0)).where(lt_debt.notna() | st_debt.notna(), np.nan)
    total_debt = total_debt_all.combine_first(summed_debt).fillna(0.0)
    net_debt = total_debt - cash

    shares = _pick_concept_series(
        inc_df,
        valid_q_cols,
        [
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic",
        ],
        label_keywords=("shares outstanding, diluted", "diluted shares"),
    )
    if shares.notna().sum() < 3:
        shares_bs = _pick_concept_series(
            bs_valid,
            valid_q_cols,
            ["CommonStockSharesOutstanding", "CommonStockSharesIssued"],
            label_keywords=("shares outstanding",),
        )
        shares = shares.combine_first(shares_bs)

    # Fallback: derive shares = NetIncome / DilutedEPS for Q4 slots where weighted avg shares is NaN
    eps_dil = _pick_concept_series(
        inc_df,
        valid_q_cols,
        ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
        label_keywords=("earnings per share",),
    )
    derived_shares = pd.Series(
        np.where((eps_dil.abs() > 1e-4) & net_inc.notna(), (net_inc / eps_dil).abs(), np.nan),
        index=valid_q_cols,
    )
    shares = shares.combine_first(derived_shares)

    q_df = pd.DataFrame(
        {
            "fiscal_label": valid_q_cols,
            "period_end": [period_map[c] for c in valid_q_cols],
            "revenue": rev.values,
            "gross_profit": gross_profit.values,
            "operating_income": op_inc.values,
            "net_income": net_inc.values,
            "ebitda": ebitda.values,
            "ocf": ocf.values,
            "capex": capex.values,
            "fcf": fcf.values,
            "buybacks": buybacks.values,
            "dividends": dividends.values,
            "total_assets": assets.values,
            "total_equity": equity.values,
            "cash": cash.values,
            "total_debt": total_debt.values,
            "net_debt": net_debt.values,
            "shares": shares.values,
            "source": "SEC_EDGAR_XBRL",
        }
    )
    q_df = q_df.sort_values("period_end", ascending=True).drop_duplicates(subset=["period_end"], keep="last").reset_index(drop=True)
    q_df["shares"] = q_df["shares"].interpolate(method="linear", limit_direction="both").ffill().bfill()
    q_df["total_equity"] = q_df["total_equity"].ffill()
    q_df["net_debt"] = q_df["net_debt"].ffill().fillna(0.0)

    if q_df["net_income"].notna().sum() < 4 and q_df["revenue"].notna().sum() < 4:
        return pd.DataFrame()
    return q_df


# ---------------------------------------------------------------------------
# 3. yfinance Quarterly + Annual Fallback Extractor (with FX conversion for ADRs)
# ---------------------------------------------------------------------------
def _get_fx_series(from_ccy: str, to_ccy: str, cache_mgr: SQLiteCacheManager) -> pd.Series | float:
    """Fetch 5Y daily FX conversion multiplier (from_ccy -> to_ccy) with 12h caching."""
    f_ccy = (from_ccy or "USD").upper().strip()
    t_ccy = (to_ccy or "USD").upper().strip()
    if f_ccy == t_ccy:
        return 1.0

    cache_key = f"{FX_CACHE_PREFIX}{f_ccy}_{t_ccy}"
    cached = cache_mgr.get(cache_key, max_age_seconds=TTL_DAILY_DATA)
    if isinstance(cached, pd.DataFrame) and not cached.empty and "rate" in cached.columns:
        s = cached["rate"].copy()
        s.index = pd.to_datetime(s.index)
        return s.sort_index()

    pair_direct = f"{f_ccy}{t_ccy}=X"
    pair_inv = f"{t_ccy}{f_ccy}=X"
    try:
        hist = yf.Ticker(pair_direct).history(period="6y", auto_adjust=False)
        if hist is not None and not hist.empty and "Close" in hist.columns:
            s = hist["Close"].dropna()
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            cache_mgr.set(cache_key, pd.DataFrame({"rate": s}), ttl_seconds=TTL_DAILY_DATA)
            return s.sort_index()
    except Exception:
        pass

    try:
        hist_inv = yf.Ticker(pair_inv).history(period="6y", auto_adjust=False)
        if hist_inv is not None and not hist_inv.empty and "Close" in hist_inv.columns:
            s = (1.0 / hist_inv["Close"].replace(0, np.nan)).dropna()
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            cache_mgr.set(cache_key, pd.DataFrame({"rate": s}), ttl_seconds=TTL_DAILY_DATA)
            return s.sort_index()
    except Exception:
        pass

    return 1.0


def _yf_pick_row(df: pd.DataFrame | None, candidates: list[str]) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype="float64")
    idx_map = {str(k).strip().lower(): k for k in df.index}
    for cand in candidates:
        key = cand.strip().lower()
        if key in idx_map:
            s = pd.to_numeric(df.loc[idx_map[key]], errors="coerce")
            if s.notna().any():
                return s
    return pd.Series(np.nan, index=df.columns, dtype="float64")


def _parse_yf_statement_triplet(
    inc: pd.DataFrame | None,
    bs: pd.DataFrame | None,
    cf: pd.DataFrame | None,
    is_annual: bool = False,
) -> pd.DataFrame:
    """Parse a (income_stmt, balance_sheet, cashflow) triplet from yfinance into standard quarterly rows."""
    if inc is None or inc.empty:
        return pd.DataFrame()

    cols = sorted([pd.Timestamp(c).tz_localize(None) if getattr(pd.Timestamp(c), "tzinfo", None) else pd.Timestamp(c) for c in inc.columns])
    if not cols:
        return pd.DataFrame()

    def _reidx(df_src: pd.DataFrame | None) -> pd.DataFrame:
        if df_src is None or df_src.empty:
            return pd.DataFrame(columns=cols)
        cp = df_src.copy()
        cp.columns = [pd.Timestamp(c).tz_localize(None) if getattr(pd.Timestamp(c), "tzinfo", None) else pd.Timestamp(c) for c in cp.columns]
        return cp

    inc_c, bs_c, cf_c = _reidx(inc), _reidx(bs), _reidx(cf)
    all_dates = sorted(set(inc_c.columns) | set(bs_c.columns) | set(cf_c.columns))

    rev = _yf_pick_row(inc_c, ["Total Revenue", "Operating Revenue", "Net Interest Income"]).reindex(all_dates)
    gp = _yf_pick_row(inc_c, ["Gross Profit"]).reindex(all_dates)
    cost = _yf_pick_row(inc_c, ["Cost Of Revenue", "Reconciled Cost Of Revenue"]).reindex(all_dates)
    gp = gp.combine_first(rev - cost)

    op_inc = _yf_pick_row(
        inc_c,
        ["Operating Income", "Total Operating Income As Reported", "EBIT", "Pretax Income"],
    ).reindex(all_dates)
    net_inc = _yf_pick_row(
        inc_c,
        [
            "Net Income Common Stockholders",
            "Net Income",
            "Diluted NI Availto Com Stockholders",
            "Net Income From Continuing Operation Net Minority Interest",
        ],
    ).reindex(all_dates)
    ebitda = _yf_pick_row(inc_c, ["EBITDA", "Normalized EBITDA"]).reindex(all_dates)
    da = _yf_pick_row(
        inc_c,
        ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"],
    ).reindex(all_dates)
    da_cf = _yf_pick_row(cf_c, ["Depreciation And Amortization", "Depreciation Amortization Depletion"]).reindex(all_dates)
    da = da.abs().combine_first(da_cf.abs())
    ebitda = ebitda.combine_first(op_inc + da.fillna(0.0))

    ocf = _yf_pick_row(
        cf_c,
        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    ).reindex(all_dates)
    capex = _yf_pick_row(cf_c, ["Capital Expenditure", "Capital Expenditure Reported"]).reindex(all_dates).abs()
    fcf = _yf_pick_row(cf_c, ["Free Cash Flow"]).reindex(all_dates)
    fcf = fcf.combine_first(ocf - capex.fillna(0.0))

    buybacks = _yf_pick_row(
        cf_c,
        ["Repurchase Of Capital Stock", "Common Stock Payments"],
    ).reindex(all_dates).abs()
    dividends = _yf_pick_row(
        cf_c,
        ["Cash Dividends Paid", "Common Stock Dividend Paid"],
    ).reindex(all_dates).abs()

    assets = _yf_pick_row(bs_c, ["Total Assets"]).reindex(all_dates)
    equity = _yf_pick_row(
        bs_c,
        ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    ).reindex(all_dates)
    cash = _yf_pick_row(
        bs_c,
        [
            "Cash Cash Equivalents And Short Term Investments",
            "Cash And Cash Equivalents",
            "Cash Financial",
        ],
    ).reindex(all_dates).fillna(0.0)
    debt = _yf_pick_row(bs_c, ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"]).reindex(all_dates).fillna(0.0)
    net_debt = _yf_pick_row(bs_c, ["Net Debt"]).reindex(all_dates)
    net_debt = net_debt.combine_first(debt - cash)

    shares = _yf_pick_row(
        inc_c,
        ["Diluted Average Shares", "Basic Average Shares"],
    ).reindex(all_dates)
    shares_bs = _yf_pick_row(bs_c, ["Ordinary Shares Number", "Share Issued"]).reindex(all_dates)
    shares = shares.combine_first(shares_bs)

    if not is_annual:
        out = pd.DataFrame(
            {
                "fiscal_label": [f"YF_Q_{d.strftime('%Y-%m')}" for d in all_dates],
                "period_end": [d.normalize() for d in all_dates],
                "revenue": rev.values,
                "gross_profit": gp.values,
                "operating_income": op_inc.values,
                "net_income": net_inc.values,
                "ebitda": ebitda.values,
                "ocf": ocf.values,
                "capex": capex.values,
                "fcf": fcf.values,
                "buybacks": buybacks.values,
                "dividends": dividends.values,
                "total_assets": assets.values,
                "total_equity": equity.values,
                "cash": cash.values,
                "total_debt": debt.values,
                "net_debt": net_debt.values,
                "shares": shares.values,
                "source": "yfinance_Quarterly",
            }
        )
        return out

    # Convert each annual column into 4 synthetic quarterly rows (flow / 4.0, point-in-time balance sheet)
    # so 4-quarter rolling TTM seamlessly spans full 5-year history for 20-F ADR filers (ASML, AZN, etc.)
    synth_rows: list[dict[str, Any]] = []
    for d in all_dates:
        for q_offset in (3, 2, 1, 0):
            q_end = (d - pd.DateOffset(months=3 * q_offset)).normalize()
            synth_rows.append(
                {
                    "fiscal_label": f"YF_FY{d.year}_Q{4 - q_offset}",
                    "period_end": q_end,
                    "revenue": rev.loc[d] / 4.0 if pd.notna(rev.loc[d]) else np.nan,
                    "gross_profit": gp.loc[d] / 4.0 if pd.notna(gp.loc[d]) else np.nan,
                    "operating_income": op_inc.loc[d] / 4.0 if pd.notna(op_inc.loc[d]) else np.nan,
                    "net_income": net_inc.loc[d] / 4.0 if pd.notna(net_inc.loc[d]) else np.nan,
                    "ebitda": ebitda.loc[d] / 4.0 if pd.notna(ebitda.loc[d]) else np.nan,
                    "ocf": ocf.loc[d] / 4.0 if pd.notna(ocf.loc[d]) else np.nan,
                    "capex": capex.loc[d] / 4.0 if pd.notna(capex.loc[d]) else np.nan,
                    "fcf": fcf.loc[d] / 4.0 if pd.notna(fcf.loc[d]) else np.nan,
                    "buybacks": buybacks.loc[d] / 4.0 if pd.notna(buybacks.loc[d]) else np.nan,
                    "dividends": dividends.loc[d] / 4.0 if pd.notna(dividends.loc[d]) else np.nan,
                    "total_assets": assets.loc[d],
                    "total_equity": equity.loc[d],
                    "cash": cash.loc[d],
                    "total_debt": debt.loc[d],
                    "net_debt": net_debt.loc[d],
                    "shares": shares.loc[d],
                    "source": "yfinance_AnnualSynth",
                }
            )
    return pd.DataFrame(synth_rows)


def _extract_yfinance_quarterly(ticker: str, cache_mgr: SQLiteCacheManager) -> pd.DataFrame:
    """Fallback financial extractor combining yfinance quarterly + annual statements and FX conversion."""
    tk = yf.Ticker(ticker)
    q_df = _parse_yf_statement_triplet(
        tk.quarterly_income_stmt,
        tk.quarterly_balance_sheet,
        tk.quarterly_cashflow,
        is_annual=False,
    )
    a_df = _parse_yf_statement_triplet(
        tk.income_stmt,
        tk.balance_sheet,
        tk.cashflow,
        is_annual=True,
    )

    if q_df.empty and a_df.empty:
        return pd.DataFrame()

    if not q_df.empty and not a_df.empty:
        q_flow_valid = q_df[q_df["revenue"].notna() | q_df["net_income"].notna() | q_df["ocf"].notna()]
        earliest_q = (q_flow_valid["period_end"].min() if not q_flow_valid.empty else q_df["period_end"].min()) - pd.Timedelta(days=45)
        older_a = a_df[a_df["period_end"] < earliest_q]
        merged = pd.concat([older_a, q_df], ignore_index=True)
        merged["source"] = "yfinance_Fallback"
    elif not q_df.empty:
        merged = q_df.copy()
        merged["source"] = "yfinance_Fallback"
    else:
        merged = a_df.copy()
        merged["source"] = "yfinance_Fallback"

    merged = merged.sort_values("period_end", ascending=True).drop_duplicates(subset=["period_end"], keep="last").reset_index(drop=True)

    # FX alignment if financialCurrency != trading currency (e.g., ASML reports EUR, trades USD)
    try:
        info = tk.info or {}
        trade_ccy = str(info.get("currency") or "USD").upper()
        fin_ccy = str(info.get("financialCurrency") or trade_ccy).upper()
    except Exception:
        trade_ccy, fin_ccy = "USD", "USD"

    if fin_ccy != trade_ccy:
        fx = _get_fx_series(fin_ccy, trade_ccy, cache_mgr)
        monetary_cols = [
            "revenue",
            "gross_profit",
            "operating_income",
            "net_income",
            "ebitda",
            "ocf",
            "capex",
            "fcf",
            "buybacks",
            "dividends",
            "total_assets",
            "total_equity",
            "cash",
            "total_debt",
            "net_debt",
        ]
        if isinstance(fx, pd.Series) and not fx.empty:
            fx_df = pd.DataFrame(
                {
                    "fx_date": pd.to_datetime(fx.index).tz_localize(None).astype("datetime64[ns]"),
                    "fx_rate": fx.values,
                }
            ).sort_values("fx_date")
            merged_dates = pd.DataFrame(
                {"period_end": pd.to_datetime(merged["period_end"]).dt.tz_localize(None).astype("datetime64[ns]")}
            ).sort_values("period_end")
            matched_fx = pd.merge_asof(
                merged_dates,
                fx_df,
                left_on="period_end",
                right_on="fx_date",
                direction="backward",
            )["fx_rate"].bfill().ffill().fillna(1.0)
            for col in monetary_cols:
                merged[col] = merged[col] * matched_fx.values
        elif isinstance(fx, (int, float)) and fx != 1.0:
            for col in monetary_cols:
                merged[col] = merged[col] * float(fx)

    if merged["shares"].isna().all():
        try:
            sh = tk.fast_info.get("shares")
            if sh and sh > 0:
                merged["shares"] = float(sh)
        except Exception:
            pass

    merged["shares"] = merged["shares"].interpolate(method="linear", limit_direction="both").ffill().bfill()
    merged["total_equity"] = merged["total_equity"].ffill().bfill()
    merged["net_debt"] = merged["net_debt"].ffill().fillna(0.0)
    return merged


def fetch_ticker_quarterly_financials(
    ticker: str,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> pd.DataFrame:
    """Fetch 5-year quarterly fundamentals for `ticker` (SEC XBRL primary, yfinance automatic fallback, 7d cache)."""
    cache_mgr = cache or default_cache
    sym = normalize_ticker(ticker)
    cache_key = f"{FIN_CACHE_PREFIX}{sym}"

    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_QUARTERLY_FINANCIALS)
        if isinstance(cached, pd.DataFrame) and not cached.empty:
            cached["period_end"] = pd.to_datetime(cached["period_end"], errors="coerce")
            return cached.sort_values("period_end").reset_index(drop=True)

    edgar_df = pd.DataFrame()
    try:
        edgar_df = _extract_edgar_quarterly(sym)
    except Exception as exc:
        logger.info("EDGAR XBRL unavailable for %s (%s); falling back to yfinance.", sym, exc)

    # Trigger yfinance fallback/augmentation whenever EDGAR lacks >=12 quarters or misses EBITDA/FCF rows (e.g. 20-F IFRS ADRs like ASML, AZN)
    is_fin = is_financial_track(sym)
    edgar_incomplete = (
        edgar_df.empty
        or len(edgar_df) < 12
        or edgar_df["revenue"].notna().sum() < 8
        or edgar_df["net_income"].notna().sum() < 8
        or (not is_fin and (edgar_df["ebitda"].notna().sum() < 6 or edgar_df["fcf"].notna().sum() < 6))
    )

    final_df = edgar_df
    if edgar_incomplete or sym in ADR_FOREIGN_FALLBACK_TICKERS:
        try:
            yf_df = _extract_yfinance_quarterly(sym, cache_mgr)
        except Exception as exc:
            logger.warning("yfinance fallback failed for %s: %s", sym, exc)
            yf_df = pd.DataFrame()

        if not yf_df.empty:
            if edgar_df.empty:
                final_df = yf_df
            else:
                edgar_score = (
                    edgar_df["revenue"].notna().sum()
                    + edgar_df["net_income"].notna().sum()
                    + edgar_df["ebitda"].notna().sum()
                    + edgar_df["fcf"].notna().sum()
                )
                yf_score = (
                    yf_df["revenue"].notna().sum()
                    + yf_df["net_income"].notna().sum()
                    + yf_df["ebitda"].notna().sum()
                    + yf_df["fcf"].notna().sum()
                )
                if edgar_df["ebitda"].notna().sum() < 6 and yf_df["ebitda"].notna().sum() >= 8:
                    final_df = yf_df
                else:
                    earliest_edgar = edgar_df["period_end"].min() - pd.Timedelta(days=45)
                    older_yf = yf_df[yf_df["period_end"] < earliest_edgar]
                    if not older_yf.empty:
                        final_df = pd.concat([older_yf, edgar_df], ignore_index=True)
                        final_df["source"] = "Hybrid_EDGAR+yfinance"
                    elif yf_score > edgar_score + 6:
                        final_df = yf_df

    if not final_df.empty:
        final_df = final_df.sort_values("period_end", ascending=True).reset_index(drop=True)
        cache_mgr.set(cache_key, final_df, ttl_seconds=TTL_QUARTERLY_FINANCIALS)
        return final_df

    stale = cache_mgr.get(cache_key, allow_stale=True)
    if isinstance(stale, pd.DataFrame) and not stale.empty:
        stale["period_end"] = pd.to_datetime(stale["period_end"], errors="coerce")
        return stale
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# 4. TTM Metrics, Economic Share Alignment & merge_asof 5Y/1Y Historical Multiples
# ---------------------------------------------------------------------------
def _align_historical_shares(
    shares_raw: pd.Series,
    implied_current_shares: float | None,
) -> pd.Series:
    """Eliminate unadjusted historical split cliffs and align dual-class / ADR share counts (BRK-B, GOOGL, ADRs)."""
    s = pd.to_numeric(shares_raw, errors="coerce").copy()
    if s.dropna().empty:
        if implied_current_shares and implied_current_shares > 0:
            return pd.Series(implied_current_shares, index=shares_raw.index, dtype="float64")
        return s

    s = s.interpolate(method="linear", limit_direction="both").ffill().bfill()

    # Step backward from newest to oldest to smooth any unadjusted >1.9x single-quarter split step
    vals = s.to_numpy(dtype="float64").copy()
    for i in range(len(vals) - 2, -1, -1):
        if vals[i] > 0 and vals[i + 1] > 0:
            ratio = vals[i + 1] / vals[i]
            if ratio > 1.9 or ratio < 0.52:
                # Snap to common integer/simple split ratios if close (2, 3, 4, 5, 10, 15, 20)
                common_splits = np.array([2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 0.5, 0.25, 0.2, 0.1])
                nearest = common_splits[np.argmin(np.abs(common_splits - ratio))]
                if abs(nearest - ratio) / nearest < 0.18:
                    vals[: i + 1] *= nearest

    # Scale entire series if latest share count reflects a single share class / ADR ratio (e.g., BRK-B 1:1500, GOOGL A+B+C)
    if implied_current_shares and implied_current_shares > 0 and vals[-1] > 0:
        scale = implied_current_shares / vals[-1]
        if scale > 1.35 or scale < 0.72:
            vals *= scale

    return pd.Series(vals, index=shares_raw.index, dtype="float64")


def _positive_median(series: pd.Series | None, max_cap: float = 1000.0) -> float:
    """Compute median strictly excluding non-positive and extreme near-zero-denominator artifact multiples."""
    if series is None or series.empty:
        return np.nan
    s = pd.to_numeric(series, errors="coerce")
    valid = s[(s > 0.0) & (s < max_cap)]
    return float(valid.median()) if not valid.empty else np.nan


def _discount_pct(current_val: float, median_val: float) -> float:
    """Positive value = % discount below historical median (undervalued); negative = % premium."""
    if pd.isna(current_val) or pd.isna(median_val) or current_val <= 0 or median_val <= 0:
        return np.nan
    return float((1.0 - current_val / median_val) * 100.0)


def _yoy_growth_pct(curr: float, prev: float) -> float:
    if pd.isna(curr) or pd.isna(prev) or abs(prev) < 1e-9:
        return np.nan
    if prev < 0:
        # Turnaround from loss to profit
        return 100.0 if curr > 0 else np.nan
    return float((curr / prev - 1.0) * 100.0)


def _extract_clean_close_series(price_df: pd.DataFrame | None) -> pd.Series:
    """Extract a sorted, tz-naive, deduplicated numeric Close series from an OHLCV DataFrame."""
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return pd.Series(dtype=float)

    df = price_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    if df.empty:
        return pd.Series(dtype=float)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]
    return pd.to_numeric(df["Close"], errors="coerce").dropna()


def compute_idiosyncratic_shock(
    price_df: pd.DataFrame | None,
    sp500_price_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Detect isolated short-term stock crashes vs S&P 500 (`^GSPC`) with zero extra API calls.

    Triggers `idiosyncratic_shock = True` when:
      - (stock 5D return <= -8.0% AND stock 5D return - S&P 500 5D return <= -6.0%p) OR
      - (stock 10D return <= -12.0% AND stock 10D return - S&P 500 10D return <= -9.0%p)
    """
    out: dict[str, Any] = {
        "ret_5d_pct": np.nan,
        "ret_10d_pct": np.nan,
        "sp500_ret_5d_pct": np.nan,
        "sp500_ret_10d_pct": np.nan,
        "rel_5d_pct": np.nan,
        "rel_10d_pct": np.nan,
        "idiosyncratic_shock": False,
        "summary": "",
    }
    s_close = _extract_clean_close_series(price_df)
    if len(s_close) < 6:
        return out

    curr_s = float(s_close.iloc[-1])
    last_dt = s_close.index[-1]
    if curr_s <= 0:
        return out

    base_s5 = float(s_close.iloc[-6])
    if base_s5 > 0:
        out["ret_5d_pct"] = (curr_s / base_s5 - 1.0) * 100.0
    if len(s_close) >= 11:
        base_s10 = float(s_close.iloc[-11])
        if base_s10 > 0:
            out["ret_10d_pct"] = (curr_s / base_s10 - 1.0) * 100.0

    sp_close_all = _extract_clean_close_series(sp500_price_df)
    if not sp_close_all.empty:
        sp_close = sp_close_all[sp_close_all.index <= last_dt]
        if len(sp_close) >= 6 and float(sp_close.iloc[-1]) > 0:
            curr_sp = float(sp_close.iloc[-1])
            base_sp5 = float(sp_close.iloc[-6])
            if base_sp5 > 0:
                out["sp500_ret_5d_pct"] = (curr_sp / base_sp5 - 1.0) * 100.0
            if len(sp_close) >= 11:
                base_sp10 = float(sp_close.iloc[-11])
                if base_sp10 > 0:
                    out["sp500_ret_10d_pct"] = (curr_sp / base_sp10 - 1.0) * 100.0

    if pd.notna(out["ret_5d_pct"]) and pd.notna(out["sp500_ret_5d_pct"]):
        out["rel_5d_pct"] = float(out["ret_5d_pct"] - out["sp500_ret_5d_pct"])
    if pd.notna(out["ret_10d_pct"]) and pd.notna(out["sp500_ret_10d_pct"]):
        out["rel_10d_pct"] = float(out["ret_10d_pct"] - out["sp500_ret_10d_pct"])

    trig_5d = bool(
        pd.notna(out["ret_5d_pct"])
        and pd.notna(out["rel_5d_pct"])
        and float(out["ret_5d_pct"]) <= -8.0
        and float(out["rel_5d_pct"]) <= -6.0
    )
    trig_10d = bool(
        pd.notna(out["ret_10d_pct"])
        and pd.notna(out["rel_10d_pct"])
        and float(out["ret_10d_pct"]) <= -12.0
        and float(out["rel_10d_pct"]) <= -9.0
    )

    if trig_5d or trig_10d:
        out["idiosyncratic_shock"] = True
        parts_txt: list[str] = []
        if trig_5d:
            parts_txt.append(f"5거래일 {float(out['ret_5d_pct']):+.1f}% (S&P 500 대비 {float(out['rel_5d_pct']):+.1f}%p)")
        if trig_10d:
            parts_txt.append(f"10거래일 {float(out['ret_10d_pct']):+.1f}% (S&P 500 대비 {float(out['rel_10d_pct']):+.1f}%p)")
        out["summary"] = " · ".join(parts_txt)

    return out


def _compute_ttm_cagr_pct(series: pd.Series | None, min_q_span: int = 8, target_q_span: int = 16) -> float:
    """Compute 3~5Y annualized TTM growth rate (%) across `min_q_span..target_q_span` quarters."""
    if series is None or series.empty:
        return np.nan
    s = pd.to_numeric(series, errors="coerce").reset_index(drop=True)
    n = len(s)
    if n <= min_q_span:
        return np.nan
    curr_val = s.iloc[-1]
    if pd.isna(curr_val) or float(curr_val) <= 0.0:
        return np.nan

    last_pos = n - 1
    candidates: list[tuple[int, int, float]] = []
    for idx in range(0, last_pos - min_q_span + 1):
        v = s.iloc[idx]
        if pd.notna(v) and float(v) > 0.0:
            q_span = last_pos - idx
            in_pref = 0 if (12 <= q_span <= 16) else 1
            candidates.append((in_pref, abs(q_span - target_q_span), idx))

    if not candidates:
        return np.nan
    candidates.sort(key=lambda t: (t[0], t[1]))
    chosen_idx = candidates[0][2]
    q_span = last_pos - chosen_idx
    base_val = float(s.iloc[chosen_idx])
    years = float(q_span) / 4.0
    if years <= 0.0 or base_val <= 0.0:
        return np.nan
    cagr_pct = ((float(curr_val) / base_val) ** (1.0 / years) - 1.0) * 100.0
    return float(max(-80.0, min(250.0, cagr_pct)))


def _compute_price_return_stats(price_df: pd.DataFrame | None) -> dict[str, float]:
    """Compute 52W High, 52W drawdown %, YTD %, and 1Y return % from daily OHLCV DataFrame."""
    out = {
        "high_52w": np.nan,
        "high_52w_dd_pct": np.nan,
        "ytd_pct": np.nan,
        "return_1y_pct": np.nan,
    }
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return out

    df = price_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]

    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if close.empty:
        return out
    curr_c = float(close.iloc[-1])
    last_dt = close.index[-1]

    # 52W High (252 trading days)
    tail_252 = df.loc[close.index].tail(252)
    high_col = tail_252["High"] if "High" in tail_252.columns else tail_252["Close"]
    h_52w = pd.to_numeric(high_col, errors="coerce").max()
    if pd.notna(h_52w) and float(h_52w) > 0:
        out["high_52w"] = float(h_52w)
        out["high_52w_dd_pct"] = (curr_c / float(h_52w) - 1.0) * 100.0

    # YTD % (last close of previous calendar year vs latest close)
    prev_yr = close[close.index.year < last_dt.year]
    if not prev_yr.empty:
        base_ytd = float(prev_yr.iloc[-1])
        if base_ytd > 0:
            out["ytd_pct"] = (curr_c / base_ytd - 1.0) * 100.0

    # 1Y Return % (1 calendar year ago via backward lookup, fallback 252 trading days)
    target_1y = last_dt - pd.DateOffset(years=1)
    hist_1y = close[close.index <= target_1y]
    if not hist_1y.empty:
        base_1y = float(hist_1y.iloc[-1])
        if base_1y > 0:
            out["return_1y_pct"] = (curr_c / base_1y - 1.0) * 100.0
    elif len(close) >= 253:
        base_1y = float(close.iloc[-253])
        if base_1y > 0:
            out["return_1y_pct"] = (curr_c / base_1y - 1.0) * 100.0

    return out


def build_ticker_analytics(
    ticker: str,
    snap_row: dict[str, Any],
    price_df: pd.DataFrame,
    q_fin_df: pd.DataFrame,
    sp500_ret_1y_pct: float = np.nan,
    sp500_price_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Combine Finviz snapshot, 5Y daily technicals, and 5Y quarterly fundamentals into TTM & valuation bands."""
    sym = normalize_ticker(ticker)
    sector = str(snap_row.get("Sector", "Unknown"))
    industry = str(snap_row.get("Industry", "Unknown"))
    fin_track = is_financial_track(sym, sector, industry)

    # Latest Price, Technicals, Short-Term Timing Indicators, Relative Returns & Idiosyncratic Crash Lag Check
    p_stats = _compute_price_return_stats(price_df)
    idio_info = compute_idiosyncratic_shock(price_df, sp500_price_df)
    st_ind = compute_short_term_indicators(price_df)
    if price_df is not None and not price_df.empty:
        last_p = price_df.iloc[-1]
        close_price = float(last_p["Close"])
        sma_200 = float(last_p["SMA_200"]) if pd.notna(last_p.get("SMA_200")) else np.nan
        sma_200_diff = float(last_p["SMA_200_diff_pct"]) if pd.notna(last_p.get("SMA_200_diff_pct")) else np.nan
        bb40_mid = float(last_p["BB40_mid"]) if pd.notna(last_p.get("BB40_mid")) else np.nan
        bb40_upper = float(last_p["BB40_upper"]) if pd.notna(last_p.get("BB40_upper")) else np.nan
        bb40_lower = float(last_p["BB40_lower"]) if pd.notna(last_p.get("BB40_lower")) else np.nan
        bb40_pct_b = float(last_p["BB40_pct_b"]) if pd.notna(last_p.get("BB40_pct_b")) else np.nan
    else:
        close_price = float(snap_row.get("Price", np.nan))
        sma_200 = sma_200_diff = bb40_mid = bb40_upper = bb40_lower = bb40_pct_b = np.nan

    # Pure chart-level short-term state (`Short_Chart_Code`) without top-level macro lock override
    st_bb20 = st_ind.get("bb20_pct_b")
    st_rsi14 = st_ind.get("rsi14")
    st_in_zone = bool(
        (pd.notna(close_price) and pd.notna(sma_200) and close_price < sma_200)
        or (pd.notna(sma_200_diff) and sma_200_diff < 0.0)
        or (pd.notna(bb40_pct_b) and bb40_pct_b <= 0.25)
        or (pd.notna(p_stats["high_52w_dd_pct"]) and p_stats["high_52w_dd_pct"] <= -25.0 and pd.notna(bb40_pct_b) and bb40_pct_b <= 0.45)
    )
    if st_bb20 is not None and pd.notna(st_bb20) and float(st_bb20) >= 0.95 and st_rsi14 is not None and pd.notna(st_rsi14) and float(st_rsi14) >= 70.0:
        short_chart_code = "SHORT_OVERHEATED"
    elif bool(st_ind.get("below_sma5")) and bool(st_ind.get("below_sma20")) and bool(st_ind.get("macd_neg_expanding")):
        short_chart_code = "FALLING_WAIT"
    elif st_in_zone and bool(st_ind.get("above_sma5")) and bool(st_ind.get("rsi_turning_up")):
        short_chart_code = "REBOUND_CONFIRMED"
    elif st_in_zone and st_rsi14 is not None and pd.notna(st_rsi14) and float(st_rsi14) <= 35.0 and bool(st_ind.get("macd_downside_slowing")):
        short_chart_code = "BASE_BUILDING"
    else:
        short_chart_code = "NEUTRAL_WAIT"

    snap_ytd = pd.to_numeric(snap_row.get("Perf_YTD_Pct"), errors="coerce")
    eff_ytd = float(p_stats["ytd_pct"]) if pd.notna(p_stats["ytd_pct"]) else (float(snap_ytd) if pd.notna(snap_ytd) else np.nan)
    eff_perf_ytd = eff_ytd
    ret_1y = p_stats["return_1y_pct"]
    sp_ret_1y = float(sp500_ret_1y_pct) if pd.notna(sp500_ret_1y_pct) else np.nan
    vs_sp500_1y = (ret_1y - sp_ret_1y) if (pd.notna(ret_1y) and pd.notna(sp_ret_1y)) else np.nan

    mcap_snap = float(snap_row.get("Market_Cap", np.nan))
    implied_shares = (mcap_snap / close_price) if (pd.notna(mcap_snap) and mcap_snap > 0 and pd.notna(close_price) and close_price > 0) else None

    ttm_df = pd.DataFrame()
    val_ts_df = pd.DataFrame()

    # Initialize computed fundamental & valuation outputs
    fin_source = "Snapshot_Only"
    quarters_count = 0
    ttm_rev = ttm_gp = ttm_op = ttm_ni = ttm_ebitda = ttm_fcf = np.nan
    ttm_gm_pct = ttm_om_pct = ttm_nm_pct = np.nan
    rev_yoy = ni_yoy = ebitda_yoy = fcf_yoy = np.nan
    gm_yoy_diff = om_yoy_diff = nm_yoy_diff = np.nan
    hist_rev_cagr = hist_eps_cagr = hist_growth_cagr = np.nan
    om_5y_mean = nm_5y_mean = np.nan
    shares_3y_chg = np.nan
    latest_net_debt = latest_equity = np.nan
    ttm_eps = latest_bps = np.nan

    curr_per = float(snap_row.get("PE", np.nan))
    curr_pfcf = float(snap_row.get("PFCF", np.nan))
    curr_pbr = float(snap_row.get("PB", np.nan))
    curr_ev_ebitda = np.nan

    per_5y_med = per_1y_med = np.nan
    ev_ebitda_5y_med = ev_ebitda_1y_med = np.nan
    pfcf_5y_med = pfcf_1y_med = np.nan
    pbr_5y_med = pbr_1y_med = np.nan

    if q_fin_df is not None and not q_fin_df.empty:
        qf = q_fin_df.copy().sort_values("period_end", ascending=True).reset_index(drop=True)
        fin_source = str(qf["source"].iloc[-1])
        quarters_count = len(qf)
        qf["shares_aligned"] = _align_historical_shares(qf["shares"], implied_shares)

        min_q = 4 if len(qf) >= 4 else max(1, len(qf))
        scale_f = (4.0 / min_q) if len(qf) < 4 else 1.0

        def _roll4(col_name: str) -> pd.Series:
            s = pd.to_numeric(qf[col_name], errors="coerce")
            if len(qf) >= 4:
                return s.rolling(4, min_periods=3).mean() * 4.0
            return s.rolling(min_q, min_periods=1).mean() * 4.0

        qf["ttm_revenue"] = _roll4("revenue")
        qf["ttm_gross_profit"] = _roll4("gross_profit")
        qf["ttm_op_income"] = _roll4("operating_income")
        qf["ttm_net_income"] = _roll4("net_income")
        qf["ttm_ebitda"] = _roll4("ebitda")
        qf["ttm_ocf"] = _roll4("ocf")
        qf["ttm_capex"] = _roll4("capex")
        qf["ttm_fcf"] = _roll4("fcf")
        qf["ttm_buybacks"] = _roll4("buybacks")
        qf["ttm_dividends"] = _roll4("dividends")

        rev_pos = qf["ttm_revenue"].where(qf["ttm_revenue"] > 0, np.nan)
        qf["ttm_gross_margin_pct"] = (qf["ttm_gross_profit"] / rev_pos) * 100.0
        qf["ttm_op_margin_pct"] = (qf["ttm_op_income"] / rev_pos) * 100.0
        qf["ttm_net_margin_pct"] = (qf["ttm_net_income"] / rev_pos) * 100.0

        sh_pos = qf["shares_aligned"].where(qf["shares_aligned"] > 0, np.nan)
        qf["ttm_eps"] = qf["ttm_net_income"] / sh_pos
        qf["bps"] = pd.to_numeric(qf["total_equity"], errors="coerce") / sh_pos
        qf["effective_date"] = pd.to_datetime(qf["period_end"]) + pd.Timedelta(days=SEC_FILING_LAG_DAYS)
        ttm_df = qf

        last_q = qf.iloc[-1]
        ttm_rev = float(last_q["ttm_revenue"]) if pd.notna(last_q["ttm_revenue"]) else np.nan
        ttm_gp = float(last_q["ttm_gross_profit"]) if pd.notna(last_q["ttm_gross_profit"]) else np.nan
        ttm_op = float(last_q["ttm_op_income"]) if pd.notna(last_q["ttm_op_income"]) else np.nan
        ttm_ni = float(last_q["ttm_net_income"]) if pd.notna(last_q["ttm_net_income"]) else np.nan
        ttm_ebitda = float(last_q["ttm_ebitda"]) if pd.notna(last_q["ttm_ebitda"]) else np.nan
        ttm_fcf = float(last_q["ttm_fcf"]) if pd.notna(last_q["ttm_fcf"]) else np.nan
        ttm_gm_pct = float(last_q["ttm_gross_margin_pct"]) if pd.notna(last_q["ttm_gross_margin_pct"]) else np.nan
        ttm_om_pct = float(last_q["ttm_op_margin_pct"]) if pd.notna(last_q["ttm_op_margin_pct"]) else np.nan
        ttm_nm_pct = float(last_q["ttm_net_margin_pct"]) if pd.notna(last_q["ttm_net_margin_pct"]) else np.nan
        latest_net_debt = float(last_q["net_debt"]) if pd.notna(last_q["net_debt"]) else 0.0
        latest_equity = float(last_q["total_equity"]) if pd.notna(last_q["total_equity"]) else np.nan
        ttm_eps = float(last_q["ttm_eps"]) if pd.notna(last_q["ttm_eps"]) else np.nan
        latest_bps = float(last_q["bps"]) if pd.notna(last_q["bps"]) else np.nan

        # YoY comparisons (4 quarters prior, or single-quarter YoY fallback if 5..7 quarters)
        if len(qf) >= 5:
            prev_y = qf.iloc[-5]
            rev_yoy = _yoy_growth_pct(ttm_rev, prev_y["ttm_revenue"])
            ni_yoy = _yoy_growth_pct(ttm_ni, prev_y["ttm_net_income"])
            ebitda_yoy = _yoy_growth_pct(ttm_ebitda, prev_y["ttm_ebitda"])
            fcf_yoy = _yoy_growth_pct(ttm_fcf, prev_y["ttm_fcf"])
            if pd.notna(ttm_gm_pct) and pd.notna(prev_y["ttm_gross_margin_pct"]):
                gm_yoy_diff = float(ttm_gm_pct - prev_y["ttm_gross_margin_pct"])
            if pd.notna(ttm_om_pct) and pd.notna(prev_y["ttm_op_margin_pct"]):
                om_yoy_diff = float(ttm_om_pct - prev_y["ttm_op_margin_pct"])
            if pd.notna(ttm_nm_pct) and pd.notna(prev_y["ttm_net_margin_pct"]):
                nm_yoy_diff = float(ttm_nm_pct - prev_y["ttm_net_margin_pct"])

        # Multi-year (3~5Y) historical TTM growth trend & 5Y average margins for Valuation_Regime calibration
        hist_rev_cagr = _compute_ttm_cagr_pct(qf["ttm_revenue"])
        hist_eps_cagr = _compute_ttm_cagr_pct(qf["ttm_eps"])
        if pd.isna(hist_eps_cagr):
            hist_eps_cagr = _compute_ttm_cagr_pct(qf["ttm_net_income"])
        valid_cagrs = [float(v) for v in (hist_rev_cagr, hist_eps_cagr) if pd.notna(v)]
        if valid_cagrs:
            hist_growth_cagr = max(valid_cagrs)

        om_hist_clean = pd.to_numeric(qf["ttm_op_margin_pct"], errors="coerce").dropna()
        if not om_hist_clean.empty:
            om_5y_mean = float(om_hist_clean.mean())
        nm_hist_clean = pd.to_numeric(qf["ttm_net_margin_pct"], errors="coerce").dropna()
        if not nm_hist_clean.empty:
            nm_5y_mean = float(nm_hist_clean.mean())

        # 3-Year share count net change % (12 quarters back, or earliest >= 6 quarters back)
        valid_sh = qf.dropna(subset=["shares_aligned"])
        if len(valid_sh) >= 13:
            sh_now = float(valid_sh["shares_aligned"].iloc[-1])
            sh_3y = float(valid_sh["shares_aligned"].iloc[-13])
            if sh_3y > 0:
                shares_3y_chg = (sh_now / sh_3y - 1.0) * 100.0
        elif len(valid_sh) >= 6:
            sh_now = float(valid_sh["shares_aligned"].iloc[-1])
            sh_old = float(valid_sh["shares_aligned"].iloc[0])
            if sh_old > 0:
                shares_3y_chg = (sh_now / sh_old - 1.0) * 100.0

        # Merge 5-Year daily Close prices with TTM fundamentals via backward merge_asof (+45d filing lag)
        if price_df is not None and not price_df.empty:
            p_reset = price_df[["Close"]].reset_index().rename(columns={price_df.index.name or "index": "Date"})
            p_reset["Date"] = pd.to_datetime(p_reset["Date"]).dt.tz_localize(None).astype("datetime64[ns]")
            p_reset = p_reset.sort_values("Date")

            merge_cols = [
                "effective_date",
                "period_end",
                "shares_aligned",
                "ttm_net_income",
                "ttm_ebitda",
                "ttm_fcf",
                "total_equity",
                "net_debt",
                "ttm_eps",
                "bps",
            ]
            q_for_asof = qf[merge_cols].dropna(subset=["effective_date"]).copy()
            q_for_asof["effective_date"] = pd.to_datetime(q_for_asof["effective_date"]).dt.tz_localize(None).astype("datetime64[ns]")
            q_for_asof = q_for_asof.sort_values("effective_date")

            merged_ts = pd.merge_asof(
                p_reset,
                q_for_asof,
                left_on="Date",
                right_on="effective_date",
                direction="backward",
            )

            # Backfill only the earliest few months of the 5Y window if the oldest filing lag starts slightly after 5Y start
            for bcol in ["shares_aligned", "ttm_net_income", "ttm_ebitda", "ttm_fcf", "total_equity", "net_debt", "ttm_eps", "bps"]:
                merged_ts[bcol] = merged_ts[bcol].bfill(limit=95)

            mcap_ts = merged_ts["Close"] * merged_ts["shares_aligned"]
            ev_ts = mcap_ts + merged_ts["net_debt"].fillna(0.0)

            merged_ts["PER"] = np.where(merged_ts["ttm_net_income"] > 0, mcap_ts / merged_ts["ttm_net_income"], np.nan)
            merged_ts["EV_EBITDA"] = np.where(
                (merged_ts["ttm_ebitda"] > 0) & (ev_ts > 0),
                ev_ts / merged_ts["ttm_ebitda"],
                np.nan,
            )
            merged_ts["PFCF"] = np.where(merged_ts["ttm_fcf"] > 0, mcap_ts / merged_ts["ttm_fcf"], np.nan)
            merged_ts["PBR"] = np.where(merged_ts["total_equity"] > 0, mcap_ts / merged_ts["total_equity"], np.nan)
            val_ts_df = merged_ts

            last_1y = merged_ts.tail(252)
            per_5y_med = _positive_median(merged_ts["PER"])
            per_1y_med = _positive_median(last_1y["PER"])
            ev_ebitda_5y_med = _positive_median(merged_ts["EV_EBITDA"])
            ev_ebitda_1y_med = _positive_median(last_1y["EV_EBITDA"])
            pfcf_5y_med = _positive_median(merged_ts["PFCF"])
            pfcf_1y_med = _positive_median(last_1y["PFCF"])
            pbr_5y_med = _positive_median(merged_ts["PBR"])
            pbr_1y_med = _positive_median(last_1y["PBR"])

            # Current multiples computed using latest market cap + latest TTM figures (so current and 5Y median share identical accounting basis!)
            latest_sh = float(last_q["shares_aligned"]) if pd.notna(last_q["shares_aligned"]) else (implied_shares or np.nan)
            curr_mcap = close_price * latest_sh if pd.notna(latest_sh) and pd.notna(close_price) else mcap_snap
            curr_ev = curr_mcap + (latest_net_debt if pd.notna(latest_net_debt) else 0.0) if pd.notna(curr_mcap) else np.nan

            if pd.notna(curr_mcap) and pd.notna(ttm_ni) and ttm_ni > 0:
                curr_per = float(curr_mcap / ttm_ni)
            if pd.notna(curr_ev) and curr_ev > 0 and pd.notna(ttm_ebitda) and ttm_ebitda > 0:
                curr_ev_ebitda = float(curr_ev / ttm_ebitda)
            if pd.notna(curr_mcap) and pd.notna(ttm_fcf) and ttm_fcf > 0:
                curr_pfcf = float(curr_mcap / ttm_fcf)
            if pd.notna(curr_mcap) and pd.notna(latest_equity) and latest_equity > 0:
                curr_pbr = float(curr_mcap / latest_equity)

    # Prefer Finviz snapshot margins if XBRL gross margin wasn't reported (e.g. certain service companies),
    # or blend cleanly so no stock has missing margins
    eff_gm = ttm_gm_pct if pd.notna(ttm_gm_pct) else float(snap_row.get("Gross_Margin_Pct", np.nan))
    eff_om = ttm_om_pct if pd.notna(ttm_om_pct) else float(snap_row.get("Oper_Margin_Pct", np.nan))
    eff_nm = ttm_nm_pct if pd.notna(ttm_nm_pct) else float(snap_row.get("Profit_Margin_Pct", np.nan))

    fwd_pe = float(snap_row.get("Fwd_PE", np.nan))
    eps_next_5y = float(snap_row.get("EPS_Next_5Y_Pct", np.nan))
    finviz_peg = float(snap_row.get("PEG", np.nan))
    fwd_peg = (fwd_pe / eps_next_5y) if (pd.notna(fwd_pe) and fwd_pe > 0 and pd.notna(eps_next_5y) and eps_next_5y > 0) else finviz_peg

    per_5y_disc = _discount_pct(curr_per, per_5y_med)
    if pd.notna(curr_per) and pd.notna(per_5y_med) and curr_per > 0 and per_5y_med > 0:
        per_5y_gap = round((curr_per / per_5y_med - 1.0) * 100.0, 1)
    elif pd.notna(per_5y_disc):
        per_5y_gap = round(-float(per_5y_disc), 1)
    else:
        per_5y_gap = np.nan

    metrics = {
        "Ticker": sym,
        "Company": snap_row.get("Company", sym),
        "Sector": sector,
        "Industry": industry,
        "Index_Tag": snap_row.get("Index_Tag", ""),
        "Track": "Financial" if fin_track else "Standard",
        "Financial_Source": fin_source,
        "Quarters_Count": quarters_count,
        "Market_Cap_B": snap_row.get("Market_Cap_B", np.nan),
        "Close": round(close_price, 2) if pd.notna(close_price) else np.nan,
        "Perf_YTD_Pct": round(eff_perf_ytd, 2) if pd.notna(eff_perf_ytd) else np.nan,
        "YTD_Return_Pct": round(eff_ytd, 2) if pd.notna(eff_ytd) else np.nan,
        "Display_YTD_Pct": round(eff_ytd, 2) if pd.notna(eff_ytd) else np.nan,
        "High_52W": round(p_stats["high_52w"], 2) if pd.notna(p_stats["high_52w"]) else np.nan,
        "High_52W_Drawdown_Pct": round(p_stats["high_52w_dd_pct"], 2) if pd.notna(p_stats["high_52w_dd_pct"]) else np.nan,
        "High_52W_DD_Pct": round(p_stats["high_52w_dd_pct"], 2) if pd.notna(p_stats["high_52w_dd_pct"]) else np.nan,
        "Return_1Y_Pct": round(ret_1y, 2) if pd.notna(ret_1y) else np.nan,
        "SP500_Return_1Y_Pct": round(sp_ret_1y, 2) if pd.notna(sp_ret_1y) else np.nan,
        "VS_SP500_1Y_Pct": round(vs_sp500_1y, 2) if pd.notna(vs_sp500_1y) else np.nan,
        "Return_5D_Pct": round(float(idio_info["ret_5d_pct"]), 2) if pd.notna(idio_info["ret_5d_pct"]) else np.nan,
        "Return_10D_Pct": round(float(idio_info["ret_10d_pct"]), 2) if pd.notna(idio_info["ret_10d_pct"]) else np.nan,
        "SP500_Return_5D_Pct": round(float(idio_info["sp500_ret_5d_pct"]), 2) if pd.notna(idio_info["sp500_ret_5d_pct"]) else np.nan,
        "SP500_Return_10D_Pct": round(float(idio_info["sp500_ret_10d_pct"]), 2) if pd.notna(idio_info["sp500_ret_10d_pct"]) else np.nan,
        "Rel_SP500_5D_Pct": round(float(idio_info["rel_5d_pct"]), 2) if pd.notna(idio_info["rel_5d_pct"]) else np.nan,
        "Rel_SP500_10D_Pct": round(float(idio_info["rel_10d_pct"]), 2) if pd.notna(idio_info["rel_10d_pct"]) else np.nan,
        "Idiosyncratic_Shock": bool(idio_info["idiosyncratic_shock"]),
        "Idiosyncratic_Shock_Summary": str(idio_info["summary"]),
        # Technicals (Long-term 200D/BB40 + Short-term 5D/20D/50D/BB20/RSI14/MACD state)
        "SMA_200": round(sma_200, 2) if pd.notna(sma_200) else np.nan,
        "SMA_200_diff_pct": round(sma_200_diff, 2) if pd.notna(sma_200_diff) else np.nan,
        "BB40_mid": round(bb40_mid, 2) if pd.notna(bb40_mid) else np.nan,
        "BB40_upper": round(bb40_upper, 2) if pd.notna(bb40_upper) else np.nan,
        "BB40_lower": round(bb40_lower, 2) if pd.notna(bb40_lower) else np.nan,
        "BB40_pct_b": round(bb40_pct_b, 4) if pd.notna(bb40_pct_b) else np.nan,
        "SMA_5": st_ind.get("sma5") if st_ind.get("sma5") is not None else np.nan,
        "SMA_20": st_ind.get("sma20") if st_ind.get("sma20") is not None else np.nan,
        "SMA_50": st_ind.get("sma50") if st_ind.get("sma50") is not None else np.nan,
        "Above_SMA5": bool(st_ind.get("above_sma5", False)),
        "Below_SMA5": bool(st_ind.get("below_sma5", False)),
        "Below_SMA20": bool(st_ind.get("below_sma20", False)),
        "Below_SMA50": bool(st_ind.get("below_sma50", False)),
        "BB20_pct_b": st_ind.get("bb20_pct_b") if st_ind.get("bb20_pct_b") is not None else np.nan,
        "Stock_RSI14": st_ind.get("rsi14") if st_ind.get("rsi14") is not None else np.nan,
        "RSI_Turning_Up": bool(st_ind.get("rsi_turning_up", False)),
        "MACD_Neg_Expanding": bool(st_ind.get("macd_neg_expanding", False)),
        "MACD_Downside_Slowing": bool(st_ind.get("macd_downside_slowing", False)),
        "Short_Chart_Code": short_chart_code,
        # Quality & Earnings Trend
        "Gross_Margin_Pct": round(eff_gm, 2) if pd.notna(eff_gm) else np.nan,
        "Oper_Margin_Pct": round(eff_om, 2) if pd.notna(eff_om) else np.nan,
        "Profit_Margin_Pct": round(eff_nm, 2) if pd.notna(eff_nm) else np.nan,
        "ROE_Pct": snap_row.get("ROE_Pct", np.nan),
        "ROA_Pct": snap_row.get("ROA_Pct", np.nan),
        "ROIC_Pct": snap_row.get("ROIC_Pct", np.nan),
        "Dividend_Pct": snap_row.get("Dividend_Pct", np.nan),
        "LT_Debt_Eq": snap_row.get("LT_Debt_Eq", np.nan),
        "Debt_Eq": snap_row.get("Debt_Eq", np.nan),
        "Quick_Ratio": snap_row.get("Quick_Ratio", np.nan),
        "Curr_Ratio": snap_row.get("Curr_Ratio", np.nan),
        "Net_Debt_B": round(latest_net_debt / 1e9, 2) if pd.notna(latest_net_debt) else np.nan,
        "TTM_Revenue_B": round(ttm_rev / 1e9, 2) if pd.notna(ttm_rev) else np.nan,
        "TTM_EBITDA_B": round(ttm_ebitda / 1e9, 2) if pd.notna(ttm_ebitda) else np.nan,
        "TTM_FCF_B": round(ttm_fcf / 1e9, 2) if pd.notna(ttm_fcf) else np.nan,
        "TTM_Net_Income_B": round(ttm_ni / 1e9, 2) if pd.notna(ttm_ni) else np.nan,
        "TTM_EPS": round(ttm_eps, 2) if pd.notna(ttm_eps) else np.nan,
        "BPS": round(latest_bps, 2) if pd.notna(latest_bps) else np.nan,
        "Rev_YoY_Pct": round(rev_yoy, 2) if pd.notna(rev_yoy) else np.nan,
        "NI_YoY_Pct": round(ni_yoy, 2) if pd.notna(ni_yoy) else float(snap_row.get("EPS_This_Y_Pct", np.nan)),
        "EBITDA_YoY_Pct": round(ebitda_yoy, 2) if pd.notna(ebitda_yoy) else np.nan,
        "FCF_YoY_Pct": round(fcf_yoy, 2) if pd.notna(fcf_yoy) else np.nan,
        "GM_YoY_Diff_Pct": round(gm_yoy_diff, 2) if pd.notna(gm_yoy_diff) else np.nan,
        "OM_YoY_Diff_Pct": round(om_yoy_diff, 2) if pd.notna(om_yoy_diff) else np.nan,
        "NM_YoY_Diff_Pct": round(nm_yoy_diff, 2) if pd.notna(nm_yoy_diff) else np.nan,
        "Hist_Rev_CAGR_Pct": round(hist_rev_cagr, 2) if pd.notna(hist_rev_cagr) else np.nan,
        "Hist_EPS_CAGR_Pct": round(hist_eps_cagr, 2) if pd.notna(hist_eps_cagr) else np.nan,
        "Hist_Growth_CAGR_Pct": round(hist_growth_cagr, 2) if pd.notna(hist_growth_cagr) else np.nan,
        "OM_5Y_Mean_Pct": round(om_5y_mean, 2) if pd.notna(om_5y_mean) else np.nan,
        "NM_5Y_Mean_Pct": round(nm_5y_mean, 2) if pd.notna(nm_5y_mean) else np.nan,
        "Shares_3Y_Change_Pct": round(shares_3y_chg, 2) if pd.notna(shares_3y_chg) else np.nan,
        "EPS_Next_Y_Pct": snap_row.get("EPS_Next_Y_Pct", np.nan),
        "EPS_Next_5Y_Pct": eps_next_5y,
        # Current & Historical Multiples + Discounts (% positive = undervalued vs median)
        "Current_PER": round(curr_per, 2) if pd.notna(curr_per) else np.nan,
        "Fwd_PER": round(fwd_pe, 2) if pd.notna(fwd_pe) else np.nan,
        "Fwd_PEG": round(fwd_peg, 2) if pd.notna(fwd_peg) else np.nan,
        "PER_5Y_Median": round(per_5y_med, 2) if pd.notna(per_5y_med) else np.nan,
        "PER_1Y_Median": round(per_1y_med, 2) if pd.notna(per_1y_med) else np.nan,
        "PER_5Y_Discount_Pct": round(per_5y_disc, 2) if pd.notna(per_5y_disc) else np.nan,
        "PER_5Y_Gap_Pct": per_5y_gap,
        "PER_1Y_Discount_Pct": round(_discount_pct(curr_per, per_1y_med), 2) if pd.notna(_discount_pct(curr_per, per_1y_med)) else np.nan,
        "Current_EV_EBITDA": round(curr_ev_ebitda, 2) if pd.notna(curr_ev_ebitda) else np.nan,
        "EV_EBITDA_5Y_Median": round(ev_ebitda_5y_med, 2) if pd.notna(ev_ebitda_5y_med) else np.nan,
        "EV_EBITDA_1Y_Median": round(ev_ebitda_1y_med, 2) if pd.notna(ev_ebitda_1y_med) else np.nan,
        "EV_EBITDA_5Y_Discount_Pct": round(_discount_pct(curr_ev_ebitda, ev_ebitda_5y_med), 2) if pd.notna(_discount_pct(curr_ev_ebitda, ev_ebitda_5y_med)) else np.nan,
        "EV_EBITDA_1Y_Discount_Pct": round(_discount_pct(curr_ev_ebitda, ev_ebitda_1y_med), 2) if pd.notna(_discount_pct(curr_ev_ebitda, ev_ebitda_1y_med)) else np.nan,
        "Current_PFCF": round(curr_pfcf, 2) if pd.notna(curr_pfcf) else np.nan,
        "PFCF_5Y_Median": round(pfcf_5y_med, 2) if pd.notna(pfcf_5y_med) else np.nan,
        "PFCF_1Y_Median": round(pfcf_1y_med, 2) if pd.notna(pfcf_1y_med) else np.nan,
        "PFCF_5Y_Discount_Pct": round(_discount_pct(curr_pfcf, pfcf_5y_med), 2) if pd.notna(_discount_pct(curr_pfcf, pfcf_5y_med)) else np.nan,
        "Current_PBR": round(curr_pbr, 2) if pd.notna(curr_pbr) else np.nan,
        "PBR_5Y_Median": round(pbr_5y_med, 2) if pd.notna(pbr_5y_med) else np.nan,
        "PBR_1Y_Median": round(pbr_1y_med, 2) if pd.notna(pbr_1y_med) else np.nan,
        "PBR_5Y_Discount_Pct": round(_discount_pct(curr_pbr, pbr_5y_med), 2) if pd.notna(_discount_pct(curr_pbr, pbr_5y_med)) else np.nan,
        "PBR_1Y_Discount_Pct": round(_discount_pct(curr_pbr, pbr_1y_med), 2) if pd.notna(_discount_pct(curr_pbr, pbr_1y_med)) else np.nan,
    }

    return {
        "metrics": metrics,
        "price_df": price_df,
        "quarterly_ttm_df": ttm_df,
        "valuation_ts_df": val_ts_df,
    }


# ---------------------------------------------------------------------------
# 4B. Short-Term Entry Timing Indicators, Next Earnings D-Day & 6-Branch Evaluator
# ---------------------------------------------------------------------------
def compute_short_term_indicators(price_df: pd.DataFrame | None) -> dict[str, Any]:
    """Compute short-term technical timing indicators from daily OHLCV DataFrame without extra network calls."""
    fallback = {
        "available": False,
        "close": None,
        "sma5": None,
        "sma20": None,
        "sma50": None,
        "sma20_diff_pct": None,
        "above_sma5": False,
        "below_sma5": False,
        "above_sma20": False,
        "below_sma20": False,
        "below_sma50": False,
        "ma_position_label": "이평선 데이터 부족",
        "bb20_upper": None,
        "bb20_lower": None,
        "bb20_pct_b": None,
        "bb20_zone_label": "데이터 부족",
        "rsi14": None,
        "rsi_prev1": None,
        "rsi_prev2": None,
        "rsi_arrow": "→",
        "rsi_dir_label": "→ 데이터 부족",
        "rsi_turning_up": False,
        "macd_hist": None,
        "macd_hist_prev1": None,
        "macd_hist_prev2": None,
        "macd_neg_expanding": False,
        "macd_downside_slowing": False,
        "macd_label": "데이터 부족",
        "volume_ratio": None,
        "is_bull_candle": False,
        "is_heavy_bear_volume": False,
        "vol_label": "거래량 데이터 부족",
    }
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return fallback

    df = price_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]

    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if len(close) < 5:
        return fallback
    df = df.loc[close.index]

    curr_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else curr_close

    # 1) Short/Medium-term Moving Averages (5D, 20D & 50D)
    sma5_s = close.rolling(5, min_periods=min(3, len(close))).mean()
    sma20_s = close.rolling(20, min_periods=min(10, len(close))).mean()
    sma50_s = close.rolling(50, min_periods=min(20, len(close))).mean()
    sma5_val = float(sma5_s.iloc[-1]) if pd.notna(sma5_s.iloc[-1]) else np.nan
    sma20_val = float(sma20_s.iloc[-1]) if pd.notna(sma20_s.iloc[-1]) else np.nan
    sma50_val = float(sma50_s.iloc[-1]) if pd.notna(sma50_s.iloc[-1]) else np.nan
    sma20_diff = ((curr_close / sma20_val - 1.0) * 100.0) if (pd.notna(sma20_val) and sma20_val > 0) else np.nan
    above_sma5 = bool(pd.notna(sma5_val) and curr_close > sma5_val)
    below_sma5 = bool(pd.notna(sma5_val) and curr_close < sma5_val)
    above_sma20 = bool(pd.notna(sma20_val) and curr_close > sma20_val)
    below_sma20 = bool(pd.notna(sma20_val) and curr_close < sma20_val)
    below_sma50 = bool(pd.notna(sma50_val) and curr_close < sma50_val)

    if pd.notna(sma5_val) and pd.notna(sma20_diff):
        ma_position_label = f"5일선 {'회복' if above_sma5 else '하회'} · 20일선 {sma20_diff:+.1f}%"
    elif pd.notna(sma5_val):
        ma_position_label = f"5일선 {'회복' if above_sma5 else '하회'}"
    else:
        ma_position_label = "이평선 계산 중"

    # 2) Short-Term Bollinger Band (20, 2) %B
    std20_s = close.rolling(20, min_periods=min(10, len(close))).std(ddof=0)
    std20_val = float(std20_s.iloc[-1]) if pd.notna(std20_s.iloc[-1]) else np.nan
    if pd.notna(sma20_val) and pd.notna(std20_val):
        bb20_upper = sma20_val + 2.0 * std20_val
        bb20_lower = sma20_val - 2.0 * std20_val
        width20 = bb20_upper - bb20_lower
        bb20_pct_b = ((curr_close - bb20_lower) / width20) if width20 > 0 else np.nan
    else:
        bb20_upper = np.nan
        bb20_lower = np.nan
        bb20_pct_b = np.nan

    if pd.isna(bb20_pct_b):
        bb20_zone_label = "데이터 부족"
    elif bb20_pct_b >= 0.95:
        bb20_zone_label = "상단 과열"
    elif bb20_pct_b >= 0.80:
        bb20_zone_label = "상단 근접"
    elif bb20_pct_b <= 0.05:
        bb20_zone_label = "하단 이탈(과매도)"
    elif bb20_pct_b <= 0.20:
        bb20_zone_label = "하단 근접"
    else:
        bb20_zone_label = "밴드 내 중립"

    # 3) Stock Wilder's RSI(14) & 2~3 day direction
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    min_p_rsi = min(14, max(2, len(close) - 1))
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=min_p_rsi, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=min_p_rsi, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_arr = 100.0 - (100.0 / (1.0 + rs))
    rsi_arr = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi_arr)
    rsi_arr = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi_arr)
    rsi_s = pd.Series(rsi_arr, index=close.index, dtype="float64").dropna()

    if not rsi_s.empty:
        r0 = float(rsi_s.iloc[-1])
        r1 = float(rsi_s.iloc[-2]) if len(rsi_s) >= 2 else r0
        r2 = float(rsi_s.iloc[-3]) if len(rsi_s) >= 3 else r1
        rsi_turning_up = bool(r0 > r1)
        if r0 > r1:
            rsi_arrow = "↑"
            rsi_dir_label = "↑ 상승 전환" if r1 <= r2 else "↑ 상승 진행"
        elif r0 < r1:
            rsi_arrow = "↓"
            rsi_dir_label = "↓ 하락 진행"
        else:
            rsi_arrow = "→"
            rsi_dir_label = "→ 보합"
    else:
        r0 = r1 = r2 = np.nan
        rsi_turning_up = False
        rsi_arrow = "→"
        rsi_dir_label = "→ 데이터 부족"

    # 4) MACD (12, 26, 9) Histogram Momentum
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    sig_line = macd_line.ewm(span=9, adjust=False).mean()
    hist_s = (macd_line - sig_line).dropna()

    if len(hist_s) >= 3:
        h0 = float(hist_s.iloc[-1])
        h1 = float(hist_s.iloc[-2])
        h2 = float(hist_s.iloc[-3])
        macd_neg_expanding = bool(h0 < 0.0 and h0 < h1 < h2)
        macd_downside_slowing = bool(h2 < 0.0 and h2 < h1 < h0)
        if macd_neg_expanding:
            macd_label = "음수 확대 (하락 가속)"
        elif macd_downside_slowing and h0 < 0.0:
            macd_label = "음수 축소 (하락 둔화)"
        elif h0 >= 0.0 and h1 < 0.0:
            macd_label = "양수 전환 (반등 신호)"
        elif h0 >= 0.0 and h0 >= h1:
            macd_label = "양수 확대 (상승 우위)"
        elif h0 >= 0.0:
            macd_label = "양수 축소 (탄력 둔화)"
        elif h0 < 0.0 and h0 > h1:
            macd_label = "음수 축소 (하락 완화)"
        else:
            macd_label = "음수 유지 (약세)"
    elif not hist_s.empty:
        h0 = float(hist_s.iloc[-1])
        h1 = float(hist_s.iloc[-2]) if len(hist_s) >= 2 else h0
        h2 = h1
        macd_neg_expanding = bool(h0 < 0.0 and h0 < h1)
        macd_downside_slowing = bool(h1 < 0.0 and h0 > h1)
        macd_label = "음수 축소 (하락 둔화)" if macd_downside_slowing else ("음수 확대 (하락 가속)" if macd_neg_expanding else "추세 관찰")
    else:
        h0 = h1 = h2 = np.nan
        macd_neg_expanding = False
        macd_downside_slowing = False
        macd_label = "데이터 부족"

    # 5) Volume Multiple (20D Avg) + Candle Direction
    open_s = pd.to_numeric(df["Open"], errors="coerce") if "Open" in df.columns else pd.Series(np.nan, index=df.index)
    curr_open = float(open_s.iloc[-1]) if pd.notna(open_s.iloc[-1]) else np.nan
    is_bull_candle = bool(curr_close > curr_open) if (pd.notna(curr_open) and curr_close != curr_open) else bool(curr_close >= prev_close)

    vol_s = pd.to_numeric(df["Volume"], errors="coerce") if "Volume" in df.columns else pd.Series(np.nan, index=df.index)
    vol_tail20 = vol_s.tail(20).dropna()
    curr_vol = float(vol_s.iloc[-1]) if pd.notna(vol_s.iloc[-1]) else np.nan
    vol_ma20 = float(vol_tail20.mean()) if not vol_tail20.empty else np.nan
    vol_ratio = (curr_vol / vol_ma20) if (pd.notna(curr_vol) and pd.notna(vol_ma20) and vol_ma20 > 0) else np.nan
    is_heavy_bear_volume = bool((not is_bull_candle) and pd.notna(vol_ratio) and vol_ratio >= 1.5)

    if pd.isna(vol_ratio):
        vol_label = "거래량 집계 중"
    elif is_bull_candle:
        vol_desc = "매수 유입" if vol_ratio >= 1.2 else "거래량 평이"
        vol_label = f"{vol_ratio:.1f}x (양봉 · {vol_desc})"
    else:
        if vol_ratio >= 1.5:
            vol_desc = "매도 압력 강함"
        elif vol_ratio >= 1.1:
            vol_desc = "매도 압력"
        else:
            vol_desc = "거래량 평이"
        vol_label = f"{vol_ratio:.1f}x (음봉 · {vol_desc})"

    return {
        "available": True,
        "close": round(curr_close, 2),
        "sma5": round(sma5_val, 2) if pd.notna(sma5_val) else None,
        "sma20": round(sma20_val, 2) if pd.notna(sma20_val) else None,
        "sma50": round(sma50_val, 2) if pd.notna(sma50_val) else None,
        "sma20_diff_pct": round(sma20_diff, 2) if pd.notna(sma20_diff) else None,
        "above_sma5": above_sma5,
        "below_sma5": below_sma5,
        "above_sma20": above_sma20,
        "below_sma20": below_sma20,
        "below_sma50": below_sma50,
        "ma_position_label": ma_position_label,
        "bb20_upper": round(bb20_upper, 2) if pd.notna(bb20_upper) else None,
        "bb20_lower": round(bb20_lower, 2) if pd.notna(bb20_lower) else None,
        "bb20_pct_b": round(float(bb20_pct_b), 2) if pd.notna(bb20_pct_b) else None,
        "bb20_zone_label": bb20_zone_label,
        "rsi14": round(r0, 1) if pd.notna(r0) else None,
        "rsi_prev1": round(r1, 1) if pd.notna(r1) else None,
        "rsi_prev2": round(r2, 1) if pd.notna(r2) else None,
        "rsi_arrow": rsi_arrow,
        "rsi_dir_label": rsi_dir_label,
        "rsi_turning_up": rsi_turning_up,
        "macd_hist": round(h0, 4) if pd.notna(h0) else None,
        "macd_hist_prev1": round(h1, 4) if pd.notna(h1) else None,
        "macd_hist_prev2": round(h2, 4) if pd.notna(h2) else None,
        "macd_neg_expanding": macd_neg_expanding,
        "macd_downside_slowing": macd_downside_slowing,
        "macd_label": macd_label,
        "volume_ratio": round(float(vol_ratio), 2) if pd.notna(vol_ratio) else None,
        "is_bull_candle": is_bull_candle,
        "is_heavy_bear_volume": is_heavy_bear_volume,
        "vol_label": vol_label,
    }


def _coerce_to_date(val: Any) -> date | None:
    """Safely convert datetime, pd.Timestamp, date, or ISO string to a `datetime.date`."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    try:
        ts = pd.to_datetime(val, errors="coerce")
        if pd.notna(ts):
            return ts.date()
    except Exception:
        pass
    return None


def _build_earnings_payload(next_dt: date | None, today: date) -> dict[str, Any]:
    """Build normalized earnings D-Day payload from `next_dt` and `today`."""
    if next_dt is None:
        return {
            "earnings_date": None,
            "d_day": None,
            "trading_days": None,
            "is_imminent": False,
            "badge_text": "",
            "short_label": "",
        }
    d_day = (next_dt - today).days
    try:
        trading_days = int(np.busday_count(today.isoformat(), next_dt.isoformat()))
    except Exception:
        trading_days = d_day
    is_imminent = bool((0 <= trading_days <= 7) or (0 <= d_day <= 10))
    d_str = "D-Day" if d_day == 0 else f"D-{d_day}일"
    badge_text = f"📅 실적 발표 {d_str} (변동성 주의 — 발표 후 진입 검토)" if is_imminent else ""
    short_label = f"{next_dt.isoformat()} ({d_str})"
    return {
        "earnings_date": next_dt.isoformat(),
        "d_day": int(d_day),
        "trading_days": int(trading_days),
        "is_imminent": is_imminent,
        "badge_text": badge_text,
        "short_label": short_label,
    }


def fetch_next_earnings_info(
    ticker: str,
    ref_date: date | None = None,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """Fetch upcoming earnings release date from `yfinance` (12h cached, fault-tolerant None on failure)."""
    sym = normalize_ticker(ticker)
    today = ref_date or datetime.now().date()
    if not sym:
        return _build_earnings_payload(None, today)

    cache_mgr = cache or default_cache
    cache_key = f"{EARNINGS_CACHE_PREFIX}{sym}"

    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, dict) and "earnings_date" in cached:
            dt = _coerce_to_date(cached.get("earnings_date"))
            if dt is None or dt >= today:
                return _build_earnings_payload(dt, today)

    next_dt: date | None = None
    try:
        cal = yf.Ticker(sym).calendar
        candidates: list[Any] = []
        if isinstance(cal, dict):
            raw_ed = cal.get("Earnings Date")
            if isinstance(raw_ed, (list, tuple, pd.Series, np.ndarray)):
                candidates.extend(list(raw_ed))
            elif raw_ed is not None:
                candidates.append(raw_ed)
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                candidates.extend(cal.loc["Earnings Date"].tolist())
            elif "Earnings Date" in cal.columns:
                candidates.extend(cal["Earnings Date"].tolist())

        future_dates: list[date] = []
        for item in candidates:
            dt = _coerce_to_date(item)
            if dt is not None and dt >= today:
                future_dates.append(dt)
        if future_dates:
            next_dt = min(future_dates)
    except Exception as exc:
        logger.debug("Next earnings date unavailable for %s: %s", sym, exc)
        next_dt = None

    cache_mgr.set(
        cache_key,
        {"earnings_date": next_dt.isoformat() if next_dt else None},
        ttl_seconds=TTL_DAILY_DATA,
    )
    return _build_earnings_payload(next_dt, today)


def _is_overvalued_vs_5y(row_dict: dict[str, Any]) -> bool:
    """Return True when key historical valuation multiples trade at a premium above 5Y median."""
    track = str(row_dict.get("Track", "Standard"))
    per_d = pd.to_numeric(row_dict.get("PER_5Y_Discount_Pct"), errors="coerce")
    sec_key = "PBR_5Y_Discount_Pct" if track == "Financial" else "EV_EBITDA_5Y_Discount_Pct"
    sec_d = pd.to_numeric(row_dict.get(sec_key), errors="coerce")

    avail = [float(x) for x in (per_d, sec_d) if pd.notna(x)]
    if not avail:
        return False
    if pd.notna(per_d) and float(per_d) < 0.0 and (pd.isna(sec_d) or float(sec_d) < 0.0):
        return True
    return bool(float(np.mean(avail)) < -5.0)


def evaluate_short_term_timing(
    price_df: pd.DataFrame | None = None,
    stock_row: dict[str, Any] | pd.Series | None = None,
    macro_dash: dict[str, Any] | None = None,
    earnings_info: dict[str, Any] | None = None,
    st_indicators: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate short-term entry timing (6 strict priority rules aligned with Stages 1~3):
      1. ⛔ 상위 경보 우선 (진입 보류)
      2. 🟠 단기 과열 (추격 매수 자제)
      3. 🔴 하락 진행 중 (관망 대기)
      4. 🟢 단기 반등 확인 (분할매수 검토)
      5. 🟡 바닥 다지기 (1차 소액 탐색)
      6. ⚪ 중립 · 대기
    """
    row_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row or {})
    ind = dict(st_indicators) if st_indicators is not None else compute_short_term_indicators(price_df)

    earn = dict(earnings_info) if isinstance(earnings_info, dict) else _build_earnings_payload(None, datetime.now().date())
    if "is_imminent" not in earn:
        earn = _build_earnings_payload(_coerce_to_date(earn.get("earnings_date")), datetime.now().date())

    sig = str(row_dict.get("Action_Signal", "") or "")
    is_earnings_warn = bool(row_dict.get("Is_Earnings_Warning", False)) or ("실적 하향 주의" in sig)

    pos_scale = 1.0
    macro_locked = False
    if isinstance(macro_dash, dict) and macro_dash:
        raw_ps = macro_dash.get("position_scale")
        tac_act = str(macro_dash.get("tactical_action", ""))
        if raw_ps is not None and not pd.isna(raw_ps):
            try:
                pos_scale = float(raw_ps)
            except (TypeError, ValueError):
                pos_scale = 0.0 if tac_act == "LOCK_DEFENSE" else 1.0
        elif tac_act == "LOCK_DEFENSE":
            pos_scale = 0.0
        # Block ONLY when effective deployment budget is 0% (LOCK_DEFENSE or RSI>=75 lock),
        # allowing partial-budget modes (e.g. BOTTOM_SCOUT 30%/50% or SKEW_PARTIAL 30%) to display chart verdicts.
        macro_locked = bool(pos_scale <= 0.0)

    close_val = pd.to_numeric(row_dict.get("Close"), errors="coerce")
    if pd.isna(close_val):
        close_val = pd.to_numeric(ind.get("close"), errors="coerce")
    sma200_val = pd.to_numeric(row_dict.get("Target_SMA200"), errors="coerce")
    if pd.isna(sma200_val):
        sma200_val = pd.to_numeric(row_dict.get("SMA_200"), errors="coerce")
    sma200_diff = pd.to_numeric(row_dict.get("SMA_200_diff_pct"), errors="coerce")
    bb40_pct_b = pd.to_numeric(row_dict.get("BB40_pct_b"), errors="coerce")

    is_strong_buy = (sig == ACTION_SIGNAL_LABELS["STRONG_BUY"]) or ("강력 분할매수" in sig)
    dd_52w_val = pd.to_numeric(row_dict.get("High_52W_Drawdown_Pct"), errors="coerce")
    if pd.isna(dd_52w_val):
        dd_52w_val = pd.to_numeric(row_dict.get("High_52W_DD_Pct"), errors="coerce")
    below_sma200 = (
        (pd.notna(close_val) and pd.notna(sma200_val) and float(close_val) < float(sma200_val))
        or (pd.notna(sma200_diff) and float(sma200_diff) < 0.0)
    )
    near_bb40_lower = pd.notna(bb40_pct_b) and float(bb40_pct_b) <= 0.25
    deep_dd_zone = (
        pd.notna(dd_52w_val)
        and float(dd_52w_val) <= -25.0
        and pd.notna(bb40_pct_b)
        and float(bb40_pct_b) <= 0.45
    )
    in_target_or_near_zone = bool(is_strong_buy or below_sma200 or near_bb40_lower or deep_dd_zone)

    is_overvalued = _is_overvalued_vs_5y(row_dict)

    bb20_pct_b = pd.to_numeric(ind.get("bb20_pct_b"), errors="coerce")
    rsi14 = pd.to_numeric(ind.get("rsi14"), errors="coerce")
    above_sma5 = bool(ind.get("above_sma5", False))
    below_sma5 = bool(ind.get("below_sma5", False))
    above_sma20 = bool(ind.get("above_sma20", False))
    below_sma20 = bool(ind.get("below_sma20", False))
    rsi_turning_up = bool(ind.get("rsi_turning_up", False))
    macd_neg_expanding = bool(ind.get("macd_neg_expanding", False))
    macd_downside_slowing = bool(ind.get("macd_downside_slowing", False))
    is_heavy_bear_vol = bool(ind.get("is_heavy_bear_volume", False))

    # Strict 6-branch priority tree
    if macro_locked or is_earnings_warn:
        code = "TOP_ALERT_HOLD"
        tone = "BLOCKED"
        verdict_badge = "⛔ 상위 경보 우선 (진입 보류)"
        verdict_message = "단기 차트 반등 여부와 무관하게 거시·과열·실적 경보가 우선 — 신규 진입 보류 (보유 시 추세·실적 점검)"
    elif pd.notna(bb20_pct_b) and float(bb20_pct_b) >= 0.95 and pd.notna(rsi14) and float(rsi14) >= 70.0:
        code = "SHORT_OVERHEATED"
        tone = "ORANGE"
        verdict_badge = "🟠 단기 과열 (추격 매수 자제)"
        verdict_message = "단기 과열 구간 — 신규 추격 매수 자제"
        if is_overvalued:
            verdict_message += " · 보유 시 일부 분할 익절 참고"
    elif below_sma5 and below_sma20 and macd_neg_expanding:
        code = "FALLING_WAIT"
        tone = "RED"
        verdict_badge = "🔴 하락 진행 중 (관망 대기)"
        verdict_message = "단기 하락 추세 지속 — 하락 속도가 진정될 때까지 대기"
        if is_heavy_bear_vol:
            verdict_message += " · 매도 압력 강함"
    elif in_target_or_near_zone and above_sma5 and rsi_turning_up:
        code = "REBOUND_CONFIRMED"
        tone = "GREEN"
        verdict_badge = "🟢 단기 반등 확인 (분할매수 검토)"
        verdict_message = "목표 매수가 부근에서 단기 반등 확인 — 1·2단계 권장 매수 금액 범위 내 분할매수 검토"
        if above_sma20:
            verdict_message += " · 단기 추세 안착"
    elif in_target_or_near_zone and pd.notna(rsi14) and float(rsi14) <= 35.0 and macd_downside_slowing:
        code = "BASE_BUILDING"
        tone = "YELLOW"
        verdict_badge = "🟡 바닥 다지기 (1차 소액 탐색)"
        verdict_message = "과매도권에서 하락 속도 둔화 — 소액 1차 분할 진입 탐색 구간"
    else:
        code = "NEUTRAL_WAIT"
        tone = "NEUTRAL"
        verdict_badge = "⚪ 중립 · 대기"
        has_sma5 = pd.notna(pd.to_numeric(ind.get("sma5"), errors="coerce"))
        bento_bucket = str(row_dict.get("Bento_Bucket", "") or "")
        is_waiting_target = (
            ("목표 매수가 대기" in sig)
            or (sig == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"])
            or (bento_bucket == "QUALITY_WATCH")
        )
        if is_waiting_target and has_sma5:
            if above_sma5:
                verdict_message = "단기 반등 흐름이나 목표 매수가(200일선 아래 & 볼린저 하단) 동시 조건 미도달 — 추격 매수 자제 및 대기"
            else:
                verdict_message = "단기 조정 진행 중이며 볼린저 하단 목표 매수가 미도달 — 하락 진정 및 목표 매수가 도달 대기"
        else:
            verdict_message = "특이 변곡 없음 — 기존 보유·관망 유지"

    budget_cap_note = ""
    if code != "TOP_ALERT_HOLD" and 0.0 < pos_scale < 1.0:
        budget_cap_note = f"현재 시장 제한 예산({int(round(pos_scale * 100))}%) 한도 내 대응"
        verdict_message = f"{verdict_message} · {budget_cap_note}"

    return {
        "code": code,
        "tone": tone,
        "verdict_badge": verdict_badge,
        "verdict_message": verdict_message,
        "budget_cap_note": budget_cap_note,
        "in_target_or_near_zone": in_target_or_near_zone,
        "is_overvalued_vs_5y": is_overvalued,
        "indicators": ind,
        "earnings": earn,
    }


def apply_revision_caveat_to_short_timing(
    short_timing: dict[str, Any],
    rev_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Append consensus-cut warning caveat when short-term technical rebound (🟢/🟡) conflicts with 🔴 30d revision."""
    if not isinstance(short_timing, dict):
        return short_timing
    out = dict(short_timing)
    if str(out.get("tone", "")) in ("GREEN", "YELLOW") and isinstance(rev_data, dict) and rev_data.get("available"):
        v30 = rev_data.get("verdict_30d") or {}
        if str(v30.get("tone", "")) == "RED":
            caveat = " · 단, 최근 이익 추정치가 하향 중이므로 하단 05 컨센서스 확인 필수"
            msg = str(out.get("verdict_message", ""))
            if caveat not in msg:
                out["verdict_message"] = msg + caveat
                out["revision_conflict_caveat"] = True
    return out


def build_short_term_timing_summary(
    ticker: str,
    price_df: pd.DataFrame | None,
    stock_row: dict[str, Any] | pd.Series | None,
    macro_dash: dict[str, Any] | None = None,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
    rev_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute short-term indicators + cached upcoming earnings D-Day and run the 6-branch timing evaluator."""
    earnings_info = fetch_next_earnings_info(
        ticker=ticker,
        force_refresh=force_refresh,
        cache=cache,
    )
    res = evaluate_short_term_timing(
        price_df=price_df,
        stock_row=stock_row,
        macro_dash=macro_dash,
        earnings_info=earnings_info,
    )
    return apply_revision_caveat_to_short_timing(res, rev_data)


# ---------------------------------------------------------------------------
# 4C. Estimate Revisions, 7-Way Price-vs-EPS Divergence, Consensus & History CSV
# ---------------------------------------------------------------------------
ESTIMATE_PERIOD_KEYS: tuple[str, ...] = ("0q", "+1q", "0y", "+1y")
ESTIMATE_PERIOD_LABELS: dict[str, str] = {
    "0q": "이번 분기 (0q)",
    "+1q": "다음 분기 (+1q)",
    "0y": "FY1 (올해)",
    "+1y": "FY2 (내년)",
}


def normalize_yf_growth_pct(
    raw_growth: Any,
    avg_val: float | None = None,
    year_ago_val: float | None = None,
) -> float | None:
    """Normalize `yfinance` estimate `growth` into percentage points (e.g. 0.145 -> 14.5, 1.0229 -> 102.29).

    Cross-checks against `(avg_val - year_ago_val) / |year_ago_val| * 100` when available so neither
    hyper-growth decimals (>1.0 like NVDA 1.0229 = +102.3%) nor already-percent feeds explode by 100x.
    """
    g = pd.to_numeric(raw_growth, errors="coerce") if raw_growth is not None else np.nan
    g_f = None if (pd.isna(g) or np.isinf(float(g))) else float(g)

    implied_pct: float | None = None
    if (
        avg_val is not None
        and year_ago_val is not None
        and pd.notna(avg_val)
        and pd.notna(year_ago_val)
        and abs(float(year_ago_val)) >= 0.05
    ):
        implied_pct = ((float(avg_val) - float(year_ago_val)) / abs(float(year_ago_val))) * 100.0

    if g_f is None:
        if implied_pct is not None and float(avg_val) * float(year_ago_val) > 0:
            return round(implied_pct, 2)
        return None

    if implied_pct is not None:
        err_as_ratio = abs(g_f * 100.0 - implied_pct)
        err_as_pct = abs(g_f - implied_pct)
        if abs(g_f) >= 1.5 and (err_as_pct + 0.5) < (err_as_ratio * 0.25):
            return round(g_f, 2)
        return round(g_f * 100.0, 2)

    if abs(g_f) >= 25.0:
        return round(g_f, 2)
    return round(g_f * 100.0, 2)


def _case_insensitive_get(row: pd.Series, target_col: str) -> Any:
    """Lookup `target_col` in `row.index` case-insensitively (e.g. `downLast7Days` vs `downLast7days`)."""
    if target_col in row.index:
        return row.get(target_col)
    t_low = target_col.lower()
    for col in row.index:
        if str(col).lower() == t_low:
            return row.get(col)
    return None


def _extract_period_row(df: Any, period_key: str) -> dict[str, Any]:
    """Safely extract a single period ('0q', '+1q', '0y', '+1y') row from yfinance estimate DataFrames."""
    if not isinstance(df, pd.DataFrame) or df.empty or period_key not in df.index:
        return {}
    row = df.loc[period_key]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    def _f(col: str) -> float | None:
        raw_v = _case_insensitive_get(row, col)
        if raw_v is None:
            return None
        v = pd.to_numeric(raw_v, errors="coerce")
        return None if (pd.isna(v) or np.isinf(float(v))) else float(v)

    avg_v = _f("avg")
    ya_v = _f("yearAgoEps")
    if ya_v is None:
        ya_v = _f("yearAgoRevenue")
    growth_pct = normalize_yf_growth_pct(_f("growth"), avg_val=avg_v, year_ago_val=ya_v)

    ccy = _case_insensitive_get(row, "currency")
    ccy_str = str(ccy).upper().strip() if (ccy is not None and pd.notna(ccy) and str(ccy).strip()) else ""
    analysts_raw = _f("numberOfAnalysts")
    return {
        "avg": avg_v,
        "low": _f("low"),
        "high": _f("high"),
        "year_ago": ya_v,
        "growth_pct": growth_pct,
        "analysts": int(round(analysts_raw)) if analysts_raw is not None else None,
        "currency": ccy_str,
    }


def _extract_eps_trend_row(df: Any, period_key: str) -> dict[str, Any]:
    """Extract `current`, `7daysAgo`, `30daysAgo`, `60daysAgo`, `90daysAgo` from `Ticker.eps_trend`."""
    if not isinstance(df, pd.DataFrame) or df.empty or period_key not in df.index:
        return {}
    row = df.loc[period_key]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    out: dict[str, Any] = {}
    for k in ("current", "7daysAgo", "30daysAgo", "60daysAgo", "90daysAgo"):
        v = pd.to_numeric(_case_insensitive_get(row, k), errors="coerce")
        out[k] = None if (pd.isna(v) or np.isinf(float(v))) else float(v)
    ccy = _case_insensitive_get(row, "currency")
    out["currency"] = str(ccy).upper().strip() if (ccy is not None and pd.notna(ccy) and str(ccy).strip()) else ""
    return out


def _extract_eps_revisions_row(df: Any, period_key: str) -> dict[str, int]:
    """Extract 7d/30d up & down revision counts (handling `downLast7Days` camel-case variance)."""
    if not isinstance(df, pd.DataFrame) or df.empty or period_key not in df.index:
        return {"up7": 0, "up30": 0, "down7": 0, "down30": 0}
    row = df.loc[period_key]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    def _i(col: str) -> int:
        v = pd.to_numeric(_case_insensitive_get(row, col), errors="coerce")
        return int(max(0, round(float(v)))) if (pd.notna(v) and not np.isinf(float(v))) else 0

    return {
        "up7": _i("upLast7days"),
        "up30": _i("upLast30days"),
        "down7": _i("downLast7days"),
        "down30": _i("downLast30days"),
    }


def _extract_recent_upgrades_downgrades(
    ud_df: Any,
    ref_utc: pd.Timestamp | None = None,
    lookback_days: int = 30,
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Extract up to `max_items` analyst grade/PT actions within `lookback_days` (index or column date safe)."""
    if not isinstance(ud_df, pd.DataFrame) or ud_df.empty:
        return []

    work = ud_df.copy()
    dt_series: pd.Series | pd.DatetimeIndex | None = None
    for cand_col in ("GradeDate", "gradeDate", "Date", "date", "Datetime"):
        if cand_col in work.columns:
            dt_series = pd.to_datetime(work[cand_col], utc=True, errors="coerce")
            break
    if dt_series is None:
        dt_series = pd.to_datetime(work.index, utc=True, errors="coerce")

    work = work.assign(_dt_utc=pd.DatetimeIndex(dt_series)).dropna(subset=["_dt_utc"])
    if work.empty:
        return []

    now_utc = ref_utc if ref_utc is not None else pd.Timestamp.now(tz="UTC")
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    cutoff = now_utc - pd.Timedelta(days=lookback_days)

    recent = work[work["_dt_utc"] >= cutoff].sort_values("_dt_utc", ascending=False).head(max_items)
    items: list[dict[str, Any]] = []
    for _, r in recent.iterrows():
        cur_pt = pd.to_numeric(_case_insensitive_get(r, "currentPriceTarget"), errors="coerce")
        pri_pt = pd.to_numeric(_case_insensitive_get(r, "priorPriceTarget"), errors="coerce")
        items.append({
            "date": pd.Timestamp(r["_dt_utc"]).strftime("%Y-%m-%d"),
            "firm": str(_case_insensitive_get(r, "Firm") or "").strip(),
            "to_grade": str(_case_insensitive_get(r, "ToGrade") or "").strip(),
            "from_grade": str(_case_insensitive_get(r, "FromGrade") or "").strip(),
            "action": str(_case_insensitive_get(r, "Action") or "").strip(),
            "pt_action": str(_case_insensitive_get(r, "priceTargetAction") or "").strip(),
            "current_pt": float(cur_pt) if (pd.notna(cur_pt) and float(cur_pt) > 0) else None,
            "prior_pt": float(pri_pt) if (pd.notna(pri_pt) and float(pri_pt) > 0) else None,
        })
    return items


def _snap_adr_eps_scale(eps_usd: float | None, implied_fwd_eps: float | None) -> float:
    """Detect multi-share ADR bundle ratio (e.g. 1 ADR = 5 local shares) and return adjustment multiplier."""
    if eps_usd is None or implied_fwd_eps is None or eps_usd <= 0 or implied_fwd_eps <= 0:
        return 1.0
    ratio = implied_fwd_eps / eps_usd
    if 0.55 <= ratio <= 1.80:
        return 1.0
    candidates = [0.1, 0.2, 0.25, 0.5, 2.0, 4.0, 5.0, 8.0, 10.0]
    nearest = min(candidates, key=lambda c: abs(c - ratio))
    if abs(nearest - ratio) / nearest <= 0.22:
        return float(nearest)
    return 1.0


def is_dual_class_unit_contaminated(
    close_price: float | None,
    eps_usd: float | None,
    snapshot_fwd_pe: float | None = None,
    ttm_eps: float | None = None,
) -> bool:
    """Detect Class A/B unit contamination (e.g. BRK-A ~$34,000 EPS leaked onto BRK-B ~$585 price)."""
    if close_price is None or close_price <= 0 or eps_usd is None or eps_usd <= 0:
        return False
    implied_pe = close_price / eps_usd
    if implied_pe < 1.0:
        return True
    if snapshot_fwd_pe is not None and snapshot_fwd_pe > 0:
        pe_ratio = implied_pe / snapshot_fwd_pe
        if pe_ratio < 0.22 or pe_ratio > 4.5:
            return True
    elif ttm_eps is not None and ttm_eps > 0:
        ttm_pe = close_price / ttm_eps
        if ttm_pe > 0 and (implied_pe / ttm_pe < 0.12 or implied_pe / ttm_pe > 10.0):
            return True
    return False


def compute_eps_revision_change(e0: float | None, ew: float | None) -> dict[str, Any]:
    """Compute EPS % change `(E_0 - E_-W) / |E_-W| * 100` with zero-denominator & sign-flip defense."""
    if e0 is None or ew is None or pd.isna(e0) or pd.isna(ew):
        return {
            "available": False,
            "pct": None,
            "eff_pct": None,
            "diff": None,
            "display": "N/A",
            "is_turnaround": False,
            "turn_type": "",
        }
    e0_f = float(e0)
    ew_f = float(ew)
    diff = e0_f - ew_f
    diff_str = f"+${abs(diff):.2f}" if diff >= 0 else f"-${abs(diff):.2f}"

    if abs(ew_f) < 0.05 or (e0_f * ew_f < 0):
        if (ew_f <= 0 < e0_f) or (abs(ew_f) < 0.05 and e0_f >= 0.05):
            return {
                "available": True,
                "pct": None,
                "eff_pct": 100.0,
                "diff": round(diff, 3),
                "display": f"흑자전환 ({diff_str})",
                "is_turnaround": True,
                "turn_type": "TO_PROFIT",
            }
        if (ew_f >= 0 > e0_f) or (abs(ew_f) < 0.05 and e0_f <= -0.05):
            return {
                "available": True,
                "pct": None,
                "eff_pct": -100.0,
                "diff": round(diff, 3),
                "display": f"적자전환 ({diff_str})",
                "is_turnaround": True,
                "turn_type": "TO_LOSS",
            }
        return {
            "available": True,
            "pct": 0.0,
            "eff_pct": 0.0,
            "diff": round(diff, 3),
            "display": f"영점 부근 ({diff_str})",
            "is_turnaround": True,
            "turn_type": "NEAR_ZERO",
        }

    pct = (e0_f - ew_f) / abs(ew_f) * 100.0
    return {
        "available": True,
        "pct": round(pct, 2),
        "eff_pct": float(pct),
        "diff": round(diff, 3),
        "display": f"{pct:+.1f}%",
        "is_turnaround": False,
        "turn_type": "",
    }


def classify_price_estimate_divergence(
    delta_price_pct: float | None,
    eps_change: dict[str, Any] | float | None,
    up30: int = 0,
    down30: int = 0,
    window_days: int = 30,
) -> dict[str, Any]:
    """Classify price vs forward EPS estimate change into 7 gap-free institutional buckets."""
    if window_days == 90:
        p_drop, p_rise, p_hot = -10.0, 10.0, 15.0
    else:
        p_drop, p_rise, p_hot = -7.0, 8.0, 12.0

    tot30 = max(0, int(up30) + int(down30))
    down_ratio = (float(down30) / float(tot30)) if tot30 > 0 else 0.0

    if isinstance(eps_change, dict):
        de_pct = eps_change.get("pct")
        de_eff = eps_change.get("eff_pct")
        de_disp = str(eps_change.get("display", "N/A"))
    else:
        de_val = _clean_opt_float(eps_change)
        de_pct = de_val
        de_eff = de_val
        de_disp = f"{de_val:+.1f}%" if de_val is not None else "N/A"

    dp = _clean_opt_float(delta_price_pct)
    if dp is None or de_eff is None:
        return {
            "available": False,
            "window_days": window_days,
            "branch": 7,
            "code": "UNAVAILABLE",
            "tone": "NEUTRAL",
            "label": "⚪ 컨센서스 변동 데이터 부족",
            "delta_price_pct": dp,
            "delta_eps_pct": de_pct,
            "delta_eps_display": de_disp,
            "up30": int(up30),
            "down30": int(down30),
            "tot30": tot30,
            "down_ratio": round(down_ratio, 4),
            "rule_tip": "해당 기간의 주가 또는 EPS 추정치 이력이 충분하지 않습니다.",
        }

    # Strict 1 -> 7 priority order (zero blind spots)
    if dp <= p_drop and (de_eff <= -2.5 or (int(down30) >= 3 and down_ratio >= 0.70)):
        branch = 1
        code = "DOWN_WITH_CUTS"
        tone = "RED"
        label = "🔴 추정치 하향 동반 하락 (컨센서스 악화 주의)"
        tip = f"주가 {p_drop:.0f}% 이하 하락({dp:+.1f}%)과 동시에 추정 EPS 하향({de_disp}, ≤-2.5% 또는 30일 하향비율 ≥70%)이 동반된 실적 악화 경계 구간입니다."
    elif dp > p_drop and de_eff <= -5.0:
        branch = 2
        code = "ESTIMATE_LEADING_DROP"
        tone = "RED"
        label = "🔴 이익 추정치 선행 급락 (하방 압력 주의)"
        tip = f"주가는 아직 큰 낙폭 전({dp:+.1f}%)이나 이익 추정치가 선행 급락({de_disp} ≤ -5.0%)해 밸류에이션 부담과 하방 압력이 커진 구간입니다."
    elif dp <= p_drop and de_eff >= -1.0 and (tot30 == 0 or down_ratio < 0.60):
        branch = 3
        code = "SOLID_EST_PRICE_DIP"
        tone = "GREEN"
        label = "🟢 추정치 견조 · 주가 눌림 (실적 대비 과도한 조정)"
        tip = f"주가는 {dp:+.1f}% 조정(≤{p_drop:.0f}%)받았으나 이익 추정치는 견조({de_disp} ≥ -1.0%, 하향비율 &lt;60%)해 펀더멘털 훼손 없는 가격 눌림 구간입니다."
    elif dp >= p_hot and de_eff <= 1.0:
        branch = 4
        code = "PRICE_AHEAD_OF_EST"
        tone = "ORANGE"
        label = "🟠 추정치 정체 · 주가 앞서감 (멀티플 팽창 주의)"
        tip = f"주가가 {dp:+.1f}% 급등(≥+{p_hot:.0f}%)했으나 이익 추정치 상향은 미미({de_disp} ≤ +1.0%)해 단기 멀티플 팽창에 따른 추격 매수 주의 구간입니다."
    elif (dp >= p_rise and de_eff >= 2.5) or (p_drop < dp < p_rise and de_eff >= 4.0):
        branch = 5
        tone = "BLUE"
        if dp >= p_rise and de_eff >= 2.5:
            code = "EARNINGS_LED_RALLY"
            label = "🔵 추정치 상향 동반 상승 (실적 기반 랠리)"
            tip = f"주가 상승({dp:+.1f}% ≥ +{p_rise:.0f}%)과 이익 추정치 상향({de_disp} ≥ +2.5%)이 동반된 건강한 실적 주도 상승 구간입니다."
        else:
            code = "EST_UP_PRICE_LAGGING"
            label = "🔵 추정치 상향 · 주가 미반영 (밸류 부담 완화)"
            tip = f"주가는 횡보·소폭 등락({dp:+.1f}%) 중이나 이익 추정치가 뚜렷이 상향({de_disp} ≥ +4.0%)되어 선행 밸류에이션 부담이 낮아진 구간입니다."
    elif dp <= p_drop:
        branch = 6
        code = "MILD_BOTH_PULLBACK"
        tone = "YELLOW"
        label = "🟡 주가 · 추정치 완만한 조정 (추이 관찰)"
        tip = f"주가 하락({dp:+.1f}% ≤ {p_drop:.0f}%)과 함께 추정치도 소폭 조정({de_disp}) 중이므로 하향세 진정 여부를 관찰할 구간입니다."
    else:
        branch = 7
        code = "ALIGNED_NEUTRAL"
        tone = "NEUTRAL"
        label = "⚪ 주가 · 추정치 방향 부합 (특이 괴리 없음)"
        tip = f"최근 {window_days}일 주가({dp:+.1f}%)와 이익 추정치({de_disp}) 간 과도한 괴리 없이 정상 범위에서 움직이고 있습니다."

    return {
        "available": True,
        "window_days": window_days,
        "branch": branch,
        "code": code,
        "tone": tone,
        "label": label,
        "delta_price_pct": round(dp, 2),
        "delta_eps_pct": round(de_pct, 2) if de_pct is not None else None,
        "delta_eps_display": de_disp,
        "up30": int(up30),
        "down30": int(down30),
        "tot30": tot30,
        "down_ratio": round(down_ratio, 4),
        "rule_tip": tip,
    }


def rebase_estimate_series_on_fiscal_rollover(
    df_period: pd.DataFrame,
    value_col: str = "rev_avg",
) -> pd.DataFrame:
    """Compute cumulative % change series while neutralizing artificial jumps on `fiscal_ref` rollover days."""
    if df_period is None or df_period.empty or value_col not in df_period.columns:
        return pd.DataFrame(columns=["date", "raw_val", "fiscal_ref", "cum_pct", "is_rollover"])

    w = df_period.copy()
    w["date"] = pd.to_datetime(w["date"], errors="coerce").dt.tz_localize(None)
    w["raw_val"] = pd.to_numeric(w[value_col], errors="coerce")
    w["fiscal_ref"] = w["fiscal_ref"].fillna("").astype(str).str.strip() if "fiscal_ref" in w.columns else ""
    w = w.dropna(subset=["date", "raw_val"])
    w = w[w["raw_val"] > 0].sort_values("date", ascending=True).drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    if w.empty:
        return pd.DataFrame(columns=["date", "raw_val", "fiscal_ref", "cum_pct", "is_rollover"])

    chain = 1.0
    cum_pcts: list[float] = [0.0]
    rollovers: list[bool] = [False]
    vals = w["raw_val"].to_numpy(dtype="float64")
    frefs = w["fiscal_ref"].tolist()

    for i in range(1, len(w)):
        prev_ref, curr_ref = frefs[i - 1], frefs[i]
        if prev_ref and curr_ref and prev_ref != curr_ref:
            step_ratio = 1.0
            is_roll = True
        elif vals[i - 1] > 0 and vals[i] > 0:
            step_ratio = float(vals[i] / vals[i - 1])
            is_roll = False
        else:
            step_ratio = 1.0
            is_roll = False
        chain *= step_ratio
        cum_pcts.append(round((chain - 1.0) * 100.0, 3))
        rollovers.append(is_roll)

    w["cum_pct"] = cum_pcts
    w["is_rollover"] = rollovers
    return w[["date", "raw_val", "fiscal_ref", "cum_pct", "is_rollover"]]


def load_accumulated_estimate_history(
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> pd.DataFrame | None:
    """Load daily accumulated estimate snapshots CSV from local `data/` or GitHub `data-history` branch (12h cached)."""
    cache_mgr = cache or default_cache
    if not force_refresh:
        cached = cache_mgr.get(ESTIMATE_HISTORY_CACHE_KEY, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, pd.DataFrame):
            return cached if not cached.empty else None
        if isinstance(cached, dict) and cached.get("missing"):
            return None

    # 1) Local CSV check (if checked out or generated locally)
    local_csv = BASE_DIR / ESTIMATE_HISTORY_CSV_RELPATH
    csv_text: str | None = None
    if local_csv.exists():
        try:
            csv_text = local_csv.read_text(encoding="utf-8")
        except Exception:
            csv_text = None

    # 2) Remote `data-history` branch fetch (GitHub Contents API with token, raw URL fallback)
    if not csv_text:
        repo = get_github_repo()
        token = get_github_token()
        if repo and "/" in repo:
            if token:
                api_url = f"https://api.github.com/repos/{repo}/contents/{ESTIMATE_HISTORY_CSV_RELPATH}?ref={ESTIMATE_HISTORY_BRANCH}"
                headers = {
                    "Accept": "application/vnd.github.v3.raw",
                    "Authorization": f"Bearer {token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                }
                try:
                    resp = requests.get(api_url, headers=headers, timeout=6)
                    if resp.status_code == 200 and "date,ticker" in resp.text[:200]:
                        csv_text = resp.text
                except Exception as exc:
                    logger.debug("GitHub API estimate history fetch skipped: %s", exc)

            if not csv_text:
                raw_url = f"https://raw.githubusercontent.com/{repo}/{ESTIMATE_HISTORY_BRANCH}/{ESTIMATE_HISTORY_CSV_RELPATH}"
                try:
                    resp_raw = requests.get(raw_url, timeout=6)
                    if resp_raw.status_code == 200 and "date,ticker" in resp_raw.text[:200]:
                        csv_text = resp_raw.text
                except Exception as exc:
                    logger.debug("GitHub Raw estimate history fetch skipped: %s", exc)

    if not csv_text:
        cache_mgr.set(ESTIMATE_HISTORY_CACHE_KEY, {"missing": True}, ttl_seconds=TTL_DAILY_DATA)
        return None

    try:
        df = pd.read_csv(io.StringIO(csv_text))
        if df.empty or not {"date", "ticker", "period"}.issubset(df.columns):
            cache_mgr.set(ESTIMATE_HISTORY_CACHE_KEY, {"missing": True}, ttl_seconds=TTL_DAILY_DATA)
            return None
        df["ticker"] = df["ticker"].astype(str).map(normalize_ticker)
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
        df = df.dropna(subset=["date", "ticker"])
        cache_mgr.set(ESTIMATE_HISTORY_CACHE_KEY, df, ttl_seconds=TTL_DAILY_DATA)
        return df
    except Exception as exc:
        logger.warning("Failed to parse estimate_snapshots.csv: %s", exc)
        cache_mgr.set(ESTIMATE_HISTORY_CACHE_KEY, {"missing": True}, ttl_seconds=TTL_DAILY_DATA)
        return None


def _match_calendar_prices(
    price_df: pd.DataFrame | None,
    fallback_close: float | None = None,
) -> dict[str, Any]:
    """Match calendar-day offsets (90, 60, 30, 7) via backward `asof` on daily trading closes."""
    empty = {
        "has_prices": False,
        "t0": None,
        "p0": fallback_close,
        "matched": {},
        "delta_p": {},
        "delta_p_5d_pct": None,
        "lag_warning": False,
        "price_series_90d": [],
    }
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return empty

    df = price_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]
    close_s = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if close_s.empty:
        return empty

    t0 = pd.Timestamp(close_s.index[-1]).normalize()
    p0 = float(close_s.iloc[-1])

    matched: dict[int, dict[str, Any]] = {0: {"date": t0.strftime("%Y-%m-%d"), "price": p0}}
    delta_p: dict[int, float | None] = {0: 0.0}

    for w in (90, 60, 30, 7):
        target_dt = t0 - pd.Timedelta(days=w)
        sub = close_s[close_s.index <= target_dt]
        if not sub.empty:
            m_dt = pd.Timestamp(sub.index[-1]).normalize()
            p_w = float(sub.iloc[-1])
        else:
            m_dt = pd.Timestamp(close_s.index[0]).normalize()
            p_w = float(close_s.iloc[0])
        matched[w] = {"date": m_dt.strftime("%Y-%m-%d"), "price": round(p_w, 4)}
        delta_p[w] = round((p0 - p_w) / p_w * 100.0, 2) if p_w > 0 else None

    # 5-trading-day recent spike/plunge lag warning (|ΔP_5d| >= 8.0%)
    idx_5d = -6 if len(close_s) >= 6 else 0
    p_5d = float(close_s.iloc[idx_5d])
    dp_5d = round((p0 - p_5d) / p_5d * 100.0, 2) if p_5d > 0 else 0.0
    lag_warn = bool(abs(dp_5d) >= 8.0)

    # 90-day normalized daily price curve anchored at matched[90]["date"] = 0.0%
    t_base = pd.Timestamp(matched[90]["date"])
    p_base = float(matched[90]["price"])
    slice_90 = close_s[close_s.index >= t_base]
    price_series_90d: list[dict[str, Any]] = []
    if p_base > 0 and not slice_90.empty:
        for dt_i, c_i in slice_90.items():
            price_series_90d.append({
                "date": pd.Timestamp(dt_i).strftime("%Y-%m-%d"),
                "close": round(float(c_i), 2),
                "cum_pct": round((float(c_i) / p_base - 1.0) * 100.0, 2),
            })

    return {
        "has_prices": True,
        "t0": t0.strftime("%Y-%m-%d"),
        "p0": round(p0, 2),
        "matched": matched,
        "delta_p": delta_p,
        "delta_p_5d_pct": dp_5d,
        "lag_warning": lag_warn,
        "price_series_90d": price_series_90d,
    }


def _fetch_raw_yf_estimate_bundle(sym: str) -> dict[str, Any]:
    """Fetch raw estimate tables & upgrade/downgrade actions from `yf.Ticker(sym)` with full fault isolation."""
    bundle: dict[str, Any] = {
        "fetched": False,
        "currency": "USD",
        "fiscal_ref_0y": "",
        "fiscal_ref_1y": "",
        "earnings_est": {},
        "revenue_est": {},
        "eps_trend": {},
        "eps_revisions": {},
        "upgrades_downgrades": [],
    }
    try:
        tk = yf.Ticker(sym)
        ee = getattr(tk, "earnings_estimate", None)
        re_df = getattr(tk, "revenue_estimate", None)
        et = getattr(tk, "eps_trend", None)
        er = getattr(tk, "eps_revisions", None)

        detected_ccy = ""
        for pk in ESTIMATE_PERIOD_KEYS:
            e_row = _extract_period_row(ee, pk)
            r_row = _extract_period_row(re_df, pk)
            t_row = _extract_eps_trend_row(et, pk)
            v_row = _extract_eps_revisions_row(er, pk)
            if e_row:
                bundle["earnings_est"][pk] = e_row
            if r_row:
                bundle["revenue_est"][pk] = r_row
            if t_row:
                bundle["eps_trend"][pk] = t_row
            bundle["eps_revisions"][pk] = v_row
            if not detected_ccy:
                detected_ccy = e_row.get("currency") or r_row.get("currency") or t_row.get("currency") or ""

        try:
            ud_raw = getattr(tk, "upgrades_downgrades", None)
            bundle["upgrades_downgrades"] = _extract_recent_upgrades_downgrades(ud_raw, lookback_days=30, max_items=5)
        except Exception as exc_ud:
            logger.debug("upgrades_downgrades unavailable for %s: %s", sym, exc_ud)

        try:
            info = tk.info or {}
            if not detected_ccy:
                detected_ccy = str(info.get("financialCurrency") or info.get("currency") or "USD").upper().strip()
            nfy_ts = info.get("nextFiscalYearEnd") or info.get("lastFiscalYearEnd")
            if nfy_ts:
                dt_fy = datetime.fromtimestamp(int(nfy_ts), tz=timezone.utc)
                if not info.get("nextFiscalYearEnd") and info.get("lastFiscalYearEnd"):
                    fy0_year = dt_fy.year + 1
                else:
                    fy0_year = dt_fy.year
                bundle["fiscal_ref_0y"] = f"{fy0_year:04d}-{dt_fy.month:02d}"
                bundle["fiscal_ref_1y"] = f"{fy0_year + 1:04d}-{dt_fy.month:02d}"
        except Exception:
            pass

        bundle["currency"] = (detected_ccy or "USD").upper().strip()
        bundle["fetched"] = bool(bundle["earnings_est"] or bundle["revenue_est"] or bundle["eps_trend"])
    except Exception as exc:
        logger.debug("Estimate revision bundle fetch failed for %s: %s", sym, exc)

    return bundle


def _assemble_estimate_revision_payload(
    sym: str,
    raw_bundle: dict[str, Any],
    price_df: pd.DataFrame | None,
    stock_row: dict[str, Any] | pd.Series | None,
    cache_mgr: SQLiteCacheManager,
    history_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Assemble full estimate revision, 7-way 30d/90d divergence, 90d normalized chart, and unified FY1/FY2 target price."""
    row_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row or {})
    curr_close = _clean_opt_float(row_dict.get("Close"))
    p_match = _match_calendar_prices(price_df, fallback_close=curr_close)
    if curr_close is None or curr_close <= 0:
        curr_close = _clean_opt_float(p_match.get("p0"))

    raw_per_5y = _clean_opt_float(row_dict.get("PER_5Y_Median"))
    if raw_per_5y is not None and raw_per_5y <= 0:
        raw_per_5y = None
    fwd_pe_snap = _clean_opt_float(row_dict.get("Fwd_PER"))
    if fwd_pe_snap is not None and fwd_pe_snap <= 0:
        fwd_pe_snap = None
    ttm_eps_snap = _clean_opt_float(row_dict.get("TTM_EPS"))

    is_capped = bool(raw_per_5y is not None and raw_per_5y > CONSENSUS_PER_CAP)
    base_multiple = min(raw_per_5y, CONSENSUS_PER_CAP) if raw_per_5y is not None else None

    src_ccy = str(raw_bundle.get("currency") or "USD").upper().strip() or "USD"
    fx_rate = 1.0
    fx_converted = False
    if src_ccy != "USD":
        fx_obj = _get_fx_series(src_ccy, "USD", cache_mgr)
        if isinstance(fx_obj, pd.Series) and not fx_obj.empty:
            last_fx = pd.to_numeric(fx_obj.iloc[-1], errors="coerce")
            if pd.notna(last_fx) and float(last_fx) > 0:
                fx_rate = float(last_fx)
                fx_converted = True
        elif isinstance(fx_obj, (int, float)) and float(fx_obj) > 0 and float(fx_obj) != 1.0:
            fx_rate = float(fx_obj)
            fx_converted = True

    ee_map = raw_bundle.get("earnings_est") or {}
    re_map = raw_bundle.get("revenue_est") or {}
    et_map = raw_bundle.get("eps_trend") or {}
    er_map = raw_bundle.get("eps_revisions") or {}

    # ADR per-share bundle calibration using FY1 (`0y`) or FY2 (`+1y`) EPS vs Close / Fwd_PER
    ref_eps_raw = (ee_map.get("0y") or {}).get("avg")
    if ref_eps_raw is None:
        ref_eps_raw = (ee_map.get("+1y") or {}).get("avg")
    if ref_eps_raw is None:
        ref_eps_raw = (et_map.get("0y") or {}).get("current")
    ref_eps_usd_pre = (float(ref_eps_raw) * fx_rate) if ref_eps_raw is not None else None
    implied_fwd_eps = (curr_close / fwd_pe_snap) if (curr_close and fwd_pe_snap) else None
    adr_scale = _snap_adr_eps_scale(ref_eps_usd_pre, implied_fwd_eps)

    # Dual-class unit contamination guard (e.g. BRK-A EPS on BRK-B price)
    check_eps_raw = (ee_map.get("+1y") or {}).get("avg") or (ee_map.get("0y") or {}).get("avg") or (et_map.get("+1y") or {}).get("current")
    check_eps_usd = (float(check_eps_raw) * fx_rate * adr_scale) if check_eps_raw is not None else None
    unit_mismatch = is_dual_class_unit_contaminated(
        close_price=curr_close,
        eps_usd=check_eps_usd,
        snapshot_fwd_pe=fwd_pe_snap,
        ttm_eps=ttm_eps_snap,
    )

    if unit_mismatch:
        mismatch_reason = "컨센서스 단위 불일치/미제공으로 괴리율 및 예상 주가 산출을 생략합니다."
        empty_target = {
            "ticker": sym,
            "available": False,
            "unit_mismatch": True,
            "source_currency": src_ccy,
            "fx_converted": fx_converted,
            "fx_rate_to_usd": round(fx_rate, 4),
            "adr_scale_applied": float(adr_scale),
            "current_price": round(curr_close, 2) if curr_close is not None else None,
            "raw_per_5y_median": round(raw_per_5y, 2) if raw_per_5y is not None else None,
            "base_multiple": round(base_multiple, 2) if base_multiple is not None else None,
            "is_capped_at_45": is_capped,
            "can_estimate_price": False,
            "skip_reason": mismatch_reason,
            "periods": [],
        }
        return {
            "ticker": sym,
            "available": False,
            "unit_mismatch": True,
            "skip_reason": mismatch_reason,
            "source_currency": src_ccy,
            "fx_converted": fx_converted,
            "fx_rate_to_usd": round(fx_rate, 4),
            "adr_scale_applied": float(adr_scale),
            "current_price": round(curr_close, 2) if curr_close is not None else None,
            "lag_warning": bool(p_match.get("lag_warning", False)),
            "delta_p_5d_pct": p_match.get("delta_p_5d_pct"),
            "verdict_30d": classify_price_estimate_divergence(None, None, window_days=30),
            "verdict_90d": classify_price_estimate_divergence(None, None, window_days=90),
            "revisions_summary": {"up7": 0, "down7": 0, "up30": 0, "down30": 0, "tot30": 0, "down_ratio": 0.0, "down_ratio_pct_str": "0.0%"},
            "consensus_rows_4": [],
            "consensus_target": empty_target,
            "chart_90d": {"available": False, "price_daily": [], "eps_points": [], "rev_history_ready": False, "rev_trading_days": 0, "rev_series": {}},
            "upgrades_downgrades": raw_bundle.get("upgrades_downgrades") or [],
        }

    def _conv_eps(v: float | None) -> float | None:
        return round(float(v) * fx_rate * adr_scale, 4) if v is not None else None

    def _conv_rev_b(v: float | None) -> float | None:
        return round((float(v) * fx_rate) / 1e9, 3) if v is not None else None

    # Scale eps_trend for all 4 periods into USD per share
    trend_usd: dict[str, dict[str, float | None]] = {}
    for pk in ESTIMATE_PERIOD_KEYS:
        tr = et_map.get(pk) or {}
        e_curr_fallback = (ee_map.get(pk) or {}).get("avg")
        curr_e = tr.get("current") if tr.get("current") is not None else e_curr_fallback
        trend_usd[pk] = {
            "current": _conv_eps(curr_e),
            "7daysAgo": _conv_eps(tr.get("7daysAgo")),
            "30daysAgo": _conv_eps(tr.get("30daysAgo")),
            "60daysAgo": _conv_eps(tr.get("60daysAgo")),
            "90daysAgo": _conv_eps(tr.get("90daysAgo")),
        }

    # Build unified 4-row consensus table (`0q`, `+1q`, `0y`, `+1y`) AND FY1/FY2 target price from IDENTICAL numbers
    consensus_rows_4: list[dict[str, Any]] = []
    fy_target_periods: list[dict[str, Any]] = []
    any_target_ok = False
    has_any_fy_eps = False
    has_neg_fy_eps = False

    for pk in ESTIMATE_PERIOD_KEYS:
        e_src = ee_map.get(pk) or {}
        r_src = re_map.get(pk) or {}
        t_src = trend_usd.get(pk) or {}
        v_src = er_map.get(pk) or {"up7": 0, "up30": 0, "down7": 0, "down30": 0}

        eps_avg_u = _conv_eps(e_src.get("avg")) if e_src.get("avg") is not None else t_src.get("current")
        eps_low_u = _conv_eps(e_src.get("low"))
        eps_high_u = _conv_eps(e_src.get("high"))
        rev_avg_b = _conv_rev_b(r_src.get("avg"))
        rev_low_b = _conv_rev_b(r_src.get("low"))
        rev_high_b = _conv_rev_b(r_src.get("high"))

        chg_30_pk = compute_eps_revision_change(eps_avg_u, t_src.get("30daysAgo"))
        chg_90_pk = compute_eps_revision_change(eps_avg_u, t_src.get("90daysAgo"))
        analysts_cnt = e_src.get("analysts") or r_src.get("analysts")

        row_item = {
            "period_key": pk,
            "label": ESTIMATE_PERIOD_LABELS[pk],
            "revenue_b": round(rev_avg_b, 2) if rev_avg_b is not None else None,
            "revenue_low_b": round(rev_low_b, 2) if rev_low_b is not None else None,
            "revenue_high_b": round(rev_high_b, 2) if rev_high_b is not None else None,
            "rev_growth_pct": round(float(r_src["growth_pct"]), 2) if r_src.get("growth_pct") is not None else None,
            "eps_usd": round(eps_avg_u, 2) if eps_avg_u is not None else None,
            "eps_low_usd": round(eps_low_u, 2) if eps_low_u is not None else None,
            "eps_high_usd": round(eps_high_u, 2) if eps_high_u is not None else None,
            "eps_growth_pct": round(float(e_src["growth_pct"]), 2) if e_src.get("growth_pct") is not None else None,
            "eps_rev_30d_pct": chg_30_pk.get("pct"),
            "eps_rev_30d_display": chg_30_pk.get("display", "N/A"),
            "eps_rev_90d_display": chg_90_pk.get("display", "N/A"),
            "up30": v_src.get("up30", 0),
            "down30": v_src.get("down30", 0),
            "analysts": analysts_cnt,
        }
        consensus_rows_4.append(row_item)

        if pk in ("0y", "+1y"):
            fy_code = "FY1" if pk == "0y" else "FY2"
            fy_label = ESTIMATE_PERIOD_LABELS[pk]
            if row_item["eps_usd"] is not None:
                has_any_fy_eps = True
                if row_item["eps_usd"] <= 0:
                    has_neg_fy_eps = True

            implied_price = None
            upside_pct = None
            if base_multiple is not None and eps_avg_u is not None and eps_avg_u > 0:
                implied_price = round(base_multiple * round(eps_avg_u, 2), 2)
                any_target_ok = True
                if curr_close is not None and curr_close > 0:
                    upside_pct = round((implied_price / curr_close - 1.0) * 100.0, 2)

            fy_target_periods.append({
                "period": fy_code,
                "period_key": pk,
                "label": fy_label,
                "revenue_b": row_item["revenue_b"],
                "rev_growth_pct": row_item["rev_growth_pct"],
                "eps_usd": row_item["eps_usd"],
                "eps_growth_pct": row_item["eps_growth_pct"],
                "analysts": analysts_cnt,
                "implied_price": implied_price,
                "upside_pct": upside_pct,
            })

    skip_reason = ""
    if not any_target_ok:
        if not has_any_fy_eps or has_neg_fy_eps:
            skip_reason = "컨센서스 EPS 추정치 미제공(또는 적자 전망)으로 예상 주가 산출 생략"
        elif base_multiple is None:
            skip_reason = "과거 5년 중앙값 PER 미확인으로 예상 주가 산출 생략"
        else:
            skip_reason = "유효한 컨센서스 EPS 추정치 부족으로 예상 주가 산출 생략"

    consensus_target = {
        "ticker": sym,
        "available": bool(raw_bundle.get("fetched", False)),
        "unit_mismatch": False,
        "source_currency": src_ccy,
        "fx_converted": fx_converted,
        "fx_rate_to_usd": round(fx_rate, 4),
        "adr_scale_applied": float(adr_scale),
        "current_price": round(curr_close, 2) if curr_close is not None else None,
        "raw_per_5y_median": round(raw_per_5y, 2) if raw_per_5y is not None else None,
        "base_multiple": round(base_multiple, 2) if base_multiple is not None else None,
        "is_capped_at_45": is_capped,
        "can_estimate_price": any_target_ok,
        "skip_reason": skip_reason,
        "periods": fy_target_periods,
    }
    consensus_target["conservative_1y"] = compute_conservative_1y_target(consensus_target, row_dict)

    # Choose primary EPS horizon for divergence: `+1y` (내년 FY2) default, fallback to `0y` (올해 FY1)
    t_1y = trend_usd.get("+1y") or {}
    t_0y = trend_usd.get("0y") or {}
    if t_1y.get("current") is not None and (t_1y.get("30daysAgo") is not None or t_1y.get("90daysAgo") is not None):
        primary_pk = "+1y"
        primary_lbl = "FY2 (내년)"
    elif t_0y.get("current") is not None and (t_0y.get("30daysAgo") is not None or t_0y.get("90daysAgo") is not None):
        primary_pk = "0y"
        primary_lbl = "FY1 (올해)"
    else:
        primary_pk = "+1y"
        primary_lbl = "FY2 (내년)"

    p_tr = trend_usd.get(primary_pk) or {}
    p_rev_cnt = er_map.get(primary_pk) or {"up7": 0, "up30": 0, "down7": 0, "down30": 0}
    up30 = int(p_rev_cnt.get("up30", 0))
    down30 = int(p_rev_cnt.get("down30", 0))
    tot30 = up30 + down30
    down_ratio = (float(down30) / float(tot30)) if tot30 > 0 else 0.0

    eps_chg_30 = compute_eps_revision_change(p_tr.get("current"), p_tr.get("30daysAgo"))
    eps_chg_90 = compute_eps_revision_change(p_tr.get("current"), p_tr.get("90daysAgo"))
    dp_map = p_match.get("delta_p") or {}

    verdict_30d = classify_price_estimate_divergence(
        delta_price_pct=dp_map.get(30),
        eps_change=eps_chg_30,
        up30=up30,
        down30=down30,
        window_days=30,
    )
    verdict_90d = classify_price_estimate_divergence(
        delta_price_pct=dp_map.get(90),
        eps_change=eps_chg_90,
        up30=up30,
        down30=down30,
        window_days=90,
    )

    # Build 5-point normalized 90-day EPS curves (-90d = 0.0% -> -60d -> -30d -> -7d -> t0)
    matched_dates = p_match.get("matched") or {}
    eps_points_90d: list[dict[str, Any]] = []
    if p_match.get("has_prices") and 90 in matched_dates:
        base_1y = t_1y.get("90daysAgo")
        base_0y = t_0y.get("90daysAgo")
        step_defs = [
            (90, "90daysAgo", "-90일"),
            (60, "60daysAgo", "-60일"),
            (30, "30daysAgo", "-30일"),
            (7, "7daysAgo", "-7일"),
            (0, "current", "현재"),
        ]
        for w_day, col_k, tag_lbl in step_defs:
            dt_str = (matched_dates.get(w_day) or {}).get("date")
            if not dt_str:
                continue
            v1 = t_1y.get(col_k)
            v0 = t_0y.get(col_k)
            c1 = None
            if base_1y is not None and v1 is not None and abs(base_1y) >= 0.05 and (base_1y * v1 > 0):
                c1 = round((v1 - base_1y) / abs(base_1y) * 100.0, 2)
            c0 = None
            if base_0y is not None and v0 is not None and abs(base_0y) >= 0.05 and (base_0y * v0 > 0):
                c0 = round((v0 - base_0y) / abs(base_0y) * 100.0, 2)
            eps_points_90d.append({
                "offset_days": w_day,
                "tag": tag_lbl,
                "date": dt_str,
                "eps_1y_usd": round(v1, 2) if v1 is not None else None,
                "eps_0y_usd": round(v0, 2) if v0 is not None else None,
                "eps_1y_cum_pct": c1,
                "eps_0y_cum_pct": c0,
            })

    # Optional accumulated daily revenue estimate history from `data-history` CSV (>=14 trading days)
    rev_trading_days = 0
    rev_series_out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(history_df, pd.DataFrame) and not history_df.empty:
        sub_h = history_df[history_df["ticker"] == sym].copy()
        if not sub_h.empty and p_match.get("has_prices") and 90 in matched_dates:
            t_base_dt = pd.Timestamp(matched_dates[90]["date"])
            sub_h = sub_h[sub_h["date"] >= t_base_dt]
            rev_trading_days = int(sub_h["date"].dt.normalize().nunique())
            if rev_trading_days >= MIN_REV_HISTORY_TRADING_DAYS:
                for pk_h in ("+1y", "0y"):
                    p_df_h = sub_h[sub_h["period"] == pk_h]
                    rebased = rebase_estimate_series_on_fiscal_rollover(p_df_h, value_col="rev_avg")
                    if len(rebased) >= 2:
                        rev_series_out[pk_h] = [
                            {
                                "date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
                                "rev_b": round(float(r["raw_val"]) * fx_rate / 1e9, 2),
                                "cum_pct": round(float(r["cum_pct"]), 2),
                                "is_rollover": bool(r["is_rollover"]),
                            }
                            for _, r in rebased.iterrows()
                        ]

    has_revision = bool(verdict_30d.get("available") or verdict_90d.get("available"))
    implied_fwd_pe_now = (
        round(curr_close / p_tr["current"], 2)
        if (curr_close and p_tr.get("current") and p_tr["current"] > 0)
        else fwd_pe_snap
    )

    return {
        "ticker": sym,
        "available": has_revision,
        "unit_mismatch": False,
        "skip_reason": "" if has_revision else "해당 종목의 컨센서스 EPS 수정 추이 데이터가 제공되지 않습니다.",
        "source_currency": src_ccy,
        "fx_converted": fx_converted,
        "fx_rate_to_usd": round(fx_rate, 4),
        "adr_scale_applied": float(adr_scale),
        "current_price": round(curr_close, 2) if curr_close is not None else None,
        "t0_date": p_match.get("t0"),
        "primary_period_key": primary_pk,
        "primary_period_label": primary_lbl,
        "primary_eps_current": round(p_tr["current"], 2) if p_tr.get("current") is not None else None,
        "implied_fwd_pe": implied_fwd_pe_now,
        "lag_warning": bool(p_match.get("lag_warning", False)),
        "delta_p_5d_pct": p_match.get("delta_p_5d_pct"),
        "verdict_30d": verdict_30d,
        "verdict_90d": verdict_90d,
        "revisions_summary": {
            "up7": int(p_rev_cnt.get("up7", 0)),
            "down7": int(p_rev_cnt.get("down7", 0)),
            "up30": up30,
            "down30": down30,
            "tot30": tot30,
            "down_ratio": round(down_ratio, 4),
            "down_ratio_pct_str": f"{down_ratio * 100.0:.0f}%" if tot30 > 0 else "0%",
        },
        "consensus_rows_4": consensus_rows_4,
        "consensus_target": consensus_target,
        "chart_90d": {
            "available": bool(p_match.get("price_series_90d") and eps_points_90d),
            "base_date": (matched_dates.get(90) or {}).get("date"),
            "price_daily": p_match.get("price_series_90d") or [],
            "eps_points": eps_points_90d,
            "rev_history_ready": bool(rev_trading_days >= MIN_REV_HISTORY_TRADING_DAYS and rev_series_out),
            "rev_trading_days": rev_trading_days,
            "rev_series": rev_series_out,
        },
        "upgrades_downgrades": raw_bundle.get("upgrades_downgrades") or [],
    }


def compute_conservative_1y_target(
    cons_data: dict[str, Any] | None,
    stock_row: dict[str, Any] | pd.Series | None,
) -> dict[str, Any]:
    """Compute conservative implied FY1/FY2 target prices using 1Y Median PER when multiple compression is present.

    Displayed when `PER_1Y_Median` is >=15% lower than `PER_5Y_Median` OR `Valuation_Regime == 'DERATING_CAUTION'`.
    """
    empty_res: dict[str, Any] = {
        "show": False,
        "triggered": False,
        "per_1y_median": None,
        "per_5y_median": None,
        "multiple_1y_applied": None,
        "per_1y_gap_vs_5y_pct": None,
        "fy1_price": None,
        "fy2_price": None,
        "summary_text": "",
    }
    if stock_row is None:
        return empty_res

    r_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row)
    per_1y = _clean_opt_float(r_dict.get("PER_1Y_Median"))
    per_5y = _clean_opt_float(r_dict.get("PER_5Y_Median"))
    if per_5y is None and isinstance(cons_data, dict):
        per_5y = _clean_opt_float(cons_data.get("raw_per_5y_median"))
    if per_1y is None or per_1y <= 0.0:
        return empty_res

    val_regime = str(r_dict.get("Valuation_Regime") or "").strip().upper()
    gap_pct = ((per_1y / per_5y - 1.0) * 100.0) if (per_5y is not None and per_5y > 0.0) else None
    is_15pct_lower = bool(gap_pct is not None and gap_pct <= -15.0 + 1e-9)
    triggered = bool(is_15pct_lower or val_regime == "DERATING_CAUTION")
    mult_1y = round(min(float(per_1y), CONSENSUS_PER_CAP), 2)

    out = dict(empty_res)
    out["triggered"] = triggered
    out["per_1y_median"] = round(float(per_1y), 2)
    out["per_5y_median"] = round(float(per_5y), 2) if per_5y is not None else None
    out["multiple_1y_applied"] = mult_1y
    out["per_1y_gap_vs_5y_pct"] = round(float(gap_pct), 1) if gap_pct is not None else None

    if not triggered or not isinstance(cons_data, dict) or not cons_data.get("can_estimate_price"):
        return out

    fy1_price: float | None = None
    fy2_price: float | None = None
    for p_item in cons_data.get("periods") or []:
        if not isinstance(p_item, dict):
            continue
        p_code = str(p_item.get("period") or "")
        p_key = str(p_item.get("period_key") or "")
        eps_u = _clean_opt_float(p_item.get("eps_usd"))
        if eps_u is None or eps_u <= 0.0:
            continue
        est_p = round(mult_1y * round(float(eps_u), 2), 2)
        if p_code == "FY1" or p_key == "0y":
            fy1_price = est_p
        elif p_code == "FY2" or p_key == "+1y":
            fy2_price = est_p

    if fy1_price is None and fy2_price is None:
        return out

    fy1_txt = f"${fy1_price:,.2f}" if fy1_price is not None else "산출 생략"
    fy2_txt = f"${fy2_price:,.2f}" if fy2_price is not None else "산출 생략"
    out["show"] = True
    out["fy1_price"] = fy1_price
    out["fy2_price"] = fy2_price
    out["summary_text"] = (
        f"보수적 참고 예상 주가 (최근 1년 중앙 PER {mult_1y:.1f}x 적용 시: 올해 {fy1_txt} / 내년 {fy2_txt})"
    )
    return out


def get_estimate_revision_data(
    ticker: str,
    price_df: pd.DataFrame | None = None,
    stock_row: dict[str, Any] | pd.Series | None = None,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
) -> dict[str, Any]:
    """On-demand fetcher for forward EPS/Revenue estimate revisions, 7-way divergence, and unified FY1/FY2 target price (12h cached)."""
    sym = normalize_ticker(ticker)
    cache_mgr = cache or default_cache
    if not sym:
        return _assemble_estimate_revision_payload("", {"fetched": False}, price_df, stock_row, cache_mgr)

    cache_key = f"{ESTIMATE_REV_CACHE_PREFIX}{sym}"
    raw_bundle: dict[str, Any] | None = None

    if not force_refresh:
        cached = cache_mgr.get(cache_key, max_age_seconds=TTL_DAILY_DATA)
        if isinstance(cached, dict) and "earnings_est" in cached and "eps_trend" in cached:
            raw_bundle = cached

    if raw_bundle is None:
        raw_bundle = _fetch_raw_yf_estimate_bundle(sym)
        if raw_bundle.get("fetched"):
            cache_mgr.set(cache_key, raw_bundle, ttl_seconds=TTL_DAILY_DATA)
        else:
            stale = cache_mgr.get(cache_key, allow_stale=True)
            if isinstance(stale, dict) and "earnings_est" in stale:
                raw_bundle = stale
            else:
                cache_mgr.set(cache_key, raw_bundle, ttl_seconds=TTL_DAILY_DATA)

    history_df = load_accumulated_estimate_history(force_refresh=force_refresh, cache=cache_mgr)
    return _assemble_estimate_revision_payload(
        sym=sym,
        raw_bundle=raw_bundle,
        price_df=price_df,
        stock_row=stock_row,
        cache_mgr=cache_mgr,
        history_df=history_df,
    )


def fetch_consensus_estimates(
    ticker: str,
    stock_row: dict[str, Any] | pd.Series | None = None,
    force_refresh: bool = False,
    cache: SQLiteCacheManager | None = None,
    price_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fetch FY1/FY2 consensus Revenue & EPS estimates via unified `get_estimate_revision_data` source."""
    rev = get_estimate_revision_data(
        ticker=ticker,
        price_df=price_df,
        stock_row=stock_row,
        force_refresh=force_refresh,
        cache=cache,
    )
    return rev["consensus_target"]


# ---------------------------------------------------------------------------
# 4D. Structured Financial Statement Tables (Annual 5Y+TTM & Quarterly 8Q)
# ---------------------------------------------------------------------------
def _fmt_fin_cell(val: float | None, unit: str) -> str:
    """Format a financial table cell into human-readable $B / $M / % / $ strings."""
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "-"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "-"
    if unit == "pct":
        return f"{v:+.1f}%"
    if unit == "eps":
        return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"
    # money
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1e9:
        return f"{sign}${av / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:,.1f}M"
    return f"{sign}${av:,.0f}"


def _clean_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _extract_fiscal_year(fiscal_label: str, period_end: pd.Timestamp) -> int:
    """Parse fiscal year integer from edgartools / yfinance labels."""
    lbl = str(fiscal_label or "").strip()
    if lbl.startswith("Q") and " " in lbl:
        parts = lbl.split()
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1])
    if lbl.startswith("YF_FY") and "_" in lbl:
        yr_part = lbl.replace("YF_FY", "").split("_")[0]
        if yr_part.isdigit():
            return int(yr_part)
    if pd.notna(period_end):
        return int(pd.Timestamp(period_end).year)
    return 0


def _format_quarter_col_label(fiscal_label: str, period_end: pd.Timestamp) -> str:
    """Format quarter column header compactly (e.g. \"'26 Q3\")."""
    lbl = str(fiscal_label or "").strip()
    if lbl.startswith("Q") and " " in lbl:
        parts = lbl.split()
        if len(parts) == 2 and parts[1].isdigit():
            return f"'{parts[1][-2:]} {parts[0]}"
    if lbl.startswith("YF_FY") and "_Q" in lbl:
        yr_part, q_part = lbl.replace("YF_FY", "").split("_", 1)
        if yr_part.isdigit():
            return f"'{yr_part[-2:]} {q_part}"
    if pd.notna(period_end):
        ts = pd.Timestamp(period_end)
        q_num = (ts.month - 1) // 3 + 1
        return f"'{str(ts.year)[-2:]} Q{q_num}"
    return lbl or "Q?"


def _build_stmt_bundle(
    period_cols: list[str],
    metric_specs: list[tuple[str, str, list[float | None]]],
) -> dict[str, Any]:
    """Assemble display DataFrame and raw numeric rows for one (period_mode, stmt_mode) view."""
    rows_meta: list[dict[str, Any]] = []
    table_records: list[dict[str, Any]] = []
    for name, unit, vals in metric_specs:
        clean_vals = [_clean_opt_float(v) for v in vals]
        fmt_vals = [_fmt_fin_cell(v, unit) for v in clean_vals]
        rows_meta.append({
            "metric": name,
            "unit": unit,
            "values": clean_vals,
            "formatted": fmt_vals,
        })
        rec: dict[str, Any] = {"항목": name}
        for col_lbl, f_str in zip(period_cols, fmt_vals):
            rec[col_lbl] = f_str
        table_records.append(rec)

    disp_df = pd.DataFrame(table_records, columns=["항목"] + period_cols) if table_records else pd.DataFrame(columns=["항목"] + period_cols)
    return {
        "columns": period_cols,
        "display_df": disp_df,
        "rows": rows_meta,
    }


def build_financial_statement_tables(
    ttm_df: pd.DataFrame | None,
    stock_row: dict[str, Any] | pd.Series | None = None,
) -> dict[str, Any]:
    """Build Annual (5Y+TTM) and Quarterly (up to 8Q) Income Statement & Cash Flow tables from cached `quarterly_ttm_df`."""
    row_dict = stock_row.to_dict() if isinstance(stock_row, pd.Series) else dict(stock_row or {})
    track = str(row_dict.get("Track", "Standard"))
    is_fin = track == "Financial"

    empty_stmt = {"columns": [], "display_df": pd.DataFrame(columns=["항목"]), "rows": []}
    if ttm_df is None or ttm_df.empty:
        return {
            "available": False,
            "is_financial": is_fin,
            "source": "N/A",
            "annual": {"income": empty_stmt, "cashflow": empty_stmt},
            "quarterly": {"income": empty_stmt, "cashflow": empty_stmt},
        }

    df = ttm_df.copy()
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
    for col in ("revenue", "gross_profit", "operating_income", "net_income", "ebitda", "ocf", "capex", "fcf", "shares_aligned", "shares"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if df["shares_aligned"].isna().all():
        df["shares_aligned"] = df["shares"]

    valid_mask = df["revenue"].notna() | df["net_income"].notna() | df["ocf"].notna()
    vdf = df.loc[valid_mask].sort_values("period_end", ascending=True).reset_index(drop=True)
    if vdf.empty:
        return {
            "available": False,
            "is_financial": is_fin,
            "source": "N/A",
            "annual": {"income": empty_stmt, "cashflow": empty_stmt},
            "quarterly": {"income": empty_stmt, "cashflow": empty_stmt},
        }

    # Effective CAPEX fallback when capex is missing but OCF & FCF both exist and differ
    capex_eff = vdf["capex"].copy()
    derive_mask = capex_eff.isna() & vdf["ocf"].notna() & vdf["fcf"].notna() & ((vdf["ocf"] - vdf["fcf"]).abs() > 1e5)
    capex_eff.loc[derive_mask] = (vdf.loc[derive_mask, "ocf"] - vdf.loc[derive_mask, "fcf"]).abs()
    vdf["capex_eff"] = capex_eff

    sh_pos = vdf["shares_aligned"].where(vdf["shares_aligned"] > 0, np.nan)
    vdf["diluted_eps"] = vdf["net_income"] / sh_pos
    vdf["fy_num"] = [_extract_fiscal_year(lbl, pe) for lbl, pe in zip(vdf["fiscal_label"], vdf["period_end"])]

    src_label = str(vdf["source"].iloc[-1]) if "source" in vdf.columns else "Cached"

    # ---------------- 1) ANNUAL (Latest 5 Completed FY + TTM) ----------------
    fy_groups: list[dict[str, Any]] = []
    valid_fys = sorted(int(y) for y in vdf["fy_num"].unique() if y > 0)
    max_fy = max(valid_fys) if valid_fys else 0

    for fy in valid_fys:
        g = vdf[vdf["fy_num"] == fy]
        n_q = len(g)
        if n_q >= 4:
            scale = 1.0
            min_cnt = 3
            g_use = g.tail(4)
            rev_s = g_use["revenue"].sum(min_count=min_cnt)
            gp_s = g_use["gross_profit"].sum(min_count=min_cnt)
            op_s = g_use["operating_income"].sum(min_count=min_cnt)
            ni_s = g_use["net_income"].sum(min_count=min_cnt)
            eb_s = g_use["ebitda"].sum(min_count=min_cnt)
            ocf_s = g_use["ocf"].sum(min_count=min_cnt)
            cap_s = g_use["capex_eff"].sum(min_count=min_cnt)
            fcf_s = g_use["fcf"].sum(min_count=min_cnt)
            sh_avg = g_use["shares_aligned"].mean()
            eps_s = (ni_s / sh_avg) if (pd.notna(ni_s) and pd.notna(sh_avg) and sh_avg > 0) else np.nan
        elif fy < max_fy and n_q >= 2:
            scale = 4.0
            rev_s = g["revenue"].mean() * scale if g["revenue"].notna().any() else np.nan
            gp_s = g["gross_profit"].mean() * scale if g["gross_profit"].notna().any() else np.nan
            op_s = g["operating_income"].mean() * scale if g["operating_income"].notna().any() else np.nan
            ni_s = g["net_income"].mean() * scale if g["net_income"].notna().any() else np.nan
            eb_s = g["ebitda"].mean() * scale if g["ebitda"].notna().any() else np.nan
            ocf_s = g["ocf"].mean() * scale if g["ocf"].notna().any() else np.nan
            cap_s = g["capex_eff"].mean() * scale if g["capex_eff"].notna().any() else np.nan
            fcf_s = g["fcf"].mean() * scale if g["fcf"].notna().any() else np.nan
            sh_avg = g["shares_aligned"].mean()
            eps_s = (ni_s / sh_avg) if (pd.notna(ni_s) and pd.notna(sh_avg) and sh_avg > 0) else np.nan
        else:
            continue

        fy_groups.append({
            "label": f"FY{str(fy)[-2:]}",
            "fy": fy,
            "revenue": _clean_opt_float(rev_s),
            "rev_growth": None,
            "gross_profit": _clean_opt_float(gp_s),
            "operating_income": _clean_opt_float(op_s),
            "net_income": _clean_opt_float(ni_s),
            "diluted_eps": _clean_opt_float(eps_s),
            "ebitda": _clean_opt_float(eb_s),
            "ocf": _clean_opt_float(ocf_s),
            "capex": _clean_opt_float(cap_s),
            "fcf": _clean_opt_float(fcf_s),
        })

    # Compute YoY revenue growth across consecutive FYs before slicing to 5 displayed years
    for i in range(1, len(fy_groups)):
        c_r = fy_groups[i]["revenue"]
        p_r = fy_groups[i - 1]["revenue"]
        if c_r is not None and p_r is not None and p_r > 0:
            fy_groups[i]["rev_growth"] = (c_r / p_r - 1.0) * 100.0

    ann_records = fy_groups[-5:]

    # Build TTM column (latest 4 valid quarters)
    tail4 = vdf.tail(4)
    last_row = vdf.iloc[-1]

    def _ttm_pick(ttm_col: str, raw_col: str) -> float | None:
        if ttm_col in vdf.columns and pd.notna(last_row.get(ttm_col)):
            return _clean_opt_float(last_row.get(ttm_col))
        if len(tail4) >= 3 and tail4[raw_col].notna().sum() >= 3:
            return _clean_opt_float(tail4[raw_col].mean() * 4.0)
        return None

    ttm_rev = _ttm_pick("ttm_revenue", "revenue")
    ttm_gp = _ttm_pick("ttm_gross_profit", "gross_profit")
    ttm_op = _ttm_pick("ttm_op_income", "operating_income")
    ttm_ni = _ttm_pick("ttm_net_income", "net_income")
    ttm_eb = _ttm_pick("ttm_ebitda", "ebitda")
    ttm_ocf = _ttm_pick("ttm_ocf", "ocf")
    ttm_cap = _ttm_pick("ttm_capex", "capex_eff")
    ttm_fcf = _ttm_pick("ttm_fcf", "fcf")

    ttm_eps = _clean_opt_float(last_row.get("ttm_eps"))
    if ttm_eps is None and ttm_ni is not None:
        sh_latest = _clean_opt_float(last_row.get("shares_aligned"))
        if sh_latest is not None and sh_latest > 0:
            ttm_eps = ttm_ni / sh_latest

    ttm_rev_g = _clean_opt_float(row_dict.get("Rev_YoY_Pct"))
    if ttm_rev_g is None and len(vdf) >= 5 and "ttm_revenue" in vdf.columns:
        prev_ttm_r = _clean_opt_float(vdf.iloc[-5].get("ttm_revenue"))
        if ttm_rev is not None and prev_ttm_r is not None and prev_ttm_r > 0:
            ttm_rev_g = (ttm_rev / prev_ttm_r - 1.0) * 100.0

    ann_records.append({
        "label": "TTM",
        "fy": 9999,
        "revenue": ttm_rev,
        "rev_growth": ttm_rev_g,
        "gross_profit": ttm_gp,
        "operating_income": ttm_op,
        "net_income": ttm_ni,
        "diluted_eps": ttm_eps,
        "ebitda": ttm_eb,
        "ocf": ttm_ocf,
        "capex": ttm_cap,
        "fcf": ttm_fcf,
    })

    ann_cols = [r["label"] for r in ann_records]

    def _income_specs_for(recs: list[dict[str, Any]]) -> list[tuple[str, str, list[float | None]]]:
        specs: list[tuple[str, str, list[float | None]]] = [
            ("매출", "money", [r["revenue"] for r in recs]),
            ("매출성장률(%)", "pct", [r["rev_growth"] for r in recs]),
        ]
        gp_vals = [r["gross_profit"] for r in recs]
        if not is_fin or any(v is not None for v in gp_vals):
            if any(v is not None for v in gp_vals) or not is_fin:
                specs.append(("매출총이익", "money", gp_vals))
        specs.extend([
            ("영업이익", "money", [r["operating_income"] for r in recs]),
            ("순이익", "money", [r["net_income"] for r in recs]),
            ("희석 EPS($)", "eps", [r["diluted_eps"] for r in recs]),
        ])
        eb_vals = [r["ebitda"] for r in recs]
        if not is_fin:
            specs.append(("EBITDA", "money", eb_vals))
        return specs

    def _cf_specs_for(recs: list[dict[str, Any]]) -> list[tuple[str, str, list[float | None]]]:
        return [
            ("영업현금흐름(OCF)", "money", [r["ocf"] for r in recs]),
            ("CAPEX", "money", [r["capex"] for r in recs]),
            ("잉여현금흐름(FCF)", "money", [r["fcf"] for r in recs]),
        ]

    # ---------------- 2) QUARTERLY (Latest 8 Quarters) ----------------
    real_q = vdf[~vdf["fiscal_label"].astype(str).str.startswith("YF_FY")].copy()
    q_src = real_q if len(real_q) >= 4 else vdf.copy()
    q_tail = q_src.tail(8).reset_index(drop=True)

    q_records: list[dict[str, Any]] = []
    for _, qr in q_tail.iterrows():
        pe = qr["period_end"]
        rev_q = _clean_opt_float(qr["revenue"])
        rev_g_yoy = None
        if rev_q is not None and pd.notna(pe):
            target_pe = pe - pd.Timedelta(days=365)
            diffs = (vdf["period_end"] - target_pe).abs()
            matches = vdf.loc[diffs <= pd.Timedelta(days=45)]
            if not matches.empty:
                best_idx = diffs.loc[matches.index].idxmin()
                prev_r = _clean_opt_float(vdf.loc[best_idx, "revenue"])
                if prev_r is not None and prev_r > 0:
                    rev_g_yoy = (rev_q / prev_r - 1.0) * 100.0
        q_records.append({
            "label": _format_quarter_col_label(str(qr["fiscal_label"]), pe),
            "revenue": rev_q,
            "rev_growth": rev_g_yoy,
            "gross_profit": _clean_opt_float(qr["gross_profit"]),
            "operating_income": _clean_opt_float(qr["operating_income"]),
            "net_income": _clean_opt_float(qr["net_income"]),
            "diluted_eps": _clean_opt_float(qr["diluted_eps"]),
            "ebitda": _clean_opt_float(qr["ebitda"]),
            "ocf": _clean_opt_float(qr["ocf"]),
            "capex": _clean_opt_float(qr["capex_eff"]),
            "fcf": _clean_opt_float(qr["fcf"]),
        })

    q_cols = [r["label"] for r in q_records]

    return {
        "available": True,
        "is_financial": is_fin,
        "source": src_label,
        "annual": {
            "income": _build_stmt_bundle(ann_cols, _income_specs_for(ann_records)),
            "cashflow": _build_stmt_bundle(ann_cols, _cf_specs_for(ann_records)),
        },
        "quarterly": {
            "income": _build_stmt_bundle(q_cols, _income_specs_for(q_records)),
            "cashflow": _build_stmt_bundle(q_cols, _cf_specs_for(q_records)),
        },
    }


# ---------------------------------------------------------------------------
# 5. Universe-Wide Batch Pipeline Entry Point
# ---------------------------------------------------------------------------
def _enrich_metrics_from_cached_estimates(
    metrics: dict[str, Any],
    price_df: pd.DataFrame | None,
    cache_mgr: SQLiteCacheManager,
    history_df: pd.DataFrame | None,
) -> None:
    """Populate `EPS_Rev_30D_Pct`, `EPS_Rev_90D_Pct`, and `Implied_FY1_Target_Price` from local SQLite/CSV caches (zero HTTP calls)."""
    sym = normalize_ticker(str(metrics.get("Ticker", "")))
    metrics.setdefault("EPS_Rev_30D_Pct", np.nan)
    metrics.setdefault("EPS_Rev_90D_Pct", np.nan)
    metrics.setdefault("Implied_FY1_Target_Price", np.nan)
    if not sym:
        return

    cached_raw = cache_mgr.get(f"{ESTIMATE_REV_CACHE_PREFIX}{sym}", max_age_seconds=TTL_DAILY_DATA)
    if isinstance(cached_raw, dict) and ("earnings_est" in cached_raw or "eps_trend" in cached_raw):
        try:
            payload = _assemble_estimate_revision_payload(
                sym=sym,
                raw_bundle=cached_raw,
                price_df=price_df,
                stock_row=metrics,
                cache_mgr=cache_mgr,
                history_df=None,
            )
            v30 = payload.get("verdict_30d") or {}
            v90 = payload.get("verdict_90d") or {}
            if v30.get("delta_eps_pct") is not None:
                metrics["EPS_Rev_30D_Pct"] = float(v30["delta_eps_pct"])
            elif "적자전환" in str(v30.get("delta_eps_display", "")):
                metrics["EPS_Rev_30D_Pct"] = -100.0

            if v90.get("delta_eps_pct") is not None:
                metrics["EPS_Rev_90D_Pct"] = float(v90["delta_eps_pct"])
            elif "적자전환" in str(v90.get("delta_eps_display", "")):
                metrics["EPS_Rev_90D_Pct"] = -100.0

            cons_t = payload.get("consensus_target") or {}
            for p_item in cons_t.get("periods") or []:
                if isinstance(p_item, dict) and (p_item.get("period") == "FY1" or p_item.get("period_key") == "0y"):
                    if p_item.get("implied_price") is not None:
                        metrics["Implied_FY1_Target_Price"] = float(p_item["implied_price"])
                    break
        except Exception as exc:
            logger.debug("Cached estimate enrichment skipped for %s: %s", sym, exc)

    if not isinstance(history_df, pd.DataFrame) or history_df.empty:
        return

    sub_h = history_df[history_df["ticker"] == sym]
    if sub_h.empty:
        return

    # Fallback FY1 implied target price from accumulated daily snapshot CSV when uncached
    if pd.isna(metrics.get("Implied_FY1_Target_Price")):
        sub_0y = sub_h[sub_h["period"] == "0y"].copy()
        if not sub_0y.empty and "eps_avg" in sub_0y.columns:
            sub_0y["eps_num"] = pd.to_numeric(sub_0y["eps_avg"], errors="coerce")
            sub_0y = sub_0y.dropna(subset=["eps_num"]).sort_values("date")
            if not sub_0y.empty:
                eps_0y = float(sub_0y["eps_num"].iloc[-1])
                per_5y = _clean_opt_float(metrics.get("PER_5Y_Median"))
                curr_c = _clean_opt_float(metrics.get("Close"))
                fwd_pe_s = _clean_opt_float(metrics.get("Fwd_PER"))
                ttm_eps_s = _clean_opt_float(metrics.get("TTM_EPS"))
                if (
                    eps_0y > 0.0
                    and per_5y is not None
                    and per_5y > 0.0
                    and not is_dual_class_unit_contaminated(curr_c, eps_0y, snapshot_fwd_pe=fwd_pe_s, ttm_eps=ttm_eps_s)
                ):
                    metrics["Implied_FY1_Target_Price"] = round(min(per_5y, CONSENSUS_PER_CAP) * round(eps_0y, 2), 2)

    # Fallback 30D / 90D EPS revision % from accumulated daily snapshot CSV (same fiscal_ref guard)
    if pd.isna(metrics.get("EPS_Rev_30D_Pct")) or pd.isna(metrics.get("EPS_Rev_90D_Pct")):
        for pk_cand in ("+1y", "0y"):
            sub_p = sub_h[sub_h["period"] == pk_cand].copy()
            if len(sub_p) < 2 or "eps_avg" not in sub_p.columns:
                continue
            sub_p["eps_num"] = pd.to_numeric(sub_p["eps_avg"], errors="coerce")
            sub_p = sub_p.dropna(subset=["date", "eps_num"]).sort_values("date")
            if len(sub_p) < 2:
                continue
            last_dt = pd.Timestamp(sub_p["date"].iloc[-1])
            last_eps = float(sub_p["eps_num"].iloc[-1])
            last_fref = str(sub_p["fiscal_ref"].iloc[-1] or "").strip() if "fiscal_ref" in sub_p.columns else ""
            same_fy = sub_p[sub_p["fiscal_ref"].fillna("").astype(str).str.strip() == last_fref] if last_fref else sub_p
            if len(same_fy) < 2:
                continue

            if pd.isna(metrics.get("EPS_Rev_30D_Pct")):
                past_30 = same_fy[same_fy["date"] <= (last_dt - pd.Timedelta(days=25))]
                if not past_30.empty:
                    chg30 = compute_eps_revision_change(last_eps, float(past_30["eps_num"].iloc[-1]))
                    if chg30.get("eff_pct") is not None:
                        metrics["EPS_Rev_30D_Pct"] = round(float(chg30["eff_pct"]), 2)

            if pd.isna(metrics.get("EPS_Rev_90D_Pct")):
                past_90 = same_fy[same_fy["date"] <= (last_dt - pd.Timedelta(days=75))]
                if not past_90.empty:
                    chg90 = compute_eps_revision_change(last_eps, float(past_90["eps_num"].iloc[-1]))
                    if chg90.get("eff_pct") is not None:
                        metrics["EPS_Rev_90D_Pct"] = round(float(chg90["eff_pct"]), 2)
            break


def build_universe_dataset(
    universe_df: pd.DataFrame,
    force_refresh: bool = False,
    max_workers: int = 4,
    cache: SQLiteCacheManager | None = None,
    progress_callback: Any = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Fetch 5Y prices + 5Y quarterly financials for all stocks in `universe_df` and compute TTM & valuation medians.

    Enforces `max_workers <= 4` and chunked `yf.download` to prevent Yahoo Finance HTTP 429 / SEC rate limits.
    """
    cache_mgr = cache or default_cache
    _ensure_edgar_identity()
    safe_workers = max(1, min(int(max_workers or 4), 4))

    def _notify(frac: float, msg: str) -> None:
        if callable(progress_callback):
            try:
                progress_callback(max(0.0, min(1.0, float(frac))), msg)
            except Exception:
                pass

    tickers = [normalize_ticker(t) for t in universe_df["Ticker"].tolist()]
    total_n = max(1, len(tickers))
    _notify(0.08, f"5년 일봉 주가 및 기술적 지표 배치 수집 중 ({len(tickers)}종목)...")
    fetch_syms = list(dict.fromkeys(tickers + ["^GSPC"]))
    price_map = fetch_batch_prices(fetch_syms, force_refresh=force_refresh, cache=cache_mgr, chunk_size=35)
    sp500_df = price_map.get("^GSPC", pd.DataFrame())
    sp500_stats = _compute_price_return_stats(sp500_df)
    sp500_ret_1y_pct = sp500_stats["return_1y_pct"]

    # Fetch 5Y quarterly financials concurrently (capped at <= 4 workers for SEC/Yahoo rate-limit safety)
    fin_map: dict[str, pd.DataFrame] = {}
    done_cnt = 0
    _notify(0.25, f"5년 분기 재무제표(SEC XBRL / yfinance) 수집 중 (0/{len(tickers)})...")
    with ThreadPoolExecutor(max_workers=safe_workers) as pool:
        fut_to_sym = {
            pool.submit(
                fetch_ticker_quarterly_financials,
                sym,
                force_refresh,
                cache_mgr,
            ): sym
            for sym in tickers
        }
        for fut in as_completed(fut_to_sym):
            sym = fut_to_sym[fut]
            try:
                fin_map[sym] = fut.result()
            except Exception as exc:
                logger.error("Financial extraction failed for %s: %s", sym, exc)
                fin_map[sym] = pd.DataFrame()
            done_cnt += 1
            if done_cnt == len(tickers) or done_cnt % 5 == 0:
                _notify(
                    0.25 + 0.55 * (done_cnt / float(total_n)),
                    f"5년 분기 재무제표 및 밸류에이션 밴드 수집 중 ({done_cnt}/{len(tickers)})...",
                )

    history_df: pd.DataFrame | None = None
    try:
        history_df = load_accumulated_estimate_history(force_refresh=False, cache=cache_mgr)
    except Exception:
        history_df = None

    _notify(0.85, f"역사적 멀티플 중앙값 및 단기 차트 지표 통합 계산 중 ({len(tickers)}종목)...")
    rows: list[dict[str, Any]] = []
    histories: dict[str, dict[str, pd.DataFrame]] = {}

    for _, snap_series in universe_df.iterrows():
        snap_dict = snap_series.to_dict()
        sym = normalize_ticker(snap_dict["Ticker"])
        p_df_sym = price_map.get(sym, pd.DataFrame())
        bundle = build_ticker_analytics(
            ticker=sym,
            snap_row=snap_dict,
            price_df=p_df_sym,
            q_fin_df=fin_map.get(sym, pd.DataFrame()),
            sp500_ret_1y_pct=sp500_ret_1y_pct,
            sp500_price_df=sp500_df,
        )
        _enrich_metrics_from_cached_estimates(
            metrics=bundle["metrics"],
            price_df=bundle["price_df"],
            cache_mgr=cache_mgr,
            history_df=history_df,
        )
        rows.append(bundle["metrics"])
        histories[sym] = {
            "price_df": bundle["price_df"],
            "quarterly_ttm_df": bundle["quarterly_ttm_df"],
            "valuation_ts_df": bundle["valuation_ts_df"],
        }

    _notify(1.0, "데이터 수집 및 정량 지표 계산 완료")
    metrics_df = pd.DataFrame(rows)
    return metrics_df, histories


if __name__ == "__main__":
    from universe import build_universe

    t0 = time.perf_counter()
    _, u_df = build_universe(force_refresh=False)
    m_df, _ = build_universe_dataset(u_df, force_refresh=False)
    elapsed = time.perf_counter() - t0
    print(f"[stock_engine] Processed {len(m_df)} stocks in {elapsed:.2f}s")
    print("Financial sources:", m_df["Financial_Source"].value_counts().to_dict())
    cols = [
        "Ticker",
        "Track",
        "Financial_Source",
        "Quarters_Count",
        "Close",
        "SMA_200_diff_pct",
        "BB40_pct_b",
        "Current_PER",
        "PER_5Y_Median",
        "PER_5Y_Discount_Pct",
        "Current_EV_EBITDA",
        "EV_EBITDA_5Y_Median",
        "Current_PBR",
        "PBR_5Y_Median",
    ]
    print(m_df[cols].to_string(index=False))
