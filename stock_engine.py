"""Stock price technicals, 5Y SEC XBRL / yfinance quarterly financials, and historical valuation engine."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from edgar import Company, set_identity

from config import (
    ADR_FOREIGN_FALLBACK_TICKERS,
    BB_NUM_STD,
    BB_WINDOW,
    SEC_FILING_LAG_DAYS,
    SMA_WINDOW,
    TTL_DAILY_DATA,
    TTL_QUARTERLY_FINANCIALS,
    get_edgar_identity,
    is_financial_track,
    normalize_ticker,
)
from db_cache import SQLiteCacheManager, default_cache

logger = logging.getLogger(__name__)

PRICE_CACHE_PREFIX = "prices:daily_5y_v1:"
FIN_CACHE_PREFIX = "financials:quarterly_5y_v1:"
FX_CACHE_PREFIX = "fx:daily_5y_v1:"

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
) -> dict[str, pd.DataFrame]:
    """Fetch 5-year daily OHLCV + technicals for all tickers using batch yf.download and 12h SQLite cache."""
    cache_mgr = cache or default_cache
    norm_tickers = [normalize_ticker(t) for t in tickers if normalize_ticker(t)]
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
        try:
            raw = yf.download(
                missing,
                period="5y",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            logger.warning("Batch yf.download failed (%s); falling back to per-ticker download.", exc)
            raw = pd.DataFrame()

        has_multi = isinstance(raw.columns, pd.MultiIndex) if raw is not None and not raw.empty else False

        for sym in missing:
            sub = pd.DataFrame()
            if raw is not None and not raw.empty:
                if has_multi:
                    lvl0 = raw.columns.get_level_values(0)
                    lvl_last = raw.columns.get_level_values(-1)
                    if sym in lvl0:
                        sub = raw[sym].dropna(how="all").copy()
                    elif sym in lvl_last:
                        sub = raw.xs(sym, axis=1, level=-1).dropna(how="all").copy()
                elif len(missing) == 1:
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
        earliest_q = q_df["period_end"].min() - pd.Timedelta(days=45)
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


def build_ticker_analytics(
    ticker: str,
    snap_row: dict[str, Any],
    price_df: pd.DataFrame,
    q_fin_df: pd.DataFrame,
) -> dict[str, Any]:
    """Combine Finviz snapshot, 5Y daily technicals, and 5Y quarterly fundamentals into TTM & valuation bands."""
    sym = normalize_ticker(ticker)
    sector = str(snap_row.get("Sector", "Unknown"))
    industry = str(snap_row.get("Industry", "Unknown"))
    fin_track = is_financial_track(sym, sector, industry)

    # Latest Price & Technicals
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
        "Perf_YTD_Pct": snap_row.get("Perf_YTD_Pct", np.nan),
        # Technicals
        "SMA_200": round(sma_200, 2) if pd.notna(sma_200) else np.nan,
        "SMA_200_diff_pct": round(sma_200_diff, 2) if pd.notna(sma_200_diff) else np.nan,
        "BB40_mid": round(bb40_mid, 2) if pd.notna(bb40_mid) else np.nan,
        "BB40_upper": round(bb40_upper, 2) if pd.notna(bb40_upper) else np.nan,
        "BB40_lower": round(bb40_lower, 2) if pd.notna(bb40_lower) else np.nan,
        "BB40_pct_b": round(bb40_pct_b, 4) if pd.notna(bb40_pct_b) else np.nan,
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
        "Shares_3Y_Change_Pct": round(shares_3y_chg, 2) if pd.notna(shares_3y_chg) else np.nan,
        "EPS_Next_Y_Pct": snap_row.get("EPS_Next_Y_Pct", np.nan),
        "EPS_Next_5Y_Pct": eps_next_5y,
        # Current & Historical Multiples + Discounts (% positive = undervalued vs median)
        "Current_PER": round(curr_per, 2) if pd.notna(curr_per) else np.nan,
        "Fwd_PER": round(fwd_pe, 2) if pd.notna(fwd_pe) else np.nan,
        "Fwd_PEG": round(fwd_peg, 2) if pd.notna(fwd_peg) else np.nan,
        "PER_5Y_Median": round(per_5y_med, 2) if pd.notna(per_5y_med) else np.nan,
        "PER_1Y_Median": round(per_1y_med, 2) if pd.notna(per_1y_med) else np.nan,
        "PER_5Y_Discount_Pct": round(_discount_pct(curr_per, per_5y_med), 2) if pd.notna(_discount_pct(curr_per, per_5y_med)) else np.nan,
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
# 5. Universe-Wide Batch Pipeline Entry Point
# ---------------------------------------------------------------------------
def build_universe_dataset(
    universe_df: pd.DataFrame,
    force_refresh: bool = False,
    max_workers: int = 4,
    cache: SQLiteCacheManager | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Fetch 5Y prices + 5Y quarterly financials for all stocks in `universe_df` and compute TTM & valuation medians.

    Returns:
        tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
            - Summary metrics DataFrame (1 row per ticker, ready for `scorer.py`).
            - Per-ticker time-series dictionary (`price_df`, `quarterly_ttm_df`, `valuation_ts_df`) for Tab 3 Deep-Dive charts.
    """
    cache_mgr = cache or default_cache
    _ensure_edgar_identity()

    tickers = [normalize_ticker(t) for t in universe_df["Ticker"].tolist()]
    price_map = fetch_batch_prices(tickers, force_refresh=force_refresh, cache=cache_mgr)

    # Fetch 5Y quarterly financials concurrently (4 workers stays politely within SEC 10 req/s rate limit)
    fin_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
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

    rows: list[dict[str, Any]] = []
    histories: dict[str, dict[str, pd.DataFrame]] = {}

    for _, snap_series in universe_df.iterrows():
        snap_dict = snap_series.to_dict()
        sym = normalize_ticker(snap_dict["Ticker"])
        bundle = build_ticker_analytics(
            ticker=sym,
            snap_row=snap_dict,
            price_df=price_map.get(sym, pd.DataFrame()),
            q_fin_df=fin_map.get(sym, pd.DataFrame()),
        )
        rows.append(bundle["metrics"])
        histories[sym] = {
            "price_df": bundle["price_df"],
            "quarterly_ttm_df": bundle["quarterly_ttm_df"],
            "valuation_ts_df": bundle["valuation_ts_df"],
        }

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
