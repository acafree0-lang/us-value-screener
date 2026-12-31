"""Daily forward EPS & revenue estimate snapshot collector for `data-history` branch.

Usage:
    python scripts/collect_estimates.py --csv-path data/estimate_snapshots.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

# Ensure project root is importable when executed as `python scripts/collect_estimates.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import TARGET_UNIVERSE_SIZE, get_fallback_universe_tickers, normalize_ticker  # noqa: E402
from stock_engine import (  # noqa: E402
    _case_insensitive_get,
    _extract_period_row,
    normalize_yf_growth_pct,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("collect_estimates")

CSV_COLUMNS: list[str] = [
    "date",
    "ticker",
    "period",
    "fiscal_ref",
    "close_price",
    "rev_avg",
    "rev_growth",
    "eps_avg",
    "eps_growth",
    "num_analysts",
]


def _now_us_eastern() -> pd.Timestamp:
    """Return current timestamp in `America/New_York` (handles EDT/EST via pandas/pytz/zoneinfo)."""
    try:
        return pd.Timestamp.now(tz="America/New_York")
    except Exception:
        return pd.Timestamp(datetime.now(timezone(timedelta(hours=-5))))


def resolve_latest_completed_us_trade_date(force: bool = False) -> str:
    """Inspect `^GSPC` recent daily bars to return the latest completed US trading date (`YYYY-MM-DD`).

    Prevents holiday duplicate rows and avoids recording incomplete intraday bars during US trading hours
    unless `--force` is explicitly set.
    """
    hist = pd.DataFrame()
    for attempt in range(3):
        try:
            hist = yf.Ticker("^GSPC").history(period="10d", interval="1d", auto_adjust=False)
            if isinstance(hist, pd.DataFrame) and not hist.empty and "Close" in hist.columns:
                break
        except Exception as exc:
            logger.warning("^GSPC history fetch attempt %d failed: %s", attempt + 1, exc)
        time.sleep(1.0 + attempt)

    if hist is None or hist.empty or "Close" not in hist.columns:
        raise RuntimeError("Failed to retrieve ^GSPC daily bars to determine completed US trade_date.")

    df = hist.dropna(subset=["Close"]).copy()
    idx_dates = pd.to_datetime(df.index, errors="coerce")
    if getattr(idx_dates, "tz", None) is not None:
        idx_dates = idx_dates.tz_convert("America/New_York").tz_localize(None)
    df.index = idx_dates.normalize()
    df = df[~df.index.isna()].sort_index(ascending=True)
    df = df[~df.index.duplicated(keep="last")]
    if df.empty:
        raise RuntimeError("^GSPC daily bars contained no valid dated Close rows.")

    now_et = _now_us_eastern()
    latest_dt = pd.Timestamp(df.index[-1]).date()

    # If US regular session has not closed + settled yet (< 16:15 ET), use previous completed trading day
    if (not force) and latest_dt == now_et.date() and (now_et.hour, now_et.minute) < (16, 15):
        if len(df) < 2:
            raise RuntimeError("Intraday bar detected before 16:15 ET and no prior completed trading day available.")
        chosen_dt = pd.Timestamp(df.index[-2]).date()
        logger.info(
            "US market still open/settling (%s ET); using last completed session %s instead of intraday %s.",
            now_et.strftime("%Y-%m-%d %H:%M"),
            chosen_dt.isoformat(),
            latest_dt.isoformat(),
        )
        return chosen_dt.isoformat()

    return latest_dt.isoformat()


def is_trade_date_already_recorded(csv_path: Path, trade_date: str) -> bool:
    """Return True if `trade_date` already exists in `csv_path`."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    try:
        existing = pd.read_csv(csv_path, usecols=["date"], dtype={"date": str})
        recorded_dates = set(existing["date"].dropna().astype(str).str.strip().tolist())
        return trade_date in recorded_dates
    except Exception as exc:
        logger.warning("Could not inspect existing CSV dates in %s: %s", csv_path, exc)
        return False


def _load_sibling_watchlist_tickers(csv_path: Path | None) -> list[str]:
    """Load and union-merge normalized tickers across all sibling `watchlist*.json` files on `data-history`."""
    if csv_path is None or not csv_path.parent.exists():
        return []

    out: list[str] = []
    seen: set[str] = set()
    candidates = sorted(
        p
        for p in csv_path.parent.glob("watchlist*.json")
        if p.is_file() and not p.name.lower().startswith("local_watchlist")
    )
    for wl_path in candidates:
        if wl_path.stat().st_size == 0:
            continue
        try:
            raw = json.loads(wl_path.read_text(encoding="utf-8"))
            items = raw.get("tickers", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for item in items:
                norm = normalize_ticker(str(item or ""))
                if norm and norm not in seen:
                    seen.add(norm)
                    out.append(norm)
        except Exception as exc:
            logger.warning("Could not parse sibling watchlist file (%s): %s", wl_path, exc)
    return out


def resolve_target_tickers(override_tickers: str | None = None, csv_path: Path | None = None) -> list[str]:
    """Resolve target universe tickers via `universe.build_universe`, merging sibling `watchlist.json` tickers."""
    if override_tickers and override_tickers.strip():
        syms: list[str] = []
        seen: set[str] = set()
        for raw in override_tickers.split(","):
            norm = normalize_ticker(raw)
            if norm and norm not in seen:
                seen.add(norm)
                syms.append(norm)
        if syms:
            return syms

    extra_wl = _load_sibling_watchlist_tickers(csv_path)
    base_list: list[str] = []
    try:
        from universe import build_universe

        tickers, _ = build_universe(target_size=TARGET_UNIVERSE_SIZE, force_refresh=True)
        cleaned = [normalize_ticker(t) for t in (tickers or []) if normalize_ticker(t)]
        deduped = list(dict.fromkeys(cleaned))
        if len(deduped) >= 40:
            logger.info("Loaded %d live Method-B universe tickers via universe.py.", len(deduped))
            base_list = deduped
        else:
            logger.warning("Live universe returned %d tickers (<40); falling back to config.py 70-stock backup list.", len(deduped))
    except Exception as exc:
        logger.warning("universe.build_universe failed (%s); falling back to config.py 70-stock backup list.", exc)

    if not base_list:
        base_list = get_fallback_universe_tickers(target_size=TARGET_UNIVERSE_SIZE)
        logger.info("Using %d fallback tickers from config.py.", len(base_list))

    merged = list(dict.fromkeys([*base_list, *extra_wl]))
    if len(merged) > len(base_list):
        logger.info(
            "Merged %d outside-universe watchlist tickers from watchlist.json (total=%d).",
            len(merged) - len(base_list),
            len(merged),
        )
    return merged


def _resolve_fiscal_refs(tk: yf.Ticker) -> tuple[str, str]:
    """Infer `(fiscal_ref_0y, fiscal_ref_1y)` as `YYYY-MM` strings for `0y` and `+1y`."""
    try:
        info = tk.info or {}
        nfy = info.get("nextFiscalYearEnd")
        lfy = info.get("lastFiscalYearEnd")
        if nfy:
            dt = datetime.fromtimestamp(int(nfy), tz=timezone.utc)
            return f"{dt.year:04d}-{dt.month:02d}", f"{dt.year + 1:04d}-{dt.month:02d}"
        if lfy:
            dt = datetime.fromtimestamp(int(lfy), tz=timezone.utc)
            return f"{dt.year + 1:04d}-{dt.month:02d}", f"{dt.year + 2:04d}-{dt.month:02d}"
    except Exception:
        pass

    try:
        inc = getattr(tk, "income_stmt", None)
        if isinstance(inc, pd.DataFrame) and not inc.empty and len(inc.columns) > 0:
            col_dts = pd.to_datetime(inc.columns, errors="coerce").dropna().sort_values()
            if len(col_dts) > 0:
                last_dt = pd.Timestamp(col_dts[-1])
                return f"{last_dt.year + 1:04d}-{last_dt.month:02d}", f"{last_dt.year + 2:04d}-{last_dt.month:02d}"
    except Exception:
        pass

    now_yr = datetime.now(timezone.utc).year
    return f"{now_yr:04d}-12", f"{now_yr + 1:04d}-12"


def _prefetch_batch_closes(tickers: list[str], trade_date: str, chunk_size: int = 35) -> dict[str, float]:
    """Batch-download 10d daily Close prices in chunks of 35 to minimize per-ticker Yahoo HTTP calls."""
    target_ts = pd.Timestamp(trade_date)
    close_map: dict[str, float] = {}
    if not tickers:
        return close_map

    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        try:
            raw = yf.download(
                chunk,
                period="10d",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            has_multi = isinstance(raw.columns, pd.MultiIndex) if raw is not None and not raw.empty else False
            for sym in chunk:
                sub = pd.DataFrame()
                if raw is not None and not raw.empty:
                    if has_multi:
                        if sym in raw.columns.get_level_values(0):
                            sub = raw[sym]
                        elif sym in raw.columns.get_level_values(-1):
                            sub = raw.xs(sym, axis=1, level=-1)
                    elif len(chunk) == 1:
                        sub = raw
                if not sub.empty and "Close" in sub.columns:
                    p_clean = sub.dropna(subset=["Close"]).copy()
                    if not p_clean.empty:
                        p_idx = pd.to_datetime(p_clean.index, errors="coerce")
                        if getattr(p_idx, "tz", None) is not None:
                            p_idx = p_idx.tz_convert("America/New_York").tz_localize(None)
                        p_clean.index = p_idx.normalize()
                        p_clean = p_clean[~p_clean.index.isna()].sort_index(ascending=True)
                        le_sub = p_clean[p_clean.index <= target_ts]
                        if not le_sub.empty:
                            close_map[sym] = round(float(le_sub["Close"].iloc[-1]), 4)
                        else:
                            close_map[sym] = round(float(p_clean["Close"].iloc[-1]), 4)
        except Exception as exc:
            logger.warning("Batch close prefetch chunk failed (%s); individual fallback will handle.", exc)
        if start + chunk_size < len(tickers):
            time.sleep(0.35)

    return close_map


def _fetch_single_ticker_snapshot(
    sym: str,
    trade_date: str,
    max_retries: int = 2,
    prefetched_close: float | None = None,
) -> list[dict[str, Any]]:
    """Fetch `0y` and `+1y` consensus rows for `sym` as of `trade_date` with up to `max_retries` retries."""
    target_ts = pd.Timestamp(trade_date)

    for attempt in range(max_retries + 1):
        try:
            tk = yf.Ticker(sym)
            close_price: float | None = prefetched_close
            if close_price is None:
                p_hist = tk.history(period="10d", interval="1d", auto_adjust=False)
                if isinstance(p_hist, pd.DataFrame) and not p_hist.empty and "Close" in p_hist.columns:
                    p_clean = p_hist.dropna(subset=["Close"]).copy()
                    p_idx = pd.to_datetime(p_clean.index, errors="coerce")
                    if getattr(p_idx, "tz", None) is not None:
                        p_idx = p_idx.tz_convert("America/New_York").tz_localize(None)
                    p_clean.index = p_idx.normalize()
                    p_clean = p_clean[~p_clean.index.isna()].sort_index(ascending=True)
                    sub = p_clean[p_clean.index <= target_ts]
                    if not sub.empty:
                        close_price = round(float(sub["Close"].iloc[-1]), 4)
                    elif not p_clean.empty:
                        close_price = round(float(p_clean["Close"].iloc[-1]), 4)

            ee_df = getattr(tk, "earnings_estimate", None)
            re_df = getattr(tk, "revenue_estimate", None)
            et_df = getattr(tk, "eps_trend", None)
            fref_0y, fref_1y = _resolve_fiscal_refs(tk)
            fref_map = {"0y": fref_0y, "+1y": fref_1y}

            rows: list[dict[str, Any]] = []
            has_any_metric = False

            for period_key in ("0y", "+1y"):
                e_row = _extract_period_row(ee_df, period_key)
                r_row = _extract_period_row(re_df, period_key)

                eps_avg = e_row.get("avg")
                if eps_avg is None and isinstance(et_df, pd.DataFrame) and not et_df.empty and period_key in et_df.index:
                    tr_s = et_df.loc[period_key]
                    if isinstance(tr_s, pd.DataFrame):
                        tr_s = tr_s.iloc[0]
                    v_cur = pd.to_numeric(_case_insensitive_get(tr_s, "current"), errors="coerce")
                    if pd.notna(v_cur):
                        eps_avg = float(v_cur)

                rev_avg = r_row.get("avg")
                rev_growth = r_row.get("growth_pct")
                if rev_growth is None and rev_avg is not None and r_row.get("year_ago") is not None:
                    rev_growth = normalize_yf_growth_pct(None, avg_val=rev_avg, year_ago_val=r_row.get("year_ago"))

                eps_growth = e_row.get("growth_pct")
                if eps_growth is None and eps_avg is not None and e_row.get("year_ago") is not None:
                    eps_growth = normalize_yf_growth_pct(None, avg_val=eps_avg, year_ago_val=e_row.get("year_ago"))

                num_analysts = e_row.get("analysts") if e_row.get("analysts") is not None else r_row.get("analysts")

                if eps_avg is not None or rev_avg is not None:
                    has_any_metric = True

                rows.append(
                    {
                        "date": trade_date,
                        "ticker": sym,
                        "period": period_key,
                        "fiscal_ref": fref_map[period_key],
                        "close_price": f"{close_price:.4f}" if close_price is not None else "",
                        "rev_avg": f"{float(rev_avg):.2f}" if rev_avg is not None else "",
                        "rev_growth": f"{float(rev_growth):.4f}" if rev_growth is not None else "",
                        "eps_avg": f"{float(eps_avg):.4f}" if eps_avg is not None else "",
                        "eps_growth": f"{float(eps_growth):.4f}" if eps_growth is not None else "",
                        "num_analysts": str(int(num_analysts)) if num_analysts is not None else "",
                    }
                )

            if close_price is not None and has_any_metric:
                return rows
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
            elif close_price is not None:
                # Some holding companies may legitimately lack sell-side estimates while price succeeded
                return rows
        except Exception as exc:
            logger.warning("[%s] attempt %d/%d failed: %s", sym, attempt + 1, max_retries + 1, exc)
            if attempt < max_retries:
                time.sleep(1.2 * (attempt + 1))

    return []


def append_rows_to_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Append snapshot rows to UTF-8 CSV (creating parent dirs and header if file does not exist)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect daily forward EPS & revenue consensus snapshots.")
    parser.add_argument(
        "--csv-path",
        type=str,
        default="data/estimate_snapshots.csv",
        help="Target CSV file path (default: data/estimate_snapshots.csv)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow latest trading bar even during US intraday hours.",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Optional comma-separated ticker list override for testing.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.5,
        help="Delay in seconds between tickers (default: 0.5).",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv_path)
    trade_date = resolve_latest_completed_us_trade_date(force=bool(args.force))
    logger.info("Resolved latest completed US trade_date: %s", trade_date)

    if is_trade_date_already_recorded(csv_path, trade_date):
        logger.info("[SKIP] trade_date %s already exists in %s. Exiting cleanly (0).", trade_date, csv_path)
        return 0

    tickers = resolve_target_tickers(args.tickers, csv_path=csv_path)
    total = len(tickers)
    if total == 0:
        logger.error("No target tickers resolved; aborting.")
        return 1

    batch_closes = _prefetch_batch_closes(tickers, trade_date=trade_date, chunk_size=35)
    all_rows: list[dict[str, Any]] = []
    succeeded = 0

    for idx, sym in enumerate(tickers, start=1):
        t_rows = _fetch_single_ticker_snapshot(
            sym,
            trade_date=trade_date,
            max_retries=2,
            prefetched_close=batch_closes.get(sym),
        )
        has_est = any(bool(r.get("eps_avg") or r.get("rev_avg")) for r in t_rows)
        if t_rows and has_est:
            succeeded += 1
            all_rows.extend(t_rows)
            logger.info("(%d/%d) %s -> OK (%d rows)", idx, total, sym, len(t_rows))
        elif t_rows:
            # Price present but estimates blank (e.g. non-covered holding structure)
            all_rows.extend(t_rows)
            logger.warning("(%d/%d) %s -> price only (no sell-side estimates)", idx, total, sym)
        else:
            logger.warning("(%d/%d) %s -> FAILED", idx, total, sym)

        if idx < total and args.sleep > 0:
            time.sleep(float(args.sleep))

    success_rate = succeeded / float(total)
    logger.info(
        "Collection summary for %s: %d/%d tickers with estimates (%.1f%%).",
        trade_date,
        succeeded,
        total,
        success_rate * 100.0,
    )

    if success_rate < 0.70:
        logger.error(
            "Estimate collection success rate %.1f%% is below 70.0%% safety threshold. Aborting without CSV write.",
            success_rate * 100.0,
        )
        return 1

    append_rows_to_csv(csv_path, all_rows)
    logger.info("Appended %d rows for %s into %s.", len(all_rows), trade_date, csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
