"""Permanent regression test suite for US Mega-Cap Quality & Value Screener (`us-value-screener`).

Covers:
- 🔴-1: UTC timezone preservation in `_extract_recent_upgrades_downgrades` (DatetimeIndex & GradeDate column)
- 🔴-2: Custom weight scaling SSOT (`Total_Score == Q + V + T == sum(Score_Breakdown)`) + `Fundamental_Score` invariance
- 🔴-3: 5-stage `classify_bento_bucket` overvalued/overheated priority for non-Top5 stocks
- 🔴-4: `evaluate_short_term_timing` `NEUTRAL_WAIT` target-waiting vs hold/watch branch reachability + top-level block
- 🔴-5: `scripts/collect_estimates.py` sibling `watchlist.json` union merge & ticker normalization
- 🟢-3 / 🟡-4: Smart Refresh (`clear_daily`) preserving 7d financials & 24h AI cache + `clear_expired` purge
- 📄-4 / 🟢-2: `.env.example` placeholder secret filtering, GitHub repo URL normalization, and weight sum invariants
- 🟢-1 & Edge Cases: Zero circular imports in `ui_styles` / `charts`, empty-DataFrame chart resilience, dual-class unit guard
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent

import ai_analyst
import charts
import config
import db_cache
import scorer
import stock_engine
import ui_styles
import watchlist_store
from scripts import collect_estimates


class TestAuditRegressions(unittest.TestCase):
    def test_01_upgrades_downgrades_utc_timezone_preservation(self) -> None:
        self.assertEqual(stock_engine.ESTIMATE_REV_CACHE_PREFIX, "estimates:rev_v2:")
        ref_ts = pd.Timestamp("2026-12-26T00:00:00Z")

        # Case A: DatetimeIndex with mixed timezone offsets (EST -05:00 & UTC Z)
        idx_df = pd.DataFrame(
            {
                "Firm": ["Morgan Stanley", "Goldman Sachs", "Old Broker"],
                "ToGrade": ["Overweight", "Buy", "Hold"],
                "FromGrade": ["Equal-Weight", "Neutral", "Buy"],
                "Action": ["up", "main", "down"],
                "currentPriceTarget": [220.0, 250.0, 140.0],
                "priorPriceTarget": [195.0, 240.0, 160.0],
            },
            index=pd.Index(
                [
                    "2026-12-20 09:30:00-05:00",
                    "2026-12-23 14:00:00Z",
                    "2026-09-01 10:00:00Z",  # >30d ago -> filtered out
                ]
            ),
        )
        res_idx = stock_engine._extract_recent_upgrades_downgrades(idx_df, lookback_days=30, max_items=5, ref_utc=ref_ts)
        self.assertEqual(len(res_idx), 2)
        self.assertEqual(res_idx[0]["firm"], "Goldman Sachs")
        self.assertEqual(res_idx[0]["current_pt"], 250.0)
        self.assertEqual(res_idx[1]["firm"], "Morgan Stanley")

        # Case B: Non-zero integer index + explicit GradeDate column (verifies no index alignment NaT loss)
        col_df = pd.DataFrame(
            {
                "GradeDate": ["2026-12-18 08:00:00-05:00", "2026-12-24 16:00:00Z"],
                "Firm": ["JPMorgan", "BofA"],
                "ToGrade": ["Overweight", "Buy"],
                "FromGrade": ["Neutral", "Buy"],
                "Action": ["up", "main"],
            },
            index=[501, 999],
        )
        res_col = stock_engine._extract_recent_upgrades_downgrades(col_df, lookback_days=30, max_items=5, ref_utc=ref_ts)
        self.assertEqual(len(res_col), 2)
        self.assertEqual(res_col[0]["firm"], "BofA")

    def test_02_custom_weight_scaling_and_fundamental_invariance(self) -> None:
        sample_df = pd.DataFrame(
            [
                {
                    "Ticker": "NVDA",
                    "Company": "NVIDIA",
                    "Sector": "Technology",
                    "Industry": "Semiconductors",
                    "Index_Tag": "BOTH",
                    "Track": "Standard",
                    "Close": 135.0,
                    "Market_Cap_B": 3300.0,
                    "Gross_Margin_Pct": 75.0,
                    "Oper_Margin_Pct": 62.0,
                    "Profit_Margin_Pct": 55.0,
                    "ROE_Pct": 115.0,
                    "ROA_Pct": 55.0,
                    "ROIC_Pct": 72.0,
                    "Rev_YoY_Pct": 94.0,
                    "NI_YoY_Pct": 108.0,
                    "EBITDA_YoY_Pct": 98.0,
                    "FCF_YoY_Pct": 85.0,
                    "TTM_FCF_B": 60.0,
                    "GM_YoY_Diff_Pct": 3.2,
                    "OM_YoY_Diff_Pct": 5.4,
                    "NM_YoY_Diff_Pct": 4.1,
                    "EPS_Next_Y_Pct": 42.0,
                    "EPS_Next_5Y_Pct": 35.0,
                    "LT_Debt_Eq": 0.14,
                    "Debt_Eq": 0.17,
                    "Quick_Ratio": 3.4,
                    "Curr_Ratio": 4.1,
                    "Shares_3Y_Change_Pct": -1.8,
                    "Current_PER": 32.0,
                    "Fwd_PER": 24.0,
                    "Fwd_PEG": 0.85,
                    "PER_5Y_Median": 48.0,
                    "PER_1Y_Median": 42.0,
                    "PER_5Y_Discount_Pct": 33.3,
                    "PER_1Y_Discount_Pct": 23.8,
                    "Current_EV_EBITDA": 26.0,
                    "EV_EBITDA_5Y_Median": 39.0,
                    "EV_EBITDA_5Y_Discount_Pct": 33.3,
                    "Current_PFCF": 38.0,
                    "PFCF_5Y_Median": 52.0,
                    "PFCF_5Y_Discount_Pct": 26.9,
                    "SMA_200": 150.0,
                    "SMA_200_diff_pct": -10.0,
                    "BB40_lower": 136.0,
                    "BB40_upper": 164.0,
                    "BB40_pct_b": -0.03,
                },
                {
                    "Ticker": "JPM",
                    "Company": "JPMorgan Chase",
                    "Sector": "Financial",
                    "Industry": "Banks - Diversified",
                    "Index_Tag": "SP500",
                    "Track": "Financial",
                    "Close": 240.0,
                    "Market_Cap_B": 680.0,
                    "Profit_Margin_Pct": 33.0,
                    "ROE_Pct": 16.5,
                    "ROA_Pct": 1.35,
                    "Rev_YoY_Pct": 8.5,
                    "NI_YoY_Pct": 11.0,
                    "NM_YoY_Diff_Pct": 0.6,
                    "EPS_Next_Y_Pct": 6.5,
                    "EPS_Next_5Y_Pct": 8.0,
                    "Dividend_Pct": 2.15,
                    "Shares_3Y_Change_Pct": -4.2,
                    "Current_PER": 12.5,
                    "Fwd_PER": 12.1,
                    "Fwd_PEG": 1.51,
                    "PER_5Y_Median": 12.2,
                    "PER_1Y_Median": 12.6,
                    "PER_5Y_Discount_Pct": -2.5,
                    "PER_1Y_Discount_Pct": 0.8,
                    "Current_PBR": 1.95,
                    "PBR_5Y_Median": 1.72,
                    "PBR_5Y_Discount_Pct": -13.4,
                    "SMA_200": 225.0,
                    "SMA_200_diff_pct": 6.67,
                    "BB40_lower": 222.0,
                    "BB40_upper": 252.0,
                    "BB40_pct_b": 0.60,
                },
            ]
        )

        base_scored = scorer.score_universe(sample_df)
        base_fund = dict(zip(base_scored["Ticker"], base_scored["Fundamental_Score"]))

        for weights in (
            {"quality": 40, "valuation": 40, "timing": 20},
            {"quality": 60, "valuation": 20, "timing": 20},
            {"quality": 25, "valuation": 55, "timing": 20},
            {"quality": 50, "valuation": 50, "timing": 0},
        ):
            sdf = scorer.score_universe(sample_df, custom_weights=weights)
            curr_fund = dict(zip(sdf["Ticker"], sdf["Fundamental_Score"]))
            self.assertEqual(base_fund, curr_fund, f"Fundamental_Score drifted under weights={weights}")

            for _, row in sdf.iterrows():
                tot = round(float(row["Total_Score"]), 2)
                cat_sum = round(
                    float(row["Quality_Score"]) + float(row["Valuation_Score"]) + float(row["Timing_Score"]),
                    2,
                )
                bd_sum = round(sum(float(it["score"]) for it in row["Score_Breakdown"]), 2)
                self.assertAlmostEqual(tot, cat_sum, places=2)
                self.assertAlmostEqual(tot, bd_sum, places=2)

        w60_df = scorer.score_universe(sample_df, custom_weights={"quality": 60, "valuation": 20, "timing": 20})
        jpm_row = w60_df[w60_df["Ticker"] == "JPM"].iloc[0].to_dict()
        self.assertTrue(jpm_row["Is_Custom_Weights"])
        prompt = ai_analyst._build_analyst_prompt(jpm_row, [])
        self.assertIn("/60", prompt)
        self.assertIn("/20", prompt)
        self.assertIn("[사용자 가중치 환산 적용]", prompt)

    def test_03_bento_bucket_overvalued_priority(self) -> None:
        # High quality + high Fundamental_Score (58.8 >= 55), non-Top5 HOLD, but heavily overvalued (-52.5% 5Y PER discount)
        avgo_like = {
            "Is_Earnings_Warning": False,
            "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"],
            "Fundamental_Score": 58.8,
            "Track": "Standard",
            "PER_5Y_Discount_Pct": -52.5,
            "EV_EBITDA_5Y_Discount_Pct": -35.0,
            "SMA_200_diff_pct": 22.0,
            "BB40_pct_b": 1.01,
        }
        self.assertEqual(scorer.classify_bento_bucket(avgo_like), "OVERVALUED_HOT")

        # Actual Top 5 Watchlist candidate remains QUALITY_WATCH
        top5_like = dict(avgo_like, Action_Signal=config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"], PER_5Y_Discount_Pct=18.0, BB40_pct_b=0.55)
        self.assertEqual(scorer.classify_bento_bucket(top5_like), "QUALITY_WATCH")

        # Strong Buy & Value Trap priorities remain top 1 & 2
        sb_like = dict(avgo_like, Action_Signal=config.ACTION_SIGNAL_LABELS["STRONG_BUY"])
        self.assertEqual(scorer.classify_bento_bucket(sb_like), "STRONG_BUY")
        vt_like = dict(avgo_like, Is_Earnings_Warning=True)
        self.assertEqual(scorer.classify_bento_bucket(vt_like), "EARNINGS_WARNING")

    def test_04_short_term_timing_neutral_wait_branches_and_top_block(self) -> None:
        green_macro = {"macro_status": "GREEN", "tactical_action": "NORMAL_HOLD", "position_scale": 1.0}
        prices_up = pd.DataFrame(
            {
                "Open": np.linspace(100, 103, 40),
                "High": np.linspace(101, 104, 40),
                "Low": np.linspace(99, 102, 40),
                "Close": np.linspace(100, 103, 40),
                "Volume": np.full(40, 1_000_000),
            },
            index=pd.bdate_range("2026-10-01", periods=40),
        )
        # 1) Target-waiting stock above 5D SMA
        res_watch = stock_engine.evaluate_short_term_timing(
            price_df=prices_up,
            stock_row={
                "Ticker": "MSFT",
                "Close": 103.0,
                "Target_SMA200": 92.0,
                "SMA_200_diff_pct": 11.9,
                "BB40_pct_b": 0.62,
                "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"],
                "Bento_Bucket": "QUALITY_WATCH",
            },
            macro_dash=green_macro,
        )
        self.assertEqual(res_watch["code"], "NEUTRAL_WAIT")
        self.assertIn("목표 매수가", res_watch["verdict_message"])

        # 2) Non-waiting HOLD / OVERVALUED_HOT stock reaches default hold/watch message
        res_hold = stock_engine.evaluate_short_term_timing(
            price_df=prices_up,
            stock_row={
                "Ticker": "AVGO",
                "Close": 103.0,
                "Target_SMA200": 92.0,
                "SMA_200_diff_pct": 11.9,
                "BB40_pct_b": 0.62,
                "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"],
                "Bento_Bucket": "OVERVALUED_HOT",
            },
            macro_dash=green_macro,
        )
        self.assertEqual(res_hold["code"], "NEUTRAL_WAIT")
        self.assertEqual(res_hold["verdict_message"], "특이 변곡 없음 — 기존 보유·관망 유지")

        # 3) Macro LOCK_DEFENSE (position_scale == 0) overrides to TOP_ALERT_HOLD
        lock_macro = {"macro_status": "RED", "tactical_action": "LOCK_DEFENSE", "position_scale": 0.0}
        res_block = stock_engine.evaluate_short_term_timing(
            price_df=prices_up,
            stock_row={"Ticker": "MSFT", "Close": 103.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"]},
            macro_dash=lock_macro,
        )
        self.assertEqual(res_block["code"], "TOP_ALERT_HOLD")

    def test_05_smart_cache_refresh_and_expired_purge(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uvs_reg_cache_") as tmp:
            mgr = db_cache.SQLiteCacheManager(pathlib.Path(tmp) / "isolated.db")
            for k in (
                "macro:official_3tier_v5",
                "universe:base_snapshot_v1:top30",
                "prices:daily_5y_v1:MSFT",
                "fx:daily_5y_v1:EURUSD",
                "earnings:next_v1:MSFT",
                "estimates:rev_v2:MSFT",
                "news:yf_v1:MSFT",
            ):
                mgr.set(k, {"v": 1}, ttl_seconds=3600)
            mgr.set("financials:quarterly_5y_v1:MSFT", {"quarters": 20}, ttl_seconds=7 * 86400)
            mgr.set("ai_report:v6:MSFT", {"markdown": "ok"}, ttl_seconds=86400)
            mgr.set("stale:old_entry", {"x": 0}, ttl_seconds=60)
            with mgr._connect() as conn:
                conn.execute("UPDATE kv_cache SET expires_at = ? WHERE cache_key = ?", (time.time() - 30, "stale:old_entry"))
                conn.commit()

            self.assertEqual(mgr.clear_expired(), 1)
            self.assertIsNone(mgr.get("stale:old_entry"))

            # Smart Refresh: deletes 7 daily keys, preserves 7d financials & 24h AI report
            self.assertEqual(mgr.clear_daily(), 7)
            self.assertIsNone(mgr.get("macro:official_3tier_v5"))
            self.assertIsNone(mgr.get("estimates:rev_v2:MSFT"))
            self.assertEqual(mgr.get("financials:quarterly_5y_v1:MSFT"), {"quarters": 20})
            self.assertEqual(mgr.get("ai_report:v6:MSFT"), {"markdown": "ok"})

            # Full Reset: deletes remaining financials & AI report
            self.assertEqual(mgr.clear_all(), 2)
            self.assertIsNone(mgr.get("financials:quarterly_5y_v1:MSFT"))
            self.assertIsNone(mgr.get("ai_report:v6:MSFT"))

    def test_06_placeholder_secret_filtering_and_repo_normalization(self) -> None:
        for ph in (
            "your_fred_api_key_here",
            "your_gemini_api_key_here",
            "Your Name your_email@example.com",
            "ghp_your_github_personal_access_token_here",
            "",
            "   ",
        ):
            self.assertIsNone(config._clean_secret_value(ph))

        self.assertEqual(config._clean_secret_value("real_token_123"), "real_token_123")
        self.assertEqual(
            config.normalize_github_repo("https://github.com/acafree0-lang/us-value-screener.git"),
            "acafree0-lang/us-value-screener",
        )
        self.assertEqual(
            config.normalize_github_repo("git@github.com:acafree0-lang/us-value-screener.git"),
            "acafree0-lang/us-value-screener",
        )
        self.assertEqual(sum(config.DEFAULT_CATEGORY_WEIGHTS.values()), 100)
        self.assertEqual(sum(config.STANDARD_QUALITY_WEIGHTS.values()), 40)
        self.assertEqual(sum(config.FINANCIAL_QUALITY_WEIGHTS.values()), 40)
        self.assertEqual(sum(config.STANDARD_VALUATION_WEIGHTS.values()), 40)
        self.assertEqual(sum(config.FINANCIAL_VALUATION_WEIGHTS.values()), 40)
        self.assertEqual(sum(config.TIMING_WEIGHTS.values()), 20)

    def test_07_collect_estimates_watchlist_union(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uvs_reg_wl_") as tmp:
            data_dir = pathlib.Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "watchlist.json").write_text(
                json.dumps({"tickers": ["nke", "brk.b", "goog", "TSM"]}),
                encoding="utf-8",
            )
            merged = collect_estimates._load_sibling_watchlist_tickers(data_dir / "estimate_snapshots.csv")
            self.assertEqual(merged, ["NKE", "BRK-B", "GOOGL", "TSM"])

    def test_08_module_isolation_charts_and_edge_cases(self) -> None:
        # Verify ui_styles.py and charts.py never import app.py (zero circular dependency)
        for mod_name in ("ui_styles.py", "charts.py"):
            tree = ast.parse((ROOT / mod_name).read_text(encoding="utf-8"))
            imported = {
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            } | {
                node.module or ""
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
            }
            self.assertNotIn("app", imported, f"{mod_name} must not import app.py")

        # Verify CommonMark single-line assembly strips 4-space indentation
        compacted = ui_styles._compact_html("<div>\n        <span>Hello</span>\n    </div>")
        self.assertNotIn("\n", compacted)
        self.assertFalse(compacted.startswith("    "))

        # Verify all 6 Plotly chart builders handle BOTH empty AND populated DataFrames cleanly with transparent backgrounds
        empty_df = pd.DataFrame()
        pop_dates = pd.bdate_range("2025-01-02", periods=60)
        pop_price = pd.DataFrame(
            {
                "Open": np.linspace(100, 120, 60),
                "High": np.linspace(102, 123, 60),
                "Low": np.linspace(98, 118, 60),
                "Close": np.linspace(100, 121, 60),
                "SMA_200": np.linspace(95, 110, 60),
                "BB40_upper": np.linspace(108, 128, 60),
                "BB40_mid": np.linspace(100, 118, 60),
                "BB40_lower": np.linspace(92, 108, 60),
            },
            index=pop_dates,
        )
        pop_ttm = pd.DataFrame(
            {
                "period_end": pd.date_range("2024-03-31", periods=6, freq="QE"),
                "ttm_revenue": np.linspace(50e9, 90e9, 6),
                "ttm_gross_margin_pct": np.linspace(70.0, 75.0, 6),
                "ttm_op_margin_pct": np.linspace(55.0, 62.0, 6),
                "ttm_net_margin_pct": np.linspace(48.0, 54.0, 6),
                "ttm_ebitda": np.linspace(30e9, 58e9, 6),
                "ttm_fcf": np.linspace(25e9, 50e9, 6),
                "ttm_net_income": np.linspace(24e9, 48e9, 6),
            }
        )
        pop_val_ts = pd.DataFrame(
            {
                "Date": pop_dates,
                "Close": np.linspace(100, 121, 60),
                "PER": np.linspace(28.0, 36.0, 60),
                "EV_EBITDA": np.linspace(20.0, 27.0, 60),
                "PBR": np.linspace(5.0, 7.0, 60),
            }
        )
        figs = [
            charts.build_earnings_trend_chart("TEST", empty_df, empty_df, "Standard"),
            charts.build_valuation_band_chart("TEST", empty_df, {"Track": "Standard"}),
            charts.build_technical_entry_chart("TEST", empty_df),
            charts.build_consensus_target_chart({"current_price": 100.0, "periods": []}),
            charts.build_financial_metric_bar_chart("TEST", {"metric": "매출", "unit": "money", "values": []}, [], "연도"),
            charts.build_price_vs_estimate_90d_chart("TEST", {}),
            charts.build_earnings_trend_chart("NVDA", pop_ttm, pop_price, "Standard"),
            charts.build_valuation_band_chart(
                "NVDA",
                pop_val_ts,
                {"Track": "Standard", "PER_5Y_Median": 35.0, "PER_1Y_Median": 31.0, "EV_EBITDA_5Y_Median": 26.0, "EV_EBITDA_1Y_Median": 23.0},
            ),
            charts.build_technical_entry_chart("NVDA", pop_price),
            charts.build_consensus_target_chart(
                {
                    "current_price": 121.0,
                    "periods": [
                        {"label": "FY1 (올해)", "implied_price": 150.0, "upside_pct": 24.0},
                        {"label": "FY2 (내년)", "implied_price": 185.0, "upside_pct": 52.9},
                    ],
                }
            ),
            charts.build_financial_metric_bar_chart(
                "NVDA",
                {"metric": "매출", "unit": "money", "values": [60e9, 95e9, 130e9]},
                ["FY24", "FY25", "TTM"],
                "회계연도",
            ),
            charts.build_price_vs_estimate_90d_chart(
                "NVDA",
                {
                    "chart_90d": {
                        "base_date": "2025-01-02",
                        "price_daily": [{"date": "2025-01-02", "cum_pct": 0.0, "close": 100.0}, {"date": "2025-03-26", "cum_pct": 12.5, "close": 112.5}],
                        "eps_points": [
                            {"date": "2025-01-02", "tag": "-90d", "eps_1y_cum_pct": 0.0, "eps_1y_usd": 4.0, "eps_0y_cum_pct": 0.0, "eps_0y_usd": 3.0},
                            {"date": "2025-03-26", "tag": "현재", "eps_1y_cum_pct": 8.0, "eps_1y_usd": 4.32, "eps_0y_cum_pct": 5.0, "eps_0y_usd": 3.15},
                        ],
                    }
                },
            ),
        ]
        for fig in figs:
            self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
            self.assertEqual(fig.layout.plot_bgcolor, "rgba(0,0,0,0)")

        # Verify dual-class Class A/B unit contamination defense (e.g. BRK-B ~$450 vs Class A EPS ~$31,000 -> implied PE < 1.0)
        self.assertTrue(stock_engine.is_dual_class_unit_contaminated(455.0, 31200.0, snapshot_fwd_pe=21.5))
        self.assertFalse(stock_engine.is_dual_class_unit_contaminated(455.0, 21.1, snapshot_fwd_pe=21.5))

    def test_09_track_routing_and_missing_ticker_fallbacks(self) -> None:
        # V & MA forced to Standard Track; JPM & BRK-B routed to Financial Track
        self.assertFalse(config.is_financial_track("V", "Financial", "Credit Services"))
        self.assertFalse(config.is_financial_track("MA", "Financial", "Credit Services"))
        self.assertTrue(config.is_financial_track("JPM", "Financial", "Banks - Diversified"))
        self.assertTrue(config.is_financial_track("BRK.B", "Financial", "Insurance - Diversified"))
        self.assertEqual(config.normalize_ticker("brk.b"), "BRK-B")
        self.assertEqual(config.normalize_ticker("goog"), "GOOGL")

        # Missing / NaN ticker resilience across financial tables, commentary, and AI prompt builder
        nan_row = {"Ticker": "ZZZZZZINVALID", "Company": "Invalid Corp", "Track": "Standard", "Close": np.nan}
        fin_tbl = stock_engine.build_financial_statement_tables(pd.DataFrame(), nan_row)
        self.assertIsInstance(fin_tbl, dict)
        comm = scorer.generate_rule_based_commentary(nan_row, rev_data=None)
        self.assertTrue(isinstance(comm, str) and len(comm) > 0)
        prompt = ai_analyst._build_analyst_prompt(nan_row, [])
        self.assertIn("ZZZZZZINVALID", prompt)

    def test_10_family_profiles_default_override_and_case_insensitive_resolution(self) -> None:
        old_fp = os.environ.pop("FAMILY_PROFILES", None)
        try:
            self.assertEqual(
                config.DEFAULT_FAMILY_PROFILES,
                [("default", "본인"), ("bg", "BG"), ("sm", "SM")],
            )
            self.assertEqual(
                config.get_family_profiles(),
                [("default", "본인"), ("bg", "BG"), ("sm", "SM")],
            )
            self.assertEqual(config.sanitize_profile_id("BG"), "bg")
            self.assertEqual(config.sanitize_profile_id("  SM! "), "sm")
            self.assertEqual(config.sanitize_profile_id(""), "default")

            self.assertEqual(config.resolve_profile("BG"), ("bg", "BG"))
            self.assertEqual(config.resolve_profile("bg"), ("bg", "BG"))
            self.assertEqual(config.resolve_profile("SM"), ("sm", "SM"))
            self.assertEqual(config.resolve_profile("default"), ("default", "본인"))
            self.assertEqual(config.resolve_profile("본인"), ("default", "본인"))
            self.assertEqual(config.resolve_profile("unknown_user"), ("default", "본인"))
            self.assertEqual(config.resolve_profile(None), ("default", "본인"))

            os.environ["FAMILY_PROFILES"] = "default:본인, bg:BG, sm:SM, guest:게스트"
            self.assertEqual(
                config.get_family_profiles(),
                [("default", "본인"), ("bg", "BG"), ("sm", "SM"), ("guest", "게스트")],
            )
            self.assertEqual(config.resolve_profile("GUEST"), ("guest", "게스트"))
        finally:
            if old_fp is None:
                os.environ.pop("FAMILY_PROFILES", None)
            else:
                os.environ["FAMILY_PROFILES"] = old_fp

    def test_11_multi_profile_watchlist_isolation_and_legacy_path_preservation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uvs_multi_prof_") as tmp:
            t_root = pathlib.Path(tmp)

            # Verify exact remote & local paths preserve `data/watchlist.json` for `default` while isolating `bg` & `sm`
            uid_d, rem_d, loc_d = watchlist_store.resolve_watchlist_paths("default", base_dir=t_root)
            uid_b, rem_b, loc_b = watchlist_store.resolve_watchlist_paths("BG", base_dir=t_root)
            uid_s, rem_s, loc_s = watchlist_store.resolve_watchlist_paths("SM", base_dir=t_root)

            self.assertEqual((uid_d, rem_d, loc_d.name), ("default", "data/watchlist.json", "local_watchlist.json"))
            self.assertEqual((uid_b, rem_b, loc_b.name), ("bg", "data/watchlist_bg.json", "local_watchlist_bg.json"))
            self.assertEqual((uid_s, rem_s, loc_s.name), ("sm", "data/watchlist_sm.json", "local_watchlist_sm.json"))

            self.assertEqual(
                watchlist_store.format_watchlist_commit_message("BG"),
                "chore(watchlist): sync watchlist (bg) [skip ci]",
            )

            # Local persistence & toggle isolation across `default`, `bg`, `sm`
            watchlist_store.save_watchlist_record(["NVDA", "MSFT"], token="", user_id="default", base_dir=t_root)
            watchlist_store.save_watchlist_record(["avgo", "TSM"], token="", user_id="BG", base_dir=t_root)
            watchlist_store.save_watchlist_record(["AAPL", "brk.b"], token="", user_id="SM", base_dir=t_root)

            rec_d = watchlist_store.load_watchlist_record(token="", user_id="default", base_dir=t_root)
            rec_b = watchlist_store.load_watchlist_record(token="", user_id="bg", base_dir=t_root)
            rec_s = watchlist_store.load_watchlist_record(token="", user_id="sm", base_dir=t_root)

            self.assertEqual(rec_d["tickers"], ["NVDA", "MSFT"])
            self.assertEqual(rec_b["tickers"], ["AVGO", "TSM"])
            self.assertEqual(rec_s["tickers"], ["AAPL", "BRK-B"])

            # Removing TSM from `bg` and adding NKE must NOT touch `default` or `sm`
            after_rm, added1 = watchlist_store.compute_toggled_watchlist(rec_b["tickers"], "TSM")
            self.assertFalse(added1)
            after_add, added2 = watchlist_store.compute_toggled_watchlist(after_rm, "NKE")
            self.assertTrue(added2)
            watchlist_store.save_watchlist_record(after_add, token="", user_id="bg", base_dir=t_root)

            self.assertEqual(
                watchlist_store.load_watchlist_record(token="", user_id="default", base_dir=t_root)["tickers"],
                ["NVDA", "MSFT"],
            )
            self.assertEqual(
                watchlist_store.load_watchlist_record(token="", user_id="bg", base_dir=t_root)["tickers"],
                ["AVGO", "NKE"],
            )
            self.assertEqual(
                watchlist_store.load_watchlist_record(token="", user_id="sm", base_dir=t_root)["tickers"],
                ["AAPL", "BRK-B"],
            )

    def test_12_collect_estimates_multi_profile_watchlist_union(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uvs_multi_union_") as tmp:
            data_dir = pathlib.Path(tmp) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "watchlist.json").write_text(json.dumps({"tickers": ["NVDA", "nke"]}), encoding="utf-8")
            (data_dir / "watchlist_bg.json").write_text(json.dumps({"tickers": ["tsm", "brk.b"]}), encoding="utf-8")
            (data_dir / "watchlist_sm.json").write_text(json.dumps({"tickers": ["goog", "NKE", "DIS"]}), encoding="utf-8")
            # Local fallback files must be ignored by remote `data-history` collector
            (data_dir / "local_watchlist_bg.json").write_text(json.dumps({"tickers": ["SHOULD_SKIP"]}), encoding="utf-8")

            merged = collect_estimates._load_sibling_watchlist_tickers(data_dir / "estimate_snapshots.csv")
            self.assertEqual(merged, ["NVDA", "NKE", "TSM", "BRK-B", "GOOGL", "DIS"])
            self.assertNotIn("SHOULD_SKIP", merged)

    def test_13_circular_css_status_dot_helpers_and_color_tokens(self) -> None:
        # Verify exact CSS circular geometry (`border-radius: 50%`) and high-contrast Light/Dark tokens
        css = ui_styles.CUSTOM_CSS
        self.assertIn(".uv-dot", css)
        self.assertIn("border-radius: 50% !important;", css)
        for token in (
            "#059669",
            "#10B981",
            "#065F46",
            "#D1FAE5",
            "#6EE7B7",
            "#F59E0B",
            "#B45309",
            "#FBBF24",
            "#92400E",
            "#FEF3C7",
            "#FDE68A",
            "#EA580C",
            "#F97316",
            "#DC2626",
            "#EF4444",
            "#2563EB",
            "#3B82F6",
            "#7C3AED",
            "#8B5CF6",
            "#64748B",
            "#94A3B8",
        ):
            self.assertIn(token, css, f"Missing expected high-contrast color token in CUSTOM_CSS: {token}")

        # Verify leading 3D sphere / triangle emoji stripping & circular HTML badge output
        pill_g = ui_styles.render_status_badge_html("🟢 Macro 안정 · 비중 100%", tone="GREEN", pill=True)
        self.assertIn("uv-status-pill uv-pill-green", pill_g)
        self.assertIn("uv-dot uv-dot-green", pill_g)
        self.assertNotIn("🟢", pill_g)
        self.assertIn("Macro 안정 · 비중 100%", pill_g)

        pill_y = ui_styles.render_status_badge_html("🟡 주의 (경계 강화)", tone="YELLOW", pill=True, size="sm")
        self.assertIn("uv-pill-yellow", pill_y)
        self.assertIn("uv-dot-yellow uv-dot-sm", pill_y)
        self.assertNotIn("🟡", pill_y)

        pill_warn = ui_styles.render_status_badge_html("⚠️ 실적 하향 주의", pill=True)
        self.assertIn("uv-pill-red", pill_warn)
        self.assertIn("uv-dot-red", pill_warn)
        self.assertNotIn("⚠️", pill_warn)
        self.assertNotIn("▲", pill_warn)

    def test_14_view3_multiselect_empty_means_all_and_wrap_css(self) -> None:
        # Verify stMultiSelect natural tag wrap & mask removal CSS exists in ui_styles.CUSTOM_CSS
        self.assertIn('[data-testid="stMultiSelectTagsContainer"]', ui_styles.CUSTOM_CSS)
        self.assertIn("flex-wrap: wrap !important;", ui_styles.CUSTOM_CSS)
        self.assertIn("mask-image: none !important;", ui_styles.CUSTOM_CSS)

        # Verify View 3 filter semantics without spinning up full Streamlit server
        df = pd.DataFrame(
            [
                {"Ticker": "NVDA", "Sector": "Technology", "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"], "Index_Tag": "BOTH", "Track": "Standard"},
                {"Ticker": "JPM", "Sector": "Financial", "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"], "Index_Tag": "SP500", "Track": "Financial"},
                {"Ticker": "LLY", "Sector": "Healthcare", "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"], "Index_Tag": "SP500", "Track": "Standard"},
                {"Ticker": "NKE", "Sector": "Consumer Cyclical", "Action_Signal": config.ACTION_SIGNAL_LABELS["WARNING"], "Index_Tag": "CUSTOM", "Track": "Standard"},
            ]
        )

        # Import apply_view3_filters helper from app source AST (zero side-effect execution of top-level Streamlit script)
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)
        fn_node = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "apply_view3_filters"
        )
        ns: dict[str, object] = {"pd": pd}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), filename="app.py", mode="exec"), ns)
        apply_fn = ns["apply_view3_filters"]
        assert callable(apply_fn)

        # 1) Empty multiselects (`[]`, `[]`) -> returns ALL 4 rows
        res_all = apply_fn(df, selected_sectors=[], selected_signals=[])
        self.assertEqual(len(res_all), 4)

        # 2) Selecting 2 sectors filters cleanly to matching rows
        res_sec = apply_fn(df, selected_sectors=["Technology", "Financial"], selected_signals=[])
        self.assertEqual(res_sec["Ticker"].tolist(), ["NVDA", "JPM"])

        # 3) Selecting 1 signal + clearing sectors (`[]`) filters by signal across all sectors
        res_sig = apply_fn(df, selected_sectors=[], selected_signals=[config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]])
        self.assertEqual(res_sig["Ticker"].tolist(), ["NVDA", "LLY"])

        # 4) Clearing both back to `[]` restores all 4 rows
        res_cleared = apply_fn(df, selected_sectors=[], selected_signals=[])
        self.assertEqual(len(res_cleared), 4)


if __name__ == "__main__":
    unittest.main()
