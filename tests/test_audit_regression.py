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
import macro_engine
import scorer
import stock_engine
import ui_styles
import universe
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
        # Verify Okabe-Ito colorblind-safe 3-shape CSS geometry (.uv-sym-buy / .uv-sym-hold / .uv-sym-sell) and Light/Dark tokens
        css = ui_styles.CUSTOM_CSS
        self.assertIn(".uv-sym", css)
        self.assertIn(".uv-sym-buy", css)
        self.assertIn(".uv-sym-hold", css)
        self.assertIn(".uv-sym-sell", css)
        self.assertIn("border-radius: 50% !important;", css)
        self.assertIn("border-radius: 2px !important;", css)
        for token in (
            "#0055D4",
            "#3B82F6",
            "#1E3A8A",
            "#DBEAFE",
            "#0284C7",
            "#38BDF8",
            "#E0F2FE",
            "#6D28D9",
            "#A78BFA",
            "#EDE9FE",
            "#FACC15",
            "#713F12",
            "#FEF9C3",
            "#475569",
            "#CBD5E1",
            "#F1F5F9",
            "#EA580C",
            "#FB923C",
            "#FFEDD5",
            "#881337",
            "#F43F5E",
            "#FFE4E6",
        ):
            self.assertIn(token, css, f"Missing expected Okabe-Ito color token in CUSTOM_CSS: {token}")

        # Ensure traffic-light green hexes are completely absent from CUSTOM_CSS
        for banned_green in ("#10B981", "#10b981", "#059669", "#D1FAE5", "#22C55E", "#22c55e"):
            self.assertNotIn(banned_green, css)

        # Verify leading emoji stripping & 3-shape HTML badge output (buy=●, hold=○, sell=■)
        pill_g = ui_styles.render_status_badge_html("🟢 Macro 안정 · 비중 100%", tone="GREEN", pill=True)
        self.assertIn("uv-status-pill uv-pill-cobalt", pill_g)
        self.assertIn("uv-sym uv-sym-buy uv-sym-cobalt", pill_g)
        self.assertNotIn("🟢", pill_g)
        self.assertIn("Macro 안정 · 비중 100%", pill_g)

        pill_y = ui_styles.render_status_badge_html("🟡 주의 (경계 강화)", tone="YELLOW", pill=True, size="sm")
        self.assertIn("uv-pill-gold", pill_y)
        self.assertIn("uv-sym-buy uv-sym-gold uv-sym-sm", pill_y)
        self.assertNotIn("🟡", pill_y)

        pill_h = ui_styles.render_status_badge_html("⚪ 보유 유지 (0% 매도)", tone="SLATE", pill=True)
        self.assertIn("uv-pill-slate", pill_h)
        self.assertIn("uv-sym-hold uv-sym-slate", pill_h)
        self.assertNotIn("⚪", pill_h)

        pill_warn = ui_styles.render_status_badge_html("⚠️ 실적 하향 주의", pill=True)
        self.assertIn("uv-pill-burgundy", pill_warn)
        self.assertIn("uv-sym-sell uv-sym-burgundy", pill_warn)
        self.assertNotIn("⚠️", pill_warn)
        self.assertNotIn("🔴", pill_warn)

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

    def test_15_phase2_hy_spread_asymmetric_healing_and_nfci_thresholds(self) -> None:
        self.assertEqual(macro_engine.MACRO_CACHE_KEY, "macro:official_3tier_v8")
        idx = pd.bdate_range("2026-09-01", periods=65)

        # 1) HY 5.8% & >= SMA20 (widening above 5.5%) -> RED
        hy_widening = pd.Series(np.concatenate([np.full(45, 4.8), np.linspace(5.2, 5.8, 20)]), index=idx)
        c_wide = macro_engine._eval_hy_spread(hy_widening)
        self.assertEqual(c_wide["risk_level"], "RED")
        self.assertFalse(c_wide["is_healing"])

        # 2) HY 5.8% & < SMA20 (peaked at 6.6% within 60D, now cooling below SMA20 ~6.25%) -> YELLOW healing + BLUE bottom
        hy_healing = pd.Series(
            np.concatenate([np.full(40, 5.0), np.full(20, 6.6), np.array([6.3, 6.1, 5.95, 5.85, 5.80])]),
            index=idx,
        )
        c_heal = macro_engine._eval_hy_spread(hy_healing)
        self.assertEqual(c_heal["risk_level"], "YELLOW")
        self.assertTrue(c_heal["is_healing"])
        self.assertIn("고점 통과 진정 국면", c_heal["status_label"])
        self.assertIn("고점 통과 진정 국면", c_heal["interpretation"])
        self.assertTrue(c_heal["is_bottom_signal"])

        # 3) HY 7.6% -> unconditional RED even if below 20D SMA (~8.2%)
        hy_extreme = pd.Series(np.concatenate([np.full(45, 8.4), np.full(19, 8.3), np.array([7.6])]), index=idx)
        c_ext = macro_engine._eval_hy_spread(hy_extreme)
        self.assertEqual(c_ext["risk_level"], "RED")

        # 4) HY < 4.50% -> GREEN; 4.50~5.50% -> YELLOW
        self.assertEqual(macro_engine._eval_hy_spread(pd.Series(np.full(25, 4.35), index=idx[:25]))["risk_level"], "GREEN")
        self.assertEqual(macro_engine._eval_hy_spread(pd.Series(np.full(25, 4.85), index=idx[:25]))["risk_level"], "YELLOW")

        # 5) NFCI post-2010 thresholds (-0.10 / +0.20) and 26W bottom (>= +0.15, -0.05 drop, < SMA4W)
        w_idx = pd.date_range("2026-01-02", periods=30, freq="W-FRI")
        self.assertEqual(macro_engine._eval_nfci(pd.Series(np.full(30, -0.25), index=w_idx))["risk_level"], "GREEN")
        self.assertEqual(macro_engine._eval_nfci(pd.Series(np.full(30, -0.05), index=w_idx))["risk_level"], "YELLOW")
        self.assertEqual(macro_engine._eval_nfci(pd.Series(np.full(30, 0.24), index=w_idx))["risk_level"], "RED")

        nfci_turn = pd.Series(np.concatenate([np.full(25, -0.15), np.array([0.22, 0.19, 0.16, 0.13, 0.11])]), index=w_idx)
        c_nf_turn = macro_engine._eval_nfci(nfci_turn)
        self.assertEqual(c_nf_turn["risk_level"], "YELLOW")
        self.assertTrue(c_nf_turn["is_bottom_signal"])

    def test_16_phase2_term_premium_sole_red_and_yellow_two_tier_split(self) -> None:
        def _card(cid: str, grp: str, rl: str = "GREEN", btm: bool = False) -> dict[str, object]:
            return {
                "id": cid,
                "group": grp,
                "name": cid,
                "display_value": "0.0",
                "risk_level": rl,
                "display_tone": rl,
                "is_bottom_signal": btm,
            }

        calm_tactical = {
            "vix": {"id": "vix", "group": "T", "name": "VIX", "display_value": "16.0", "value": 16.0, "risk_level": "GREEN", "display_tone": "GREEN", "vix_stage": 0, "vix_peaked_out": False, "is_bottom_signal": False},
            "sp500_drawdown": {"id": "sp500_drawdown", "group": "T", "name": "DD", "display_value": "-2.0%", "value": -2.0, "risk_level": "GREEN", "display_tone": "GREEN", "dd_stage": 0, "is_bottom_signal": False},
            "sp500_rsi14": {"id": "sp500_rsi14", "group": "T", "name": "RSI", "display_value": "54.0", "value": 54.0, "risk_level": "GREEN", "display_tone": "GREEN", "is_bottom_signal": False},
            "skew": {"id": "skew", "group": "T", "name": "SKEW", "display_value": "132.0", "value": 132.0, "risk_level": "GREEN", "display_tone": "GREEN", "is_bottom_signal": False},
        }

        # 1) Term Premium >= 1.0% sole RED (HY & MOVE GREEN, Group B RED < 2) -> YELLOW (STRICT, 0.60), NOT RED(0.0)
        md_tp_sole = {
            "hy_spread": _card("hy_spread", "A", "GREEN"),
            "move": _card("move", "A", "GREEN"),
            "term_premium_10y": _card("term_premium_10y", "A", "RED"),
            "nfci": _card("nfci", "B", "GREEN"),
            "sahm": _card("sahm", "B", "GREEN"),
            "inflation_cross": _card("inflation_cross", "B", "YELLOW"),
        }
        res_tp = macro_engine.evaluate_priority_tree(md_tp_sole, calm_tactical)
        self.assertEqual(res_tp["macro_status"], "YELLOW")
        self.assertEqual(res_tp["macro_caution_tier"], "STRICT")
        self.assertEqual(res_tp["tactical_action"], "NORMAL_HOLD")
        self.assertAlmostEqual(res_tp["position_scale"], 0.60)
        badges_tp = macro_engine.resolve_tier_header_badges(res_tp)
        self.assertIn("Macro 복합 주의 · 비중 60%", badges_tp["tier1_header_badge"])

        # Also verify 21D change >= +0.40%p adds "단기 금리 급등 주의"
        tp_idx = pd.bdate_range("2026-11-01", periods=25)
        tp_surge = pd.Series(np.concatenate([np.full(5, 0.35), np.linspace(0.40, 0.85, 20)]), index=tp_idx)
        tp_card = macro_engine._eval_term_premium_10y(tp_surge)
        self.assertTrue(tp_card["is_rate_surge_21d"])
        self.assertIn("단기 금리 급등 주의", tp_card["interpretation"])

        # 2) Mild YELLOW (0.85): e.g. PPI > CPI alone (Group A all GREEN, Group B 1 YELLOW)
        md_mild = {
            "hy_spread": _card("hy_spread", "A", "GREEN"),
            "move": _card("move", "A", "GREEN"),
            "term_premium_10y": _card("term_premium_10y", "A", "GREEN"),
            "nfci": _card("nfci", "B", "GREEN"),
            "sahm": _card("sahm", "B", "GREEN"),
            "inflation_cross": _card("inflation_cross", "B", "YELLOW"),
        }
        res_mild = macro_engine.evaluate_priority_tree(md_mild, calm_tactical)
        self.assertEqual(res_mild["macro_status"], "YELLOW")
        self.assertEqual(res_mild["macro_caution_tier"], "MILD")
        self.assertAlmostEqual(res_mild["position_scale"], 0.85)
        self.assertIn("Macro 경미 주의 · 비중 85%", macro_engine.resolve_tier_header_badges(res_mild)["tier1_header_badge"])

        # Mild YELLOW triggers BUY_STEP_1 at VIX = 21.5 (scale 1.00), whereas Strict YELLOW triggers BUY_STEP_1 * 0.75 = 0.75 (no Step-1 skip)
        vix21_tactical = dict(
            calm_tactical,
            vix=dict(calm_tactical["vix"], value=21.5, vix_stage=1),
        )
        res_mild_vix21 = macro_engine.evaluate_priority_tree(md_mild, vix21_tactical)
        self.assertEqual(res_mild_vix21["tactical_action"], "BUY_STEP_1")
        self.assertAlmostEqual(res_mild_vix21["position_scale"], 1.00)

        md_strict_ab = dict(md_mild, move=_card("move", "A", "YELLOW"))  # Group A 1 YELLOW + Group B 1 YELLOW -> STRICT
        res_strict_vix21 = macro_engine.evaluate_priority_tree(md_strict_ab, vix21_tactical)
        self.assertEqual(res_strict_vix21["macro_caution_tier"], "STRICT")
        self.assertEqual(res_strict_vix21["tactical_action"], "BUY_STEP_1")
        self.assertAlmostEqual(res_strict_vix21["position_scale"], 0.75)

    def test_17_phase2_bottom_scout_two_stage_and_overheated_split_with_short_timing(self) -> None:
        def _card(cid: str, grp: str, rl: str = "GREEN", btm: bool = False) -> dict[str, object]:
            return {
                "id": cid,
                "group": grp,
                "name": cid,
                "display_value": "0.0",
                "risk_level": rl,
                "display_tone": rl,
                "is_bottom_signal": btm,
            }

        # 1) Early Bottom Scout (`EARLY_30`, 0.30): Macro RED, macro_bottom_turn=False, DD <= -18.5%, Group A bottom >= 1
        md_red_early = {
            "hy_spread": _card("hy_spread", "A", "RED", btm=False),
            "move": _card("move", "A", "YELLOW", btm=True),  # 1 daily Group-A bottom signal
            "term_premium_10y": _card("term_premium_10y", "A", "GREEN", btm=False),
            "nfci": _card("nfci", "B", "YELLOW", btm=False),
            "sahm": _card("sahm", "B", "GREEN", btm=False),
            "inflation_cross": _card("inflation_cross", "B", "YELLOW", btm=False),
        }
        tc_deep = {
            "vix": {"id": "vix", "group": "T", "name": "VIX", "display_value": "31.0", "value": 31.0, "risk_level": "RED", "display_tone": "BLUE", "vix_stage": 3, "vix_peaked_out": False, "is_bottom_signal": True},
            "sp500_drawdown": {"id": "sp500_drawdown", "group": "T", "name": "DD", "display_value": "-19.2%", "value": -19.2, "risk_level": "YELLOW", "display_tone": "BLUE", "dd_stage": 2, "is_bottom_signal": True},
            "sp500_rsi14": {"id": "sp500_rsi14", "group": "T", "name": "RSI", "display_value": "28.0", "value": 28.0, "risk_level": "GREEN", "display_tone": "BLUE", "is_bottom_signal": True},
            "skew": {"id": "skew", "group": "T", "name": "SKEW", "display_value": "120.0", "value": 120.0, "risk_level": "GREEN", "display_tone": "GREEN", "is_bottom_signal": False},
        }
        res_early = macro_engine.evaluate_priority_tree(md_red_early, tc_deep)
        self.assertEqual(res_early["macro_status"], "RED")
        self.assertFalse(res_early["macro_bottom_turn"])
        self.assertEqual(res_early["tactical_action"], "BOTTOM_SCOUT")
        self.assertEqual(res_early["bottom_scout_mode"], "EARLY")
        self.assertAlmostEqual(res_early["position_scale"], 0.60)
        b_early = macro_engine.resolve_tier_header_badges(res_early)
        self.assertIn("선행 바닥 정찰", b_early["tier1_turn_badge"])
        self.assertIn("60%", b_early["tier2_header_badge"])

        # 2) Confirmed Bottom Scout (`CONFIRMED`, 1.00): Macro RED + macro_bottom_turn=True (Group B bottoms >= 2)
        md_red_conf = dict(
            md_red_early,
            sahm=_card("sahm", "B", "RED", btm=True),
            inflation_cross=_card("inflation_cross", "B", "YELLOW", btm=True),
        )
        res_conf = macro_engine.evaluate_priority_tree(md_red_conf, tc_deep)
        self.assertTrue(res_conf["macro_bottom_turn"])
        self.assertEqual(res_conf["tactical_action"], "BOTTOM_SCOUT")
        self.assertEqual(res_conf["bottom_scout_mode"], "CONFIRMED")
        self.assertAlmostEqual(res_conf["position_scale"], 1.00)
        b_conf = macro_engine.resolve_tier_header_badges(res_conf)
        self.assertIn("매크로 바닥 전환", b_conf["tier1_turn_badge"])
        self.assertIn("100%", b_conf["tier2_header_badge"])

        # 3) OVERHEATED_CAUTION split: RSI >= 75 -> 0.0 (blocks short-term timing) vs SKEW-only -> 0.40 (does NOT block)
        md_green = {k: _card(k, "A" if k in ("hy_spread", "move", "term_premium_10y") else "B", "GREEN") for k in md_red_early}
        tc_rsi_lock = {
            "vix": {"id": "vix", "group": "T", "name": "VIX", "display_value": "13.5", "value": 13.5, "risk_level": "GREEN", "display_tone": "GREEN", "vix_stage": 0, "vix_peaked_out": False, "is_bottom_signal": False},
            "sp500_drawdown": {"id": "sp500_drawdown", "group": "T", "name": "DD", "display_value": "-0.5%", "value": -0.5, "risk_level": "GREEN", "display_tone": "GREEN", "dd_stage": 0, "is_bottom_signal": False},
            "sp500_rsi14": {"id": "sp500_rsi14", "group": "T", "name": "RSI", "display_value": "76.4", "value": 76.4, "risk_level": "ORANGE", "display_tone": "ORANGE", "is_bottom_signal": False},
            "skew": {"id": "skew", "group": "T", "name": "SKEW", "display_value": "155.0", "value": 155.0, "risk_level": "ORANGE", "display_tone": "ORANGE", "is_bottom_signal": False},
        }
        res_rsi = macro_engine.evaluate_priority_tree(md_green, tc_rsi_lock)
        self.assertEqual(res_rsi["tactical_action"], "OVERHEATED_CAUTION")
        self.assertEqual(res_rsi["overheated_submode"], "RSI_LOCK")
        self.assertAlmostEqual(res_rsi["position_scale"], 0.0)
        self.assertIn("단기 과열(RSI) · 매수 보류 (0%)", macro_engine.resolve_tier_header_badges(res_rsi)["tier2_header_badge"])

        tc_skew_only = dict(
            tc_rsi_lock,
            sp500_rsi14={"id": "sp500_rsi14", "group": "T", "name": "RSI", "display_value": "58.0", "value": 58.0, "risk_level": "GREEN", "display_tone": "GREEN", "is_bottom_signal": False},
        )
        res_skew = macro_engine.evaluate_priority_tree(md_green, tc_skew_only)
        self.assertEqual(res_skew["tactical_action"], "OVERHEATED_CAUTION")
        self.assertEqual(res_skew["overheated_submode"], "SKEW_PARTIAL")
        self.assertAlmostEqual(res_skew["position_scale"], 0.40)
        self.assertIn("옵션 SKEW 경계 · 목표가 종목만 40%", macro_engine.resolve_tier_header_badges(res_skew)["tier2_header_badge"])

        # Verify evaluate_short_term_timing blocking behavior:
        # RSI_LOCK (0.0) -> TOP_ALERT_HOLD (`⛔`), whereas SKEW_PARTIAL (0.40) & EARLY (0.60) -> NOT blocked + budget cap note
        rebound_prices = pd.DataFrame(
            {
                "Open": np.concatenate([np.linspace(110, 95, 35), np.array([95.5, 96.0, 96.5, 97.5, 99.0])]),
                "High": np.concatenate([np.linspace(111, 96, 35), np.array([96.5, 97.0, 97.5, 98.5, 100.0])]),
                "Low": np.concatenate([np.linspace(109, 94, 35), np.array([94.5, 95.0, 95.5, 96.5, 98.0])]),
                "Close": np.concatenate([np.linspace(110, 95, 35), np.array([95.2, 95.8, 96.4, 97.8, 99.5])]),
                "Volume": np.full(40, 1_200_000),
            },
            index=pd.bdate_range("2026-10-01", periods=40),
        )
        sb_stock = {
            "Ticker": "MSFT",
            "Close": 99.5,
            "Target_SMA200": 108.0,
            "SMA_200_diff_pct": -7.87,
            "BB40_pct_b": 0.12,
            "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"],
            "Is_Earnings_Warning": False,
        }

        st_rsi_block = stock_engine.evaluate_short_term_timing(price_df=rebound_prices, stock_row=sb_stock, macro_dash=res_rsi)
        self.assertEqual(st_rsi_block["code"], "TOP_ALERT_HOLD")

        st_skew_open = stock_engine.evaluate_short_term_timing(price_df=rebound_prices, stock_row=sb_stock, macro_dash=res_skew)
        self.assertNotEqual(st_skew_open["code"], "TOP_ALERT_HOLD")
        self.assertIn("현재 시장 제한 예산(40%) 한도 내 대응", st_skew_open["verdict_message"])

        st_early_open = stock_engine.evaluate_short_term_timing(price_df=rebound_prices, stock_row=sb_stock, macro_dash=res_early)
        self.assertNotEqual(st_early_open["code"], "TOP_ALERT_HOLD")
        self.assertIn("현재 시장 제한 예산(60%) 한도 내 대응", st_early_open["verdict_message"])

        # Also check Gemini AI prompt carries Phase 4 context accurately
        ai_prompt_skew = ai_analyst._build_analyst_prompt(sb_stock, [], macro_context=res_skew, short_term_timing=st_skew_open)
        self.assertIn("옵션 SKEW 단독 경계", ai_prompt_skew)
        self.assertIn("40%", ai_prompt_skew)

    def test_18_premarket_vix_future_date_filtering(self) -> None:
        gspc_dates = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"])
        vix_dates_premarket = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28"])

        raw_pre = {
            "^GSPC": pd.Series([7318.07, 7378.44, 7430.93], index=gspc_dates),
            "^VIX": pd.Series([17.35, 15.68, 14.82, 17.05], index=vix_dates_premarket),
            "^MOVE": pd.Series([86.89, 85.05, 82.73], index=gspc_dates),
            "^SKEW": pd.Series([152.34, 154.80, 152.37], index=gspc_dates),
        }
        aligned_pre = macro_engine._align_yf_series_map_to_gspc(raw_pre)
        self.assertEqual(str(aligned_pre["^VIX"].index[-1].date()), "2026-12-24")
        self.assertAlmostEqual(float(aligned_pre["^VIX"].iloc[-1]), 14.82)

        # Once regular US trading opens on 2026-12-28, ^GSPC also has 2026-12-28 -> intraday VIX 17.05 is preserved
        gspc_open_dates = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28"])
        raw_open = dict(raw_pre, **{"^GSPC": pd.Series([7318.07, 7378.44, 7430.93, 7412.10], index=gspc_open_dates)})
        aligned_open = macro_engine._align_yf_series_map_to_gspc(raw_open)
        self.assertEqual(str(aligned_open["^VIX"].index[-1].date()), "2026-12-28")
        self.assertAlmostEqual(float(aligned_open["^VIX"].iloc[-1]), 17.05)

    def test_19_derating_caution_5y_multiple_cap_and_weight_invariance(self) -> None:
        # Standard Track: 5Y PER discount +35% (>=15%), forward growth 5.0% (<8%), past growth 16.0% (halved) & 1Y PER 18x vs 5Y 28x (-35.7%)
        derating_std = {
            "Ticker": "LEGACY_STD",
            "Company": "Legacy Growth Corp",
            "Sector": "Technology",
            "Industry": "Software - Infrastructure",
            "Close": 110.0,
            "Gross_Margin_Pct": 68.0,
            "Oper_Margin_Pct": 24.0,
            "Profit_Margin_Pct": 18.0,
            "ROIC_Pct": 16.0,
            "ROE_Pct": 20.0,
            "Rev_YoY_Pct": 4.0,
            "GM_YoY_Diff_Pct": 0.1,
            "OM_YoY_Diff_Pct": 0.1,
            "TTM_FCF_B": 8.5,
            "EBITDA_YoY_Pct": 4.5,
            "FCF_YoY_Pct": 5.0,
            "EPS_Next_5Y_Pct": 5.0,
            "EPS_Next_Y_Pct": 4.8,
            "Hist_Growth_CAGR_Pct": 16.0,
            "LT_Debt_Eq": 0.35,
            "Debt_Eq": 0.55,
            "Quick_Ratio": 1.4,
            "Net_Debt_B": -2.0,
            "Shares_3Y_Change_Pct": -3.2,
            "Current_PER": 18.2,
            "Fwd_PER": 17.3,
            "Fwd_PEG": 3.46,
            "PER_5Y_Median": 28.0,
            "PER_1Y_Median": 18.0,
            "PER_5Y_Discount_Pct": 35.0,
            "PER_1Y_Discount_Pct": -1.1,
            "Current_EV_EBITDA": 11.5,
            "EV_EBITDA_5Y_Median": 19.0,
            "EV_EBITDA_5Y_Discount_Pct": 39.5,
            "Current_PFCF": 16.5,
            "PFCF_5Y_Median": 24.0,
            "PFCF_5Y_Discount_Pct": 31.2,
            "SMA_200": 118.0,
            "SMA_200_diff_pct": -6.78,
            "BB40_lower": 105.0,
            "BB40_upper": 125.0,
            "BB40_pct_b": 0.25,
        }
        # Pure Financial Track derating stock: 5Y PER discount +30%, 5Y PBR discount +32%, growth 4.5% vs past 13%, 1Y PER -28% vs 5Y
        derating_fin = {
            "Ticker": "USB",
            "Company": "Regional Bank Corp",
            "Sector": "Financial",
            "Industry": "Banks - Regional",
            "Close": 42.0,
            "ROE_Pct": 13.0,
            "ROA_Pct": 1.05,
            "Profit_Margin_Pct": 22.0,
            "Rev_YoY_Pct": 3.0,
            "NI_YoY_Pct": 3.5,
            "NM_YoY_Diff_Pct": 0.1,
            "EPS_Next_5Y_Pct": 4.5,
            "EPS_Next_Y_Pct": 4.0,
            "Hist_Growth_CAGR_Pct": 13.0,
            "Shares_3Y_Change_Pct": -1.5,
            "Dividend_Pct": 3.8,
            "Current_PER": 9.8,
            "Fwd_PER": 9.4,
            "Fwd_PEG": 2.09,
            "PER_5Y_Median": 14.0,
            "PER_1Y_Median": 10.0,
            "PER_5Y_Discount_Pct": 30.0,
            "PER_1Y_Discount_Pct": 2.0,
            "Current_PBR": 1.02,
            "PBR_5Y_Median": 1.50,
            "PBR_1Y_Median": 1.05,
            "PBR_5Y_Discount_Pct": 32.0,
            "PBR_1Y_Discount_Pct": 2.9,
            "SMA_200": 44.0,
            "SMA_200_diff_pct": -4.55,
            "BB40_lower": 40.0,
            "BB40_upper": 46.0,
            "BB40_pct_b": 0.33,
        }
        # Counterpart without derating (same discounts, but healthy 14% forward growth)
        healthy_std = dict(derating_std, Ticker="HEALTHY_STD", EPS_Next_5Y_Pct=14.0, EPS_Next_Y_Pct=14.0)

        df_in = pd.DataFrame([derating_std, derating_fin, healthy_std])
        scored = scorer.score_universe(df_in)
        by_sym = {r["Ticker"]: r for _, r in scored.iterrows()}

        r_std = by_sym["LEGACY_STD"]
        r_fin = by_sym["USB"]
        r_ok = by_sym["HEALTHY_STD"]

        self.assertEqual(r_std["Valuation_Regime"], "DERATING_CAUTION")
        self.assertEqual(r_std["Valuation_Regime_Label"], "성장 둔화 · 멀티플 재조정 주의")
        self.assertAlmostEqual(r_std["Score_Details"]["valuation"]["per_5y_discount"], 4.80, places=2)
        self.assertAlmostEqual(r_std["Score_Details"]["valuation"]["ev_ebitda_5y_discount"], 6.00, places=2)

        # Uncapped healthy peer gets full 8.0 and 10.0 on 5Y multiples; P/FCF & 1Y PER stay identical
        self.assertEqual(r_ok["Valuation_Regime"], "NORMAL")
        self.assertAlmostEqual(r_ok["Score_Details"]["valuation"]["per_5y_discount"], 8.00, places=2)
        self.assertAlmostEqual(r_ok["Score_Details"]["valuation"]["ev_ebitda_5y_discount"], 10.00, places=2)
        self.assertAlmostEqual(
            r_std["Score_Details"]["valuation"]["per_1y_discount"],
            r_ok["Score_Details"]["valuation"]["per_1y_discount"],
            places=2,
        )
        self.assertAlmostEqual(
            r_std["Score_Details"]["valuation"]["pfcf_and_bonus"],
            r_ok["Score_Details"]["valuation"]["pfcf_and_bonus"],
            places=2,
        )

        # Pure Financial Track 60% cap: 5Y PER max 4.80 + 1Y PER, 5Y PBR max 7.20 + 1Y PBR
        self.assertEqual(r_fin["Valuation_Regime"], "DERATING_CAUTION")
        p1_expected = scorer._score_discount_vs_median(derating_fin["PER_1Y_Discount_Pct"], 4.0)
        b1_expected = scorer._score_discount_vs_median(derating_fin["PBR_1Y_Discount_Pct"], 4.0)
        self.assertAlmostEqual(r_fin["Score_Details"]["valuation"]["per_5y_1y_discount"], round(4.80 + p1_expected, 2), places=2)
        self.assertAlmostEqual(r_fin["Score_Details"]["valuation"]["pbr_5y_discount"], round(7.20 + b1_expected, 2), places=2)

        # Fundamental_Score invariance & Total_Score == Q + V + T == sum(Score_Breakdown) under custom weights
        base_funds = dict(zip(scored["Ticker"], scored["Fundamental_Score"]))
        for weights in (
            {"quality": 40, "valuation": 40, "timing": 20},
            {"quality": 60, "valuation": 20, "timing": 20},
            {"quality": 25, "valuation": 55, "timing": 20},
            {"quality": 50, "valuation": 50, "timing": 0},
        ):
            w_df = scorer.score_universe(df_in, custom_weights=weights)
            self.assertEqual(base_funds, dict(zip(w_df["Ticker"], w_df["Fundamental_Score"])))
            for _, wr in w_df.iterrows():
                tot = round(float(wr["Total_Score"]), 2)
                cat_sum = round(float(wr["Quality_Score"]) + float(wr["Valuation_Score"]) + float(wr["Timing_Score"]), 2)
                bd_sum = round(sum(float(it["score"]) for it in wr["Score_Breakdown"]), 2)
                self.assertAlmostEqual(tot, cat_sum, places=2)
                self.assertAlmostEqual(tot, bd_sum, places=2)

        # Conservative 1Y Median PER target price reference check
        cons_mock = {
            "can_estimate_price": True,
            "raw_per_5y_median": 28.0,
            "periods": [
                {"period": "FY1", "period_key": "0y", "eps_usd": 6.50},
                {"period": "FY2", "period_key": "+1y", "eps_usd": 7.00},
            ],
        }
        c1y = stock_engine.compute_conservative_1y_target(cons_mock, r_std)
        self.assertTrue(c1y["show"])
        self.assertAlmostEqual(c1y["fy1_price"], 117.00, places=2)
        self.assertAlmostEqual(c1y["fy2_price"], 126.00, places=2)
        self.assertIn("보수적 참고 예상 주가 (최근 1년 중앙 PER 18.0x 적용 시", c1y["summary_text"])

    def test_20_rerating_growth_overvalued_exemption_vs_hot_stocks(self) -> None:
        # Quality compounder: moderate 5Y PER premium (-22%), Quality_Raw >= 30, PEG 1.18 <= 1.35, BB40_pct_b 0.58 < 0.85
        rerating_leader = {
            "Ticker": "META_LIKE",
            "Company": "Rerating Compounder Inc",
            "Sector": "Communication Services",
            "Industry": "Internet Content & Information",
            "Close": 580.0,
            "Gross_Margin_Pct": 81.0,
            "Oper_Margin_Pct": 41.0,
            "OM_5Y_Mean_Pct": 33.5,
            "Profit_Margin_Pct": 35.0,
            "ROIC_Pct": 28.0,
            "ROE_Pct": 34.0,
            "Rev_YoY_Pct": 19.0,
            "GM_YoY_Diff_Pct": 1.2,
            "OM_YoY_Diff_Pct": 3.5,
            "TTM_FCF_B": 52.0,
            "EBITDA_YoY_Pct": 24.0,
            "FCF_YoY_Pct": 22.0,
            "EPS_Next_5Y_Pct": 20.5,
            "EPS_Next_Y_Pct": 19.5,
            "LT_Debt_Eq": 0.22,
            "Debt_Eq": 0.25,
            "Quick_Ratio": 2.4,
            "Net_Debt_B": -35.0,
            "Shares_3Y_Change_Pct": -4.5,
            "Current_PER": 26.8,
            "Fwd_PER": 23.0,
            "Fwd_PEG": 1.18,
            "PER_5Y_Median": 22.0,
            "PER_1Y_Median": 25.0,
            "PER_5Y_Discount_Pct": -21.8,
            "PER_1Y_Discount_Pct": -7.2,
            "Current_EV_EBITDA": 16.5,
            "EV_EBITDA_5Y_Median": 14.0,
            "EV_EBITDA_5Y_Discount_Pct": -17.9,
            "Current_PFCF": 27.0,
            "PFCF_5Y_Median": 23.5,
            "PFCF_5Y_Discount_Pct": -14.9,
            "SMA_200": 515.0,
            "SMA_200_diff_pct": 12.6,
            "BB40_lower": 530.0,
            "BB40_upper": 616.0,
            "BB40_pct_b": 0.58,
        }
        # Extreme 5Y premium (-52.5% < -35%) + BB upper breakout (1.01 >= 0.85) -> must stay OVERVALUED_HOT
        avgo_hot = dict(
            rerating_leader,
            Ticker="AVGO_HOT",
            PER_5Y_Discount_Pct=-52.5,
            EV_EBITDA_5Y_Discount_Pct=-42.0,
            SMA_200_diff_pct=24.0,
            BB40_pct_b=1.01,
        )
        # Moderate 5Y premium (-22%), high quality & low PEG, BUT short-term BB40_pct_b = 0.90 >= 0.85 -> must stay OVERVALUED_HOT
        bb_hot = dict(
            rerating_leader,
            Ticker="BB_HOT",
            BB40_pct_b=0.90,
        )
        # Filler Top 5 undervalued peers so META_LIKE is evaluated as a non-Top-5 HOLD stock in classify_bento_bucket
        fillers = [
            dict(
                rerating_leader,
                Ticker=f"VAL_{i}",
                PER_5Y_Discount_Pct=24.0 + i,
                PER_1Y_Discount_Pct=15.0,
                EV_EBITDA_5Y_Discount_Pct=22.0 + i,
                PFCF_5Y_Discount_Pct=20.0,
                SMA_200_diff_pct=3.0,
                BB40_pct_b=0.45,
            )
            for i in range(6)
        ]

        sdf = scorer.score_universe(pd.DataFrame([rerating_leader, avgo_hot, bb_hot, *fillers]))
        rmap = {r["Ticker"]: r for _, r in sdf.iterrows()}

        r_meta = rmap["META_LIKE"]
        self.assertGreaterEqual(float(r_meta["Quality_Raw"]), 30.0)
        self.assertEqual(r_meta["Valuation_Regime"], "RERATING_GROWTH")
        self.assertEqual(r_meta["Valuation_Regime_Label"], "이익 고성장 · 멀티플 재평가")
        self.assertNotEqual(r_meta["Action_Signal"], config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"])
        expected_bucket = "QUALITY_WATCH" if float(r_meta["Fundamental_Score"]) >= 55.0 else "NEUTRAL_HOLD"
        self.assertEqual(r_meta["Bento_Bucket"], expected_bucket)

        # Both extreme 5Y premium and short-term BB overheat remain strictly OVERVALUED_HOT
        self.assertNotEqual(rmap["AVGO_HOT"]["Valuation_Regime"], "RERATING_GROWTH")
        self.assertEqual(rmap["AVGO_HOT"]["Bento_Bucket"], "OVERVALUED_HOT")
        self.assertNotEqual(rmap["BB_HOT"]["Valuation_Regime"], "RERATING_GROWTH")
        self.assertEqual(rmap["BB_HOT"]["Bento_Bucket"], "OVERVALUED_HOT")

        # Also check direct classify_bento_bucket when Fundamental_Score < 55 on a RERATING_GROWTH row -> NEUTRAL_HOLD
        rerating_mid = dict(r_meta.to_dict(), Fundamental_Score=53.0, Action_Signal=config.ACTION_SIGNAL_LABELS["HOLD"])
        self.assertEqual(scorer.classify_bento_bucket(rerating_mid), "NEUTRAL_HOLD")

    def test_21_idiosyncratic_shock_isolated_crash_vs_market_selloff(self) -> None:
        dates = pd.bdate_range("2026-11-02", periods=20)
        # Calm S&P 500: ~ -0.5% over last 5 trading days, +0.4% over last 10 trading days
        sp_calm = pd.DataFrame(
            {"Close": np.concatenate([np.linspace(5950, 6025, 15), np.array([6020, 6015, 6010, 6005, 5995])])},
            index=dates,
        )
        # Stock drops -10.0% in 5 trading days (100 -> 90) while S&P 500 is -0.5% (rel = -9.5%p <= -6.0%p)
        stock_crash_5d = pd.DataFrame(
            {"Close": np.concatenate([np.full(15, 100.0), np.array([98.0, 96.0, 94.0, 92.0, 90.0])])},
            index=dates,
        )
        res_iso5 = stock_engine.compute_idiosyncratic_shock(stock_crash_5d, sp_calm)
        self.assertTrue(res_iso5["idiosyncratic_shock"])
        self.assertLessEqual(res_iso5["ret_5d_pct"], -8.0)
        self.assertLessEqual(res_iso5["rel_5d_pct"], -6.0)
        self.assertIn("5거래일", res_iso5["summary"])

        # Stock drops -13.0% over 10 trading days (100 -> 87), only -5.4% in last 5 days (92 -> 87), while S&P is calm
        stock_crash_10d = pd.DataFrame(
            {"Close": np.concatenate([np.full(10, 100.0), np.linspace(98.5, 92.0, 5), np.array([91.0, 90.0, 89.0, 88.0, 87.0])])},
            index=dates,
        )
        res_iso10 = stock_engine.compute_idiosyncratic_shock(stock_crash_10d, sp_calm)
        self.assertTrue(res_iso10["idiosyncratic_shock"])
        self.assertLessEqual(res_iso10["ret_10d_pct"], -12.0)
        self.assertLessEqual(res_iso10["rel_10d_pct"], -9.0)
        self.assertIn("10거래일", res_iso10["summary"])

        # Market-wide selloff: Stock -9.0% in 5D & -10.5% in 10D, S&P 500 -6.0% in 5D & -7.5% in 10D (rel = -3.0%p > -6.0%p)
        sp_selloff = pd.DataFrame(
            {"Close": np.concatenate([np.full(10, 6000.0), np.linspace(5960, 5898, 5), np.array([5820, 5740, 5660, 5600, 5544])])},
            index=dates,
        )
        stock_with_mkt = pd.DataFrame(
            {"Close": np.concatenate([np.full(10, 100.0), np.linspace(99.5, 98.35, 5), np.array([96.5, 94.5, 92.5, 91.0, 89.5])])},
            index=dates,
        )
        res_mkt = stock_engine.compute_idiosyncratic_shock(stock_with_mkt, sp_selloff)
        self.assertFalse(res_mkt["idiosyncratic_shock"])
        self.assertEqual(res_mkt["summary"], "")

    def test_22_top5_sector_concentration_and_diversified_toggle(self) -> None:
        hold_lbl = config.ACTION_SIGNAL_LABELS["HOLD"]
        top5_lbl = config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]
        warn_lbl = config.ACTION_SIGNAL_LABELS["WARNING"]

        mock_scored = pd.DataFrame(
            [
                {"Ticker": "TECH1", "Sector": "Technology", "Fundamental_Score": 69.0, "Total_Score": 77.0, "Is_Earnings_Warning": False, "Action_Signal": top5_lbl},
                {"Ticker": "TECH2", "Sector": "Technology", "Fundamental_Score": 67.5, "Total_Score": 75.0, "Is_Earnings_Warning": False, "Action_Signal": top5_lbl},
                {"Ticker": "TECH3", "Sector": "Technology", "Fundamental_Score": 66.0, "Total_Score": 73.5, "Is_Earnings_Warning": False, "Action_Signal": top5_lbl},
                {"Ticker": "TECH4", "Sector": "Technology", "Fundamental_Score": 64.5, "Total_Score": 72.0, "Is_Earnings_Warning": False, "Action_Signal": top5_lbl},
                {"Ticker": "HLTH1", "Sector": "Healthcare", "Fundamental_Score": 63.0, "Total_Score": 71.0, "Is_Earnings_Warning": False, "Action_Signal": top5_lbl},
                {"Ticker": "TRAP1", "Sector": "Consumer Defensive", "Fundamental_Score": 62.5, "Total_Score": 70.5, "Is_Earnings_Warning": True, "Action_Signal": warn_lbl},
                {"Ticker": "HLTH2", "Sector": "Healthcare", "Fundamental_Score": 61.0, "Total_Score": 69.0, "Is_Earnings_Warning": False, "Action_Signal": hold_lbl},
                {"Ticker": "HLTH3", "Sector": "Healthcare", "Fundamental_Score": 60.0, "Total_Score": 68.0, "Is_Earnings_Warning": False, "Action_Signal": hold_lbl},
                {"Ticker": "FIN1", "Sector": "Financial", "Fundamental_Score": 58.5, "Total_Score": 66.5, "Is_Earnings_Warning": False, "Action_Signal": hold_lbl},
                {"Ticker": "IND1", "Sector": "Industrials", "Fundamental_Score": 54.0, "Total_Score": 62.0, "Is_Earnings_Warning": False, "Action_Signal": hold_lbl},
            ]
        )

        raw_top5 = scorer.select_top_watchlist_stocks(mock_scored, top_n=5, diversify_sectors=False)
        self.assertEqual(raw_top5["Ticker"].tolist(), ["TECH1", "TECH2", "TECH3", "TECH4", "HLTH1"])
        conc_raw = scorer.detect_sector_concentration(raw_top5)
        self.assertTrue(conc_raw["is_concentrated"])
        self.assertEqual(conc_raw["badge_text"], "섹터 편중 알림 · Technology 4/5종목")

        div_top5 = scorer.select_top_watchlist_stocks(mock_scored, top_n=5, diversify_sectors=True, max_per_sector=2)
        self.assertEqual(div_top5["Ticker"].tolist(), ["TECH1", "TECH2", "HLTH1", "HLTH2", "FIN1"])
        self.assertNotIn("TRAP1", div_top5["Ticker"].tolist())
        self.assertLessEqual(int(div_top5["Sector"].value_counts().max()), 2)
        self.assertFalse(scorer.detect_sector_concentration(div_top5)["is_concentrated"])

    def test_23_ai_analyst_v7_contrarian_prompt_and_phase3_fields(self) -> None:
        self.assertEqual(ai_analyst.AI_CACHE_PREFIX, "ai_report:v8:")
        self.assertEqual(ai_analyst.get_ai_report_cache_key("msft"), "ai_report:v8:MSFT")

        sample_stock = {
            "Ticker": "NKE",
            "Company": "NIKE, Inc.",
            "Sector": "Consumer Cyclical",
            "Industry": "Footwear & Accessories",
            "Track": "Standard",
            "Total_Score": 64.2,
            "Quality_Score": 28.0,
            "Valuation_Score": 24.2,
            "Timing_Score": 12.0,
            "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"],
            "Close": 72.5,
            "YTD_Return_Pct": -24.5,
            "High_52W_Drawdown_Pct": -36.0,
            "Target_SMA200": 84.0,
            "SMA_200_diff_pct": -13.7,
            "Target_BB40_Lower": 74.0,
            "BB40_pct_b": -0.05,
            "Current_PER": 19.5,
            "Fwd_PER": 20.1,
            "Fwd_PEG": 3.2,
            "PER_5Y_Median": 31.0,
            "PER_1Y_Median": 21.0,
            "PER_5Y_Discount_Pct": 37.1,
            "PER_1Y_Discount_Pct": 7.1,
            "Valuation_Regime": "DERATING_CAUTION",
            "Valuation_Regime_Label": "성장 둔화 · 멀티플 재조정 주의",
            "Valuation_Regime_Reason": "예상 EPS 성장률 둔화 및 1년 중앙값 PER 하락으로 5Y 배점 60% 상한 적용",
            "Idiosyncratic_Shock": True,
            "Idiosyncratic_Shock_Summary": "5거래일 -10.4% (S&P 500 대비 -9.1%p)",
        }
        mock_est = {
            "available": True,
            "verdict_30d": {"delta_price_pct": -12.0, "delta_eps_display": "-1.2%", "label": "추정치 견조 · 주가 눌림"},
            "verdict_90d": {"delta_price_pct": -18.0, "delta_eps_display": "-2.0%", "label": "주가 · 추정치 완만한 조정"},
            "revisions_summary": {"up30": 4, "down30": 5, "tot30": 9, "down_ratio_pct_str": "56%"},
            "consensus_target": {
                "can_estimate_price": True,
                "raw_per_5y_median": 31.0,
                "periods": [
                    {"period": "FY1", "period_key": "0y", "eps_usd": 3.50},
                    {"period": "FY2", "period_key": "+1y", "eps_usd": 3.90},
                ],
            },
        }
        prompt = ai_analyst._build_analyst_prompt(sample_stock, [], estimate_revision=mock_est)

        self.assertIn("뉴스의 부정적 어조를 그대로 따라가 기계적인 '관망/보류' 결론을 내리지 말 것", prompt)
        self.assertIn("[비관 근거:", prompt)
        self.assertIn("[역발상·선반영 근거:", prompt)
        self.assertIn("성장 둔화 · 멀티플 재조정 주의", prompt)
        self.assertIn("보수적 참고 예상 주가 (최근 1년 중앙 PER 21.0x 적용 시", prompt)
        self.assertIn("단독 급락 · 악재 확인 우선", prompt)
        self.assertNotIn("DERATING_CAUTION", prompt)
        self.assertNotIn("Idiosyncratic_Shock", prompt)

    def test_24_all_modules_config_imports_exist_in_config(self) -> None:
        """Verify 100% of symbols imported via `from config import (...)` across all modules exist in `config.py`."""
        target_files = [
            "macro_engine.py",
            "stock_engine.py",
            "scorer.py",
            "ai_analyst.py",
            "watchlist_store.py",
            "universe.py",
            "db_cache.py",
            "app.py",
        ]
        config_exports = set(dir(config))
        missing: list[tuple[str, str]] = []

        for fname in target_files:
            fpath = ROOT / fname
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "config":
                    for alias in node.names:
                        if alias.name not in config_exports:
                            missing.append((fname, alias.name))

        self.assertEqual(missing, [], f"Missing `from config import` symbols: {missing}")

    def test_25_dependency_ordered_mtime_hot_reload_recovers_stale_config(self) -> None:
        """Verify `sync_project_modules_on_change` reloads `config` first on mtime change and skips normal UI reruns."""
        import importlib
        import sys
        import types
        from unittest.mock import patch

        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")

        # 1) Verify AST ordering in app.py: `sync_project_modules_on_change()` runs BEFORE any local `from <mod> import`
        local_mod_set = {
            "config",
            "db_cache",
            "ui_styles",
            "universe",
            "watchlist_store",
            "macro_engine",
            "stock_engine",
            "scorer",
            "charts",
            "ai_analyst",
        }
        guard_call_line: int | None = None
        first_local_import_line: int | None = None
        reload_calls_outside_guard: list[int] = []

        for node in tree.body:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "sync_project_modules_on_change"
            ):
                guard_call_line = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module in local_mod_set:
                if first_local_import_line is None or node.lineno < first_local_import_line:
                    first_local_import_line = node.lineno
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in local_mod_set:
                        if first_local_import_line is None or node.lineno < first_local_import_line:
                            first_local_import_line = node.lineno

            if not (isinstance(node, ast.FunctionDef) and node.name == "sync_project_modules_on_change"):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "reload"
                    ):
                        reload_calls_outside_guard.append(sub.lineno)

        self.assertIsNotNone(guard_call_line)
        self.assertIsNotNone(first_local_import_line)
        assert guard_call_line is not None and first_local_import_line is not None
        self.assertLess(
            guard_call_line,
            first_local_import_line,
            "Hot-reload guard must execute before any `from <local_module> import ...` statement",
        )
        self.assertEqual(reload_calls_outside_guard, [], "No ad-hoc `importlib.reload` calls should exist outside the guard")

        # Extract `HOT_RELOAD_DEPENDENCY_ORDER`, `_HOT_RELOAD_STATE_MOD_KEY`, and `sync_project_modules_on_change`
        extracted_nodes = [
            node
            for node in tree.body
            if (
                (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in ("HOT_RELOAD_DEPENDENCY_ORDER", "_HOT_RELOAD_STATE_MOD_KEY"))
                or (isinstance(node, ast.FunctionDef) and node.name == "sync_project_modules_on_change")
            )
        ]
        ns: dict[str, object] = {
            "importlib": importlib,
            "os": os,
            "sys": sys,
            "types": types,
            "Path": pathlib.Path,
            "Any": object,
            "__file__": str(ROOT / "app.py"),
        }
        exec(compile(ast.Module(body=extracted_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns)
        dep_order = ns["HOT_RELOAD_DEPENDENCY_ORDER"]
        state_key = str(ns["_HOT_RELOAD_STATE_MOD_KEY"])
        sync_fn = ns["sync_project_modules_on_change"]
        assert callable(sync_fn)

        self.assertEqual(
            dep_order,
            (
                "config",
                "db_cache",
                "ui_styles",
                "universe",
                "watchlist_store",
                "macro_engine",
                "stock_engine",
                "scorer",
                "charts",
                "ai_analyst",
            ),
        )

        prev_state_mod = sys.modules.get(state_key)
        try:
            # 2) Seed baseline snapshot at t=1000.0; verify normal UI clicks (unchanged mtimes) perform 0 reloads
            sys.modules.pop(state_key, None)
            with patch("os.path.getmtime", return_value=1000.0):
                initial_reloaded = sync_fn(base_dir=ROOT)
                self.assertEqual(initial_reloaded[0], "config")
                rerun_reloaded = sync_fn(base_dir=ROOT)
                self.assertEqual(rerun_reloaded, [], "Unchanged `.py` mtimes must trigger 0 reloads on UI reruns")

            # 3) Simulate stale `config` in `sys.modules` missing newer constants (exact Streamlit Cloud bug)
            cfg_mod = sys.modules["config"]
            removed_attrs = (
                "BOTTOM_SCOUT_CONFIRMED_SCALE",
                "MACRO_SCALE_YELLOW_MILD",
                "HY_SPREAD_HEALING_MIN",
                "NFCI_GREEN_MAX",
                "SKEW_PARTIAL_CAP_SCALE",
            )
            for attr in removed_attrs:
                self.assertTrue(hasattr(cfg_mod, attr))
                delattr(cfg_mod, attr)
                self.assertFalse(hasattr(cfg_mod, attr))

            # Reloading `macro_engine` directly BEFORE `config` would crash with ImportError
            with self.assertRaises(ImportError):
                importlib.reload(sys.modules["macro_engine"])

            # 4) Passing through `sync_project_modules_on_change` on file mtime update reloads `config` FIRST and recovers cleanly
            with patch("os.path.getmtime", return_value=2000.0):
                recovered_order = sync_fn(base_dir=ROOT)

            self.assertEqual(recovered_order[0], "config")
            self.assertLess(recovered_order.index("config"), recovered_order.index("db_cache"))
            self.assertLess(recovered_order.index("db_cache"), recovered_order.index("macro_engine"))
            self.assertLess(recovered_order.index("macro_engine"), recovered_order.index("scorer"))
            self.assertLess(recovered_order.index("scorer"), recovered_order.index("ai_analyst"))

            for attr in removed_attrs:
                self.assertTrue(hasattr(sys.modules["config"], attr), f"`config.{attr}` was not restored")
                self.assertTrue(hasattr(sys.modules["macro_engine"], attr), f"`macro_engine.{attr}` was not rebound")

            # Subsequent UI rerun at t=2000.0 does 0 reloads again
            with patch("os.path.getmtime", return_value=2000.0):
                self.assertEqual(sync_fn(base_dir=ROOT), [])
        finally:
            if prev_state_mod is not None:
                sys.modules[state_key] = prev_state_mod
            else:
                sys.modules.pop(state_key, None)
                sync_fn(base_dir=ROOT)

    def test_26_strategy_briefing_all_5_modes_dynamic_citations_and_bold_budgets(self) -> None:
        """Verify `build_strategy_briefing` produces dynamic 3-part narrative across all 5 tactical modes."""
        def _mc(
            cid: str,
            grp: str,
            disp: str,
            rl: str = "GREEN",
            btm: bool = False,
            healing: bool = False,
        ) -> dict[str, object]:
            return {
                "id": cid,
                "group": grp,
                "name": cid,
                "display_value": disp,
                "risk_level": rl,
                "display_tone": rl,
                "is_bottom_signal": btm,
                "is_healing": healing,
            }

        def _tc(
            vix: float = 15.8,
            dd: float = -1.4,
            rsi: float = 54.2,
            skew: float = 134.0,
            peaked: bool = False,
        ) -> dict[str, dict[str, object]]:
            return {
                "vix": {
                    "id": "vix",
                    "group": "T",
                    "name": "VIX",
                    "display_value": f"{vix:.2f}",
                    "value": vix,
                    "risk_level": "RED" if vix >= 30 else ("YELLOW" if vix >= 20 else "GREEN"),
                    "display_tone": "BLUE" if vix >= 20 else "GREEN",
                    "vix_stage": macro_engine._vix_to_stage(vix),
                    "vix_peaked_out": peaked,
                    "is_bottom_signal": vix >= 20,
                },
                "sp500_drawdown": {
                    "id": "sp500_drawdown",
                    "group": "T",
                    "name": "S&P 500 고점 대비 하락률",
                    "display_value": f"{dd:+.2f}%",
                    "value": dd,
                    "risk_level": "RED" if dd <= -20 else ("YELLOW" if dd <= -5 else "GREEN"),
                    "display_tone": "BLUE" if dd <= -10 else "GREEN",
                    "dd_stage": macro_engine._drawdown_to_stage(dd),
                    "is_bottom_signal": dd <= -10,
                },
                "sp500_rsi14": {
                    "id": "sp500_rsi14",
                    "group": "T",
                    "name": "S&P 500 14일 RSI",
                    "display_value": f"{rsi:.1f}",
                    "value": rsi,
                    "risk_level": "ORANGE" if rsi >= 75 else "GREEN",
                    "display_tone": "ORANGE" if rsi >= 75 else ("BLUE" if rsi <= 30 else "GREEN"),
                    "is_bottom_signal": rsi <= 30,
                },
                "skew": {
                    "id": "skew",
                    "group": "T",
                    "name": "SKEW",
                    "display_value": f"{skew:.2f}",
                    "value": skew,
                    "risk_level": "ORANGE" if (vix < 15 and skew >= 150) else "GREEN",
                    "display_tone": "ORANGE" if (vix < 15 and skew >= 150) else "GREEN",
                    "is_bottom_signal": False,
                },
            }

        md_green = {
            "hy_spread": _mc("hy_spread", "A", "2.91%", "GREEN"),
            "move": _mc("move", "A", "88.40", "GREEN"),
            "term_premium_10y": _mc("term_premium_10y", "A", "+0.28%", "GREEN"),
            "nfci": _mc("nfci", "B", "-0.48", "GREEN"),
            "sahm": _mc("sahm", "B", "+0.12%p", "GREEN"),
            "inflation_cross": _mc("inflation_cross", "B", "PPI +2.10% / CPI +2.40%", "GREEN"),
        }

        # 1) NORMAL_HOLD (GREEN 100%, MILD 75%, STRICT 50%)
        r_norm_g = macro_engine.evaluate_priority_tree(md_green, _tc())
        b_norm_g = r_norm_g["strategy_briefing"]
        self.assertEqual(set(b_norm_g.keys()), {"situation_summary", "buy_guidance", "sell_hold_guidance"})
        self.assertIn("High Yield Spread(2.91%)", b_norm_g["situation_summary"])
        self.assertIn("VIX(15.80)", b_norm_g["situation_summary"])
        self.assertIn("**평소 예산의 100%**", b_norm_g["buy_guidance"])
        self.assertIn("200일선", b_norm_g["buy_guidance"])
        self.assertIn("고평가 · 과열 주의", b_norm_g["sell_hold_guidance"])
        self.assertIn("실적 하향 주의", b_norm_g["sell_hold_guidance"])

        md_mild = dict(md_green, inflation_cross=_mc("inflation_cross", "B", "PPI +3.10% / CPI +2.80%", "YELLOW"))
        b_mild = macro_engine.evaluate_priority_tree(md_mild, _tc())["strategy_briefing"]
        self.assertIn("PPI +3.10% / CPI +2.80%", b_mild["situation_summary"])
        self.assertIn("**평소 예산의 85%**", b_mild["buy_guidance"])

        md_strict = dict(md_mild, term_premium_10y=_mc("term_premium_10y", "A", "+1.06%", "RED"))
        b_strict = macro_engine.evaluate_priority_tree(md_strict, _tc(vix=17.4))["strategy_briefing"]
        self.assertIn("10년물 Term Premium(+1.06%)", b_strict["situation_summary"])
        self.assertIn("VIX(17.40)", b_strict["situation_summary"])
        self.assertIn("**평소 예산의 60%**", b_strict["buy_guidance"])

        b_strict_step1 = macro_engine.evaluate_priority_tree(md_strict, _tc(vix=21.4))["strategy_briefing"]
        self.assertIn("VIX(21.40)", b_strict_step1["situation_summary"])
        self.assertIn("**평소 예산의 75%**", b_strict_step1["buy_guidance"])

        # 2) OVERHEATED_CAUTION (RSI_LOCK 0% vs SKEW_PARTIAL 40%)
        b_rsi = macro_engine.evaluate_priority_tree(md_green, _tc(vix=13.6, dd=-0.3, rsi=76.8, skew=153.0))["strategy_briefing"]
        self.assertIn("S&P 500 RSI(76.8)", b_rsi["situation_summary"])
        self.assertIn("**평소 예산의 0%(추격 매수 보류)**", b_rsi["buy_guidance"])
        self.assertIn("분할 익절", b_rsi["sell_hold_guidance"])

        b_skew = macro_engine.evaluate_priority_tree(md_green, _tc(vix=13.4, dd=-0.8, rsi=58.0, skew=154.5))["strategy_briefing"]
        self.assertIn("VIX(13.40)", b_skew["situation_summary"])
        self.assertIn("SKEW(154.50)", b_skew["situation_summary"])
        self.assertIn("**평소 예산의 40%**", b_skew["buy_guidance"])

        # 3) BUY_STEP (100~160% acceleration; MILD stage 2 -> 120%)
        b_buy = macro_engine.evaluate_priority_tree(md_mild, _tc(vix=26.5, dd=-11.8, rsi=34.0, peaked=True))["strategy_briefing"]
        self.assertIn("VIX(26.50)", b_buy["situation_summary"])
        self.assertIn("-11.80%", b_buy["situation_summary"])
        self.assertIn("**평소 예산의 120%**", b_buy["buy_guidance"])
        self.assertIn("대기 현금", b_buy["buy_guidance"])
        self.assertIn("1~2주", b_buy["buy_guidance"])

        # 4) LOCK_DEFENSE (0%, DD -12.5% <= -12.0% -> PANIC_SELL_BLOCK_0)
        md_red = dict(md_green, hy_spread=_mc("hy_spread", "A", "5.85%", "RED"), move=_mc("move", "A", "134.20", "RED"))
        b_lock = macro_engine.evaluate_priority_tree(md_red, _tc(vix=28.0, dd=-12.5))["strategy_briefing"]
        self.assertIn("High Yield Spread(5.85%)", b_lock["situation_summary"])
        self.assertIn("MOVE(134.20)", b_lock["situation_summary"])
        self.assertIn("**평소 예산의 0%(신규 매수 보류)**", b_lock["buy_guidance"])
        self.assertIn("패닉", b_lock["sell_hold_guidance"])
        self.assertIn("실적 하향 주의", b_lock["sell_hold_guidance"])

        # 5) BOTTOM_SCOUT (EARLY 60% & CONFIRMED 100%)
        md_early = dict(md_red, move=_mc("move", "A", "118.00", "YELLOW", btm=True))
        b_early = macro_engine.evaluate_priority_tree(md_early, _tc(vix=36.0, dd=-19.4, rsi=27.5, peaked=True))["strategy_briefing"]
        self.assertIn("-19.40%", b_early["situation_summary"])
        self.assertIn("**평소 예산의 60%**", b_early["buy_guidance"])
        self.assertIn("패닉 투매", b_early["sell_hold_guidance"])

        md_conf = dict(
            md_early,
            nfci=_mc("nfci", "B", "+0.11", "YELLOW", btm=True),
            sahm=_mc("sahm", "B", "+0.46%p", "YELLOW", btm=True),
        )
        b_conf = macro_engine.evaluate_priority_tree(md_conf, _tc(vix=36.0, dd=-19.4, rsi=27.5, peaked=True))["strategy_briefing"]
        self.assertIn("NFCI(+0.11)", b_conf["situation_summary"])
        self.assertIn("**평소 예산의 100%**", b_conf["buy_guidance"])

        # Verify SQLite cache backfill in get_macro_dashboard when legacy cached entry lacked `strategy_briefing`
        with tempfile.TemporaryDirectory(prefix="uvs_brief_cache_") as tmp:
            mgr = db_cache.SQLiteCacheManager(pathlib.Path(tmp) / "macro_legacy.db")
            legacy_payload = dict(r_norm_g)
            legacy_payload.pop("strategy_briefing", None)
            mgr.set(macro_engine.MACRO_CACHE_KEY, legacy_payload, ttl_seconds=3600)
            loaded = macro_engine.get_macro_dashboard(force_refresh=False, cache=mgr)
            self.assertTrue(loaded["from_cache"])
            self.assertIn("strategy_briefing", loaded)
            self.assertIn("**평소 예산의 100%**", loaded["strategy_briefing"]["buy_guidance"])

    def test_27_signal_board_typography_headers_dot_contrast_and_card_helpers(self) -> None:
        """Verify 4-tier typography CSS, unified STEP headers, yellow dot border, source tooltip move, and 2x2 stock card."""
        css = ui_styles.CUSTOM_CSS

        # 1) 4-tier typography & high-contrast lemon-gold dot / slate text tokens
        for css_token in (
            ".major-step-header",
            "border-left: 4px solid #2563EB;",
            "font-size: 22px !important;",
            "font-size: 17px !important;",
            "font-size: 15px !important;",
            "font-size: 13px !important;",
            "line-height: 1.65",
            "#FACC15",
            "1.5px solid #713F12",
            "#334155",
            "#1E293B",
            "#E2E8F0",
            "#CBD5E1",
            ".pick-metric-grid",
        ):
            self.assertIn(css_token, css, f"Missing expected CSS token: {css_token}")

        # 2) Unified Level-1 major step header & Level-2 STEP 03 subsection header HTML helpers
        h_step12 = ui_styles.build_major_step_header_html(
            "STEP 01-02",
            "거시경제 & 시장 타이밍 환경 진단",
            right_badge_html="공식 FRED · 표준 시장 지수 반영",
        )
        h_step3 = ui_styles.build_major_step_header_html(
            "STEP 03",
            "우량 저평가 종목 선별",
            subtitle_ko="분석 대상 총 45종목 · 강력 분할매수 0종목 · 상시 저평가 우량 Top 5 · 관심종목(본인) 2종목",
            right_badge_html="목표 매수가 도달 시 권장 예산: 평소 예산의 75%",
        )
        for h in (h_step12, h_step3):
            self.assertIn('class="major-step-header"', h)
            self.assertIn('class="major-step-badge"', h)
            self.assertIn('class="major-step-title"', h)
            self.assertIn('class="major-step-right-pill"', h)
        self.assertNotIn("QUALITY &amp; VALUE STOCK SELECTION", h_step3)
        self.assertNotIn("STEP 03 ·", h_step3)

        sub_1 = ui_styles.build_step3_sub_header_html("강력 분할매수 — 목표 매수가 도달 (0종목)", dot_tone="GREEN")
        sub_2 = ui_styles.build_step3_sub_header_html("상시 저평가 우량주 Top 5 — 목표 매수가 대기", dot_tone="BLUE")
        sub_3 = ui_styles.build_step3_sub_header_html("관심종목 · 본인 (2종목)", dot_tone="YELLOW")
        for sh in (sub_1, sub_2, sub_3):
            self.assertIn('class="step3-sub-header"', sh)
            self.assertIn('class="step3-sub-title"', sh)

        bold_fmt = ui_styles.format_inline_bold_html("권장 예산 **평소 예산의 75%** <script>")
        self.assertEqual(bold_fmt, "권장 예산 <b>평소 예산의 75%</b> &lt;script&gt;")

        # 3) Extract pure HTML card helpers from app.py via AST (zero top-level Streamlit execution)
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("AI 하락 원인 & 리스크 진단", app_src)
        self.assertNotIn("QUALITY &amp; VALUE STOCK SELECTION", app_src)
        self.assertNotIn("5년 평균 PER 비교", app_src)
        self.assertIn('f"🤖\\u00a0 {sym} AI 심층 진단"', app_src)
        # Ensure View 2 (`02 종목 상세`) top recommended budget display is preserved without duplicate (%)
        self.assertIn("목표 매수가 도달 시 권장 예산 · 평소 예산의", app_src)

        tree = ast.parse(app_src, filename="app.py")
        wanted_assigns = {
            "INDICATOR_THRESHOLDS_TIP",
            "tone_css_map",
            "_STAGE5_BADGE_MAP",
            "_IDIOSYNCRATIC_SHOCK_TIP_TEXT",
            "_CARD_INDEX_LABEL_MAP",
        }
        wanted_funcs = {
            "_fmt_num",
            "_fmt_signed_pct",
            "_build_indicator_card_html",
            "_render_stage5_pill_html",
            "_render_idiosyncratic_shock_badge_html",
            "_format_valuation_discount_status",
            "_build_stock_card_metrics_html",
        }
        body_nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets
            ):
                body_nodes.append(node)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_assigns:
                body_nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
                body_nodes.append(node)

        ns: dict[str, object] = {
            "Any": object,
            "pd": pd,
            "classify_bento_bucket": scorer.classify_bento_bucket,
            "_compact_html": ui_styles._compact_html,
            "_esc_tip": ui_styles._esc_tip,
            "_tip_html": ui_styles._tip_html,
            "render_dot_html": ui_styles.render_dot_html,
            "render_status_badge_html": ui_styles.render_status_badge_html,
            "strip_leading_status_emoji": ui_styles.strip_leading_status_emoji,
            "VALUATION_BASELINE_CAP_STD_PER": config.VALUATION_BASELINE_CAP_STD_PER,
            "VALUATION_BASELINE_CAP_STD_EV_EBITDA": config.VALUATION_BASELINE_CAP_STD_EV_EBITDA,
            "VALUATION_BASELINE_CAP_FIN_PER": config.VALUATION_BASELINE_CAP_FIN_PER,
            "VALUATION_BASELINE_CAP_FIN_PBR": config.VALUATION_BASELINE_CAP_FIN_PBR,
        }
        exec(compile(ast.Module(body=body_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns)

        build_ind_fn = ns["_build_indicator_card_html"]
        build_stock_fn = ns["_build_stock_card_metrics_html"]
        assert callable(build_ind_fn) and callable(build_stock_fn)

        # Verify indicator card moves raw source code out of `.macro-sub-muted` into `.uv-tooltip`
        sample_ind = {
            "id": "inflation_cross",
            "group": "B",
            "frequency": "[월간]",
            "name": "PPI vs CPI 추세",
            "source": "FRED: PPIFIS / CPIAUCSL",
            "as_of": "2026-11-01",
            "display_value": "PPI +2.90% / CPI +2.70%",
            "delta_text": "PPI ▲ +0.20%p",
            "risk_level": "YELLOW",
            "display_tone": "YELLOW",
            "status_label": "🟡 주의",
            "interpretation": "PPI가 CPI를 상회 (+0.20%p) — 기업 원가 부담 주의",
            "is_bottom_signal": False,
        }
        ind_html = str(build_ind_fn(sample_ind))
        self.assertTrue(ind_html.startswith('<div class="uv-tip'))
        card_part, tooltip_part = ind_html.split('class="uv-tooltip">', 1)
        self.assertNotIn("FRED: PPIFIS / CPIAUCSL", card_part)
        self.assertIn("기준일 2026-11-01", card_part)
        self.assertIn("FRED: PPIFIS / CPIAUCSL", tooltip_part)
        # Ensure tildes are escaped as &#126; so GFM never produces unintended <del> strikethrough
        self.assertIn("&#126;", ui_styles._esc_tip("0.5~1.0%"))
        self.assertNotIn("~", ui_styles._esc_tip("0.5~1.0%"))

        # Verify multi-badge Standard stock card (`MU`) & Financial stock card (`JPM`)
        mu_row = {
            "Ticker": "MU",
            "Company": "Micron Technology, Inc.",
            "Sector": "Technology",
            "Index_Tag": "BOTH",
            "Track": "Standard",
            "Rank": 2,
            "Bento_Bucket": "QUALITY_WATCH",
            "Idiosyncratic_Shock": True,
            "Idiosyncratic_Shock_Summary": "5거래일 -9.4% (S&P 500 대비 -8.2%p)",
            "Close": 141.83,
            "Display_YTD_Pct": 166.3,
            "SMA_200_diff_pct": -28.4,
            "BB40_pct_b": 0.37,
            "Current_PER": 15.16,
            "PER_5Y_Median": 54.72,
            "PER_5Y_Discount_Pct": 72.3,
            "Current_EV_EBITDA": 14.11,
            "EV_EBITDA_5Y_Median": 47.44,
            "EV_EBITDA_5Y_Discount_Pct": 70.2,
            "Target_SMA200": 198.10,
            "Target_BB40_Lower": 132.40,
            "Mechanical_Buy_Trigger": 132.40,
            "Distance_To_Trigger_Pct": -6.6,
        }
        mu_hdr, mu_body = build_stock_fn(mu_row)
        self.assertIn('class="pick-badge-row"', mu_hdr)
        self.assertIn("목표가 대기", mu_hdr)
        self.assertIn("단독 급락 · 악재 확인 우선", mu_hdr)
        self.assertIn("Technology", mu_hdr)
        self.assertIn("S&amp;P 500·NDX100", mu_hdr)
        self.assertIn("전체 2위", mu_hdr)
        self.assertIn('style="white-space: nowrap;"', mu_hdr)
        self.assertNotIn("일반기업 평가", mu_hdr)
        self.assertNotIn("Top 5", mu_hdr)
        self.assertNotIn("권장", mu_hdr + mu_body)

        for lbl in (
            "현재 주가",
            "차트 위치",
            "볼린저(%B) 0.37",
            "5년 중앙 PER",
            "할인 +72.3%",
            "보조 가치지표",
            "EV/EBITDA 14.11x",
            "할인 +70.2%",
            "목표 매수가",
        ):
            self.assertIn(lbl, mu_body)
        for dec_emoji in ("💰", "💵", "📉", "📊", "🏢", "💹", "🎯"):
            self.assertNotIn(dec_emoji, mu_hdr + mu_body)

        jpm_row = dict(
            mu_row,
            Ticker="JPM",
            Company="JPMorgan Chase & Co.",
            Sector="Financial",
            Index_Tag="SP500",
            Track="Financial",
            Idiosyncratic_Shock=False,
            Current_PBR=1.95,
            PBR_5Y_Median=1.72,
            PBR_5Y_Discount_Pct=-13.4,
        )
        _, jpm_body = build_stock_fn(jpm_row)
        self.assertIn("5년 중앙 PBR", jpm_body)
        self.assertIn("PER 15.16x", jpm_body)

    def test_28_pltr_baseline_cap_nvda_retention_and_view3_defaults_pinned(self) -> None:
        """Verify PLTR-like ultra-high-multiple baseline cap (0 pts + OVERVALUED_HOT), NVDA full marks, and View 3 defaults/pinned."""
        import streamlit as st

        base_quality = {
            "Sector": "Technology",
            "Industry": "Software - Infrastructure",
            "Index_Tag": "BOTH",
            "Gross_Margin_Pct": 80.5,
            "Oper_Margin_Pct": 38.0,
            "Profit_Margin_Pct": 30.0,
            "ROIC_Pct": 26.0,
            "ROE_Pct": 32.0,
            "Rev_YoY_Pct": 28.0,
            "GM_YoY_Diff_Pct": 1.4,
            "OM_YoY_Diff_Pct": 4.2,
            "TTM_FCF_B": 14.5,
            "EBITDA_YoY_Pct": 34.0,
            "FCF_YoY_Pct": 36.0,
            "EPS_Next_5Y_Pct": 25.0,
            "EPS_Next_Y_Pct": 24.0,
            "LT_Debt_Eq": 0.12,
            "Debt_Eq": 0.15,
            "Quick_Ratio": 3.4,
            "Net_Debt_B": -18.0,
            "Shares_3Y_Change_Pct": -1.0,
        }

        # 1) PLTR-like ultra-high-multiple stock with optical 5Y discount (+44.9% PER, +57.7% EV/EBITDA) and BB %B 0.99
        pltr_hot = dict(
            base_quality,
            Ticker="PLTR_HOT",
            Company="Palantir-Like Corp",
            Close=82.50,
            Display_YTD_Pct=340.0,
            Current_PER=146.03,
            Fwd_PER=92.0,
            Fwd_PEG=3.68,
            PER_5Y_Median=264.90,
            PER_1Y_Median=180.00,
            PER_5Y_Discount_Pct=44.87,
            PER_1Y_Discount_Pct=18.87,
            Current_EV_EBITDA=158.61,
            EV_EBITDA_5Y_Median=375.30,
            EV_EBITDA_5Y_Discount_Pct=57.74,
            Current_PFCF=125.00,
            PFCF_5Y_Median=220.00,
            PFCF_5Y_Discount_Pct=43.18,
            SMA_200=63.50,
            SMA_200_diff_pct=29.92,
            BB40_lower=58.00,
            BB40_upper=82.75,
            BB40_pct_b=0.99,
        )

        # Neutral/pullback chart variant of ultra-high-multiple stock -> must classify as NEUTRAL_HOLD (never Top 5 / QUALITY_WATCH)
        pltr_cool = dict(
            pltr_hot,
            Ticker="PLTR_COOL",
            Close=66.00,
            SMA_200=63.50,
            SMA_200_diff_pct=3.94,
            BB40_lower=58.00,
            BB40_upper=80.00,
            BB40_pct_b=0.36,
        )

        # 2) NVDA-like genuinely undervalued stock (`Current_PER 15.16x`, `5Y Median 54.72x` > 45x cap)
        nvda_val = dict(
            base_quality,
            Ticker="NVDA_VAL",
            Company="NVIDIA-Like Corp",
            Industry="Semiconductors",
            Close=141.83,
            Display_YTD_Pct=-23.9,
            Current_PER=15.16,
            Fwd_PER=14.10,
            Fwd_PEG=0.72,
            PER_5Y_Median=54.72,
            PER_1Y_Median=48.00,
            PER_5Y_Discount_Pct=72.30,
            PER_1Y_Discount_Pct=68.42,
            Current_EV_EBITDA=14.11,
            EV_EBITDA_5Y_Median=47.44,
            EV_EBITDA_5Y_Discount_Pct=70.26,
            Current_PFCF=18.20,
            PFCF_5Y_Median=52.00,
            PFCF_5Y_Discount_Pct=65.00,
            SMA_200=198.10,
            SMA_200_diff_pct=-28.40,
            BB40_lower=132.40,
            BB40_upper=157.80,
            BB40_pct_b=0.37,
        )

        scored = scorer.score_universe(pd.DataFrame([pltr_hot, pltr_cool, nvda_val]))
        rmap = {r["Ticker"]: r for _, r in scored.iterrows()}

        r_pltr = rmap["PLTR_HOT"]
        r_pltr_cool = rmap["PLTR_COOL"]
        r_nvda = rmap["NVDA_VAL"]

        # Raw historical medians must remain intact
        self.assertAlmostEqual(float(r_pltr["PER_5Y_Median"]), 264.90, places=2)
        self.assertAlmostEqual(float(r_pltr["EV_EBITDA_5Y_Median"]), 375.30, places=2)

        # Effective discounts with 45x PER / 35x EV/EBITDA cap turn strongly negative for PLTR -> 0 historical discount pts
        self.assertLess(float(r_pltr["Effective_PER_5Y_Discount_Pct"]), -200.0)
        self.assertLess(float(r_pltr["Effective_PER_1Y_Discount_Pct"]), -200.0)
        self.assertLess(float(r_pltr["Effective_EV_EBITDA_5Y_Discount_Pct"]), -300.0)
        val_parts_pltr = r_pltr["Score_Details"]["valuation"]
        self.assertEqual(val_parts_pltr["per_5y_discount"], 0.0)
        self.assertEqual(val_parts_pltr["per_1y_discount"], 0.0)
        self.assertEqual(val_parts_pltr["ev_ebitda_5y_discount"], 0.0)
        self.assertEqual(val_parts_pltr["pfcf_and_bonus"], 0.0)

        # PLTR_HOT must classify as OVERVALUED_HOT and never enter WATCHLIST_TOP5; PLTR_COOL must be NEUTRAL_HOLD
        self.assertTrue(bool(r_pltr["Is_Extreme_Multiple"]))
        self.assertEqual(r_pltr["Bento_Bucket"], "OVERVALUED_HOT")
        self.assertNotEqual(r_pltr["Action_Signal"], config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"])
        self.assertTrue(bool(r_pltr_cool["Is_Extreme_Multiple"]))
        self.assertEqual(r_pltr_cool["Bento_Bucket"], "NEUTRAL_HOLD")
        self.assertNotEqual(r_pltr_cool["Action_Signal"], config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"])

        top_raw = scorer.select_top_watchlist_stocks(scored, top_n=5, diversify_sectors=False)
        top_div = scorer.select_top_watchlist_stocks(scored, top_n=5, diversify_sectors=True)
        self.assertNotIn("PLTR_HOT", top_raw["Ticker"].tolist())
        self.assertNotIn("PLTR_COOL", top_raw["Ticker"].tolist())
        self.assertNotIn("PLTR_HOT", top_div["Ticker"].tolist())
        self.assertIn("NVDA_VAL", top_raw["Ticker"].tolist())

        # NVDA_VAL effective discount under 45x/35x cap is still +66.31% / +59.69% -> full historical discount marks retained
        self.assertAlmostEqual(float(r_nvda["Effective_PER_5Y_Discount_Pct"]), (45.0 - 15.16) / 45.0 * 100.0, places=2)
        self.assertAlmostEqual(float(r_nvda["Effective_EV_EBITDA_5Y_Discount_Pct"]), (35.0 - 14.11) / 35.0 * 100.0, places=2)
        val_parts_nvda = r_nvda["Score_Details"]["valuation"]
        self.assertAlmostEqual(val_parts_nvda["per_5y_discount"], 8.0, places=2)
        self.assertAlmostEqual(val_parts_nvda["per_1y_discount"], 4.0, places=2)
        self.assertAlmostEqual(val_parts_nvda["ev_ebitda_5y_discount"], 10.0, places=2)
        self.assertEqual(r_nvda["Action_Signal"], config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"])
        self.assertEqual(r_nvda["Bento_Bucket"], "QUALITY_WATCH")

        # 3) Verify card HTML optical discount guard + View 3 default board mode & pinned `종목` column config
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")
        wanted_assigns = {
            "_STAGE5_BADGE_MAP",
            "_IDIOSYNCRATIC_SHOCK_TIP_TEXT",
            "_CARD_INDEX_LABEL_MAP",
            "VIEW3_DEFAULT_BOARD_MODE",
            "VIEW3_BOARD_MODES",
        }
        wanted_funcs = {
            "_fmt_num",
            "_fmt_signed_pct",
            "_render_stage5_pill_html",
            "_render_idiosyncratic_shock_badge_html",
            "_format_valuation_discount_status",
            "_build_stock_card_metrics_html",
            "build_view3_column_configs",
        }
        body_nodes = [
            node
            for node in tree.body
            if (
                (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets))
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_assigns)
                or (isinstance(node, ast.FunctionDef) and node.name in wanted_funcs)
            )
        ]
        ns: dict[str, object] = {
            "Any": object,
            "pd": pd,
            "st": st,
            "classify_bento_bucket": scorer.classify_bento_bucket,
            "_compact_html": ui_styles._compact_html,
            "_esc_tip": ui_styles._esc_tip,
            "_tip_html": ui_styles._tip_html,
            "render_dot_html": ui_styles.render_dot_html,
            "render_status_badge_html": ui_styles.render_status_badge_html,
            "strip_leading_status_emoji": ui_styles.strip_leading_status_emoji,
            "VALUATION_BASELINE_CAP_STD_PER": config.VALUATION_BASELINE_CAP_STD_PER,
            "VALUATION_BASELINE_CAP_STD_EV_EBITDA": config.VALUATION_BASELINE_CAP_STD_EV_EBITDA,
            "VALUATION_BASELINE_CAP_FIN_PER": config.VALUATION_BASELINE_CAP_FIN_PER,
            "VALUATION_BASELINE_CAP_FIN_PBR": config.VALUATION_BASELINE_CAP_FIN_PBR,
        }
        exec(compile(ast.Module(body=body_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns)

        build_stock_fn = ns["_build_stock_card_metrics_html"]
        build_col_cfg_fn = ns["build_view3_column_configs"]
        assert callable(build_stock_fn) and callable(build_col_cfg_fn)

        pltr_hdr, pltr_body = build_stock_fn(r_pltr)
        self.assertIn("고평가 · 과열 주의", pltr_hdr)
        self.assertIn("5Y 중앙 264.90x", pltr_body)
        self.assertIn("평가상한(45x) 초과 고밸류", pltr_body)
        self.assertIn("평가상한(35x) 초과 고밸류", pltr_body)
        self.assertNotIn("할인 +44.9%", pltr_body)
        self.assertNotIn("할인 +57.7%", pltr_body)

        _, nvda_body = build_stock_fn(r_nvda)
        self.assertIn("할인 +72.3%", nvda_body)
        self.assertIn("할인 +70.3%", nvda_body)

        self.assertEqual(ns["VIEW3_DEFAULT_BOARD_MODE"], "종합 점수 보드")
        self.assertEqual(ns["VIEW3_BOARD_MODES"][0], "종합 점수 보드")
        sb_col_cfg, vm_col_cfg = build_col_cfg_fn("40", "40", "20")
        self.assertTrue(sb_col_cfg["종목"].get("pinned"), "Scoreboard `종목` column must be pinned=True")
        self.assertTrue(vm_col_cfg["종목"].get("pinned"), "Valuation/Margin `종목` column must be pinned=True")
        self.assertEqual(vm_col_cfg["시가총액"]["type_config"]["format"], "$%,.1fB")
        self.assertIn(".st-key-vm_filter_bar", ui_styles.CUSTOM_CSS)
        self.assertIn(".vm-table-guide", ui_styles.CUSTOM_CSS)

    def test_29_method_b_70_stock_universe_quotas_trimming_and_fallback_integrity(self) -> None:
        """Verify Method-B 70-stock universe extraction, 11-sector minimum quotas, non-core-first trimming, and 70-stock fallback."""
        self.assertEqual(config.TARGET_UNIVERSE_SIZE, 70)
        self.assertEqual(config.CORE_SP500_TOP_N, 42)
        self.assertEqual(config.CORE_NDX100_TOP_N, 30)

        # 1) Static 70-stock fallback integrity & 11-sector quota compliance
        fb_tickers = config.get_fallback_universe_tickers()
        self.assertEqual(len(fb_tickers), 70)
        self.assertEqual(len(set(fb_tickers)), 70)
        self.assertIn("GOOGL", fb_tickers)
        self.assertNotIn("GOOG", fb_tickers)
        self.assertIn("BRK-B", fb_tickers)
        self.assertNotIn("BRK.B", fb_tickers)

        fb_df = universe._build_fallback_dataframe()
        self.assertEqual(len(fb_df), 70)
        fb_sec_counts = fb_df["Sector"].map(config.canonical_sector_for_quota).value_counts().to_dict()
        for canon_sec, min_q in config.SECTOR_MIN_QUOTAS.items():
            self.assertGreaterEqual(
                fb_sec_counts.get(canon_sec, 0),
                min_q,
                f"Fallback universe sector `{canon_sec}` count {fb_sec_counts.get(canon_sec, 0)} < minimum quota {min_q}",
            )

        # 2) Case A: Core < 70 with deficient sectors -> Step 2 fills deficient sectors & Step 3 fills to exact 70
        # Build synthetic S&P 500 pool (120 rows) where top 42 + NDX top 30 are heavily Tech/Comm concentrated
        sp_rows: list[dict[str, object]] = []
        mcap_cursor = 4000e9
        # Top 42 S&P 500: 24 Tech, 10 Comm, 8 Financial (0 Utilities, 0 Real Estate, 0 Basic Materials, 0 Energy, 0 Healthcare, 0 Industrials, 0 Cons Def, 0 Cons Cyc)
        for i in range(42):
            sec = "Technology" if i < 24 else ("Communication Services" if i < 34 else "Financial")
            tkr = "GOOGL" if i == 2 else ("GOOG" if i == 3 else ("BRK.B" if i == 35 else f"SP_CORE_{i:02d}"))
            sp_rows.append({"Ticker": tkr, "Company": f"Co {tkr}", "Sector": sec, "Industry": "General", "Market Cap": mcap_cursor - i * 20e9})

        # Add remaining S&P 500 ranks 43..140 covering all 11 sectors with >= 7 stocks each
        all_11_sectors = list(config.SECTOR_MIN_QUOTAS.keys())
        for j in range(98):
            sec = all_11_sectors[j % len(all_11_sectors)]
            sp_rows.append({
                "Ticker": f"SP_POOL_{j:03d}",
                "Company": f"Pool {j}",
                "Sector": sec,
                "Industry": "General",
                "Market Cap": 3000e9 - j * 15e9,
            })

        # NDX Top 30: 22 overlap with SP_CORE + 8 unique NDX Tech/Healthcare stocks
        ndx_rows: list[dict[str, object]] = []
        for k in range(22):
            ndx_rows.append(dict(sp_rows[k]))
        for k in range(8):
            ndx_rows.append({
                "Ticker": f"NDX_ONLY_{k:02d}",
                "Company": f"NDX {k}",
                "Sector": "Technology" if k < 6 else "Healthcare",
                "Industry": "General",
                "Market Cap": 1900e9 - k * 10e9,
            })

        sel_a = universe.select_method_b_universe(pd.DataFrame(sp_rows), pd.DataFrame(ndx_rows), target_size=70)
        self.assertEqual(len(sel_a), 70)
        self.assertEqual(len(set(sel_a["Ticker"])), 70)
        self.assertIn("GOOGL", sel_a["Ticker"].tolist())
        self.assertNotIn("GOOG", sel_a["Ticker"].tolist())
        self.assertIn("BRK-B", sel_a["Ticker"].tolist())
        sec_counts_a = sel_a["Sector"].map(config.canonical_sector_for_quota).value_counts().to_dict()
        for canon_sec, min_q in config.SECTOR_MIN_QUOTAS.items():
            self.assertGreaterEqual(sec_counts_a.get(canon_sec, 0), min_q, f"Case A missing quota for {canon_sec}")

        # 3) Case B: Core + Step 2 Quota Additions > 70 -> Step 3 trims back to exact 70, preserving quotas and trimming non-core first
        # Make NDX Top 30 mostly disjoint (24 unique NDX Tech stocks) so Step 1 Core alone = 41 + 24 = 65 stocks,
        # and Step 2 adds ~27 quota stocks -> ~92 stocks > 70 -> must trim back to exact 70!
        ndx_disjoint = [dict(sp_rows[k]) for k in range(6)] + [
            {
                "Ticker": f"NDX_TECH_{k:02d}",
                "Company": f"NDX Tech {k}",
                "Sector": "Technology",
                "Industry": "Software",
                "Market Cap": 1200e9 - k * 5e9,
            }
            for k in range(24)
        ]
        sel_b = universe.select_method_b_universe(pd.DataFrame(sp_rows), pd.DataFrame(ndx_disjoint), target_size=70)
        self.assertEqual(len(sel_b), 70)
        self.assertEqual(len(set(sel_b["Ticker"])), 70)
        sec_counts_b = sel_b["Sector"].map(config.canonical_sector_for_quota).value_counts().to_dict()
        for canon_sec, min_q in config.SECTOR_MIN_QUOTAS.items():
            self.assertGreaterEqual(sec_counts_b.get(canon_sec, 0), min_q, f"Case B violated quota for {canon_sec} after trimming")
        # Lowest-mcap NDX_TECH core stocks should be trimmed before top-mcap SP_CORE_00..05 Tech stocks
        self.assertIn("SP_CORE_00", sel_b["Ticker"].tolist())
        self.assertNotIn("NDX_TECH_23", sel_b["Ticker"].tolist())

    def test_30_active_buy_multipliers_and_minus12_market_sell_modes(self) -> None:
        """Verify all active buy multipliers and `-12%` early-defense vs panic-sell-block branching in `macro_engine.py`."""
        def _mc(cid: str, grp: str, rl: str = "GREEN", btm: bool = False) -> dict[str, object]:
            return {
                "id": cid,
                "group": grp,
                "name": cid,
                "display_value": "0.0",
                "risk_level": rl,
                "display_tone": rl,
                "is_bottom_signal": btm,
            }

        def _tc(
            vix: float = 16.0,
            dd: float = -2.0,
            rsi: float = 54.0,
            skew: float = 130.0,
            peaked: bool = False,
            below_sma50: bool = False,
            sma200_diff: float = 4.0,
        ) -> dict[str, dict[str, object]]:
            return {
                "vix": {
                    "id": "vix",
                    "group": "T",
                    "name": "VIX",
                    "display_value": f"{vix:.2f}",
                    "value": vix,
                    "risk_level": "GREEN",
                    "display_tone": "GREEN",
                    "vix_stage": macro_engine._vix_to_stage(vix),
                    "vix_peaked_out": peaked,
                    "is_bottom_signal": vix >= 20.0,
                },
                "sp500_drawdown": {
                    "id": "sp500_drawdown",
                    "group": "T",
                    "name": "S&P 500 고점 대비 하락률",
                    "display_value": f"{dd:+.2f}%",
                    "value": dd,
                    "dd_stage": macro_engine._drawdown_to_stage(dd),
                    "below_sma50": below_sma50,
                    "sma_200d_diff_pct": sma200_diff,
                    "risk_level": "GREEN",
                    "display_tone": "GREEN",
                    "is_bottom_signal": dd <= -10.0,
                },
                "sp500_rsi14": {
                    "id": "sp500_rsi14",
                    "group": "T",
                    "name": "S&P 500 14일 RSI",
                    "display_value": f"{rsi:.1f}",
                    "value": rsi,
                    "risk_level": "GREEN",
                    "display_tone": "GREEN",
                    "is_bottom_signal": rsi <= 30.0,
                },
                "skew": {
                    "id": "skew",
                    "group": "T",
                    "name": "SKEW",
                    "display_value": f"{skew:.2f}",
                    "value": skew,
                    "risk_level": "GREEN",
                    "display_tone": "GREEN",
                    "is_bottom_signal": False,
                },
            }

        md_green = {
            "hy_spread": _mc("hy_spread", "A", "GREEN"),
            "move": _mc("move", "A", "GREEN"),
            "term_premium_10y": _mc("term_premium_10y", "A", "GREEN"),
            "nfci": _mc("nfci", "B", "GREEN"),
            "sahm": _mc("sahm", "B", "GREEN"),
            "inflation_cross": _mc("inflation_cross", "B", "GREEN"),
        }
        md_mild = dict(md_green, inflation_cross=_mc("inflation_cross", "B", "YELLOW"))
        md_strict = dict(md_mild, move=_mc("move", "A", "YELLOW"))
        md_red = dict(md_green, hy_spread=_mc("hy_spread", "A", "RED"))

        # 1) Normal Hold scales: 1.00 / 0.85 / 0.60 + HOLD_0
        r_g = macro_engine.evaluate_priority_tree(md_green, _tc())
        r_m = macro_engine.evaluate_priority_tree(md_mild, _tc())
        r_s = macro_engine.evaluate_priority_tree(md_strict, _tc())
        self.assertEqual((r_g["position_scale"], r_g["market_sell_mode"]), (1.00, "HOLD_0"))
        self.assertEqual((r_m["position_scale"], r_m["market_sell_mode"]), (0.85, "HOLD_0"))
        self.assertEqual((r_s["position_scale"], r_s["market_sell_mode"]), (0.60, "HOLD_0"))

        # 2) BUY_STEP_1~4 accelerated scales: GREEN/MILD -> 1.00 / 1.20 / 1.40 / 1.60; STRICT -> 0.75 / 0.90 / 1.05 / 1.20
        step_inputs = [(21.0, -6.0, 1), (26.0, -12.0, 2), (32.0, -21.0, 3), (42.0, -31.0, 4)]
        expected_gm = [1.00, 1.20, 1.40, 1.60]
        expected_st = [0.75, 0.90, 1.05, 1.20]
        for (vx, dd, stg), exp_g, exp_s in zip(step_inputs, expected_gm, expected_st):
            rg_step = macro_engine.evaluate_priority_tree(md_green, _tc(vix=vx, dd=dd))
            rm_step = macro_engine.evaluate_priority_tree(md_mild, _tc(vix=vx, dd=dd))
            rs_step = macro_engine.evaluate_priority_tree(md_strict, _tc(vix=vx, dd=dd))
            self.assertEqual(rg_step["tactical_action"], f"BUY_STEP_{stg}")
            self.assertAlmostEqual(rg_step["position_scale"], exp_g)
            self.assertAlmostEqual(rm_step["position_scale"], exp_g)
            self.assertAlmostEqual(rs_step["position_scale"], exp_s)
            self.assertEqual(rg_step["market_sell_mode"], "HOLD_0")

        # 3) Overheated & Trend Overheat selective sell modes
        r_skew = macro_engine.evaluate_priority_tree(md_green, _tc(vix=13.5, rsi=61.0, skew=153.0))
        self.assertEqual((r_skew["position_scale"], r_skew["market_sell_mode"]), (0.40, "TRIM_MINOR_5_10"))

        r_trend_hot = macro_engine.evaluate_priority_tree(md_green, _tc(vix=16.0, rsi=71.2, sma200_diff=13.4))
        self.assertEqual((r_trend_hot["tactical_action"], r_trend_hot["market_sell_mode"]), ("NORMAL_HOLD", "TRIM_MINOR_5_10"))

        r_strict_hot = macro_engine.evaluate_priority_tree(md_strict, _tc(vix=17.0, rsi=68.5, sma200_diff=7.0))
        self.assertEqual((r_strict_hot["tactical_action"], r_strict_hot["market_sell_mode"]), ("NORMAL_HOLD", "TRIM_MINOR_5_10"))

        r_rsi_lock = macro_engine.evaluate_priority_tree(md_green, _tc(vix=15.5, rsi=76.2))
        self.assertEqual((r_rsi_lock["position_scale"], r_rsi_lock["market_sell_mode"]), (0.00, "TRIM_OVERHEAT_10_15"))

        # 4) LOCK_DEFENSE `-12.0%` Early Defense vs Panic-Sell Block branching
        r_def_above50 = macro_engine.evaluate_priority_tree(md_red, _tc(vix=22.0, dd=-6.0, below_sma50=False))
        self.assertEqual((r_def_above50["tactical_action"], r_def_above50["market_sell_mode"]), ("LOCK_DEFENSE", "HOLD_0"))

        r_def_early = macro_engine.evaluate_priority_tree(md_red, _tc(vix=24.0, dd=-8.5, below_sma50=True))
        self.assertEqual((r_def_early["tactical_action"], r_def_early["position_scale"], r_def_early["market_sell_mode"]), ("LOCK_DEFENSE", 0.00, "DEFENSE_EARLY_10_15"))
        self.assertIn("10~15% 선제 비중 축소", r_def_early["strategy_briefing"]["sell_hold_guidance"])

        r_panic_12 = macro_engine.evaluate_priority_tree(md_red, _tc(vix=29.0, dd=-12.0, below_sma50=True))
        self.assertEqual((r_panic_12["tactical_action"], r_panic_12["position_scale"], r_panic_12["market_sell_mode"]), ("LOCK_DEFENSE", 0.00, "PANIC_SELL_BLOCK_0"))
        self.assertIn("뒷북 패닉 손절 금지", r_panic_12["strategy_briefing"]["sell_hold_guidance"])

        r_panic_deep = macro_engine.evaluate_priority_tree(md_red, _tc(vix=33.0, dd=-17.5, below_sma50=True))
        self.assertEqual(r_panic_deep["market_sell_mode"], "PANIC_SELL_BLOCK_0")

        # 5) BOTTOM_SCOUT EARLY (0.60) & CONFIRMED (1.00) -> HOLD_0
        md_red_early = dict(md_red, move=_mc("move", "A", "YELLOW", btm=True))
        r_bs_early = macro_engine.evaluate_priority_tree(md_red_early, _tc(vix=36.0, dd=-21.0, peaked=True, below_sma50=True))
        self.assertEqual((r_bs_early["tactical_action"], r_bs_early["position_scale"], r_bs_early["market_sell_mode"]), ("BOTTOM_SCOUT", 0.60, "HOLD_0"))

        md_red_conf = dict(md_red_early, nfci=_mc("nfci", "B", "YELLOW", btm=True), sahm=_mc("sahm", "B", "YELLOW", btm=True))
        r_bs_conf = macro_engine.evaluate_priority_tree(md_red_conf, _tc(vix=36.0, dd=-21.0, peaked=True, below_sma50=True))
        self.assertEqual((r_bs_conf["tactical_action"], r_bs_conf["position_scale"], r_bs_conf["market_sell_mode"]), ("BOTTOM_SCOUT", 1.00, "HOLD_0"))

    def test_31_pltr_cap_nvda_rebound_strong_buy_first_buy_and_4tier_sell_signals(self) -> None:
        """Verify PLTR cap/exclusion vs NVDA deep-rebound STRONG_BUY, FIRST_BUY pullback, and all 4 stock sell verdicts."""
        base_q = {
            "Sector": "Technology",
            "Industry": "Semiconductors",
            "Index_Tag": "BOTH",
            "Gross_Margin_Pct": 75.0,
            "Oper_Margin_Pct": 52.0,
            "Profit_Margin_Pct": 44.0,
            "ROIC_Pct": 45.0,
            "ROE_Pct": 60.0,
            "Rev_YoY_Pct": 35.0,
            "GM_YoY_Diff_Pct": 1.5,
            "OM_YoY_Diff_Pct": 3.0,
            "TTM_FCF_B": 40.0,
            "EBITDA_YoY_Pct": 40.0,
            "FCF_YoY_Pct": 38.0,
            "EPS_Next_5Y_Pct": 26.0,
            "EPS_Next_Y_Pct": 28.0,
            "LT_Debt_Eq": 0.14,
            "Debt_Eq": 0.18,
            "Quick_Ratio": 3.2,
            "Net_Debt_B": -25.0,
            "Shares_3Y_Change_Pct": -1.5,
            "Current_PER": 18.0,
            "Fwd_PER": 15.0,
            "Fwd_PEG": 0.65,
            "PER_5Y_Median": 54.0,
            "PER_1Y_Median": 42.0,
            "PER_5Y_Discount_Pct": 66.7,
            "PER_1Y_Discount_Pct": 57.1,
            "Current_EV_EBITDA": 14.5,
            "EV_EBITDA_5Y_Median": 46.0,
            "EV_EBITDA_5Y_Discount_Pct": 68.5,
            "Current_PFCF": 20.0,
            "PFCF_5Y_Median": 48.0,
            "PFCF_5Y_Discount_Pct": 58.3,
        }

        # 1) PLTR hyper-multiple (146x PER vs 265x 5Y Median): 0 discount pts, excluded from STRONG_BUY / FIRST_BUY / Top 5
        pltr_row = dict(
            base_q,
            Ticker="PLTR_X",
            Company="Palantir-Like",
            Close=84.0,
            Current_PER=146.0,
            Fwd_PER=90.0,
            Fwd_PEG=3.6,
            PER_5Y_Median=265.0,
            PER_1Y_Median=180.0,
            PER_5Y_Discount_Pct=44.9,
            PER_1Y_Discount_Pct=18.9,
            Current_EV_EBITDA=158.0,
            EV_EBITDA_5Y_Median=375.0,
            EV_EBITDA_5Y_Discount_Pct=57.9,
            Current_PFCF=125.0,
            PFCF_5Y_Median=220.0,
            PFCF_5Y_Discount_Pct=43.2,
            SMA_200=64.0,
            SMA_200_diff_pct=31.25,
            BB40_lower=58.0,
            BB40_upper=85.0,
            BB40_pct_b=0.96,
            BB20_pct_b=0.91,
            Stock_RSI14=73.0,
        )

        # 2) NVDA deep pullback + short-term rebound confirmed (`BB40_pct_b = 0.36 <= 0.45`, `SMA_200_diff_pct = -18% <= -8%`, `REBOUND_CONFIRMED`) -> STRONG_BUY!
        nvda_rebound = dict(
            base_q,
            Ticker="NVDA_REB",
            Company="NVIDIA Rebound",
            Close=131.2,
            High_52W_Drawdown_Pct=-27.5,
            SMA_200=160.0,
            SMA_200_diff_pct=-18.0,
            BB40_lower=120.0,
            BB40_upper=151.0,
            BB40_pct_b=0.36,
            BB20_pct_b=0.42,
            Stock_RSI14=41.0,
            Above_SMA5=True,
            RSI_Turning_Up=True,
            Short_Chart_Code="REBOUND_CONFIRMED",
            EPS_Rev_30D_Pct=1.8,
        )

        # 2b) Same deep rebound chart BUT sharp EPS cut (`EPS_Rev_30D_Pct = -6.5% <= -5.0%`) -> blocked from STRONG_BUY Path 2 & flagged SELL_FUNDAMENTAL_EXIT!
        nvda_eps_cut = dict(
            nvda_rebound,
            Ticker="NVDA_EPSCUT",
            EPS_Rev_30D_Pct=-6.5,
        )

        # 3) Ultra-quality pullback leader (`Fundamental_Score >= 60`, `SMA_200_diff_pct = +1.8%` in `[-3%, +4%]`, not falling) -> FIRST_BUY!
        msft_first_buy = dict(
            base_q,
            Ticker="MSFT_FB",
            Company="Microsoft Pullback",
            Close=407.2,
            High_52W_Drawdown_Pct=-11.0,
            SMA_200=400.0,
            SMA_200_diff_pct=1.8,
            BB40_lower=395.0,
            BB40_upper=435.0,
            BB40_pct_b=0.31,
            BB20_pct_b=0.28,
            Stock_RSI14=46.0,
            Short_Chart_Code="NEUTRAL_WAIT",
        )

        # 3b) Same pullback zone BUT `Short_Chart_Code == "FALLING_WAIT"` -> must NOT trigger FIRST_BUY
        msft_falling = dict(
            msft_first_buy,
            Ticker="MSFT_FALL",
            Short_Chart_Code="FALLING_WAIT",
            Below_SMA5=True,
            Below_SMA20=True,
            MACD_Neg_Expanding=True,
        )

        # 4) Quality hold stock reaching short-term overheat (`BB20_pct_b = 0.93 >= 0.90` & `Stock_RSI14 = 72.5 >= 70`) -> SELL_MINOR_5_10
        aapl_minor_trim = dict(
            base_q,
            Ticker="AAPL_MINOR",
            Company="Apple Short Hot",
            Close=235.0,
            SMA_200=218.0,
            SMA_200_diff_pct=7.8,
            BB40_lower=208.0,
            BB40_upper=245.0,
            BB40_pct_b=0.73,
            BB20_pct_b=0.93,
            Stock_RSI14=72.5,
        )

        # 5) Weak-fundamental stock (`Fundamental_Score < 55`) breaking below 50D SMA during `DEFENSE_EARLY_10_15` vs `PANIC_SELL_BLOCK_0`
        weak_trend = {
            "Ticker": "WEAK_TREND",
            "Company": "Moderate Corp",
            "Sector": "Industrials",
            "Industry": "Machinery",
            "Index_Tag": "SP500",
            "Close": 94.0,
            "SMA_50": 100.0,
            "Below_SMA50": True,
            "SMA_200": 90.0,
            "SMA_200_diff_pct": 4.4,
            "BB40_lower": 88.0,
            "BB40_upper": 104.0,
            "BB40_pct_b": 0.38,
            "BB20_pct_b": 0.32,
            "Stock_RSI14": 43.0,
            "Gross_Margin_Pct": 32.0,
            "Oper_Margin_Pct": 14.0,
            "Profit_Margin_Pct": 10.0,
            "ROIC_Pct": 11.0,
            "ROE_Pct": 13.0,
            "Rev_YoY_Pct": 3.0,
            "GM_YoY_Diff_Pct": 0.0,
            "OM_YoY_Diff_Pct": 0.0,
            "TTM_FCF_B": 2.0,
            "EBITDA_YoY_Pct": 2.0,
            "FCF_YoY_Pct": 2.0,
            "EPS_Next_5Y_Pct": 7.0,
            "EPS_Next_Y_Pct": 6.0,
            "LT_Debt_Eq": 0.7,
            "Debt_Eq": 1.2,
            "Quick_Ratio": 0.9,
            "Shares_3Y_Change_Pct": 0.5,
            "Current_PER": 24.0,
            "Fwd_PER": 22.6,
            "Fwd_PEG": 3.2,
            "PER_5Y_Median": 22.0,
            "PER_1Y_Median": 23.0,
            "PER_5Y_Discount_Pct": -9.1,
            "PER_1Y_Discount_Pct": -4.3,
            "Current_EV_EBITDA": 15.0,
            "EV_EBITDA_5Y_Median": 14.0,
            "EV_EBITDA_5Y_Discount_Pct": -7.1,
        }

        macro_early_def = {"macro_status": "RED", "tactical_action": "LOCK_DEFENSE", "position_scale": 0.0, "market_sell_mode": "DEFENSE_EARLY_10_15"}
        sdf = scorer.score_universe(
            pd.DataFrame([pltr_row, nvda_rebound, nvda_eps_cut, msft_first_buy, msft_falling, aapl_minor_trim, weak_trend]),
            macro_dash=macro_early_def,
        )
        rmap = {r["Ticker"]: r for _, r in sdf.iterrows()}

        # PLTR checks: 0 discount pts, OVERVALUED_HOT, SELL_TRIM_10_20, excluded from buy/Top5
        self.assertEqual(rmap["PLTR_X"]["Score_Details"]["valuation"]["per_5y_discount"], 0.0)
        self.assertEqual(rmap["PLTR_X"]["Score_Details"]["valuation"]["ev_ebitda_5y_discount"], 0.0)
        self.assertEqual(rmap["PLTR_X"]["Bento_Bucket"], "OVERVALUED_HOT")
        self.assertEqual(rmap["PLTR_X"]["Action_Signal"], config.ACTION_SIGNAL_LABELS["HOLD"])
        self.assertEqual(rmap["PLTR_X"]["Sell_Signal_Code"], "SELL_TRIM_10_20")

        # NVDA_REB -> STRONG_BUY & HOLD_KEEP_0; NVDA_EPSCUT -> blocked from STRONG_BUY & SELL_FUNDAMENTAL_EXIT
        self.assertEqual(rmap["NVDA_REB"]["Action_Signal"], config.ACTION_SIGNAL_LABELS["STRONG_BUY"])
        self.assertEqual(rmap["NVDA_REB"]["Bento_Bucket"], "STRONG_BUY")
        self.assertEqual(rmap["NVDA_REB"]["Sell_Signal_Code"], "HOLD_KEEP_0")

        self.assertNotEqual(rmap["NVDA_EPSCUT"]["Action_Signal"], config.ACTION_SIGNAL_LABELS["STRONG_BUY"])
        self.assertEqual(rmap["NVDA_EPSCUT"]["Sell_Signal_Code"], "SELL_FUNDAMENTAL_EXIT")

        # MSFT_FB -> FIRST_BUY; MSFT_FALL -> WATCHLIST_TOP5 (blocked from FIRST_BUY by FALLING_WAIT)
        self.assertEqual(rmap["MSFT_FB"]["Action_Signal"], config.ACTION_SIGNAL_LABELS["FIRST_BUY"])
        self.assertEqual(rmap["MSFT_FB"]["Bento_Bucket"], "FIRST_BUY")
        self.assertEqual(rmap["MSFT_FB"]["Sell_Signal_Code"], "HOLD_KEEP_0")
        self.assertNotEqual(rmap["MSFT_FALL"]["Action_Signal"], config.ACTION_SIGNAL_LABELS["FIRST_BUY"])

        # AAPL_MINOR -> SELL_MINOR_5_10 (also verify FY1 implied target reached path)
        self.assertEqual(rmap["AAPL_MINOR"]["Sell_Signal_Code"], "SELL_MINOR_5_10")
        fy1_hit_sell = scorer.evaluate_stock_sell_signal(
            dict(rmap["MSFT_FB"].to_dict(), Close=440.0, BB20_pct_b=0.84, Stock_RSI14=66.0, Implied_FY1_Target_Price=435.0)
        )
        self.assertEqual(fy1_hit_sell["Sell_Signal_Code"], "SELL_MINOR_5_10")

        # WEAK_TREND: SELL_TRIM_10_20 under DEFENSE_EARLY_10_15, suppressed to HOLD_KEEP_0 under PANIC_SELL_BLOCK_0
        self.assertLess(float(rmap["WEAK_TREND"]["Fundamental_Score"]), 55.0)
        self.assertEqual(rmap["WEAK_TREND"]["Sell_Signal_Code"], "SELL_TRIM_10_20")
        macro_panic_block = {"macro_status": "RED", "tactical_action": "LOCK_DEFENSE", "position_scale": 0.0, "market_sell_mode": "PANIC_SELL_BLOCK_0"}
        panic_eval = scorer.evaluate_stock_sell_signal(rmap["WEAK_TREND"], macro_dash=macro_panic_block)
        self.assertEqual(panic_eval["Sell_Signal_Code"], "HOLD_KEEP_0")

        # Verify `ai_analyst._build_analyst_prompt` (`ai_report:v8:`) injects 4-stage sell verdict cleanly without raw enum codes
        ai_p = ai_analyst._build_analyst_prompt(rmap["PLTR_X"].to_dict(), [], macro_context=macro_early_def)
        self.assertIn("보유자 매도·익절 판정(4단계):", ai_p)
        self.assertIn("분할 익절 · 비중 축소 10~20%", ai_p)
        for raw_enum in ("SELL_TRIM_10_20", "SELL_FUNDAMENTAL_EXIT", "HOLD_KEEP_0", "DEFENSE_EARLY_10_15", "PANIC_SELL_BLOCK_0"):
            self.assertNotIn(raw_enum, ai_p)

    def test_32_colorblind_safe_3shape_symbols_charts_and_zero_traffic_light_emojis(self) -> None:
        """Verify 3-shape symbol classes (`uv-sym-buy`/`uv-sym-hold`/`uv-sym-sell`), 6 Plotly charts, and zero `🟢`/`🔴` UI leakage."""
        # 1) Buy / Stable / Caution tones -> `uv-sym-buy` (`●`)
        for buy_tone, css_color in (
            ("COBALT", "uv-sym-cobalt"),
            ("GREEN", "uv-sym-cobalt"),
            ("SKY", "uv-sym-sky"),
            ("BLUE", "uv-sym-sky"),
            ("PURPLE", "uv-sym-purple"),
            ("GOLD", "uv-sym-gold"),
            ("YELLOW", "uv-sym-gold"),
        ):
            sym_html = ui_styles.render_symbol_html(buy_tone)
            self.assertIn("uv-sym-buy", sym_html)
            self.assertIn(css_color, sym_html)
            self.assertNotIn("uv-sym-hold", sym_html)
            self.assertNotIn("uv-sym-sell", sym_html)
            self.assertEqual(ui_styles.get_unicode_shape_char(buy_tone), "●")

        # 2) Hold / Wait / Neutral tones -> `uv-sym-hold` (`○`)
        for hold_tone in ("SLATE", "HOLD", "WAIT", "NEUTRAL", "GRAY"):
            sym_html = ui_styles.render_symbol_html(hold_tone)
            self.assertIn("uv-sym-hold", sym_html)
            self.assertIn("uv-sym-slate", sym_html)
            self.assertNotIn("uv-sym-buy", sym_html)
            self.assertNotIn("uv-sym-sell", sym_html)
            self.assertEqual(ui_styles.get_unicode_shape_char(hold_tone), "○")

        # 3) Sell / Overheat / Risk / Lock tones -> `uv-sym-sell` (`■`)
        for sell_tone, css_color in (
            ("ORANGE", "uv-sym-orange"),
            ("SELL_MINOR", "uv-sym-orange"),
            ("SELL_TRIM", "uv-sym-orange"),
            ("BURGUNDY", "uv-sym-burgundy"),
            ("RED", "uv-sym-burgundy"),
            ("BLOCKED", "uv-sym-burgundy"),
            ("SELL_EXIT", "uv-sym-burgundy"),
        ):
            sym_html = ui_styles.render_symbol_html(sell_tone)
            self.assertIn("uv-sym-sell", sym_html)
            self.assertIn(css_color, sym_html)
            self.assertNotIn("uv-sym-buy", sym_html)
            self.assertNotIn("uv-sym-hold", sym_html)
            self.assertEqual(ui_styles.get_unicode_shape_char(sell_tone), "■")

        # 4) Plain-text emoji sanitizer eliminates all `🟢` / `🔴` / `⛔` / `⚠️` / `🟠`
        for raw_txt in (
            "🟢 강력 분할매수",
            "🔴 실적 하향 주의",
            "⛔ 상위 경보 우선 (진입 보류)",
            "⚠️ 실적 하향 주의",
            "🟠 단기 과열 (추격 매수 자제)",
            "👀 저평가 우량 Top 5",
        ):
            cleaned = ui_styles.to_colorblind_safe_text(raw_txt)
            self.assertNotIn("🟢", cleaned)
            self.assertNotIn("🔴", cleaned)
            self.assertNotIn("⛔", cleaned)
            self.assertNotIn("⚠️", cleaned)
            self.assertNotIn("🟠", cleaned)

        # 5) Zero `🟢` / `🔴` in `app.py` and `charts.py`, and colorblind-safe technical chart lines
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        charts_src = (ROOT / "charts.py").read_text(encoding="utf-8")
        self.assertNotIn("🟢", app_src)
        self.assertNotIn("🔴", app_src)
        self.assertNotIn("🟢", charts_src)
        self.assertNotIn("🔴", charts_src)
        for banned_hex in ("#10b981", "#059669", "#22c55e", "#4ade80", "#34d399", "#ef4444", "#f43f5e"):
            self.assertNotIn(banned_hex, charts_src.lower())

        dates = pd.bdate_range("2026-06-01", periods=50)
        p_df = pd.DataFrame(
            {
                "Open": np.linspace(120, 100, 50),
                "High": np.linspace(122, 102, 50),
                "Low": np.linspace(118, 96, 50),
                "Close": np.linspace(119, 98, 50),
                "SMA_200": np.full(50, 112.0),
                "BB40_upper": np.full(50, 125.0),
                "BB40_mid": np.full(50, 110.0),
                "BB40_lower": np.full(50, 99.0),
            },
            index=dates,
        )
        fig_tech = charts.build_technical_entry_chart("NVDA", p_df, lookback_years=1)
        trace_by_name = {t.name: t for t in fig_tech.data}
        bb_low_trace = next(t for nm, t in trace_by_name.items() if "볼린저밴드(40,2) 하단" in nm)
        sma200_trace = next(t for nm, t in trace_by_name.items() if "200일 이동평균선" in nm)
        bb_up_trace = next(t for nm, t in trace_by_name.items() if "BB(40,2) 상단" in nm)
        self.assertEqual(bb_low_trace.line.color, "#0055D4")
        self.assertEqual(sma200_trace.line.color, "#EA580C")
        self.assertEqual(bb_up_trace.line.color, "#BE123C")
        self.assertEqual(bb_up_trace.line.dash, "dot")

    def test_33_view3_default_scoreboard_signal_filter_exact_parity_and_pinned_ticker(self) -> None:
        """Verify View 3 `'종합 점수 보드'` default, 1:1 `투자 신호 필터` == DataFrame parity, 4-tier sell labels, and `pinned=True`."""
        import streamlit as st

        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")
        wanted_names = {
            "VIEW3_ACTION_SIGNAL_MAP",
            "ACTION_SIGNAL_DISPLAY",
            "VIEW3_SELL_SIGNAL_MAP",
            "VIEW3_DEFAULT_BOARD_MODE",
            "VIEW3_BOARD_MODES",
        }
        wanted_funcs = {
            "_display_signal",
            "_display_sell_signal",
            "apply_view3_filters",
            "build_view3_column_configs",
        }
        body_nodes = [
            node
            for node in tree.body
            if (
                (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted_names for t in node.targets))
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_names)
                or (isinstance(node, ast.FunctionDef) and node.name in wanted_funcs)
            )
        ]
        ns: dict[str, object] = {
            "Any": object,
            "pd": pd,
            "st": st,
            "ACTION_SIGNAL_LABELS": config.ACTION_SIGNAL_LABELS,
            "to_colorblind_safe_text": ui_styles.to_colorblind_safe_text,
        }
        exec(compile(ast.Module(body=body_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns)

        self.assertEqual(ns["VIEW3_DEFAULT_BOARD_MODE"], "종합 점수 보드")
        self.assertEqual(ns["VIEW3_BOARD_MODES"], ("종합 점수 보드", "섹터별 밸류·마진 비교"))

        sig_map = ns["VIEW3_ACTION_SIGNAL_MAP"]
        sell_map = ns["VIEW3_SELL_SIGNAL_MAP"]
        disp_sig_fn = ns["_display_signal"]
        disp_sell_fn = ns["_display_sell_signal"]
        apply_fn = ns["apply_view3_filters"]
        col_cfg_fn = ns["build_view3_column_configs"]
        assert isinstance(sig_map, dict) and isinstance(sell_map, dict)
        assert callable(disp_sig_fn) and callable(disp_sell_fn) and callable(apply_fn) and callable(col_cfg_fn)

        # Zero `🟢`/`🔴` in any View 3 signal or sell display label
        for v in (*sig_map.values(), *sell_map.values()):
            self.assertNotIn("🟢", str(v))
            self.assertNotIn("🔴", str(v))

        # Exact 1:1 string match between multiselect filter options and DataFrame `투자 신호` column values
        sample_df = pd.DataFrame(
            [
                {"Ticker": "NVDA", "Sector": "Technology", "Index_Tag": "BOTH", "Track": "Standard", "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"], "Sell_Signal_Code": "HOLD_KEEP_0"},
                {"Ticker": "MSFT", "Sector": "Technology", "Index_Tag": "BOTH", "Track": "Standard", "Action_Signal": config.ACTION_SIGNAL_LABELS["FIRST_BUY"], "Sell_Signal_Code": "SELL_MINOR_5_10"},
                {"Ticker": "GOOGL", "Sector": "Communication Services", "Index_Tag": "BOTH", "Track": "Standard", "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"], "Sell_Signal_Code": "HOLD_KEEP_0"},
                {"Ticker": "PLTR", "Sector": "Technology", "Index_Tag": "SP500", "Track": "Standard", "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"], "Sell_Signal_Code": "SELL_TRIM_10_20"},
                {"Ticker": "NKE", "Sector": "Consumer Cyclical", "Index_Tag": "SP500", "Track": "Standard", "Action_Signal": config.ACTION_SIGNAL_LABELS["WARNING"], "Sell_Signal_Code": "SELL_FUNDAMENTAL_EXIT"},
            ]
        )
        all_signals = [
            config.ACTION_SIGNAL_LABELS["STRONG_BUY"],
            config.ACTION_SIGNAL_LABELS["FIRST_BUY"],
            config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"],
            config.ACTION_SIGNAL_LABELS["HOLD"],
            config.ACTION_SIGNAL_LABELS["WARNING"],
        ]
        filter_options = [sig_map[s] for s in all_signals if s in set(sample_df["Action_Signal"])]
        df_signal_col = sample_df["Action_Signal"].map(disp_sig_fn).tolist()
        self.assertEqual(set(filter_options), set(df_signal_col))

        # Selecting each filter option in `투자 신호 필터` matches exact row with 0 mismatches
        for opt_lbl, expected_tkr in zip(filter_options, ["NVDA", "MSFT", "GOOGL", "PLTR", "NKE"]):
            sub = apply_fn(sample_df, selected_signals=[opt_lbl])
            self.assertEqual(sub["Ticker"].tolist(), [expected_tkr])

        # Verify 4-stage `보유·매도 신호` display labels
        df_sell_col = sample_df["Sell_Signal_Code"].map(disp_sell_fn).tolist()
        self.assertEqual(
            df_sell_col,
            [
                "⚪ 보유 유지 (0%)",
                "🟧 소폭 익절 (5~10%)",
                "⚪ 보유 유지 (0%)",
                "🟧 분할 익절 (10~20%)",
                "🟥 실적 훼손 (50%+)",
            ],
        )

        # Verify `종목` pinned=True on both View 3 tables + `보유·매도 신호` column config
        sb_cfg, vm_cfg = col_cfg_fn("40", "40", "20")
        self.assertTrue(sb_cfg["종목"].get("pinned"))
        self.assertTrue(vm_cfg["종목"].get("pinned"))
        self.assertEqual(sb_cfg["Sell_Signal_Label"]["label"], "보유·매도 신호")

    def test_34_view2_detail_summary_no_duplicate_pct_no_raw_both_hash_and_twoway_refs(self) -> None:
        """Verify View 2 (`02 종목 상세`) has zero duplicate `(50%)`, zero `BOTH · #` raw codes, and renders two-way reference lines."""
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")

        # 1) Static source guards on View 2 summary templates
        self.assertNotIn("BOTH · #", app_src)
        self.assertNotIn("(#{int(", app_src)
        self.assertIn("목표 매수가 도달 시 권장 예산 · 평소 예산의 {scale_pct_int}%", app_src)
        self.assertIn("익절·저항 참고선", app_src)
        self.assertIn("추세 방어선", app_src)

        # 2) Extract `_CARD_INDEX_LABEL_MAP`, `_STAGE5_BADGE_MAP`, `_SELL_BADGE_UI_SPEC`, `_render_sell_signal_badge_html`
        tree = ast.parse(app_src, filename="app.py")
        wanted_names = {"_CARD_INDEX_LABEL_MAP", "_STAGE5_BADGE_MAP", "_SELL_BADGE_UI_SPEC"}
        wanted_funcs = {"_render_sell_signal_badge_html"}
        body_nodes = [
            node
            for node in tree.body
            if (
                (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted_names for t in node.targets))
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted_names)
                or (isinstance(node, ast.FunctionDef) and node.name in wanted_funcs)
            )
        ]
        ns: dict[str, object] = {
            "Any": object,
            "pd": pd,
            "evaluate_stock_sell_signal": scorer.evaluate_stock_sell_signal,
            "render_status_badge_html": ui_styles.render_status_badge_html,
            "_esc_tip": ui_styles._esc_tip,
            "_tip_html": ui_styles._tip_html,
        }
        exec(compile(ast.Module(body=body_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns)

        idx_map = ns["_CARD_INDEX_LABEL_MAP"]
        st5_map = ns["_STAGE5_BADGE_MAP"]
        sell_badge_fn = ns["_render_sell_signal_badge_html"]
        assert isinstance(idx_map, dict) and isinstance(st5_map, dict) and callable(sell_badge_fn)

        self.assertEqual(idx_map["BOTH"], "S&P 500·NDX100")
        self.assertEqual(idx_map["SP500"], "S&P 500")
        self.assertEqual(idx_map["NDX100"], "Nasdaq-100")

        # Verify dropdown format matches `NVDA — NVIDIA Corp (1위 · 93.6점 · ⚪ 목표가 대기)`
        q_watch_lbl = ui_styles.to_colorblind_safe_text(st5_map["QUALITY_WATCH"][0])
        dd_label = f"NVDA — NVIDIA Corp (1위 · 93.6점 · {q_watch_lbl})"
        self.assertEqual(dd_label, "NVDA — NVIDIA Corp (1위 · 93.6점 · ⚪ 목표가 대기)")
        self.assertNotIn("BOTH", dd_label)
        self.assertNotIn("#", dd_label)

        # Verify 4-stage sell badge HTML shapes: HOLD_KEEP_0 -> `uv-sym-hold`, SELL_* -> `uv-sym-sell`
        b_hold = str(sell_badge_fn({"Sell_Signal_Code": "HOLD_KEEP_0", "Sell_Signal_Label": "보유 유지 · 0% 매도", "Sell_Pct_Guide": "0%", "Sell_Reason": "정상"}))
        b_minor = str(sell_badge_fn({"Sell_Signal_Code": "SELL_MINOR_5_10", "Sell_Signal_Label": "소폭 익절", "Sell_Pct_Guide": "5~10%", "Sell_Reason": "단기 과열"}))
        b_exit = str(sell_badge_fn({"Sell_Signal_Code": "SELL_FUNDAMENTAL_EXIT", "Sell_Signal_Label": "실적 훼손", "Sell_Pct_Guide": "50%+", "Sell_Reason": "실적 악화"}))
        self.assertIn("uv-sym-hold uv-sym-slate", b_hold)
        self.assertIn("보유 유지 0%", b_hold)
        self.assertIn("uv-sym-sell uv-sym-orange", b_minor)
        self.assertIn("소폭 익절 5&#126;10%", b_minor)
        self.assertIn("uv-sym-sell uv-sym-burgundy", b_exit)
        self.assertIn("실적 훼손 50%+", b_exit)

    def test_35_watchlist_memo_per_profile_dollar_escape_and_instant_unstar_deletion(self) -> None:
        """Verify per-profile Memo save/load, multi-`$` `&#36;` escape, 120-char cap, and instant unstar deletion."""
        import base64

        # 1) HTML & multi-dollar LaTeX guard (`$` -> `&#36;`, `<script>` -> `&lt;script&gt;`)
        raw_memo = '  평단 $138 보유, $185 도달 시 10% 익절 <script>alert("$1")</script>  '
        norm_memo = watchlist_store.normalize_memo_text(raw_memo)
        self.assertEqual(norm_memo, '평단 $138 보유, $185 도달 시 10% 익절 <script>alert("$1")</script>')

        escaped = ui_styles.escape_memo_html(norm_memo)
        self.assertNotIn("$", escaped)
        self.assertIn("&#36;138", escaped)
        self.assertIn("&#36;185", escaped)
        self.assertIn("&lt;script&gt;", escaped)
        self.assertNotIn("<script>", escaped)

        box_html = ui_styles.render_memo_box_html("평단 $138 보유, $185 도달 시 10% 익절")
        self.assertIn('class="uv-memo-box"', box_html)
        self.assertIn('class="uv-memo-lbl">Memo<', box_html)
        self.assertIn("평단 &#36;138 보유, &#36;185 도달 시 10% 익절", box_html)
        self.assertNotIn("$", box_html)
        self.assertEqual(ui_styles.render_memo_box_html("   "), "")

        # 120-char truncation & empty-string key removal
        long_memo = "가" * 145
        self.assertEqual(len(watchlist_store.normalize_memo_text(long_memo)), 120)
        cleaned_dict = watchlist_store.normalize_watchlist_memos(
            {"nvda": "  평단 $120  ", "msft": "   ", "AAPL": "매수 금지(리스트 외)"},
            active_tickers=["NVDA", "MSFT"],
        )
        self.assertEqual(cleaned_dict, {"NVDA": "평단 $120"})

        # 2) Local & GitHub Contents API (`data-history`) per-profile isolation + backward compatibility + instant deletion
        class _FakeResp:
            def __init__(self, status_code: int, payload: dict[str, object] | None = None, text: str = "") -> None:
                self.status_code = status_code
                self._payload = payload or {}
                self.text = text

            def json(self) -> dict[str, object]:
                return dict(self._payload)

        class _FakeGitHubSession:
            def __init__(self) -> None:
                self.files: dict[str, dict[str, object]] = {}
                self.seq = 1

            def get(self, url: str, headers: object = None, params: object = None, timeout: float = 6.0) -> _FakeResp:
                _ = (headers, params, timeout)
                if "/contents/" in url:
                    rel = url.split("/contents/", 1)[1]
                    if rel in self.files:
                        return _FakeResp(200, self.files[rel])
                    return _FakeResp(404, text="Not Found")
                return _FakeResp(200, {"default_branch": "main", "permissions": {"push": True}})

            def put(self, url: str, headers: object = None, json: dict[str, object] | None = None, timeout: float = 8.0) -> _FakeResp:
                _ = (headers, timeout)
                assert isinstance(json, dict)
                rel = url.split("/contents/", 1)[1]
                new_sha = f"sha_{self.seq}"
                self.seq += 1
                self.files[rel] = {"sha": new_sha, "content": json["content"]}
                return _FakeResp(200, {"content": {"sha": new_sha}})

        fake_gh = _FakeGitHubSession()
        with tempfile.TemporaryDirectory(prefix="uvs_memo_prof_") as tmp:
            t_root = pathlib.Path(tmp)

            # Save memos across `default` (`본인`), `bg` (`BG`), and `sm` (`SM`)
            watchlist_store.save_watchlist_record(
                ["NVDA", "brk.b"],
                memos={"nvda": "평단 $138 보유, $185 도달 시 10% 익절", "brk.b": "장기 코어 보유"},
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="default",
                base_dir=t_root,
            )
            watchlist_store.save_watchlist_record(
                ["NVDA", "TSM"],
                memos={"NVDA": "BG 계좌 $125 매수", "TSM": "실적 발표 후 분할 진입"},
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="BG",
                base_dir=t_root,
            )

            rec_def = watchlist_store.load_watchlist_record(
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="default",
                base_dir=t_root,
            )
            rec_bg = watchlist_store.load_watchlist_record(
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="bg",
                base_dir=t_root,
            )
            self.assertEqual(rec_def["tickers"], ["NVDA", "BRK-B"])
            self.assertEqual(
                rec_def["memos"],
                {"NVDA": "평단 $138 보유, $185 도달 시 10% 익절", "BRK-B": "장기 코어 보유"},
            )
            self.assertEqual(rec_bg["memos"], {"NVDA": "BG 계좌 $125 매수", "TSM": "실적 발표 후 분할 진입"})

            # Verify `scripts/collect_estimates.py` backward compatibility with new `"memos"` JSON schema
            data_dir = t_root / "data"
            for rel_name in ("watchlist.json", "watchlist_bg.json"):
                raw_b64 = str(fake_gh.files[f"data/{rel_name}"]["content"])
                (data_dir / rel_name).write_text(base64.b64decode(raw_b64).decode("utf-8"), encoding="utf-8")
            union_syms = collect_estimates._load_sibling_watchlist_tickers(data_dir / "estimate_snapshots.csv")
            self.assertEqual(union_syms, ["NVDA", "BRK-B", "TSM"])

            # Verify instant memo deletion on unstar (star toggle OR multiselect removal) without affecting other tickers/profiles
            toggled_list, is_added = watchlist_store.compute_toggled_watchlist(rec_def["tickers"], "NVDA")
            self.assertFalse(is_added)
            self.assertEqual(toggled_list, ["BRK-B"])
            after_unstar = watchlist_store.save_watchlist_record(
                toggled_list,
                known_sha=rec_def["sha"],
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="default",
                base_dir=t_root,
            )
            self.assertEqual(after_unstar["tickers"], ["BRK-B"])
            self.assertNotIn("NVDA", after_unstar["memos"])
            self.assertEqual(after_unstar["memos"], {"BRK-B": "장기 코어 보유"})

            # Re-adding NVDA later must NOT resurrect its deleted memo, while BG's NVDA memo stays untouched
            readded = watchlist_store.save_watchlist_record(
                ["BRK-B", "NVDA"],
                known_sha=after_unstar["sha"],
                repo="owner/repo",
                token="ghp_valid_test_tok",
                session=fake_gh,
                user_id="default",
                base_dir=t_root,
            )
            self.assertNotIn("NVDA", readded["memos"])
            self.assertEqual(
                watchlist_store.load_watchlist_record(
                    repo="owner/repo",
                    token="ghp_valid_test_tok",
                    session=fake_gh,
                    user_id="bg",
                    base_dir=t_root,
                )["memos"]["NVDA"],
                "BG 계좌 $125 매수",
            )

            # Verify shared `ai_analyst._build_analyst_prompt` never receives personal memos
            ai_prompt = ai_analyst._build_analyst_prompt({"Ticker": "NVDA", "Company": "NVIDIA Corp", "Track": "Standard"}, [])
            self.assertNotIn("평단 $138", ai_prompt)
            self.assertNotIn("BG 계좌", ai_prompt)

    def test_36_resolve_default_detail_ticker_three_tier_priority(self) -> None:
        """Verify `resolve_default_detail_ticker` 3-tier priority: Watchlist #1 -> STRONG_BUY/FIRST_BUY #1 -> Universe #1."""
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "resolve_default_detail_ticker"
        )
        ns: dict[str, object] = {
            "Iterable": object,
            "pd": pd,
            "ACTION_SIGNAL_LABELS": config.ACTION_SIGNAL_LABELS,
            "normalize_ticker": config.normalize_ticker,
        }
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), filename="app.py", mode="exec"), ns)
        resolve_fn = ns["resolve_default_detail_ticker"]
        assert callable(resolve_fn)

        df_all_tiers = pd.DataFrame(
            [
                {"Ticker": "AVGO", "Total_Score": 94.0, "Rank": 1, "Close": 180.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]},
                {"Ticker": "MSFT", "Total_Score": 91.5, "Rank": 2, "Close": 415.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["FIRST_BUY"]},
                {"Ticker": "META", "Total_Score": 89.2, "Rank": 3, "Close": 560.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"]},
                {"Ticker": "GOOGL", "Total_Score": 86.0, "Rank": 4, "Close": 172.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["STRONG_BUY"]},
                {"Ticker": "BRK-B", "Total_Score": 74.0, "Rank": 12, "Close": 452.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"]},
                {"Ticker": "BAD_NAN", "Total_Score": 50.0, "Rank": 70, "Close": np.nan, "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"]},
            ]
        )

        # 1순위: First valid ticker in active profile's watchlist (registration order, skips invalid/unpriced, normalizes `brk.b`)
        self.assertEqual(resolve_fn(df_all_tiers, ["INVALID_XYZ", "BAD_NAN", "brk.b", "GOOGL"]), "BRK-B")
        self.assertEqual(resolve_fn(df_all_tiers, ["goog", "BRK-B"]), "GOOGL")

        # 2순위-A: Empty watchlist -> highest `Total_Score` among `STRONG_BUY` (`META` 89.2 > `GOOGL` 86.0, ahead of 94.0 Top5)
        self.assertEqual(resolve_fn(df_all_tiers, []), "META")
        self.assertEqual(resolve_fn(df_all_tiers, ["NOT_IN_UNIVERSE"]), "META")

        # 2순위-B: Empty watchlist & no `STRONG_BUY` -> highest `Total_Score` among `FIRST_BUY` (`MSFT` 91.5 > `AMZN` 88.0)
        df_no_sb = pd.DataFrame(
            [
                {"Ticker": "AVGO", "Total_Score": 94.0, "Rank": 1, "Close": 180.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]},
                {"Ticker": "AMZN", "Total_Score": 88.0, "Rank": 3, "Close": 205.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["FIRST_BUY"]},
                {"Ticker": "MSFT", "Total_Score": 91.5, "Rank": 2, "Close": 415.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["FIRST_BUY"]},
            ]
        )
        self.assertEqual(resolve_fn(df_no_sb, []), "MSFT")

        # 3순위: Empty watchlist & neither `STRONG_BUY` nor `FIRST_BUY` -> overall universe #1 by `Total_Score` (`LLY` 92.4)
        df_hold_only = pd.DataFrame(
            [
                {"Ticker": "JPM", "Total_Score": 79.0, "Rank": 2, "Close": 238.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["HOLD"]},
                {"Ticker": "LLY", "Total_Score": 92.4, "Rank": 1, "Close": 790.0, "Action_Signal": config.ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]},
            ]
        )
        self.assertEqual(resolve_fn(df_hold_only, []), "LLY")
        self.assertEqual(resolve_fn(pd.DataFrame(), ["NVDA"]), "")

    def test_37_term_premium_treasury_curve_daily_bridge_official_replace_and_fallback(self) -> None:
        """Verify `THREEFYTP10` 3-factor Treasury yield bridge, clamping, premarket exclusion, official replacement, and fallback."""
        self.assertEqual(macro_engine.MACRO_CACHE_KEY, "macro:official_3tier_v8")

        rng = np.random.default_rng(20270101)
        n_total = 260
        b_dates = pd.bdate_range("2025-12-26", periods=n_total)  # 260 US business days
        gspc_s = pd.Series(np.linspace(5800.0, 6250.0, n_total), index=b_dates)

        dy10 = rng.normal(0.0, 0.04, size=n_total)
        dy5 = 0.85 * dy10 + rng.normal(0.0, 0.02, size=n_total)
        dy3m = rng.normal(0.0, 0.015, size=n_total)

        # True 3-factor sensitivity: ΔTP = 0.80 * Δy10 - 0.30 * Δy5 - 0.10 * Δy3m
        true_betas = np.array([0.80, -0.30, -0.10], dtype="float64")
        # Inject one extreme jump on the last completed trading day (`n_total - 1`) to test `[-0.25, +0.25]` %p clamping
        dy10[-1] = 0.80
        dy5[-1] = 0.10
        dy3m[-1] = 0.00  # raw predicted ΔTP[-1] = 0.80*0.80 - 0.30*0.10 = +0.61%p -> must clamp to +0.25%p!

        y10_vals = 4.20 + np.cumsum(dy10)
        y5_vals = 4.00 + np.cumsum(dy5)
        y3m_vals = 4.30 + np.cumsum(dy3m)

        dtp_true = (np.column_stack([dy10, dy5, dy3m]) @ true_betas)
        dtp_true[0] = 0.0
        tp_full_vals = 0.35 + np.cumsum(dtp_true)

        # Official FRED `THREEFYTP10` stops 4 trading days before latest completed `^GSPC` close
        n_gap = 4
        tp_official_lagged = pd.Series(tp_full_vals[:-n_gap], index=b_dates[:-n_gap])
        t_official_str = str(b_dates[-n_gap - 1].date())
        t_latest_str = str(b_dates[-1].date())
        off_last_val = float(tp_official_lagged.iloc[-1])

        # Append a future pre-market bar (`b_dates[-1] + 3 days`) onto Treasury yields ahead of `^GSPC` -> must be ignored!
        premarket_dt = b_dates[-1] + pd.Timedelta(days=3)
        tnx_with_pre = pd.Series(np.append(y10_vals, y10_vals[-1] + 0.50), index=b_dates.append(pd.DatetimeIndex([premarket_dt])))
        fvx_with_pre = pd.Series(np.append(y5_vals, y5_vals[-1] + 0.40), index=b_dates.append(pd.DatetimeIndex([premarket_dt])))
        irx_with_pre = pd.Series(np.append(y3m_vals, y3m_vals[-1] + 0.10), index=b_dates.append(pd.DatetimeIndex([premarket_dt])))

        post_close_et = pd.Timestamp(f"{t_latest_str} 18:00:00", tz="America/New_York")
        yf_map = {
            "^GSPC": gspc_s,
            "^TNX": tnx_with_pre,
            "^FVX": fvx_with_pre,
            "^IRX": irx_with_pre,
        }

        # 1) Daily Treasury-curve extension over 4-day FRED lag (with pre-market bar excluded & +0.25%p daily clamp enforced)
        tp_card = macro_engine._eval_term_premium_10y(tp_official_lagged, yf_map=yf_map, now_et=post_close_et)
        self.assertTrue(tp_card["is_bridged"])
        self.assertEqual(tp_card["bridged_days"], n_gap)
        self.assertEqual(tp_card["frequency"], "[일간·실시간 보정]")
        self.assertEqual(tp_card["official_as_of"], t_official_str)
        self.assertEqual(tp_card["as_of"], t_latest_str)

        expected_changes = np.clip(dtp_true[-n_gap:], -0.25, 0.25)
        self.assertAlmostEqual(float(expected_changes[-1]), 0.25, places=6)
        expected_final_tp = off_last_val + float(np.sum(expected_changes))
        self.assertAlmostEqual(float(tp_card["value"]), round(expected_final_tp, 3), places=3)
        self.assertAlmostEqual(float(tp_card["delta"]), 0.25, places=3)

        expected_note = (
            f"공식 FRED 확정치({t_official_str}: {off_last_val:+.2f}%) 이후 최근 {n_gap}거래일은 "
            "미국 국채 수익률 곡선(^IRX·^FVX·^TNX) 변동분으로 일별 산출된 추정치이며, "
            "연준 주간 발표 시 확정치로 자동 교체됩니다."
        )
        self.assertEqual(tp_card["bridge_tooltip_note"], expected_note)

        # Verify `.uv-tooltip` in `app._build_indicator_card_html` displays both `[일간·실시간 보정]` and the bridge notice
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")
        ind_nodes = [
            node
            for node in tree.body
            if (
                (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "tone_css_map" for t in node.targets))
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "INDICATOR_THRESHOLDS_TIP")
                or (isinstance(node, ast.FunctionDef) and node.name == "_build_indicator_card_html")
            )
        ]
        ns_card: dict[str, object] = {
            "Any": object,
            "_compact_html": ui_styles._compact_html,
            "_esc_tip": ui_styles._esc_tip,
            "_tip_html": ui_styles._tip_html,
            "render_dot_html": ui_styles.render_dot_html,
            "render_status_badge_html": ui_styles.render_status_badge_html,
        }
        exec(compile(ast.Module(body=ind_nodes, type_ignores=[]), filename="app.py", mode="exec"), ns_card)
        card_html = str(ns_card["_build_indicator_card_html"](tp_card))  # type: ignore[operator]
        self.assertIn("[일간·실시간 보정]", card_html)
        self.assertIn("미국 국채 수익률 곡선(^IRX·^FVX·^TNX) 변동분으로 일별 산출된 추정치", card_html)

        # Verify intraday unfinished `^GSPC` bar (< 16:15 ET on `t_latest_str`) steps back 1 trading day (`n_gap - 1 = 3`)
        intraday_et = pd.Timestamp(f"{t_latest_str} 10:45:00", tz="America/New_York")
        tp_intraday = macro_engine._eval_term_premium_10y(tp_official_lagged, yf_map=yf_map, now_et=intraday_et)
        self.assertTrue(tp_intraday["is_bridged"])
        self.assertEqual(tp_intraday["bridged_days"], n_gap - 1)
        self.assertEqual(tp_intraday["as_of"], str(b_dates[-2].date()))

        # 2) Weekly official FRED release arrives up to `t_latest_str` -> exact official value replaces bridged estimates
        official_updated = pd.concat(
            [
                tp_official_lagged,
                pd.Series([0.51, 0.54, 0.56, 0.59], index=b_dates[-n_gap:]),
            ]
        )
        tp_after_fed = macro_engine._eval_term_premium_10y(official_updated, yf_map=yf_map, now_et=post_close_et)
        self.assertFalse(tp_after_fed["is_bridged"])
        self.assertEqual(tp_after_fed["bridged_days"], 0)
        self.assertEqual(tp_after_fed["frequency"], "[일간]")
        self.assertEqual(tp_after_fed["as_of"], t_latest_str)
        self.assertAlmostEqual(float(tp_after_fed["value"]), 0.59, places=3)
        self.assertEqual(tp_after_fed["bridge_tooltip_note"], "")

        # 3) Missing / failed Treasury yield series or >15-day gap -> safe zero-exception fallback to official latest value
        tp_fallback_missing = macro_engine._eval_term_premium_10y(
            tp_official_lagged,
            yf_map={"^GSPC": gspc_s, "^TNX": pd.Series(dtype="float64")},
            now_et=post_close_et,
        )
        self.assertFalse(tp_fallback_missing["is_bridged"])
        self.assertEqual(tp_fallback_missing["frequency"], "[일간]")
        self.assertEqual(tp_fallback_missing["as_of"], t_official_str)
        self.assertAlmostEqual(float(tp_fallback_missing["value"]), round(off_last_val, 3), places=3)

        tp_gap_20 = pd.Series(tp_full_vals[:-20], index=b_dates[:-20])
        tp_fallback_wide_gap = macro_engine._eval_term_premium_10y(tp_gap_20, yf_map=yf_map, now_et=post_close_et)
        self.assertFalse(tp_fallback_wide_gap["is_bridged"])
        self.assertEqual(tp_fallback_wide_gap["as_of"], str(b_dates[-21].date()))


if __name__ == "__main__":
    unittest.main()
