# Project Specification: US Mega-Cap Quality & Value Screener (`us-value-screener`)

## 1. Goal & Target Universe
- Build an on-demand interactive **Streamlit** dashboard in Python that evaluates and recommends high-quality yet historically undervalued US stocks, governed by a **zero-scraping, 100% official-API 3-Tier Top-Down Macro & Market Tactical framework** and on-demand Gemini AI qualitative diagnosis.
- **Target Universe (`TARGET_UNIVERSE_SIZE = 70`, Method B Sector-Balanced Core)**:
  1. **Step 1 Market-Cap Core**: Union of **S&P 500 Top 42** by Market Cap + **Nasdaq-100 Top 30** by Market Cap (`GOOGL`/`GOOG` consolidated into `GOOGL`; `BRK.B` normalized to `BRK-B`).
  2. **Step 2 Sector Minimum Quotas**: Supplemented from the S&P 500 Market-Cap pool so all 7 major sectors (`Technology`, `Healthcare`, `Financials`/`Financial`, `Industrials`, `Consumer Cyclical`, `Consumer Defensive`, `Communication Services`) contain **>= 5 stocks** and all 4 smaller sectors (`Energy`, `Utilities`, `Real Estate`, `Basic Materials`) contain **>= 3 stocks**.
  3. **Step 3 Exact 70-Stock Lock**: Filled with next-largest S&P 500 stocks if `< 70`, or trimmed from sectors exceeding minimum quotas (non-core additions trimmed first by lowest Market Cap) if `> 70`.
  - Static 70-stock sector-balanced `FALLBACK_UNIVERSE` in `config.py` guarantees identical 70-stock sector balance even during Finviz rate-limits.
  - Per-profile persistent `⭐ 관심종목` (`watchlist_store.py`) and temporary sidebar `+ 분석 티커 수동 추가 (유니버스 외)` tickers are automatically appended on top of the 70-stock base universe.

## 2. Directory Structure
```text
us-value-screener/
├── SPEC.md
├── .env                    # FRED_API_KEY, GEMINI_API_KEY, EDGAR_IDENTITY
├── .env.example
├── requirements.txt
├── app.py                  # Streamlit main entry, mtime hot-reload guard & 3-view top-down UI orchestration
├── ui_styles.py            # Okabe-Ito colorblind-safe 3-shape (`● / ○ / ■`) CSS, 4-tier typography & tooltip helpers
├── charts.py               # Pure Plotly interactive chart builders (6 colorblind-safe Light/Dark-adaptive charts)
├── config.py               # Thresholds, weights, ticker exceptions (V/MA vs Banks), env loader
├── db_cache.py             # SQLite local cache manager (TTL-based + Smart Refresh prefix purge)
├── universe.py             # S&P 500 Top 30 + Nasdaq-100 Top 30 fetcher & deduplicator
├── macro_engine.py         # Tier-1 Macro Gate (6) + Tier-2 Timing (4) + Priority Tree + Narrative Strategy Briefing
├── stock_engine.py         # Batch price, snapshot, 5Y SEC XBRL / yfinance financials, multiples & estimate revisions
├── scorer.py               # 100-point 2-track scoring, breakdown & cross-section commentary engine
├── ai_analyst.py           # On-demand Gemini API (`gemini-4-neon`) news & revision divergence analyzer (24h cache)
├── watchlist_store.py      # Multi-profile (`본인 / BG / SM`) Watchlist sync via GitHub `data-history` branch (`data/watchlist*.json`)
├── tests/
│   └── test_audit_regression.py # 37-test regression suite (70-stock universe, Memo, Term Premium bridge, Okabe-Ito UI)
├── scripts/
│   ├── collect_estimates.py # Daily post-close consensus EPS/Revenue snapshot collector (`data-history` branch)
│   └── backtest_macro_regime.py # 16-year (2011-2026) lag-adjusted Tier 1-2 regime backtest & live parity verifier
└── .github/workflows/
    └── daily_estimates.yml # Weekday post-close GitHub Actions workflow (`git worktree` -> `data-history` CSV)
```

## 3. Critical Library & Technical Rules (2026 Standards)
1. **SEC EDGAR (`edgartools` >= 6.0)**:
   - Install `edgartools`, import via `from edgar import Company, set_identity`.
   - Always call `set_identity(os.getenv("EDGAR_IDENTITY"))` (or `st.secrets["EDGAR_IDENTITY"]`) at startup.
   - **Important v6+ API Rule**: Use `cash_flow_statement()` (NOT `cashflow_statement()`).
   - **ADR / Foreign Filer Fallback**: If a ticker (e.g., `ASML`, `AZN`, `ARM`, `PDD`, `LIN`) lacks standardized quarterly 10-Q/10-K XBRL rows in `edgartools`, automatically fall back to `yfinance` (`Ticker.quarterly_income_stmt`, `quarterly_balance_sheet`, `quarterly_cashflow`, `income_stmt`) so no ticker crashes the pipeline.
2. **Finviz Batching (`finvizfinance`)**:
   - Use `finvizfinance.screener.overview.Overview()`, `Valuation()`, `Financial()`, and `Performance()` ordered by Market Cap descending (chunked at `chunk_size=35`) to dynamically extract the Method-B **70-stock sector-balanced universe** AND retrieve snapshot metrics in minimal HTTP calls.
   - Maintain a hardcoded 70-stock sector-balanced `FALLBACK_UNIVERSE` in `config.py` in case Finviz rate-limits.
3. **Price & Technical Batching (`yfinance`, HTTP 429 Resilient)**:
   - Fetch 5-year daily OHLCV for all 70+ universe tickers + `^GSPC` using chunked batch `yf.download(..., period="5y", group_by="ticker", threads=True)` (`chunk_size=35` with SQLite cache reuse) and cap concurrent financial workers at `max_workers <= 4` with cold-start `st.progress` status feedback in `app.py`.
   - Compute long-term `SMA_200`, `SMA_200_diff_pct`, and **Bollinger Bands (window=40, num_std=2)** (`BB40_mid`, `BB40_upper`, `BB40_lower`, `%B`), plus short-term `SMA_5`, `SMA_20`, `SMA_50`, `BB(20,2) %B`, `Stock_RSI14`, `MACD(12,26,9)` momentum, and `Short_Chart_Code`.
4. **5-Year & 1-Year Historical Valuation Medians (No Web Scraping)**:
   - Combine quarterly TTM EPS, TTM EBITDA, TTM FCF, Book Value, Net Debt, and Shares Outstanding with 5-year daily Close prices using `pandas.merge_asof` (backward match by quarter end + 45-day filing lag to prevent look-ahead bias).
   - Calculate 5-year Median and 1-year Median for `PER`, `EV/EBITDA`, `P/FCF`, and `PBR` (exclude negative multiples when computing medians).
5. **Zero-Scraping 3-Tier Macro & Market Tactical Engine (`fredapi` + `yfinance` ONLY, SQLite Key `macro:official_3tier_v8`)**:
   - **No scraping, no unofficial JSON/CSV/Excel downloads, and no manual inputs**: Use strictly **6 official FRED series** (`BAMLH0A0HYM2`, `THREEFYTP10`, `NFCI`, `SAHMREALTIME`, `PPIFIS`, `CPIAUCSL`) and **4 standard `yfinance` indices** (`^MOVE`, `^VIX`, `^GSPC`, `^SKEW`), plus **3 US Treasury yield curve indices** (`^IRX` 3M, `^FVX` 5Y, `^TNX` 10Y) used solely to bridge `THREEFYTP10`'s weekly publication lag.
   - **Pre-Market Derivative Desync Guard**: Aligns all 4 `yfinance` series (`^MOVE`, `^VIX`, `^GSPC`, `^SKEW`) to `^GSPC` trading dates (`<= last_gspc_date`, dropping genuine NaNs before `ffill(limit=5)`) so pre-market CBOE global session `^VIX` ticks ahead of `^GSPC` never alter the prior regular close's verdict before US cash market open.
   - **Separate `risk_level` (`"GREEN"` | `"YELLOW"` | `"RED"` | `"ORANGE"`) and `is_bottom_signal` (`bool`)** on every indicator so bottom-turn signals never overwrite active risk warnings.
   - **Fault Tolerance**: Isolate each indicator with `try-except` (defaulting failed cards to `GREEN / 데이터 일시 지연`).
   - **Tier-1 Macro Gate (6 Indicators — Phase 2 16Y Backtest Calibrated)**:
     - *Group A — Immediate Credit/Bond Risk (3)*:
       1. **High Yield Spread** (`FRED: BAMLH0A0HYM2`, Daily, %): `<4.50` GREEN / `4.50~5.50` OR `(5.50~7.50 & curr < SMA20)` YELLOW (`"고점 통과 진정 국면"` healing phase) / `>=7.50` OR `(>=5.50 & curr >= SMA20)` RED. Bottom (`🔵`): 60D max `>=6.00` AND `curr <= max_60d - 0.50` AND `curr < SMA20`.
       2. **MOVE Index** (`yfinance: ^MOVE`, Daily): `<100` GREEN / `100~130` YELLOW (`120+` "경계 강화") / `>=130` RED. Bottom (`🔵`): 60D max `>=130` AND `curr < SMA20`.
       3. **10Y Term Premium** (`FRED: THREEFYTP10` + Daily US Treasury Curve Bridge via `^IRX`·`^FVX`·`^TNX`, %): `<0.50` (with 21D change `<+0.30%p`) GREEN / `0.50~1.00` or 21D change `>=+0.30%p` YELLOW / `>=1.00` RED (appends `"단기 금리 급등 주의"` when 21D change `>=+0.40%p`). Bottom (`🔵`): 60D max `>=1.00` AND `curr <= max_60d - 0.15` AND `curr < SMA20`. When official `THREEFYTP10` (`t_official`) trails `^GSPC`'s latest completed regular trading day by `1~15` trading days, fits no-intercept OLS (`numpy.linalg.lstsq`) on trailing `252` (`>=60`) common daily changes $(\Delta \text{TP}_t, \Delta y_{10,t}, \Delta y_{5,t}, \Delta y_{3m,t})$, clamps daily estimates to `[-0.25, +0.25]` `%p`, cumulatively extends the daily series (`frequency = "[일간·실시간 보정]"` + transparent `.uv-tooltip` footnote), automatically reverts to official FRED values upon weekly release, and falls back safely to `t_official` if yield fetch fails.
     - *Group B — Medium-Term Macro Health (3, 100% FRED)*:
       4. **Chicago Fed NFCI** (`FRED: NFCI`, Weekly): `<-0.10` GREEN / `-0.10~+0.20` YELLOW / `>=+0.20` RED. Bottom (`🔵`): 26W max `>=+0.15` AND `curr <= max_26w - 0.05` AND `curr < SMA4W`.
       5. **Sahm Rule Recession Indicator** (`FRED: SAHMREALTIME`, Monthly, %p): `<0.30` GREEN / `0.30~0.50` YELLOW / `>=0.50` RED. Bottom (`🔵`): 12M max `>=0.50` AND `curr < prev_month`.
       6. **Inflation Pressure Cross** (`FRED: PPIFIS` YoY % vs `FRED: CPIAUCSL` YoY %, Monthly via 3Y+ `pct_change(12)*100`): `CPI<3.0 & PPI<=CPI` GREEN / `CPI>=3.5 & PPI>prev_PPI` RED / else YELLOW. Bottom (`🔵`): 12M max `CPI>=3.0` AND `PPI<CPI` AND `curr_CPI < CPI_3m_ago`.
     - *Composite `macro_status`, `macro_caution_tier`, and `macro_base_scale`*:
       - `RED` (`macro_base_scale = 0.0`): `High Yield Spread == "RED"` OR `MOVE == "RED"` OR `Group B RED >= 2` (sole `Term Premium >= 1.0%` without `HY/MOVE RED` or `Group B RED >= 2` routes to `YELLOW STRICT`).
       - `GREEN` (`macro_base_scale = 1.00`): Not `RED` and all 6 indicators `GREEN`.
       - `YELLOW` — 2-tier split:
         - `STRICT` (`macro_base_scale = 0.60`): Not `RED` and (`Term Premium == "RED"` OR `Group B RED == 1` OR `Group A YELLOW >= 2` OR `(Group A YELLOW >= 1 & Group B YELLOW >= 1)`).
         - `MILD` (`macro_base_scale = 0.85`): All other mild/single-group caution states (e.g., `PPI > CPI` sole caution or single `YELLOW`).
     - *Composite `macro_bottom_turn`*: `(Group B bottoms >= 2) OR (Group B bottoms >= 1 AND Group A bottoms >= 2)`.
   - **Tier-2 Market Tactical Timing (4 Indicators via `yfinance`)**:
     7. **VIX** (`^VIX`, Daily): `<15` GREEN (자만 구간) / `15~20` GREEN (정상) / `>=20` BLUE split-buy candidate (`20+: 1단`, `25+: 2단`, `30+: 3단`, `40+: 4단`). `vix_peaked_out`: `<= -8%` from 5D high OR 2 consecutive daily declines (adds 1~2 week cooldown notice).
     8. **S&P 500 52W Drawdown** (`^GSPC`, % vs 252D max close): `0~-5%` GREEN / `-5~-10%` YELLOW / `-10~-20%` BLUE / `<=-20%` RED/BLUE. Stages: `-10~-15%`(1단), `-15~-20%`(2단), `-20~-30%`(3단), `<=-30%`(4단).
     9. **S&P 500 Wilder's RSI(14)** (`^GSPC` daily close): `<=30` BLUE (`<=25` 투매 극점) / `30~70` GREEN / `70~75` YELLOW / `>=75` ORANGE (추격매수 금지).
     10. **SKEW** (`^SKEW`, VIX composite only): `VIX<15 & SKEW>=150` ORANGE / `VIX<15 & 140<=SKEW<150` YELLOW / all else GREEN.
   - **Strict 5-Branch Priority Tree (`tactical_action`, 16Y `Active_BuyOnly` Validated Scales)**:
     1. `BOTTOM_SCOUT` (`🟣`): In `macro_status=="RED"`, two sub-modes (`bottom_scout_mode`):
        - `CONFIRMED` (`position_scale=1.00`, `100%`): `macro_bottom_turn==True` & (`SP500<=-18.5%` OR `(VIX>=35 & vix_peaked_out)`).
        - `EARLY` (`position_scale=0.60`, `60%`): `macro_bottom_turn==False` & `SP500<=-18.5%` & (`(VIX>=35 & vix_peaked_out)` OR `Group A bottoms >= 1`).
     2. `LOCK_DEFENSE` (`🔴`, `position_scale=0.00`): all other `macro_status=="RED"`.
     3. `BUY_STEP_1~4` (`🔵`): In `macro_status!="RED"` with `VIX>=20` or `SP500<=-10%`, stage = `max(vix_stage, dd_stage)`:
        - `GREEN` or `YELLOW MILD`: **`1.00 / 1.20 / 1.40 / 1.60` (`100% / 120% / 140% / 160%` — `>100%` portion accelerated within cash reserves)**.
        - `YELLOW STRICT`: Does NOT skip Step 1; applies `0.75` multiplier -> **`0.75 / 0.90 / 1.05 / 1.20` (`75% / 90% / 105% / 120%`)**.
     4. `OVERHEATED_CAUTION` (`🟠`): In `macro_status!="RED"`, two sub-modes (`overheated_submode`):
        - `RSI_LOCK` (`position_scale=0.00`): `RSI14 >= 75`.
        - `SKEW_PARTIAL` (`position_scale=min(macro_base_scale, 0.40)` = `40%`): `RSI14 < 75` & `(VIX<15 & SKEW>=150)` (selective 40% cap exclusively for Stage-3 target-price undervalued picks).
     5. `NORMAL_HOLD` (`🟢` `1.00` / `🟡` `0.85` MILD · `0.60` STRICT): all remaining states.
   - **Selective Market-Level Sell Action Codes (`market_sell_mode`, `market_sell_pct_guide`, 16Y `TwoWay_Conservative` Validated)**:
     - `HOLD_0` (`0% 매도 · 우량주 보유 유지`): Normal/accumulation states (`GREEN`, `YELLOW MILD`, `BUY_STEP_1~4`, `BOTTOM_SCOUT`, and `LOCK_DEFENSE` while `DD > -12%` & `Close >= SMA50`).
     - `TRIM_MINOR_5_10` (`고밸류·단기 과열 종목만 5~10% 이내 소폭 익절`): `SKEW_PARTIAL`, OR (`Macro != RED` & `S&P 500 200D SMA disparity >= +12%` & `RSI >= 70`), OR (`YELLOW STRICT` & `RSI >= 68`).
     - `TRIM_OVERHEAT_10_15` (`급등·고밸류 종목 10~15% 분할 익절`): `RSI_LOCK` (`S&P 500 RSI >= 75`).
     - `DEFENSE_EARLY_10_15` (`추세 이탈·고밸류 종목 10~15% 선제 비중 축소`): `LOCK_DEFENSE` with `S&P 500 52W DD > -12.0%` AND `Close < 50D SMA`.
     - `PANIC_SELL_BLOCK_0` (`0% 매도 · 깊은 하락 구간 뒷북 패닉 손절 금지`): `LOCK_DEFENSE` with `S&P 500 52W DD <= -12.0%` (blocks late capitulation selling; only fundamental-impairment stocks reviewed on rebounds).
   - **Dynamic Narrative Strategy Briefing (`build_strategy_briefing`)**:
     - Computed inside `evaluate_priority_tree()` (and automatically backfilled on legacy cached `macro:official_3tier_v6` entries), returning `strategy_briefing` with 3 Korean narrative fields using exact English financial proper nouns (`High Yield Spread`, `MOVE`, `10년물 Term Premium`, `NFCI`, `Sahm Rule`, `PPI`, `CPI`, `VIX`, `S&P 500`, `RSI`, `SKEW`) without redundant parenthetical translations:
       - `situation_summary` (2~3 sentences): cites the exact active caution/risk/overheat/bottom indicators and live values explaining why today's strategy mode and budget ratio are proposed.
       - `buy_guidance` (1~2 sentences): bolds the recommended buy budget ratio (`**평소 예산의 100%**` / `75%` / `50%` / `30%` / `0%`) and guides selective entry at target prices (`200일선`·`볼린저 하단`), 1~2 week split intervals, and anti-chasing discipline.
       - `sell_hold_guidance` (1~2 sentences): provides balanced two-way portfolio guidance across all 5 priority modes (maintaining core quality compounders, partial profit-taking on `고평가 · 과열 주의` and short-term spiked holdings to secure dry powder, reducing weight in `실적 하향 주의` holdings, and avoiding panic-selling in extreme fear zones).
6. **Gemini API (`google-genai` SDK)**:
   - Use `from google import genai` (`google-genai` package), supporting `.env` and `st.secrets`.
   - Fixed `gemini-4-neon` model (`GEMINI_MODEL_NAME`), exponential backoff retry on transient `429`/`5xx`, on-demand execution, and 24-hour SQLite caching (`ai_report:v8:` via shared `get_ai_report_cache_key()` / `get_cached_ai_report()` helpers, injecting 4-stage stock hold/sell verdicts and selective market sell guidance in plain Korean).
   - Injects **both 30-day and 90-day** price vs forward EPS changes, 7-way divergence verdicts, 30d up/down analyst counts, 30d upgrades/downgrades, 5-day price spike `lag_warning`, **5Y/1Y Valuation Regime (`성장 둔화 · 멀티플 재조정 주의` / `이익 고성장 · 멀티플 재평가`)**, **conservative 1Y Median PER target price reference**, and **market-relative `Idiosyncratic_Shock` status**.
   - **Contrarian Check (Anti-Fear-Bias Rule)**: Explicitly prohibits echoing negative bottom-zone headlines into mechanical hold/avoid calls; mandates a 1:1 balanced contrast between `[비관 근거: 2~3Y FCF & moat impairment logic]` and `[역발상·선반영 근거: 52W drawdown, 5Y/1Y multiple discount, and resilient EPS estimates]` in Sections ② and ⑤.
7. **2-Tier SQLite Caching & Smart Refresh (`db_cache.py`)**:
   - Store serialized DataFrames/JSON in local `screener_cache.db` (expired entries are automatically purged once per new Streamlit session via `clear_expired()`).
   - TTL: SEC/Quarterly Financials = **7 days**; Gemini AI Reports = **24 hours**; Daily Prices, Finviz Snapshots, Macro Indicators, On-Demand Estimate Revisions, News & `data-history` CSV = **12 hours**.
   - **Smart Refresh**: Clicking `[🔄 실시간 데이터 강제 새로고침]` refreshes all 12-hour daily caches (`macro:`, `universe:`, `prices:`, `fx:`, `earnings:`, `estimates:`, `news:`) and re-syncs remote `watchlist.json` while preserving 7-day SEC financials and 24-hour AI reports by default; checking `"재무제표(7일)·AI 진단(24시간) 캐시까지 전체 초기화"` executes a full `clear_all_cache()` reset.
8. **2-Stage Hybrid Price-vs-Forward-Estimate Divergence Engine (`stock_engine.py` + `data-history` Branch)**:
   - **Stage 1 (Immediate On-Demand `yfinance` Engine)**:
     - Triggered on-demand only for the selected ticker in `종목 상세` (cached 12h under `estimates:rev_v2:<TICKER>`), keeping initial 45-stock dashboard load fast and keeping `scorer.py` 100-pt scores/grades immutable.
     - Extracts `eps_trend` (`0q`, `+1q`, `0y`, `+1y`: `current`, `7/30/60/90daysAgo`), `eps_revisions` (7d/30d up & down counts, `tot30`, `down_ratio`), `earnings_estimate` & `revenue_estimate` (growth normalized against implied YoY % so neither hyper-growth ratios `>1.0` nor percent feeds distort by 100×), and UTC-normalized 30-day `upgrades_downgrades` (up to 5 items).
     - **Dual-Class & FX/ADR Guards**: Converts non-USD estimates (e.g., `EUR` for `ASML`) to `USD`, calibrates multi-share ADR ratios, and detects Class A/B unit contamination (`implied_pe < 1.0` or extreme mismatch vs snapshot `Fwd_PER`) to safely skip target price & divergence with `"컨센서스 단위 불일치/미제공"`.
     - **Calendar-Day Backward `asof` Matching & Zero/Sign-Flip Defense**: Matches `t0 - N days` (`N in [90, 60, 30, 7]`) to the exact or preceding trading close; handles `|E_-W| < 0.05` or sign flips as `흑자전환` / `적자전환 (+$X.XX)`.
     - **7-Way Gap-Free Divergence Classification** (`30d`: `P_drop=-7%`, `P_rise=+8%`, `P_hot=+12%`; `90d`: `P_drop=-10%`, `P_rise=+10%`, `P_hot=+15%`):
       1. `🔴 추정치 하향 동반 하락 (컨센서스 악화 주의)`
       2. `🔴 이익 추정치 선행 급락 (하방 압력 주의)`
       3. `🟢 추정치 견조 · 주가 눌림 (실적 대비 과도한 조정)`
       4. `🟠 추정치 정체 · 주가 앞서감 (멀티플 팽창 주의)`
       5. `🔵 추정치 상향 동반 상승 (실적 기반 랠리)` / `🔵 추정치 상향 · 주가 미반영 (밸류 부담 완화)`
       6. `🟡 주가 · 추정치 완만한 조정 (추이 관찰)` (absorbs remaining `ΔP <= P_drop` cases with zero blind spots)
       7. `⚪ 주가 · 추정치 방향 부합 (특이 괴리 없음)`
     - **Revision Lag Warning (`lag_warning`)**: Flagged `True` when 5-trading-day price move `|ΔP_5d| >= 8.0%`.
   - **Stage 2 (Daily Accumulated Snapshot on `data-history` Branch)**:
     - `scripts/collect_estimates.py` resolves the latest **completed** US trading date from `^GSPC` daily bars (skipping holidays & pre-close intraday bars unless `--force`), immediately exits `0` if `trade_date` already exists in CSV, enforces a `>= 70%` ticker success gate (`Exit 1` otherwise), and appends `0y`/`+1y` rows (`date,ticker,period,fiscal_ref,close_price,rev_avg,rev_growth,eps_avg,eps_growth,num_analysts`) to UTF-8 CSV.
     - `.github/workflows/daily_estimates.yml` runs on weekday post-close schedules (`23 22 * * 1-5` and backup `37 2 * * 2-6` UTC + `workflow_dispatch`) using **`git worktree`** on `data-history` so `main` and sibling `data-history` files are never overwritten.
     - `load_accumulated_estimate_history()` reads `data-history/data/estimate_snapshots.csv` via GitHub API (`GITHUB_TOKEN` optional) or raw URL fallback (12h cached), neutralizes `fiscal_ref` rollover jumps via chain rebasing, and activates the revenue revision curve on the 90-day chart once `>= 14` trading days accumulate.
9. **PC · Mobile Multi-Profile Persistent Watchlist Sync (`watchlist_store.py` + `data-history` Branch)**:
   - **Built-in Zero-PIN Family Profiles (`본인 / BG / SM`)**: `config.DEFAULT_FAMILY_PROFILES = [("default", "본인"), ("bg", "BG"), ("sm", "SM")]` works out-of-the-box without extra env vars (optionally overridable via `FAMILY_PROFILES` in `.env` or `st.secrets`), with case-insensitive `sanitize_profile_id()` / `resolve_profile()` (`BG` -> `bg`, `SM` -> `sm`) and bidirectional `?user=<id>` URL query parameter sync (`st.query_params["user"]`) while sharing all macro, stock, financial, and Gemini AI caches across profiles.
   - **Per-Profile Storage Isolation, Watchlist-Only `Memo` & 100% Legacy Preservation**:
     - `본인` (`user_id == "default"`): `data/watchlist.json` on `data-history` (local fallback `data/local_watchlist.json`), preserving existing watchlists 100%.
     - `BG` (`user_id == "bg"`): `data/watchlist_bg.json` (local fallback `data/local_watchlist_bg.json`).
     - `SM` (`user_id == "sm"`): `data/watchlist_sm.json` (local fallback `data/local_watchlist_sm.json`).
     - Stores `"memos": { "TICKER": "메모 내용" }` alongside `"tickers"` (trimmed, max `120` chars, empty strings omitted, and any ticker absent from active `"tickers"` automatically purged on every save/unstar without confirmation; never passed to shared `ai_analyst.py` prompts).
   - Auto-creates `refs/heads/data-history` from the default branch (`main`) if missing on first save (`404`/`422`), retries once on `409 Conflict` by refreshing blob `sha`, and tags commits with `"chore(watchlist): sync watchlist ({user_id}) [skip ci]"`.
   - Falls back cleanly to `data/local_watchlist*.json` + `st.session_state` (`sync_mode = "local"`) when `GITHUB_TOKEN` is absent or offline, without unhandled exceptions (`.gitignore` excludes `data/local_watchlist*.json` and `data/watchlist*.json`).
   - Cached per `(repo, has_token, user_id)` (`@st.cache_data(ttl=60)`), re-synced for the active `user_id` on `[🔄 실시간 데이터 강제 새로고침]`, outside-universe tickers in the active profile's watchlist automatically join the analyzed universe, and `scripts/collect_estimates.py` union-merges all `data/watchlist*.json` files into daily consensus snapshots.

## 4. Two-Track 100-Point Scoring System (`scorer.py`)
- **Track Classification**:
  - Pure Financials (`Sector == 'Financial'` AND Industry is Banks, Insurance, Asset Management, Diversified Financials, e.g., `JPM`, `BAC`, `WFC`, `BRK-B`, `MS`, `GS`, `AXP`, `BLK`, `SPGI` -> note: `V`, `MA` are explicitly forced into **Standard Track**).
- **Score Breakdown (Total 100 pts)**:
  1. **Quality & Earnings Trend (40 pts)**:
     - *Standard Track*: Sector-relative Gross & Operating Margin advantage (6) + ROIC >= 12% & ROE >= 15% (6) + TTM Revenue YoY > 0 (4) + Gross/Operating Margin YoY stable or expanding (4) + FCF > 0 & EBITDA/FCF YoY growing (4) + Next 5Y EPS Est Growth >= 10% (5) + Forward EPS estimate trend / Fwd EPS > TTM EPS (5) + Healthy Debt/Liquidity (LT Debt/Eq <= 0.5, Total <= 1.0, Quick >= 1.0) (3) + 3-Year Shares Outstanding net reduction (3).
     - *Financial Track*: ROE >= 12-15% (8) + ROA >= 1.0% & Net Margin (6) + TTM Revenue & Net Income YoY growth (10) + Next 5Y EPS Growth (5) + Forward EPS growth (5) + 3-Year Share Buyback & Dividend stability (6).
  2. **Historical Undervaluation (40 pts)**:
     - *Standard Track*: Discount vs 5Y Median PER (8) + Discount vs 1Y Median PER (4) + Discount vs 5Y Median EV/EBITDA (10) + P/FCF attractiveness & Bonus when PER > 5Y Median but EV/EBITDA < 5Y Median (6) + Fwd PER < TTM PER (4) + Fwd PEG <= 1.5~2.0 (8).
     - *Financial Track*: Discount vs 5Y/1Y Median PER (12: 8 pts 5Y + 4 pts 1Y) + Discount vs 5Y Median PBR (16: 12 pts 5Y + 4 pts 1Y) + Fwd PER & Fwd PEG (12).
     - **Valuation Baseline Cap (Optical Discount Illusion Guard)**:
       - Preserves raw historical medians (`PER_5Y_Median`, `PER_1Y_Median`, `EV_EBITDA_5Y_Median`, `PBR_5Y_Median`, `PFCF_5Y_Median`) for display, while capping the historical comparison baseline (`eff_med = min(raw_median, baseline_cap)`) when computing effective historical discount scores (`Effective_PER_5Y_Discount_Pct`, `Effective_PER_1Y_Discount_Pct`, `Effective_EV_EBITDA_5Y_Discount_Pct`, `Effective_PBR_5Y_Discount_Pct`, `Effective_PFCF_5Y_Discount_Pct`):
         - *Standard Track Caps*: `PER <= 45.0x` (matching Section `05` implied target price ceiling), `EV/EBITDA <= 35.0x`, `P/FCF <= 45.0x`.
         - *Pure Financial Track Caps*: `PER <= 25.0x`, `PBR <= 3.5x`.
       - Prevents post-turnaround hyper-multiple stocks (e.g., `PER 146x` vs `5Y Median 265x`) from earning illusory historical discount points (`0 pts`), while genuinely undervalued stocks (e.g., `NVDA` at `PER 15x` vs capped `45x` -> `+66.3%` effective discount) retain full marks.
     - **Extreme High-Multiple Guard (`Is_Extreme_Multiple`)**:
       - Triggered when `Current_PER >= 80.0x & (Fwd_PER >= 45.0x or missing)` OR (Standard Track) `Current_EV_EBITDA >= 60.0x`.
       - Strictly excluded from `WATCHLIST_TOP5` (`🔵 목표가 대기`), `STRONG_BUY`, and `RERATING_GROWTH`; `classify_bento_bucket` routes extreme-multiple stocks to **`OVERVALUED_HOT` (`🟠 고평가 · 과열 주의`)** when technically hot (`BB40_pct_b >= 0.85` or `SMA_200_diff_pct >= +25.0%` or raw 5Y premium `<= -15%`) and **`NEUTRAL_HOLD` (`⚪ 중립 · 보유`)** in neutral/pullback chart zones.
     - **5-Year Multiple Illusion Calibration (`Valuation_Regime`)**:
       - `DERATING_CAUTION` (`성장 둔화 · 멀티플 재조정 주의`): Triggered when `Effective_PER_5Y_Discount_Pct >= 15.0%` AND expected forward earnings growth `< 8.0%` AND (`expected growth <= 0.5 * historical 3~5Y TTM growth` OR `PER_1Y_Median <= 0.75 * PER_5Y_Median`). Caps raw `5Y PER` discount points at **60%** (`max 4.8/8.0`) and `5Y EV/EBITDA` at **60%** (`max 6.0/10.0`; Pure Financials: `5Y PBR` capped at `max 7.2/12.0`), while keeping `1Y median discount`, `P/FCF`, `Fwd PER vs TTM`, and `PEG` uncapped.
       - `RERATING_GROWTH` (`이익 고성장 · 멀티플 재평가`): Triggered when not `Is_Extreme_Multiple`, `-35.0% <= PER_5Y_Discount_Pct <= -15.0%` AND `Quality_Raw >= 30.0/40` AND (`Fwd_PEG <= 1.35` OR (`forward EPS growth >= 18.0%` & current operating margin > 5Y average)) AND `BB40_pct_b < 0.85`. Exempts structural compounders from `OVERVALUED_HOT` (`🟠 고평가 · 과열 주의`) in `classify_bento_bucket`, routing to `QUALITY_WATCH` (`Fundamental_Score >= 55`) or `NEUTRAL_HOLD` (stocks with `PER_5Y_Discount_Pct < -35.0%` or `BB40_pct_b >= 0.85` remain `OVERVALUED_HOT`).
       - `NORMAL`: All remaining stocks.
  3. **Technical Entry Timing (20 pts)**:
     - *SMA 200 Proximity (10 pts)*: `<= -10%` below SMA200 = 10 pts; `-10% to 0%` = 6~9 pts; `0% to +10%` = 1~5 pts; `> +10%` = 0 pts.
     - *Bollinger Band (40, 2) %B (10 pts)*: `%B <= 0` = 10 pts; `0 < %B <= 0.25` = 6~9 pts; `0.25 < %B <= 0.50` = 2~5 pts; `> 0.50` = 0 pts.
- **Idiosyncratic Crash Lag Buffer (`Idiosyncratic_Shock`, Zero Extra API Calls)**:
  - Compares each stock's daily bars against `^GSPC` daily bars; flags `Idiosyncratic_Shock = True` when `(5D return <= -8.0% & stock 5D - S&P 500 5D <= -6.0%p)` OR `(10D return <= -12.0% & stock 10D - S&P 500 10D <= -9.0%p)`.
  - Preserves candidate eligibility while displaying a high-contrast amber circular-dot pill **`단독 급락 · 악재 확인 우선`** (with 3~10 day analyst revision lag guidance tooltip) on `01 시그널 보드` cards and `02 종목 상세 -> 01 종합 판단`.
- **Action Signal Tags (2-Tier Buy + Top 5 Watchlist) & 4-Stage Individual Hold/Sell Verdicts**:
  - `⚠️ 실적 하향 주의`: Triggered if Revenue YoY < 0 AND Operating/Net Margin YoY < 0 AND Forward EPS declining (excluded from Buy/Top 5 recommendations regardless of valuation score).
  - `🟢 강력 분할매수 — 핵심 매수 구간` (`STRONG_BUY`): Not flagged as warning or `Is_Extreme_Multiple`, `Fundamental_Score >= 55.0/80`, and either:
    1) `Close < SMA_200` AND `BB(40,2) %B <= 0.20`, OR
    2) `(SMA_200_diff_pct <= -8.0% OR High_52W_Drawdown_Pct <= -25.0%)` AND `BB(40,2) %B <= 0.45` AND short-term chart `단기 반등 확인` (`REBOUND_CONFIRMED`) without severe EPS estimate cuts (`<= -5%`).
  - `🔵 1차 분할매수 — 우량 주도주 눌림목` (`FIRST_BUY`): Not `STRONG_BUY`, warning, `OVERVALUED_HOT`, or `Is_Extreme_Multiple`; `Fundamental_Score >= 60.0/80`; `(-3.0% <= SMA_200_diff_pct <= +4.0% OR BB(20,2) %B <= 0.20)`; and short-term chart is NOT `하락 진행 중` (`FALLING_WAIT`) (guided at 50% of recommended budget for initial entry).
  - `👀 저평가 우량 Top 5 (목표 매수가 대기)`: Top 5 non-warning, non-extreme-multiple quality stocks (`Fundamental_Score >= 55.0/80`) ranked by **(Quality + Valuation score)** when not yet in `STRONG_BUY` or `FIRST_BUY`, displaying exact target entry prices (`SMA 200` and `BB(40,2) Lower Band`).
  - `⚪ 보유/관망`: All remaining stocks.
  - **4-Stage Individual Stock Hold/Sell Signal (`Sell_Signal_Code`, `Sell_Signal_Label`, `Sell_Pct_Guide`, `Sell_Reason`)**:
    1. `SELL_FUNDAMENTAL_EXIT` (`실적 훼손 · 비중 축소/교체 50%+`): `EARNINGS_WARNING`/`VALUE_TRAP` OR (`30d/90d EPS revision <= -5.0%` & `Close < SMA_200`).
    2. `SELL_TRIM_10_20` (`분할 익절 · 비중 축소 10~20%`): (`OVERVALUED_HOT` & `(BB(20,2) %B >= 0.85 OR Close < SMA_5)`) OR (`market_sell_mode == "DEFENSE_EARLY_10_15"` & `Close < SMA_50` & `Fundamental_Score < 55.0`).
    3. `SELL_MINOR_5_10` (`소폭 익절 · 현금 충전 5~10% 이내`): Non-impaired stock with `(BB(20,2) %B >= 0.90 & Stock RSI(14) >= 70)` OR `(Close >= Implied FY1 Target Price & BB(20,2) %B >= 0.80)`.
    4. `HOLD_KEEP_0` (`보유 유지 · 0% 매도`): All remaining normal hold states (suppressing pure trend-break selling during `PANIC_SELL_BLOCK_0`).

## 5. Streamlit Fintech 3-View UI Layout (`app.py`)
- **Global UI System**:
  - `US Mega-Cap Screener` header with data timestamp and 1-click **physical paper folder-tab navigation rail** (`st.container(key="folder_tabs_rail")` with 3 `st.button` tabs): **`01 시그널 보드` | `02 종목 상세` | `03 밸류·마진 비교`** (`st.session_state["active_view"]` & `["selected_ticker"]` synced).
  - Light/Dark theme-adaptive RGBA cards (`border-radius: 14px`), `tabular-nums` alignment, single-line HTML assembly (CommonMark-safe), mobile (`<= 640px`) responsive grid stacking, `@media print` browser PDF print polish (page-break protection across `.uv-card`, `.macro-card`, stock cards, detail summary cards, and standalone AI cards), and global black hover tooltip (`.uv-tooltip`: `#111827` / `#F9FAFB`).
  - **Okabe-Ito Colorblind-Safe Palette & 3-Shape Geometric System (`●` Buy / `○` Hold·Wait / `■` Sell·Risk)**:
    - Eliminates traffic-light green (`🟢`, `#10B981`, `#16A34A`, `#059669`) and circular red (`🔴`) across all HTML badges, indicator cards, progress bars, tables, heatmaps, plain-text widgets, and all 6 Plotly charts.
    - **3 CSS Geometric Symbol Classes (`ui_styles.py`)**:
      - **`.uv-sym-buy` (`●` `10px × 10px` filled circle, `border-radius: 50%`) — Buy · Macro Stable · Caution (partial buy allowed)**:
        - `cobalt` (Light `#0055D4` / Dark `#3B82F6`, badge `#DBEAFE` / `#1E3A8A`): `강력 분할매수`, `정상 순항 (100%)`, `Macro 안정`, `지표 정상`, `단기 반등 확인`, `실적 무관 과매도(눌림목)`.
        - `sky` (Light `#0284C7` / Dark `#38BDF8`, badge `#E0F2FE` / `#0C4A6E`): `1차 분할매수 · 눌림목`, `조정 분할매수 1~4단계`, `고점 통과·하락 전환`, `실적 상향 동반 상승`.
        - `purple` (Light `#6D28D9` / Dark `#A78BFA`, badge `#EDE9FE` / `#4C1D95`): `대바닥 분할매수`.
        - `gold` (Light `#FACC15` fill + `1.5px solid #713F12` brown border / Dark `#FDE047` + `#FEF08A` border, badge `#FEF9C3` / `#713F12`): `경미 주의(85%)`, `복합 주의(60%)`, `바닥 다지기`, `단독 급락 · 악재 확인 우선`.
      - **`.uv-sym-hold` (`○` `10px × 10px` hollow ring, `border-radius: 50%`, `background: transparent`, `border: 2.2px solid`) — Hold · Target Wait · Neutral**:
        - `slate` (Light `#475569` / Dark `#CBD5E1`, badge `#F1F5F9` / `#334155`): `보유 유지 (0% 매도)`, `목표가 대기`, `중립 · 보유`, `타이밍 중립`, `투매권 패닉매도 금지 (0%)`.
      - **`.uv-sym-sell` (`■` `10px × 10px` angular square, `border-radius: 2px`) — Sell · Overheat · Risk · Buy Lock (0%)**:
        - `orange` (Light `#EA580C` + `#7C2D12` border / Dark `#FB923C`, badge `#FFEDD5` / `#9A3412`): `소폭 익절 (5~10%)`, `분할 익절 (10~20%)`, `고평가 · 과열 주의`, `단기 과열 주의 / SKEW 경계`, `실적 대비 단기 급등`.
        - `burgundy` (Light `#881337` + `#4C0519` border / Dark `#F43F5E` + `#FFE4E6` border, badge `#FFE4E6` / `#881337`): `실적 훼손 (50%+)`, `실적 하향 주의`, `초입 방어 축소 (10~15%)`, `매수 위험 · 신규 매수 중단 (0%)`, `단기 하락 진행 중`, `상위 경보 우선`.
    - **Plain-Text Widgets (`st.dataframe`, `st.selectbox`, `st.multiselect`, `st.expander`)**: Uses circle vs square Unicode emojis (`🔵`, `🩵`, `🟣`, `🟡` for buy/stable/caution; `⚪` for hold/wait/neutral; `🟧`, `🟥` for sell/overheat/risk) via `to_colorblind_safe_text()` with zero `🟢`/`🔴`.
    - **Up/Down Numerals, Progress Bars & 6 Plotly Charts (`charts.py`)**: `+` gain/discount uses Cobalt Blue (`#0055D4` / `#60A5FA`), `-` drop/premium uses Vermilion/Amber Orange (`#C2410C` / `#FB923C`); `왜 이 점수인가` progress bars use Cobalt Blue (`#0055D4`), Sky Blue (`#0284C7`), and Amber Orange (`#EA580C`); all 6 Plotly charts use Okabe-Ito Cobalt/Sky/Amber-Orange/Violet/Burgundy/Slate with distinct dash & marker styles (specifically in Goal Entry Chart ③: BB(40,2) Lower Target = Cobalt Blue `#0055D4`, 200D SMA = Amber Orange `#EA580C`, Upper Overheat = Burgundy dotted `#BE123C`).
  - **4-Tier Signal Board Typography Hierarchy & GFM/Block Tooltip Safety (`ui_styles.py`)**:
    - *Level 1 (`22px` · `800`)*: Shared `render_major_step_header(step_badge, title_ko, subtitle_ko, right_badge_html)` unifies `[STEP 01-02]` **`거시경제 & 시장 타이밍 환경 진단`** (right pill: `공식 FRED · 표준 시장 지수 반영`) and `[STEP 03]` **`우량 저평가 종목 선별`** (1-line summary + right recommended budget pill) 1:1 with `4px solid #2563EB` left accent bar, slate/blue tint card, capsule step badge, and `>= 28px` vertical separation between zones (removing duplicate English eyebrow and `STEP 03 ·` prefix).
    - *Level 2 (`17px` · `700`)*: `🧭 오늘의 투자 전략` banner heading, `📊 1·2단계 거시경제 & 시장 타이밍 상세 지표 보기` `st.expander` summary bar, and all `STEP 03` subsection headers via `render_step3_sub_header()` (`강력 분할매수 — 목표 매수가 도달 (N종목)`, `상시 저평가 우량주 Top 5 — 목표 매수가 대기`, `관심종목 · {프로필} (N종목)`).
    - *Level 3 (`15px` · `700`)*: `1단계: 거시경제 점검` and `2단계: 시장 타이밍` headers inside the detail expander.
    - *Level 4 (`13px ~ 14px`)*: `그룹 A / 그룹 B` labels (`13px` · `600`) and narrative briefing / indicator card prose (`14px` · `line-height: 1.65`).
    - *HTML5 Block Tooltip & GFM Tilde Protection*: `_tip_html(..., block=True)` emits `<div class="uv-tip uv-tip-block">` + `<div class="uv-tooltip">` (preventing HTML5 auto-closing around block cards), `[data-testid="stElementContainer"]:has(.uv-tip:hover)` elevates `z-index: 999` above sibling containers, and `_esc_tip` / `_tip_html` escape `~` as `&#126;` so numeric ranges (`0.5~1.0%`, `15~20`, `30~70`) never trigger unintended GFM `<del>` strikethrough.
  - **State-Split `st.expander` Collapse & Tooltip Protection**: Expander collapse/expand height transitions are disabled (`transition: none !important; animation: none !important; height: auto !important;`), closed/mid-collapse `[data-testid="stExpanderDetails"][inert]` and `details:not([open])` enforce `display: none !important; overflow: hidden !important;` so collapsing cards/Plotly charts never overlap lower sections, while fully open `details[open]` allows `overflow: visible !important;` with downward tooltips (`.uv-tip-bottom`) on first-row elements so tooltips never collide with `<summary>`.
- **Sidebar**: Top zero-PIN **`👤 사용자 프로필`** one-click switcher (`본인` | `BG` | `SM`, bidirectionally synced with `?user=` URL query param and home-screen bookmark caption), `[🔄 실시간 데이터 강제 새로고침]` button with optional `"재무제표(7일)·AI 진단(24시간) 캐시까지 전체 초기화"` checkbox, `+ 분석 티커 수동 추가 (유니버스 외)` input, and scoring category weight sliders (dynamically scaling `Total_Score`, `Quality/Valuation/Timing_Score`, effective `/max` denominators, and `Score_Breakdown` with a `"⚖️ 가중치 환산 적용 중"` badge while keeping the `55/80` `Fundamental_Score` safety-margin gate invariant).
- **View-Scoped Macro UI & Shared Backend State**:
  - **UI Restricted to `01 시그널 보드` Only**: The `[STEP 01-02] 거시경제 & 시장 타이밍 환경 진단` major header, **🧭 오늘의 투자 전략** two-way narrative banner (side-by-side **Buy Stance Badge** `●`/`■` + **Market Sell/Hold Stance Badge** `○`/`■` with `ⓘ` hover trigger tooltips, thin horizontal divider, full-width **`오늘의 시장 진단`**, and 2-column **`매수 전략`** / **`보유·매도 전략`** prose), 10-chip **mini status strip**, and `st.expander("📊 1·2단계 거시경제 & 시장 타이밍 상세 지표 보기")` (auto-expanded when `RED`, `YELLOW`, or overheated; collapsed when `GREEN`) are grouped inside `.st-key-market_env_zone` and rendered **exclusively on `01 시그널 보드`** (hidden on `02 종목 상세` and `03 밸류·마진 비교`).
  - **High-Contrast 10 Detail Indicator Cards (`.macro-card`)**: Raw developer source codes (`FRED: BAMLH0A0HYM2`, `yfinance: ^MOVE`, `FRED: PPIFIS / CPIAUCSL`, etc.) are moved out of the card body into `.uv-tooltip` (`원천 심볼: ...`), leaving crisp single-line `변화량 · 기준일 YYYY-MM-DD` metadata and high-contrast slate interpretation prose (Light `#334155` / `#1E293B`, Dark `#CBD5E1` / `#E2E8F0`).
  - **Unified Tier-1 & Tier-2 Right-Side Header Pills (`resolve_tier_header_badges`)**:
    - Both **`1단계: 거시경제 점검`** and **`2단계: 시장 타이밍`** (`15px` · `700`) share identical left-title / right-pill header geometry (`.tier-header` + `.tier-pill`) with high Light/Dark contrast:
      - *Tier-1 (`macro_status` & `macro_caution_tier`)*: `🟢 Macro 안정 · 비중 100%` (`GREEN`) | `🟡 Macro 경미 주의 · 비중 75%` (`YELLOW MILD`) | `🟡 Macro 복합 주의 · 비중 50%` (`YELLOW STRICT`) | `🔴 Macro 위험 · 신규 매수 중단` (`RED`), plus auxiliary `🟣 선행 바닥 정찰` (`EARLY_30`) or `🌟 매크로 바닥 전환` (`macro_bottom_turn`) pill alongside when active.
      - *Tier-2 (`tactical_action` 5-priority 1:1 sync)*:
        1. `BOTTOM_SCOUT` → `🟣 대바닥 선행 정찰 · 소액 분할 (30%)` (`EARLY_30`) or `🟣 대바닥 전환 확인 · 분할매수 (50%)` (`CONFIRMED_50`)
        2. `LOCK_DEFENSE` → `🔴 Macro 위험 구간 · 관망 (0%)` (wins whenever Tier-1 is `RED` without #1, even if `VIX >= 20`)
        3. `BUY_STEP_1~4` → `🔵 조정 진입 · 분할매수 {N}단계 ({100|75|50}%)` (`N = 1~4`)
        4. `OVERHEATED_CAUTION` → `🟠 단기 과열(RSI) · 매수 보류 (0%)` (`RSI_LOCK`) or `🟠 옵션 SKEW 경계 · 목표가 종목만 30%` (`SKEW_PARTIAL`)
        5. `NORMAL_HOLD` → `🟢 타이밍 중립 · 목표 매수가 대기 ({100|75|50}%)` (including `YELLOW STRICT` + `20 <= VIX < 25` Step-1 hold)
  - **Shared Backend Calculation**: `macro_engine` (`macro_dash`) runs globally across all 3 views so `02 종목 상세` recommended budget ratio guidance, `03 차트·단기시점` top-level alert override (`⛔ 상위 경보 우선` triggered strictly when `position_scale <= 0.0` or earnings warning, while partial-budget modes `0 < position_scale < 1` display normal chart verdicts with `"현재 시장 제한 예산({int(scale*100)}%) 한도 내 대응"`), and bottom `Gemini AI 심층 진단` prompt context remain 100% synchronized.
- **View 1 — `시그널 보드` (Market Environment Zone + `STEP 03` Stock Selection & Persistent Watchlist)**:
  - **Top Zone (`STEP 01-02` Market Environment)**: Contained inside `.st-key-market_env_zone` (`[STEP 01-02] 거시경제 & 시장 타이밍 환경 진단` header + narrative `🧭 오늘의 투자 전략` banner + 10-chip mini traffic-light strip + collapsible 10-indicator detail grid).
  - **Unified `STEP 03` Boundary (`[STEP 03] 우량 저평가 종목 선별`)**: Separated by `>= 28px` vertical breathing room and rendered via `render_major_step_header()` with 1-line universe summary (`분석 대상 총 N종목 · 강력 분할매수 N종목 · 상시 저평가 우량 Top 5 · 관심종목({프로필}) N종목`) and right-side recommended budget pill (`목표 매수가 도달 시 권장 예산: 평소 예산의 N%`).
  - **Slim `⭐ 내 관심종목 바로가기` Bar**: Displayed immediately beneath the `STEP 03` header whenever 1+ tickers are in the Watchlist for 1-click navigation to `02 종목 상세`.
  - **Streamlined 2×2 Stock Cards, Two-Way Watchlist Badges, Sector Concentration Guard & Unified Level-2 Subsections**:
    - All 3 subsections (`분할매수 추천 후보 — 핵심 타점 & 주도주 눌림목 (총 N종목)` combining `● 강력 분할매수` Cobalt Blue and `● 1차 분할매수 · 눌림목` Sky Cyan half-budget cards, `상시 저평가 우량주 Top 5 — 목표 매수가 대기`, `관심종목 · {프로필} (N종목)`) share identical `render_step3_sub_header()` (`17px` · `700`) geometry, with **automatic `섹터 편중 알림 · {Sector} {K}/{N}종목` badge** (when `>= 3` displayed cards share a sector) and **`섹터 분산 보기 (섹터당 최대 2종목)` one-click toggle** on Top 5, plus **`➕ 관심종목 빠른 추가 · 편집`** bar and `🟥 실적 하향 주의 종목` expander.
    - `⭐ 관심종목` cards display the holder-oriented **4-stage hold/sell badge** (`○ 보유 유지 0%` / `■ 소폭 익절 5~10%` / `■ 분할 익절 10~20%` / `■ 실적 훼손 50%+`) with `Sell_Reason` in `.uv-tooltip` alongside the buy/status pill, render a compact 1~2 line personal **`.uv-memo-box`** right below `목표 매수가` when a memo exists (`html.escape` + `$` -> `&#36;` LaTeX-safe) plus a **`📝 Memo`** `st.popover` (`저장` / `지우기`) in the tile button row (strictly omitted from `분할매수 추천`, `Top 5`, and `03 밸류·마진 비교`), and wrap `.pick-meta` segments (`{Sector} · {소속 지수} · 전체 {N}위`) in `<span style="white-space: nowrap;">`.
    - Core numbers scan in a **symmetric 2-row fixed-height 2×2 `.pick-metric-grid`** (`[1줄차 핵심 수치(볼드) / 2줄차 보조 비교치]` with attached middle dot `5Y 중앙 X.XXx ·` so `·` never wraps onto a new line start): `현재 주가` (`$XXX.XX` / colored `YTD ±X.X%`), `차트 위치` (`200일선 ±X.X%` / `볼린저(%B) 0.XX`), `5년 중앙 PER` (Pure Financials: `5년 중앙 PBR`; `X.XXx` / `5Y 중앙 X.XXx · 할인 ±X.X%` or orange **`평가상한(45x) 초과 고밸류`** when current multiple exceeds baseline cap), and `보조 가치지표` (`EV/EBITDA X.XXx` or `PER X.XXx` / `5Y 중앙 X.XXx · 할인 ±X.X%` or **`평가상한(35x) 초과 고밸류`**), followed by a light-blue **`목표 매수가`** highlight box (`① 200일선 | ② 볼린저(40,2) 하단 · 동시 충족가`) and balanced 1:1 bottom buttons (`[종목 상세 보기 →]` and `[🤖 {TICKER} AI 심층 진단]`).
- **View 2 — `종목 상세` (`01~06` Collapsible Sections + Standalone Bottom `🤖 Gemini AI 심층 진단`)**:
  - **Default Entry Ticker Priority (`resolve_default_detail_ticker`)**: Before any manual ticker selection (and upon `본인 / BG / SM` profile switch without manual selection), resolves default ticker by: **1순위** active profile's first valid `⭐ 관심종목` (registration order) → **2순위** `STRONG_BUY` #1 by `Total_Score` (or `FIRST_BUY` #1 if none) → **3순위** overall universe #1 by `Total_Score`; once the user manually clicks/selects a ticker, that choice is preserved for the session.
  - **Top Control Header Card (`detail_top_ctrl_card`)**: No macro banner at top; displays `[← 시그널 보드]`, concise `종목 상세 분석 대상 선택` dropdown (`(★ )TICKER — Company (N위 · XX.X점 · ⚪ 목표가 대기)` using colorblind-safe shape emojis), and **`[📂 모두 펼치기 (01~06) / 📁 기본 보기 (01만 펼침)]`** toggle button.
  - **Up-Front Data Preloading**: Precomputes `sel_rev_data` (`get_estimate_revision_data`), `sel_sell_live` (`evaluate_stock_sell_signal`), `sel_short_timing`, `cons_data`, `fin_tables`, `news_items`, and 24h SQLite cached AI report (`get_cached_ai_report`) before any expander so collapsed state never causes cross-section data omission.
  - **6 Collapsible `st.expander` Sections (`01` Expanded by Default, `02`~`06` Collapsed by Default, 1-Line Live Metric Summaries in Titles)**:
    1. **`01 종합 판단`** *(default expanded — total score · verdict · price & YTD)*: Left card (header `[☆ 관심종목 추가]` / `[★ 관심종목]` toggle + **`📝 Memo`** `st.popover` & compact **`.uv-memo-box`** when active profile starred, colorblind-safe status badges, unbroken 1-line `목표 매수가 도달 시 권장 예산 · 평소 예산의 N%` pill without duplicate `(%)`, inline **4-stage hold/sell badge (`○` / `■`) + rationale**, total score with `nowrap` Korean sub-scores `우량 X/40 · 저평가 X/40 · 매수가 근접 X/20`, 2×2 snapshot tiles with `S&P 500·NDX100 · 전체 N위` market-cap subtext, 6-stage horizontal position gauge, and **`💡 핵심 요약`**) + Right card (`왜 이 점수인가`: uniform 2-row summary mini boxes for `우량도`, `저평가도`, `목표가 근접도` + wide non-truncated `minmax(136px, max-content)` Korean 9-item `Score_Breakdown` with Cobalt/Sky/Amber-Orange mini bars).
    2. **`02 가치·퀄리티`** *(default collapsed — current PER & 5Y discount or baseline-cap warning / PBR for banks · Quality score)*: Left Valuation card (`Forward PER` vs `5Y Median PER` hero banner with `평가상한 초과 고밸류` optical-discount guard + 8 tiles; auto-switches to `PBR` & `배당수익률` for Pure Financials) + Right Quality & Financial Health card (6 profitability + 3 health/buyback tiles with Cobalt/Gold/Orange health tinting).
    3. **`03 차트·단기시점`** *(default collapsed — SMA200 gap · BB %B · short-term timing status)*: 3 interactive colorblind-safe Plotly charts (① 실적 3단계 추세, ② 5년/1년 밸류에이션 밴드, ③ 일봉 캔들 + 오렌지 200일선 + 코발트 블루 BB(40,2) 하단 목표선 + 버건디 점선 상단 과열선) + compact Short-Term Timing Summary Box featuring a 1-line two-way holder reference bar (**`익절·저항 참고선 (단기 볼린저 상단 $XXX · 올해 예상주가 $XXX)`** and **`추세 방어선 (50일선 $XXX · 200일선 $XXX)`**).
    4. **`04 재무제표`** *(default collapsed — Revenue YoY · Operating Margin/ROE · FCF/Net Income summary)*: Zero-extra-API structured tables from 7-day cached `SEC EDGAR XBRL` / `yfinance` statements with **`[연간 (5Y+TTM) | 분기별]`** and **`[손익계산서 | 현금흐름표]`** toggles. Left (62%) `st.dataframe` (`on_select="rerun"`, `selection_mode="single-row"`) bidirectionally synced with Right (38%) `st.pills` + responsive Plotly trend bar chart.
    5. **`05 미래 실적·전망`** *(default collapsed — implied target price & 30d price-vs-EPS divergence verdict)*: Unified Implied Target Price Card (`FY1`/`FY2` 5-column consensus table + 3-bar Plotly chart, `5Y 중앙값 PER` capped at `45배`, automatic **`보수적 참고 예상 주가`** reference line, FX/ADR/dual-class safeguards) + Price vs Forward Estimate Revision Divergence Card (`[30일 기준 | 90일 기준]` toggle, 7-way verdict banner, 4 KPI tiles, 90-day normalized Plotly comparison chart, 4-row consensus table, and inline 30-day analyst upgrades/downgrades table).
    6. **`06 최신 뉴스`** *(default collapsed — collected headline count & latest headline preview)*: Styled clickable news headline cards (`publisher` · `published`).
  - **Standalone Bottom `🤖 Gemini AI 심층 진단` Card**: Placed **outside** `06 최신 뉴스` at the very bottom as an independent accent-bordered card (`standalone_ai_card_*`) with clean icon-to-title spacing (`🤖\u00a0 {TICKER} Gemini AI 심층 진단`). Preserves on-demand `gemini-4-neon` execution (`max_output_tokens=8192`) and 24-hour SQLite cache (`ai_report:v8:`).
- **View 3 — `밸류·마진 비교` (Scoreboard Default, Pinned `종목` & Colorblind-Safe Heatmap)**:
  - No top macro banner; opens directly into **`[종합 점수 보드 | 섹터별 밸류·마진 비교]`** mode switch (**defaulting to `'종합 점수 보드'`** via `VIEW3_DEFAULT_BOARD_MODE`), **`⭐ 관심종목만 보기` toggle**, bold-labeled (`13.5px` · `font-weight: 700`, Light `#1E293B` / Dark `#F1F5F9`) `섹터 필터`, `소속 지수 필터`, `투자 신호 필터` (referencing the exact `VIEW3_ACTION_SIGNAL_MAP` strings displayed in the DataFrame `투자 신호` column for 0 filter mismatches), and `평가 기준` controls, `★` watchlist prefix in table ticker columns, and CSV download.
  - `'종합 점수 보드'` includes the 4-stage shape-prefixed **`보유·매도 신호`** column (`⚪ 보유 유지 (0%)`, `🟧 소폭 익절 (5~10%)`, `🟧 분할 익절 (10~20%)`, `🟥 실적 훼손 (50%+)`).
  - Both `'종합 점수 보드'` and `'섹터별 밸류·마진 비교'` `st.dataframe`s pin the **`종목` column on the left (`st.column_config.TextColumn("종목", pinned=True)`)** during horizontal scrolling, format `시가총액` with thousands commas (`$3,404.4B`), and display a high-contrast 1-line `.vm-table-guide` bar above the table (`표 좌측 체크박스(행) 클릭 시 02 종목 상세로 이동` + Cobalt Blue vs Amber Orange color legend).
  - Heatmap mode highlights healthy margins (`Gross ≥ 40%`, `Op ≥ 20%`, `Profit ≥ 10%`; Pure Financials: `ROE·Profit`) and `5Y PER 괴리율(%) < 0` with colorblind-safe **soft Cobalt Blue (`rgba(59, 130, 246, 0.22)` / Light `#DBEAFE`)** and underperforming margins / `>= +15%` 5Y PER premium with **soft Amber Orange (`rgba(234, 88, 12, 0.22)` / Light `#FFEDD5`)** — explicitly **excluding ultra-high-multiple stocks (`현재 PER > 45.0x` and `Forward PER > 35.0x`)** from blue undervaluation shading.
  - Every column includes `st.column_config` `help` tooltips, row-click navigation opens `종목 상세`, and full column interpretation guide sits in a collapsible expander.
