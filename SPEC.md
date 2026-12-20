# Project Specification: US Mega-Cap Quality & Value Screener (`us-value-screener`)

## 1. Goal & Target Universe
- Build an on-demand interactive **Streamlit** dashboard in Python that evaluates and recommends high-quality yet historically undervalued US stocks, governed by a **zero-scraping, 100% official-API 3-Tier Top-Down Macro & Market Tactical framework** and on-demand Gemini AI qualitative diagnosis.
- **Target Universe**: Top 30 S&P 500 stocks by Market Cap + Top 30 Nasdaq-100 stocks by Market Cap.
  - Deduplicate overlapping tickers.
  - Consolidate dual-class shares of the same company (`GOOGL` and `GOOG` -> keep `GOOGL` only).
  - Normalize ticker formats across sources (`BRK.B` -> `BRK-B`).
  - Expected unique universe size: ~42 to 46 stocks, plus user-defined custom watchlist tickers from the sidebar.

## 2. Directory Structure
```text
us-value-screener/
├── SPEC.md
├── .env                    # FRED_API_KEY, GEMINI_API_KEY, EDGAR_IDENTITY
├── .env.example
├── requirements.txt
├── app.py                  # Streamlit main entry & 3-tier top-down UI
├── config.py               # Thresholds, weights, ticker exceptions (V/MA vs Banks), env loader
├── db_cache.py             # SQLite local cache manager (TTL-based)
├── universe.py             # S&P 500 Top 30 + Nasdaq-100 Top 30 fetcher & deduplicator
├── macro_engine.py         # Tier-1 Macro Gate (6) + Tier-2 Tactical Timing (4) + Priority Tree
├── stock_engine.py         # Batch price, snapshot, 5Y SEC XBRL / yfinance financials & historical multiples
├── scorer.py               # 100-point 2-track scoring & signal classification engine
├── ai_analyst.py           # On-demand Gemini API (`gemini-4-neon`) news & catalyst analyzer with retry & caching
```

## 3. Critical Library & Technical Rules (2026 Standards)
1. **SEC EDGAR (`edgartools` >= 6.0)**:
   - Install `edgartools`, import via `from edgar import Company, set_identity`.
   - Always call `set_identity(os.getenv("EDGAR_IDENTITY"))` (or `st.secrets["EDGAR_IDENTITY"]`) at startup.
   - **Important v6+ API Rule**: Use `cash_flow_statement()` (NOT `cashflow_statement()`).
   - **ADR / Foreign Filer Fallback**: If a ticker (e.g., `ASML`, `AZN`, `ARM`, `PDD`, `LIN`) lacks standardized quarterly 10-Q/10-K XBRL rows in `edgartools`, automatically fall back to `yfinance` (`Ticker.quarterly_income_stmt`, `quarterly_balance_sheet`, `quarterly_cashflow`, `income_stmt`) so no ticker crashes the pipeline.
2. **Finviz Batching (`finvizfinance`)**:
   - Use `finvizfinance.screener.overview.Overview()`, `Valuation()`, `Financial()`, and `Performance()` with `filters_dict={'Index': 'S&P 500'}` and `{'Index': 'NASDAQ 100'}`, ordered by Market Cap descending, to dynamically extract Top 30 unique companies per index AND retrieve snapshot metrics in minimal HTTP calls.
   - Maintain a hardcoded fallback list of S&P 500 Top 30 + Nasdaq-100 Top 30 tickers in `config.py` in case Finviz rate-limits.
3. **Price & Technical Batching (`yfinance`)**:
   - Fetch 5-year daily OHLCV for all ~45 tickers using batch `yf.download(..., period="5y", group_by="ticker", threads=True)`.
   - Compute `SMA_200`, `SMA_200_diff_pct`, and **Bollinger Bands (window=40, num_std=2)**: `BB40_mid`, `BB40_upper`, `BB40_lower`, and `%B = (Close - BB40_lower) / (BB40_upper - BB40_lower)`.
4. **5-Year & 1-Year Historical Valuation Medians (No Web Scraping)**:
   - Combine quarterly TTM EPS, TTM EBITDA, TTM FCF, Book Value, Net Debt, and Shares Outstanding with 5-year daily Close prices using `pandas.merge_asof` (backward match by quarter end + 45-day filing lag to prevent look-ahead bias).
   - Calculate 5-year Median and 1-year Median for `PER`, `EV/EBITDA`, `P/FCF`, and `PBR` (exclude negative multiples when computing medians).
5. **Zero-Scraping 3-Tier Macro & Market Tactical Engine (`fredapi` + `yfinance` ONLY)**:
   - **No scraping, no unofficial JSON/CSV/Excel downloads, and no manual inputs**: Use strictly **6 official FRED series** (`BAMLH0A0HYM2`, `THREEFYTP10`, `NFCI`, `SAHMREALTIME`, `PPIFIS`, `CPIAUCSL`) and **4 standard `yfinance` indices** (`^MOVE`, `^VIX`, `^GSPC`, `^SKEW`).
   - **Separate `risk_level` (`"GREEN"` | `"YELLOW"` | `"RED"` | `"ORANGE"`) and `is_bottom_signal` (`bool`)** on every indicator so bottom-turn signals never overwrite active risk warnings.
   - **Fault Tolerance**: Apply `ffill().dropna()` on all time series and isolate each indicator with `try-except` (defaulting failed cards to `GREEN / 데이터 일시 지연`).
   - **Tier-1 Macro Gate (6 Indicators)**:
     - *Group A — Immediate Credit/Bond Risk (3)*:
       1. **High Yield Spread** (`FRED: BAMLH0A0HYM2`, Daily, %): `<4.0` GREEN / `4.0~5.0` YELLOW / `>=5.0` RED. Bottom (`🔵`): 60D max `>=6.5` AND `curr <= max_60d - 0.5` AND `curr < MA20`.
       2. **MOVE Index** (`yfinance: ^MOVE`, Daily): `<100` GREEN / `100~130` YELLOW (`120+` "경계 강화") / `>=130` RED. Bottom (`🔵`): 60D max `>=130` AND `curr < MA20`.
       3. **10Y Term Premium** (`FRED: THREEFYTP10`, Daily, %): `<0.5` (with 21D change `<+0.30%p`) GREEN / `0.5~1.0` or 21D change `>=+0.30%p` YELLOW / `>=1.0` RED. Bottom (`🔵`): 60D max `>=1.0` AND `curr <= max_60d - 0.15` AND `curr < MA20`.
     - *Group B — Medium-Term Macro Health (3, 100% FRED)*:
       4. **Chicago Fed NFCI** (`FRED: NFCI`, Weekly): `<0.0` GREEN / `0.0~+0.50` YELLOW / `>=+0.50` RED. Bottom (`🔵`): 26W max `>=+0.50` AND `curr < MA4W`.
       5. **Sahm Rule Recession Indicator** (`FRED: SAHMREALTIME`, Monthly, %p): `<0.30` GREEN / `0.30~0.50` YELLOW / `>=0.50` RED. Bottom (`🔵`): 12M max `>=0.50` AND `curr < prev_month`.
       6. **Inflation Pressure Cross** (`FRED: PPIFIS` YoY % vs `FRED: CPIAUCSL` YoY %, Monthly via 3Y+ `pct_change(12)*100`): `CPI<3.0 & PPI<=CPI` GREEN / `CPI>=3.5 & PPI>prev_PPI` RED / else YELLOW. Bottom (`🔵`): 12M max `CPI>=3.0` AND `PPI<CPI` AND `curr_CPI < CPI_3m_ago`.
     - *Composite `macro_status`*: `RED` if (Group A RED >= 1 OR Group B RED >= 2); `YELLOW` if not RED and (Group A YELLOW >= 1 OR Group B RED == 1 OR Group B YELLOW >= 2); else `GREEN`.
     - *Composite `macro_bottom_turn`*: `(Group B bottoms >= 2) OR (Group B bottoms >= 1 AND Group A bottoms >= 2)`.
   - **Tier-2 Market Tactical Timing (4 Indicators via `yfinance`)**:
     7. **VIX** (`^VIX`, Daily): `<15` GREEN (자만 구간) / `15~20` GREEN (정상) / `>=20` BLUE split-buy candidate (`20+: 1단`, `25+: 2단`, `30+: 3단`, `40+: 4단`). `vix_peaked_out`: `<= -8%` from 5D high OR 2 consecutive daily declines (adds 1~2 week cooldown notice).
     8. **S&P 500 52W Drawdown** (`^GSPC`, % vs 252D max close): `0~-5%` GREEN / `-5~-10%` YELLOW / `-10~-20%` BLUE / `<=-20%` RED/BLUE. Stages: `-10~-15%`(1단), `-15~-20%`(2단), `-20~-30%`(3단), `<=-30%`(4단).
     9. **S&P 500 Wilder's RSI(14)** (`^GSPC` daily close): `<=30` BLUE (`<=25` 투매 극점) / `30~70` GREEN / `70~75` YELLOW / `>=75` ORANGE (추격매수 금지).
     10. **SKEW** (`^SKEW`, VIX composite only): `VIX<15 & SKEW>=150` ORANGE / `VIX<15 & 140<=SKEW<150` YELLOW / all else GREEN.
   - **Strict Priority Tree (`tactical_action`)**:
     1. `BOTTOM_SCOUT` (`🟣`, `position_scale=0.35`): `macro_status=="RED"` & `macro_bottom_turn` & (`(VIX>=35 & vix_peaked_out)` OR `SP500<=-20%`).
     2. `LOCK_DEFENSE` (`🔴`, `position_scale=0.0`): all other `macro_status=="RED"`.
     3. `BUY_STEP_1~4` (`🔵`, `position_scale=1.0` for GREEN, `0.5` for YELLOW): (`GREEN` & (`VIX>=20` or `SP500<=-10%`)) OR (`YELLOW` & (`VIX>=25` or `SP500<=-10%`)). Stage = `max(vix_stage, dd_stage)`.
     4. `OVERHEATED_CAUTION` (`🟠`, `position_scale=0.0`): `macro_status!="RED"` & (`RSI14>=75` or `(VIX<15 & SKEW>=150)`).
     5. `NORMAL_HOLD` (`🟢`, `position_scale=1.0` for GREEN, `0.5` for YELLOW): all remaining states (with sub-tags for `YELLOW` VIX 20~25 Step-1 skip and SP500 `-5~-10%`).
6. **Gemini API (`google-genai` SDK)**:
   - Use `from google import genai` (`google-genai` package), supporting `.env` and `st.secrets`.
   - Fixed `gemini-4-neon` model (`GEMINI_MODEL_NAME`), exponential backoff retry on transient `429`/`5xx`, on-demand execution, and 24-hour SQLite caching (`ai_report:v4:`).
7. **2-Tier SQLite Caching (`db_cache.py`)**:
   - Store serialized DataFrames/JSON in local `screener_cache.db`.
   - TTL: SEC/Quarterly Financials = **7 days**; Daily Prices, Finviz Snapshots, Macro Indicators = **12 hours** (with `[🔄 실시간 데이터 강제 새로고침]` button in Streamlit sidebar).

## 4. Two-Track 100-Point Scoring System (`scorer.py`)
- **Track Classification**:
  - Pure Financials (`Sector == 'Financial'` AND Industry is Banks, Insurance, Asset Management, Diversified Financials, e.g., `JPM`, `BAC`, `WFC`, `BRK-B`, `MS`, `GS`, `AXP`, `BLK`, `SPGI` -> note: `V`, `MA` are explicitly forced into **Standard Track**).
- **Score Breakdown (Total 100 pts)**:
  1. **Quality & Earnings Trend (40 pts)**:
     - *Standard Track*: Sector-relative Gross & Operating Margin advantage (6) + ROIC >= 12% & ROE >= 15% (6) + TTM Revenue YoY > 0 (4) + Gross/Operating Margin YoY stable or expanding (4) + FCF > 0 & EBITDA/FCF YoY growing (4) + Next 5Y EPS Est Growth >= 10% (5) + Forward EPS estimate trend / Fwd EPS > TTM EPS (5) + Healthy Debt/Liquidity (LT Debt/Eq <= 0.5, Total <= 1.0, Quick >= 1.0) (3) + 3-Year Shares Outstanding net reduction (3).
     - *Financial Track*: ROE >= 12-15% (8) + ROA >= 1.0% & Net Margin (6) + TTM Revenue & Net Income YoY growth (10) + Next 5Y EPS Growth (5) + Forward EPS growth (5) + 3-Year Share Buyback & Dividend stability (6).
  2. **Historical Undervaluation (40 pts)**:
     - *Standard Track*: Discount vs 5Y Median PER (8) + Discount vs 1Y Median PER (4) + Discount vs 5Y Median EV/EBITDA (10) + P/FCF attractiveness & Bonus when PER > 5Y Median but EV/EBITDA < 5Y Median (6) + Fwd PER < TTM PER (4) + Fwd PEG <= 1.5~2.0 (8).
     - *Financial Track*: Discount vs 5Y/1Y Median PER (12) + Discount vs 5Y Median PBR (16) + Fwd PER & Fwd PEG (12).
  3. **Technical Entry Timing (20 pts)**:
     - *SMA 200 Proximity (10 pts)*: `<= -10%` below SMA200 = 10 pts; `-10% to 0%` = 6~9 pts; `0% to +10%` = 1~5 pts; `> +10%` = 0 pts.
     - *Bollinger Band (40, 2) %B (10 pts)*: `%B <= 0` = 10 pts; `0 < %B <= 0.25` = 6~9 pts; `0.25 < %B <= 0.50` = 2~5 pts; `> 0.50` = 0 pts.
- **Action Signal Tags**:
  - `⚠️ 실적 하향 주의`: Triggered if Revenue YoY < 0 AND Operating/Net Margin YoY < 0 AND Forward EPS declining (excluded from Buy/Top 5 recommendations regardless of valuation score).
  - `🟢 강력 분할매수 (목표 매수가 도달)`: Not flagged as warning, Quality+Valuation >= 55/80, `Close < SMA_200`, and `%B <= 0.15`.
  - `👀 저평가 우량 Top 5 (목표 매수가 대기)`: Top 5 non-warning stocks ranked by **(Quality + Valuation score)** when not yet in `🟢`, displaying exact target entry prices (`SMA 200` and `BB(40,2) Lower Band`).
  - `⚪ 보유/관망`: All remaining stocks.

## 5. Streamlit 3-Tier Top-Down UI Layout (`app.py`)
- **Sidebar**: `[🔄 실시간 데이터 강제 새로고침]`, custom watchlist ticker input, and scoring category weight sliders (no manual macro inputs).
- **Top Composite Action Banner**: Priority-tree verdict (`🔴` / `🟣` / `🔵` / `🟠` / `🟢`), 1-line tactical guidance, recommended deployment multiplier (`100%` / `50%` / `30~50%` / `0%`), and active warning & bottom-signal chips.
- **Section 1 — 1단계 매크로 게이트 (6 Cards)**: `macro_status` badge + `🌟 매크로 바닥 전환` badge (when active) + Group A (3 columns: HY Spread, MOVE, 10Y Term Premium) & Group B (3 columns: NFCI, Sahm Rule, PPI vs CPI YoY) with release frequency `[일간]`/`[주간]`/`[월간]`, as-of date, current value, delta, risk light, and separate `🔵` bottom badge.
- **Section 2 — 2단계 시장 전술·타이밍 (4 Cards)**: 4-column layout (`VIX`, `S&P 500 52W Drawdown`, `S&P 500 RSI(14)`, `SKEW`), visually displaying `🔒 매크로 경보로 매수 잠금 중` on VIX during `LOCK_DEFENSE`.
- **Section 3 — 3단계 개별 종목 스크리너 (Tab 1~3 Auto-Linked to Macro Verdict)**:
  - `LOCK_DEFENSE`: Pin `🔴 매크로 경보로 신규 매수 잠금(관심종목 모니터링 전용, 권장 비중 0%)` warning banner at the top of Tab 1.
  - `BOTTOM_SCOUT` / `BUY_STEP_1~4`: Display recommended deployment scale (`100%` / `50%` / `30~50%`) directly on Tab 1 recommendation & Top 5 cards.
  - `OVERHEATED_CAUTION`: Display `🟠 시장 단기 과열 구간 — 신규 추격매수 자제, 목표 매수가까지 인내` caution bar at the top of Tab 1 and Tab 2.
  - **Tab 1**: User Custom Watchlist cards (if entered) + Section A (`🟢 강력 분할매수`) + Section B (`👀 상시 저평가 우량 Top 5`) + Warning Expander.
  - **Tab 2**: Filterable/sortable color-highlighted ~45-stock scoreboard + CSV download + beginner-friendly 30-column legend cards.
  - **Tab 3**: 3 institutional Plotly Deep-Dive charts (① 실적 3단계 추세, ② 5년/1년 밸류에이션 밴드, ③ 일봉 캔들 + 파란 200일선 + 빨간 BB(40,2) 하단 목표 매수가 차트) + Compact Short-Term Entry Timing Summary Box (`[1줄 상태 배너 + 미니 지표 4칸]`: BB(20,2) %B, 종목 RSI(14) 방향, MACD(12,26,9) 모멘텀, 20일 평균 대비 거래량·양/음봉, 5일·20일선 위치, 다음 실적 발표 D-Day) + recent news + `[🤖 Gemini AI 심층 진단 실행]` (4-part report using fixed `gemini-4-neon`, cached under `ai_report:v4:`).
