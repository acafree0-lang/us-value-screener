# Project Specification: US Mega-Cap Quality & Value Screener (`us-value-screener`)

## 1. Goal & Target Universe
- Build an on-demand interactive **Streamlit** dashboard in Python that evaluates and recommends high-quality yet historically undervalued US stocks, combined with a Macro Market Risk traffic-light dashboard and on-demand Gemini AI qualitative diagnosis.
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
├── app.py                  # Streamlit main entry & 3-section UI
├── config.py               # Thresholds, weights, ticker exceptions (V/MA vs Banks), env loader
├── db_cache.py             # SQLite local cache manager (TTL-based)
├── universe.py             # S&P 500 Top 30 + Nasdaq-100 Top 30 fetcher & deduplicator
├── macro_engine.py         # 7 Macro risk indicators + bottom signals + VIX split-buy status
├── stock_engine.py         # Batch price, snapshot, 5Y SEC XBRL / yfinance financials & historical multiples
├── scorer.py               # 100-point 2-track scoring & signal classification engine
└── ai_analyst.py           # On-demand Gemini API news & catalyst analyzer with dynamic model fallback
```

## 3. Critical Library & Technical Rules (2026 Standards)
1. **SEC EDGAR (`edgartools` >= 6.0)**:
   - Install `edgartools`, import via `from edgar import Company, set_identity`.
   - Always call `set_identity(os.getenv("EDGAR_IDENTITY"))` at startup.
   - **Important v6+ API Rule**: Use `financials.cash_flow_statement()` (NOT `cashflow_statement()`).
   - **ADR / Foreign Filer Fallback**: If a ticker (e.g., `ASML`, `AZN`, `ARM`, `PDD`, `LIN`) lacks standardized quarterly 10-Q/10-K XBRL rows in `edgartools`, automatically fall back to `yfinance` (`Ticker.quarterly_income_stmt`, `quarterly_balance_sheet`, `quarterly_cashflow`, `income_stmt`) so no ticker crashes the pipeline.
2. **Finviz Batching (`finvizfinance`)**:
   - Use `finvizfinance.screener.overview.Overview()`, `Valuation()`, and `Financial()` with `filters_dict={'Index': 'S&P 500'}` and `{'Index': 'NASDAQ 100'}`, ordered by Market Cap descending, to dynamically extract Top 30 unique companies per index AND retrieve snapshot metrics (Gross/Oper/Profit Margin, ROE, ROA, ROIC, Debt/Eq, LT Debt/Eq, Current/Quick Ratio, P/E, Fwd P/E, PEG, P/S, P/B, P/FCF, EPS Next 5Y, Perf YTD) in minimal HTTP calls.
   - Maintain a hardcoded fallback list of S&P 500 Top 30 + Nasdaq-100 Top 30 tickers in `config.py` in case Finviz rate-limits.
3. **Price & Technical Batching (`yfinance`)**:
   - Fetch 5-year daily OHLCV for all ~45 tickers + `^GSPC`, `^VIX`, `^MOVE`, `^SKEW` using batch `yf.download(..., period="5y", group_by="ticker", threads=True)`.
   - Compute `SMA_200`, `SMA_200_diff_pct`, and **Bollinger Bands (window=40, num_std=2)**: `BB40_mid`, `BB40_upper`, `BB40_lower`, and `%B = (Close - BB40_lower) / (BB40_upper - BB40_lower)`.
4. **5-Year & 1-Year Historical Valuation Medians (No Web Scraping)**:
   - Combine quarterly TTM EPS, TTM EBITDA, TTM FCF, Book Value, Net Debt, and Shares Outstanding with 5-year weekly/daily Close prices using `pandas.merge_asof` (backward match by quarter end + 45-day filing lag or filing date to prevent look-ahead bias).
   - Calculate 5-year Median and 1-year Median for `PER`, `EV/EBITDA`, `P/FCF`, and `PBR` (exclude negative multiples when computing medians).
5. **Macro Indicators (`fredapi` + `fear-greed` + FINRA)**:
   - FRED series: `THREEFYTP10` (10Y Term Premium), `BAMLH0A0HYM2` (High Yield Spread), `UMCSENT` & Michigan Current/Expected components (or `CSCICP03USM665S`), `PPIACO` / `WPSFD4` (PPI YoY) vs `CPIAUCSL` (CPI YoY).
   - CNN Fear & Greed Index via `fear-greed` package (or CNN dataviz JSON endpoint `https://production.dataviz.cnn.io/index/fearandgreed/graphdata` with browser headers, cached 12h).
   - FINRA Margin Debt: Download official FINRA margin statistics Excel (`https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx` or dynamic link parse, with graceful fallback if unavailable) to compute YoY % change and 12-month moving Z-Score.
   - Optional sidebar manual input for monthly `BofA Sell Side Indicator` (default 55.0%, warning >= 57.5%).
6. **Gemini API Resilience (`google-genai` SDK)**:
   - Use `from google import genai` (`google-genai` package, NOT deprecated `google-generativeai`).
   - Support both `.env` (`os.getenv`) and Streamlit Cloud `st.secrets`.
   - Implement **dynamic model selection & retry fallback**: prefer flash models (`gemini-2.5-flash` / latest available flash model from `client.models.list()`), catch `404`, `429`, and `503` errors with exponential backoff and automatic fallback to the next available text-generation Gemini model.
   - Only trigger Gemini AI analysis **on-demand** (for Top 5 cards when button clicked, or for a selected ticker in the Deep-Dive tab) and cache responses in SQLite for 24 hours.
7. **2-Tier SQLite Caching (`db_cache.py`)**:
   - Store serialized DataFrames/JSON in local `screener_cache.db`.
   - TTL: SEC/Quarterly Financials = **7 days**; Daily Prices, Finviz Snapshots, Macro Indicators = **12 hours** (with a `[🔄 데이터 강제 새로고침]` button in Streamlit sidebar).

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
  - `🟢 강력 분할매수 (타점 도달)`: Not flagged as warning, Quality+Valuation >= 55/80, `Close < SMA_200`, and `%B <= 0.15`.
  - `👀 저평가 우량 Top 5 (타점 대기)`: Top 5 non-warning stocks ranked by **(Quality + Valuation score)** when not yet in `🟢`, displaying exact target entry prices (`SMA 200` and `BB(40,2) Lower Band`).
  - `⚪ 보유/관망`: All remaining stocks.

## 5. Streamlit UI Layout (`app.py`)
- **Top Banner (Macro Traffic Light)**: Cards for MOVE, VIX, 10Y Term Premium, HY Spread, SKEW, Margin Debt YoY/Z-Score, Fear & Greed, S&P 500 Drawdown from 52W High, plus dynamic **Action Banner** (Cash:Stock 5:5 alert if VIX>=20 & HY>=3.5%, and VIX 20/25/30/40 split-buy stage indicator).
- **Tab 1 — 핵심 추천 종목 (Actionable Picks & Watchlist Top 5)**:
  - Section A: `🟢 강력 분할매수 (타점 도달)` cards (if 0 stocks today, clearly state market is above technical oversold threshold and highlight Section B).
  - Section B: `👀 상시 저평가 우량주 Top 5 (예비 관심종목)` cards showing Total Score, Quality/Valuation/Timing breakdown, 5Y PER & EV/EBITDA discount %, and exact mechanical buy-trigger price (`SMA 200` & `BB(40,2) 하단`). Include `[🤖 AI 하락 원인 & 리스크 진단]` button.
- **Tab 2 — 전체 유니버스 스코어보드 (~45개 종목 비교)**:
  - Interactive filterable/sortable dataframe with color-coded columns, sector filter, custom weight sliders in sidebar, and CSV download.
- **Tab 3 — 종목 딥다이브 3종 차트 & AI 리포트**:
  - Select any ticker to view 3 Plotly interactive charts matching professional institutional layouts:
    1. **실적 3단계 추세 차트**: Quarterly TTM Revenue, Gross Margin %, Operating Margin %, EBITDA, and FCF overlaid with Stock Price.
    2. **5년/1년 평균 밸류에이션 밴드 차트**: 5Y Price vs PER & EV/EBITDA (or PBR for banks) with horizontal dashed lines for **5Y Median** and **1Y Median**.
    3. **매수 타점 차트**: Daily Candlestick + **200-Day SMA (Blue)** + **Bollinger Bands (40, 2) Lower Band (Red)** & Upper/Mid Bands, highlighting historical touch points where `Price < SMA200` and `Low <= BB40_Lower`.
  - Below charts: Recent news headlines + `[🤖 Gemini AI 정성 분석 실행]` generating: (1) 최근 주가 조정/할인 핵심 원인, (2) 일시적 노이즈 vs 본업 해자 훼손 판별, (3) 다음 실적 발표 체크포인트.
