"""Pure Plotly interactive chart builders (Light & Dark theme-adaptive, session-independent)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Plotly Chart Builders for Tab 3 (3 Institutional Deep-Dive Charts)
# ---------------------------------------------------------------------------
def build_earnings_trend_chart(
    ticker: str,
    ttm_df: pd.DataFrame,
    price_df: pd.DataFrame,
    track: str,
) -> go.Figure:
    """Chart ①: 3-Stage Quarterly TTM Earnings Trend (Revenue, Margins %, EBITDA/FCF) overlaid with Stock Price."""
    margin_title = (
        "수익성 마진율 추세 (영업이익률 · 순이익률 %)"
        if track == "Financial"
        else "수익성 마진율 추세 (매출총이익률 · 영업이익률 · 순이익률 %)"
    )
    cash_title = (
        "수익창출력 분기 TTM 순이익 ($B) & 주가 오버레이"
        if track == "Financial"
        else "현금창출력 분기 TTM EBITDA · FCF ($B) & 주가 오버레이"
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.075,
        row_heights=[0.35, 0.30, 0.35],
        specs=[
            [{"secondary_y": True}],
            [{"secondary_y": False}],
            [{"secondary_y": True}],
        ],
        subplot_titles=(
            f"{ticker} 분기 TTM 매출액 ($B) & 주가 추이",
            margin_title,
            cash_title,
        ),
    )

    has_q = ttm_df is not None and not ttm_df.empty and "period_end" in ttm_df.columns
    has_p = price_df is not None and not price_df.empty and "Close" in price_df.columns

    # Filter price series to 5Y range matching quarterly chart
    if has_p:
        p_weekly = price_df["Close"].resample("W-FRI").last().dropna()
    else:
        p_weekly = pd.Series(dtype="float64")

    if has_q:
        q = ttm_df.copy().sort_values("period_end")
        q["period_end"] = pd.to_datetime(q["period_end"])
        # Keep up to last 22 quarters (~5.5 years)
        q = q.tail(22)
        x_q = q["period_end"]

        # Row 1: TTM Revenue ($B) + Stock Price
        if q["ttm_revenue"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_q,
                    y=(q["ttm_revenue"] / 1e9).round(2),
                    name="TTM 매출 ($B)",
                    marker=dict(
                        color="rgba(0, 85, 212, 0.56)",
                        line=dict(color="#3B82F6", width=1.1),
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

        # Row 2: Margin % lines (Okabe-Ito colorblind-safe palette + distinct dash & marker shapes)
        if track != "Financial" and q["ttm_gross_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_gross_margin_pct"].round(2),
                    name="매출총이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#0284C7", width=2.8),
                    marker=dict(size=7, symbol="circle", color="#38BDF8", line=dict(color="#075985", width=1.2)),
                ),
                row=2,
                col=1,
            )
        if q["ttm_op_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_op_margin_pct"].round(2),
                    name="영업이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#0055D4", width=3.0),
                    marker=dict(size=7, symbol="diamond", color="#3B82F6", line=dict(color="#1E3A8A", width=1.2)),
                ),
                row=2,
                col=1,
            )
        if q["ttm_net_margin_pct"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_q,
                    y=q["ttm_net_margin_pct"].round(2),
                    name="순이익률 (%)",
                    mode="lines+markers",
                    line=dict(color="#7C3AED", width=2.6, dash="dash"),
                    marker=dict(size=7, symbol="square", color="#A78BFA", line=dict(color="#4C1D95", width=1.2)),
                ),
                row=2,
                col=1,
            )

        # Row 3: TTM EBITDA & TTM FCF ($B) (or TTM Net Income for Financials) — Sky Cyan & Cobalt Blue
        if track == "Financial" and q["ttm_net_income"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_q,
                    y=(q["ttm_net_income"] / 1e9).round(2),
                    name="TTM 순이익 ($B)",
                    marker=dict(
                        color="rgba(0, 85, 212, 0.66)",
                        line=dict(color="#3B82F6", width=1.1),
                    ),
                ),
                row=3,
                col=1,
                secondary_y=False,
            )
        else:
            if q["ttm_ebitda"].notna().any():
                fig.add_trace(
                    go.Bar(
                        x=x_q,
                        y=(q["ttm_ebitda"] / 1e9).round(2),
                        name="TTM EBITDA ($B)",
                        marker=dict(
                            color="rgba(2, 132, 199, 0.58)",
                            line=dict(color="#38BDF8", width=1.1),
                        ),
                    ),
                    row=3,
                    col=1,
                    secondary_y=False,
                )
            if q["ttm_fcf"].notna().any():
                fig.add_trace(
                    go.Bar(
                        x=x_q,
                        y=(q["ttm_fcf"] / 1e9).round(2),
                        name="TTM FCF ($B)",
                        marker=dict(
                            color="rgba(0, 85, 212, 0.68)",
                            line=dict(color="#3B82F6", width=1.1),
                        ),
                    ),
                    row=3,
                    col=1,
                    secondary_y=False,
                )

    if not p_weekly.empty:
        # High-contrast Amber Orange line cleanly distinguishable against Cobalt/Sky/Violet across all color-vision types
        fig.add_trace(
            go.Scatter(
                x=p_weekly.index,
                y=p_weekly.values.round(2),
                name="주가 ($)",
                legendgroup="stock_price",
                mode="lines",
                line=dict(color="#EA580C", width=3.0),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=p_weekly.index,
                y=p_weekly.values.round(2),
                name="주가 ($)",
                legendgroup="stock_price",
                mode="lines",
                line=dict(color="#FB923C", width=2.4, dash="dot"),
                showlegend=False,
            ),
            row=3,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="매출 ($B)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="이익률 (%)", row=2, col=1)
    fig.update_yaxes(title_text="EBITDA / FCF ($B)" if track != "Financial" else "순이익 ($B)", row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=3, col=1, secondary_y=True, showgrid=False)

    fig.update_layout(
        autosize=True,
        height=800,
        barmode="group",
        hovermode="x unified",
        margin=dict(l=55, r=55, t=112, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.075,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
    )
    return fig


def build_valuation_band_chart(
    ticker: str,
    val_ts_df: pd.DataFrame,
    stock_row: dict[str, Any],
) -> go.Figure:
    """Chart ②: 5-Year & 1-Year Historical Valuation Median Band Chart (PER & EV/EBITDA or PBR for Financial Track)."""
    track = str(stock_row.get("Track", "Standard"))
    second_col = "PBR" if track == "Financial" else "EV_EBITDA"
    second_label = "PBR (배)" if track == "Financial" else "EV/EBITDA (배)"
    second_5y_med = stock_row.get("PBR_5Y_Median") if track == "Financial" else stock_row.get("EV_EBITDA_5Y_Median")
    second_1y_med = stock_row.get("PBR_1Y_Median") if track == "Financial" else stock_row.get("EV_EBITDA_1Y_Median")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=(
            f"{ticker} 5년 PER 밸류에이션 밴드 (5년 중앙값 vs 1년 중앙값)",
            f"{ticker} 5년 {second_label} 밸류에이션 밴드 (5년 중앙값 vs 1년 중앙값)",
        ),
    )

    if val_ts_df is None or val_ts_df.empty:
        fig.add_annotation(text="밸류에이션 시계열 데이터가 부족합니다.", showarrow=False, font=dict(size=14))
        fig.update_layout(height=580, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    ts = val_ts_df.copy().sort_values("Date")
    ts["Date"] = pd.to_datetime(ts["Date"])

    def _clip_series_for_plot(s: pd.Series, med_ref: Any) -> pd.Series:
        clean = pd.to_numeric(s, errors="coerce")
        clean = clean.where(clean > 0, np.nan)
        valid = clean.dropna()
        if valid.empty:
            return clean
        q97 = float(valid.quantile(0.97))
        ref = float(med_ref) if (med_ref is not None and pd.notna(med_ref) and float(med_ref) > 0) else q97
        upper_cap = max(q97 * 1.25, ref * 2.5, 15.0)
        return clean.clip(upper=upper_cap)

    per_plot = _clip_series_for_plot(ts["PER"], stock_row.get("PER_5Y_Median"))
    sec_plot = _clip_series_for_plot(ts[second_col], second_5y_med) if second_col in ts.columns else pd.Series(np.nan, index=ts.index)

    # Panel 1: PER (Cobalt Blue) + 5Y/1Y Median horizontal lines + Price overlay (Slate)
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=per_plot.round(2),
            name="TTM PER (배)",
            mode="lines",
            line=dict(color="#0055D4", width=2.8),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=ts["Close"].round(2),
            name="주가 ($)",
            legendgroup="val_price",
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.85)", width=2.0),
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    per_5y = stock_row.get("PER_5Y_Median")
    per_1y = stock_row.get("PER_1Y_Median")
    if per_5y is not None and pd.notna(per_5y):
        fig.add_hline(
            y=float(per_5y),
            line_dash="dash",
            line_color="#BE123C",
            line_width=2.3,
            annotation_text=f"<b>5Y 중앙 PER {float(per_5y):.1f}x</b>",
            annotation_position="top left",
            annotation_font=dict(color="#BE123C", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=1,
            col=1,
            secondary_y=False,
        )
    if per_1y is not None and pd.notna(per_1y):
        fig.add_hline(
            y=float(per_1y),
            line_dash="dot",
            line_color="#EA580C",
            line_width=2.1,
            annotation_text=f"<b>1Y 중앙 PER {float(per_1y):.1f}x</b>",
            annotation_position="bottom left",
            annotation_font=dict(color="#EA580C", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=1,
            col=1,
            secondary_y=False,
        )

    # Panel 2: EV/EBITDA (or PBR) in Sky Cyan + 5Y/1Y Median horizontal lines + Price overlay
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=sec_plot.round(2),
            name=second_label,
            mode="lines",
            line=dict(color="#0284C7", width=2.8),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts["Date"],
            y=ts["Close"].round(2),
            name="주가 ($)",
            legendgroup="val_price",
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.85)", width=2.0),
            showlegend=False,
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    if second_5y_med is not None and pd.notna(second_5y_med):
        fig.add_hline(
            y=float(second_5y_med),
            line_dash="dash",
            line_color="#BE123C",
            line_width=2.3,
            annotation_text=f"<b>5Y 중앙 {float(second_5y_med):.1f}x</b>",
            annotation_position="top left",
            annotation_font=dict(color="#BE123C", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=2,
            col=1,
            secondary_y=False,
        )
    if second_1y_med is not None and pd.notna(second_1y_med):
        fig.add_hline(
            y=float(second_1y_med),
            line_dash="dot",
            line_color="#EA580C",
            line_width=2.1,
            annotation_text=f"<b>1Y 중앙 {float(second_1y_med):.1f}x</b>",
            annotation_position="bottom left",
            annotation_font=dict(color="#EA580C", size=12),
            annotation_bgcolor="rgba(128, 128, 128, 0.14)",
            annotation_borderpad=3,
            row=2,
            col=1,
            secondary_y=False,
        )

    # Single non-duplicated legend reference items for 5Y & 1Y median lines
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            name="5년 중앙값 기준선 (버건디 파선)",
            mode="lines",
            line=dict(color="#BE123C", width=2.3, dash="dash"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            name="1년 중앙값 기준선 (오렌지 점선)",
            mode="lines",
            line=dict(color="#EA580C", width=2.1, dash="dot"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    fig.update_yaxes(title_text="PER (배)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text=second_label, row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="주가 ($)", row=2, col=1, secondary_y=True, showgrid=False)

    fig.update_layout(
        autosize=True,
        height=700,
        hovermode="x unified",
        margin=dict(l=55, r=55, t=108, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.085,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
    )
    return fig


def build_technical_entry_chart(
    ticker: str,
    price_df: pd.DataFrame,
    lookback_years: int = 3,
) -> go.Figure:
    """Chart ③: Daily Candlestick + Amber-Orange 200D SMA + Cobalt-Blue BB(40,2) Lower Target + Burgundy Dotted Upper Overheat."""
    fig = go.Figure()
    if price_df is None or price_df.empty:
        fig.add_annotation(text="주가 데이터가 없습니다.", showarrow=False)
        fig.update_layout(height=560, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    df = price_df.copy().sort_index()
    cutoff = df.index.max() - pd.DateOffset(years=lookback_years)
    df = df[df.index >= cutoff]

    has_ohlc = {"Open", "High", "Low", "Close"}.issubset(df.columns)
    if has_ohlc:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"].round(2),
                high=df["High"].round(2),
                low=df["Low"].round(2),
                close=df["Close"].round(2),
                name="일봉 캔들 (상승 스카이·하락 슬레이트)",
                increasing_line_color="#0284C7",
                decreasing_line_color="#94A3B8",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"].round(2),
                mode="lines",
                name="종가 ($)",
                line=dict(color="#475569", width=2.3),
            )
        )

    # Upper Overheat (Burgundy dotted) & Mid (Violet dashed) Bollinger Bands (40, 2)
    if "BB40_upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_upper"].round(2),
                mode="lines",
                name="BB(40,2) 상단 과열선 (버건디 점선)",
                line=dict(color="#BE123C", width=1.9, dash="dot"),
            )
        )
    if "BB40_mid" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_mid"].round(2),
                mode="lines",
                name="BB(40,2) 중심선(40MA)",
                line=dict(color="rgba(124, 58, 237, 0.85)", width=1.6, dash="dash"),
            )
        )

    # Amber-Orange 200-Day SMA (Long-Term Trend Reference)
    if "SMA_200" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA_200"].round(2),
                mode="lines",
                name="200일 이동평균선 (앰버 오렌지)",
                line=dict(color="#EA580C", width=3.0),
            )
        )

    # Cobalt-Blue Bollinger Band (40, 2) Lower Target Line
    if "BB40_lower" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB40_lower"].round(2),
                mode="lines",
                name="볼린저밴드(40,2) 하단 목표선 (코발트 블루)",
                line=dict(color="#0055D4", width=2.9),
            )
        )

    # Historical Mechanical Buy Touch Markers: Close < SMA_200 AND Low <= BB40_lower
    if {"SMA_200", "BB40_lower", "Close"}.issubset(df.columns):
        low_series = df["Low"] if "Low" in df.columns else df["Close"]
        touch_mask = (df["Close"] < df["SMA_200"]) & (low_series <= df["BB40_lower"])
        touches = df[touch_mask]
        if not touches.empty:
            y_pos = (touches["Low"] if "Low" in touches.columns else touches["Close"]) * 0.975
            fig.add_trace(
                go.Scatter(
                    x=touches.index,
                    y=y_pos.round(2),
                    mode="markers",
                    name=f"과거 목표 매수가 도달 ({len(touches)}일)",
                    marker=dict(
                        symbol="triangle-up",
                        size=11,
                        color="#FACC15",
                        line=dict(color="#713F12", width=1.3),
                    ),
                    hovertemplate="<b>목표 매수가 도달</b><br>날짜: %{x|%Y-%m-%d}<br>하단 마커: $%{y:.2f}<extra></extra>",
                )
            )

    fig.update_layout(
        autosize=True,
        title=dict(
            text=f"{ticker} 목표 매수가 차트 — 200일선(오렌지) + 볼린저(40,2) 하단 목표선(코발트 블루) + 상단 과열선(버건디 점선)",
            y=0.96,
        ),
        height=640,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=55, r=45, t=90, b=82),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.11,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(128, 128, 128, 0.08)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=6, label="6개월", step="month", stepmode="backward"),
                    dict(count=1, label="1년", step="year", stepmode="backward"),
                    dict(count=2, label="2년", step="year", stepmode="backward"),
                    dict(step="all", label="전체"),
                ]
            )
        ),
        yaxis_title="주가 ($)",
    )
    return fig


def build_consensus_target_chart(consensus_data: dict[str, Any]) -> go.Figure:
    """Build 3-bar Plotly chart: 현재 주가 -> FY1 예상 주가 -> FY2 예상 주가."""
    fig = go.Figure()
    curr_p = consensus_data.get("current_price")
    periods = consensus_data.get("periods") or []
    fy1 = periods[0] if len(periods) > 0 else {}
    fy2 = periods[1] if len(periods) > 1 else {}

    labels: list[str] = ["현재 주가"]
    values: list[float] = [float(curr_p) if curr_p is not None else 0.0]
    texts: list[str] = [f"${float(curr_p):,.2f}" if curr_p is not None else "N/A"]
    colors: list[str] = ["#64748b"]

    for item in (fy1, fy2):
        lbl = str(item.get("label") or item.get("period") or "")
        ip = item.get("implied_price")
        up = item.get("upside_pct")
        if ip is not None and float(ip) > 0:
            labels.append(lbl)
            values.append(float(ip))
            up_str = f"<br>({float(up):+.1f}%)" if up is not None else ""
            texts.append(f"${float(ip):,.2f}{up_str}")
            colors.append("#0055D4" if (up is not None and float(up) >= 0) else "#EA580C")

    if len(values) <= 1:
        fig.add_annotation(text="산출 가능한 컨센서스 예상 주가가 없습니다.", showarrow=False)
        fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    y_max = max(values) * 1.28 if values else 100.0
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            textfont=dict(size=12),
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
        )
    )
    if curr_p is not None and float(curr_p) > 0:
        fig.add_hline(
            y=float(curr_p),
            line_dash="dot",
            line_color="#94a3b8",
            line_width=1.5,
        )
    fig.update_layout(
        autosize=True,
        height=300,
        margin=dict(l=48, r=18, t=26, b=36),
        yaxis=dict(title="주가 ($)", range=[0, y_max], automargin=True, showgrid=True, gridcolor="rgba(148,163,184,0.18)"),
        xaxis=dict(tickfont=dict(size=12)),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_financial_metric_bar_chart(
    ticker: str,
    metric_row: dict[str, Any],
    columns: list[str],
    period_label: str,
) -> go.Figure:
    """Build Light/Dark-adaptive Plotly bar chart for the selected financial statement metric."""
    fig = go.Figure()
    m_name = str(metric_row.get("metric", ""))
    unit = str(metric_row.get("unit", "money"))
    raw_vals = list(metric_row.get("values") or [])

    valid_vals = [float(v) for v in raw_vals if v is not None and pd.notna(v)]
    if not columns or not valid_vals:
        fig.add_annotation(
            text=f"{ticker} · '{m_name}' 데이터가 제공되지 않습니다.",
            showarrow=False,
            font=dict(size=13),
        )
        fig.update_layout(
            height=295,
            margin=dict(l=24, r=24, t=40, b=24),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Auto-scale money unit ($B vs $M)
    if unit == "money":
        max_abs = max(abs(v) for v in valid_vals)
        if max_abs >= 1e9:
            scale = 1e9
            y_title = "금액 ($B)"
            fmt_fn = lambda x: f"${x:,.1f}B" if x >= 0 else f"-${abs(x):,.1f}B"
        else:
            scale = 1e6
            y_title = "금액 ($M)"
            fmt_fn = lambda x: f"${x:,.0f}M" if x >= 0 else f"-${abs(x):,.0f}M"
    elif unit == "pct":
        scale = 1.0
        y_title = "성장률 (%)"
        fmt_fn = lambda x: f"{x:+.1f}%"
    else:
        scale = 1.0
        y_title = "희석 EPS ($)"
        fmt_fn = lambda x: f"${x:,.2f}" if x >= 0 else f"-${abs(x):,.2f}"

    plot_y: list[float | None] = []
    texts: list[str] = []
    colors: list[str] = []

    if "CAPEX" in m_name:
        pos_color = "#D97706"
        ttm_color = "#FACC15"
    elif "현금흐름" in m_name or "성장률" in m_name:
        pos_color = "#0284C7"
        ttm_color = "#38BDF8"
    else:
        pos_color = "#0055D4"
        ttm_color = "#3B82F6"

    for lbl, v in zip(columns, raw_vals):
        if v is None or pd.isna(v):
            plot_y.append(None)
            texts.append("")
            colors.append("#64748B")
        else:
            sv = float(v) / scale
            plot_y.append(sv)
            texts.append(fmt_fn(sv))
            if sv < 0:
                colors.append("#EA580C")
            elif lbl == "TTM":
                colors.append(ttm_color)
            else:
                colors.append(pos_color)

    non_null_y = [y for y in plot_y if y is not None]
    y_min = min(0.0, min(non_null_y))
    y_max = max(0.0, max(non_null_y))
    span = max(abs(y_max - y_min), 1e-6)
    pad_top = span * 0.24 if y_max >= 0 else span * 0.08
    pad_bot = span * 0.22 if y_min < 0 else 0.0

    fig.add_trace(
        go.Bar(
            x=columns,
            y=plot_y,
            text=texts,
            textposition="outside",
            textfont=dict(size=11.5),
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate=f"<b>%{{x}}</b><br>{m_name}: %{{text}}<extra></extra>",
        )
    )
    if y_min < 0:
        fig.add_hline(y=0.0, line_color="rgba(148,163,184,0.45)", line_width=1.2)

    fig.update_layout(
        autosize=True,
        title=dict(text=f"<b>{ticker} {m_name}</b>", font=dict(size=13.5), x=0.02, y=0.96),
        height=300,
        margin=dict(l=46, r=14, t=44, b=46),
        yaxis=dict(
            title=y_title,
            range=[y_min - pad_bot, y_max + pad_top],
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        ),
        xaxis=dict(type="category", title=dict(text=period_label, font=dict(size=11)), tickfont=dict(size=11.5)),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_price_vs_estimate_90d_chart(
    ticker: str,
    rev_data: dict[str, Any],
    show_rev_line: bool = False,
) -> go.Figure:
    """Build 90-day normalized comparison chart (0.0% at -90d): daily stock price vs 5-point forward EPS & optional revenue."""
    fig = go.Figure()
    c90 = (rev_data or {}).get("chart_90d") or {}
    price_daily = c90.get("price_daily") or []
    eps_points = c90.get("eps_points") or []

    if not price_daily or not eps_points:
        fig.add_annotation(
            text=f"{ticker} · 최근 90일 주가 vs 추정 EPS 비교 시계열이 충분하지 않습니다.",
            showarrow=False,
            font=dict(size=13),
        )
        fig.update_layout(
            height=305,
            margin=dict(l=36, r=20, t=38, b=36),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    p_dates = [p["date"] for p in price_daily]
    p_pcts = [p["cum_pct"] for p in price_daily]
    p_closes = [p["close"] for p in price_daily]

    fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(148, 163, 184, 0.55)", line_width=1.2)

    fig.add_trace(
        go.Scatter(
            x=p_dates,
            y=p_pcts,
            mode="lines",
            name="주가 누적 변화율 (%)",
            line=dict(color="#EA580C", width=2.4),
            customdata=p_closes,
            hovertemplate="<b>%{x}</b><br>주가 누적 변화: <b>%{y:+.2f}%</b> (종가 $%{customdata:,.2f})<extra></extra>",
        )
    )

    pts_1y = [pt for pt in eps_points if pt.get("eps_1y_cum_pct") is not None]
    if len(pts_1y) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[pt["date"] for pt in pts_1y],
                y=[pt["eps_1y_cum_pct"] for pt in pts_1y],
                mode="lines+markers",
                name="FY2 (내년, +1y) 추정 EPS (%)",
                line=dict(color="#0055D4", width=2.9),
                marker=dict(size=8, symbol="circle", color="#3B82F6", line=dict(width=1.2, color="#1E3A8A")),
                customdata=[[pt.get("tag", ""), pt.get("eps_1y_usd") or 0.0] for pt in pts_1y],
                hovertemplate=(
                    "<b>%{x} (%{customdata[0]})</b><br>"
                    "FY2 추정 EPS 변화: <b>%{y:+.2f}%</b> (컨센서스 $%{customdata[1]:,.2f})<extra></extra>"
                ),
            )
        )

    pts_0y = [pt for pt in eps_points if pt.get("eps_0y_cum_pct") is not None]
    if len(pts_0y) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[pt["date"] for pt in pts_0y],
                y=[pt["eps_0y_cum_pct"] for pt in pts_0y],
                mode="lines+markers",
                name="FY1 (올해, 0y) 추정 EPS (%)",
                line=dict(color="#0284C7", width=2.2, dash="dash"),
                marker=dict(size=7, symbol="diamond", color="#38BDF8", line=dict(width=1.1, color="#075985")),
                customdata=[[pt.get("tag", ""), pt.get("eps_0y_usd") or 0.0] for pt in pts_0y],
                hovertemplate=(
                    "<b>%{x} (%{customdata[0]})</b><br>"
                    "FY1 추정 EPS 변화: <b>%{y:+.2f}%</b> (컨센서스 $%{customdata[1]:,.2f})<extra></extra>"
                ),
            )
        )

    if show_rev_line and c90.get("rev_history_ready"):
        rev_series_map = c90.get("rev_series") or {}
        rev_pk = "+1y" if rev_series_map.get("+1y") else ("0y" if rev_series_map.get("0y") else "")
        if rev_pk:
            r_pts = rev_series_map[rev_pk]
            r_lbl = "FY2 (내년) 추정 매출 (%)" if rev_pk == "+1y" else "FY1 (올해) 추정 매출 (%)"
            fig.add_trace(
                go.Scatter(
                    x=[rp["date"] for rp in r_pts],
                    y=[rp["cum_pct"] for rp in r_pts],
                    mode="lines+markers",
                    name=r_lbl,
                    line=dict(color="#7C3AED", width=2.2, dash="dot"),
                    marker=dict(size=6, symbol="square", color="#A78BFA"),
                    customdata=[rp.get("rev_b") or 0.0 for rp in r_pts],
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        + r_lbl
                        + ": <b>%{y:+.2f}%</b> ($%{customdata:,.2f}B, 회계연도 전환 보정)<extra></extra>"
                    ),
                )
            )

    base_dt = c90.get("base_date") or (p_dates[0] if p_dates else "")
    fig.update_layout(
        autosize=True,
        title=dict(
            text=f"<b>{ticker} 최근 90일 주가 vs 추정 EPS 누적 변화율 비교</b> <span style='font-size:11.5px;opacity:0.75;'>(기준일 {base_dt} = 0.0%)</span>",
            font=dict(size=13.5),
            x=0.01,
            y=0.96,
        ),
        height=320,
        margin=dict(l=64, r=18, t=54, b=38),
        yaxis=dict(
            title=dict(text="누적 변화율 (%)", standoff=8),
            ticksuffix="%",
            zeroline=False,
            automargin=True,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.18)",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.12)",
            tickfont=dict(size=11),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

