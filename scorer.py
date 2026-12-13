"""Two-Track 100-Point Quality, Historical Valuation & Technical Entry Timing Scoring Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    ACTION_SIGNAL_LABELS,
    DEFAULT_CATEGORY_WEIGHTS,
    QUALITY_THRESHOLDS,
    SIGNAL_THRESHOLDS,
    is_financial_track,
)


# ---------------------------------------------------------------------------
# Continuous Bounded Interpolation Helpers
# ---------------------------------------------------------------------------
def _safe(val: Any) -> float:
    if val is None:
        return np.nan
    try:
        f = float(val)
        return np.nan if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return np.nan


def _lerp_clamped(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Linearly interpolate y between (x0, y0) and (x1, y1), clamped to [min(y0,y1), max(y0,y1)]."""
    if pd.isna(x):
        return 0.0
    if x0 == x1:
        return float(y1)
    t = (x - x0) / (x1 - x0)
    t = max(0.0, min(1.0, t))
    return float(y0 + t * (y1 - y0))


def _score_discount_vs_median(discount_pct: float, max_pts: float) -> float:
    """Score % discount below historical median (positive = cheaper than median, negative = premium).

    Mapping (proportion of max_pts):
      >= +25% discount  -> 100%
      +15% .. +25%      -> 82% .. 100%
        0% .. +15%      -> 52% .. 82%
      -15% ..   0%      -> 18% .. 52%
      -30% .. -15%      ->  0% .. 18%
      <  -30% premium   ->  0%
    """
    d = _safe(discount_pct)
    if pd.isna(d):
        return 0.0
    if d >= 25.0:
        ratio = 1.0
    elif d >= 15.0:
        ratio = _lerp_clamped(d, 15.0, 25.0, 0.82, 1.00)
    elif d >= 0.0:
        ratio = _lerp_clamped(d, 0.0, 15.0, 0.52, 0.82)
    elif d >= -15.0:
        ratio = _lerp_clamped(d, -15.0, 0.0, 0.18, 0.52)
    elif d >= -30.0:
        ratio = _lerp_clamped(d, -30.0, -15.0, 0.0, 0.18)
    else:
        ratio = 0.0
    return float(max_pts * ratio)


def _score_fwd_peg(fwd_peg: float, max_pts: float) -> float:
    """Score Forward PEG ratio (lower positive PEG = better growth-adjusted valuation)."""
    peg = _safe(fwd_peg)
    if pd.isna(peg) or peg <= 0.0:
        return 0.0
    if peg <= 1.0:
        ratio = 1.0
    elif peg <= QUALITY_THRESHOLDS["fwd_peg_great"]:  # <= 1.5
        ratio = _lerp_clamped(peg, 1.0, 1.5, 1.00, 0.82)
    elif peg <= QUALITY_THRESHOLDS["fwd_peg_ok"]:     # <= 2.0
        ratio = _lerp_clamped(peg, 1.5, 2.0, 0.82, 0.52)
    elif peg <= 3.0:
        ratio = _lerp_clamped(peg, 2.0, 3.0, 0.52, 0.12)
    elif peg <= 4.0:
        ratio = _lerp_clamped(peg, 3.0, 4.0, 0.12, 0.0)
    else:
        ratio = 0.0
    return float(max_pts * ratio)


def _implied_fwd_eps_growth_pct(row: pd.Series | dict[str, Any]) -> float:
    """Infer forward EPS growth % from Finviz EPS_Next_Y_Pct or (Current_PER / Fwd_PER - 1)."""
    eps_ny = _safe(row.get("EPS_Next_Y_Pct"))
    curr_pe = _safe(row.get("Current_PER"))
    fwd_pe = _safe(row.get("Fwd_PER"))
    pe_implied = ((curr_pe / fwd_pe - 1.0) * 100.0) if (pd.notna(curr_pe) and pd.notna(fwd_pe) and curr_pe > 0 and fwd_pe > 0) else np.nan

    if pd.notna(eps_ny) and pd.notna(pe_implied):
        # Use conservative average when both available, or check sign agreement
        return float(0.6 * eps_ny + 0.4 * pe_implied)
    if pd.notna(pe_implied):
        return float(pe_implied)
    if pd.notna(eps_ny):
        return float(eps_ny)
    return np.nan


# ---------------------------------------------------------------------------
# Category 1: Quality & Earnings Trend (40 Points)
# ---------------------------------------------------------------------------
def _score_quality_standard(
    row: pd.Series | dict[str, Any],
    sector_gm_med: float,
    sector_om_med: float,
) -> tuple[float, dict[str, float]]:
    """Standard Track Quality & Earnings Trend (40 pts max) per SPEC.md Section 4.1."""
    parts: dict[str, float] = {}

    # 1. Sector-relative Gross & Operating Margin advantage (6 pts: 3 GM + 3 OM)
    gm = _safe(row.get("Gross_Margin_Pct"))
    om = _safe(row.get("Oper_Margin_Pct"))
    gm_bench = sector_gm_med if pd.notna(sector_gm_med) else 45.0
    om_bench = sector_om_med if pd.notna(sector_om_med) else 20.0

    gm_pts = _lerp_clamped(gm - gm_bench, -10.0, 10.0, 0.4, 3.0) if pd.notna(gm) else 0.0
    if pd.notna(gm) and gm < gm_bench - 12.0:
        gm_pts = 0.0
    om_pts = _lerp_clamped(om - om_bench, -8.0, 8.0, 0.4, 3.0) if pd.notna(om) else 0.0
    if pd.notna(om) and om < 0:
        om_pts = 0.0
    parts["sector_margin_adv"] = round(gm_pts + om_pts, 2)

    # 2. ROIC >= 12% & ROE >= 15% (6 pts: 3 ROIC + 3 ROE)
    roic = _safe(row.get("ROIC_Pct"))
    roe = _safe(row.get("ROE_Pct"))
    roic_pts = 0.0
    if pd.notna(roic):
        if roic >= 20.0:
            roic_pts = 3.0
        elif roic >= 12.0:
            roic_pts = _lerp_clamped(roic, 12.0, 20.0, 2.2, 3.0)
        elif roic > 0.0:
            roic_pts = _lerp_clamped(roic, 0.0, 12.0, 0.0, 2.0)

    roe_pts = 0.0
    if pd.notna(roe):
        if roe >= 22.0:
            roe_pts = 3.0
        elif roe >= 15.0:
            roe_pts = _lerp_clamped(roe, 15.0, 22.0, 2.2, 3.0)
        elif roe > 0.0:
            roe_pts = _lerp_clamped(roe, 0.0, 15.0, 0.0, 2.0)
    elif pd.notna(roic) and roic >= 20.0:
        # Companies with negative accounting book equity due to massive share buybacks (e.g., HD)
        roe_pts = 2.5
    parts["roic_roe"] = round(roic_pts + roe_pts, 2)

    # 3. TTM Revenue YoY > 0 (4 pts)
    rev_yoy = _safe(row.get("Rev_YoY_Pct"))
    if pd.notna(rev_yoy):
        if rev_yoy >= 12.0:
            rev_pts = 4.0
        elif rev_yoy > 0.0:
            rev_pts = _lerp_clamped(rev_yoy, 0.0, 12.0, 2.0, 4.0)
        elif rev_yoy >= -4.0:
            rev_pts = _lerp_clamped(rev_yoy, -4.0, 0.0, 0.0, 1.2)
        else:
            rev_pts = 0.0
    else:
        rev_pts = 1.5
    parts["rev_yoy"] = round(rev_pts, 2)

    # 4. Gross/Operating Margin YoY stable or expanding (4 pts: 2 GM + 2 OM)
    gm_diff = _safe(row.get("GM_YoY_Diff_Pct"))
    om_diff = _safe(row.get("OM_YoY_Diff_Pct"))
    gm_m_pts = _lerp_clamped(gm_diff, -2.0, 1.5, 0.0, 2.0) if pd.notna(gm_diff) else 1.0
    om_m_pts = _lerp_clamped(om_diff, -2.0, 1.5, 0.0, 2.0) if pd.notna(om_diff) else 1.0
    parts["margin_trend"] = round(gm_m_pts + om_m_pts, 2)

    # 5. FCF > 0 & EBITDA/FCF YoY growing (4 pts)
    ttm_fcf_b = _safe(row.get("TTM_FCF_B"))
    ebitda_yoy = _safe(row.get("EBITDA_YoY_Pct"))
    fcf_yoy = _safe(row.get("FCF_YoY_Pct"))
    fcf_pos_pts = 1.5 if (pd.notna(ttm_fcf_b) and ttm_fcf_b > 0) else (1.0 if pd.notna(_safe(row.get("Current_PFCF"))) and _safe(row.get("Current_PFCF")) > 0 else 0.0)
    eb_g_pts = _lerp_clamped(ebitda_yoy, -3.0, 12.0, 0.0, 1.25) if pd.notna(ebitda_yoy) else 0.5
    fcf_g_pts = _lerp_clamped(fcf_yoy, -5.0, 12.0, 0.0, 1.25) if pd.notna(fcf_yoy) else 0.5
    parts["fcf_ebitda_growth"] = round(fcf_pos_pts + eb_g_pts + fcf_g_pts, 2)

    # 6. Next 5Y EPS Est Growth >= 10% (5 pts)
    eps_5y = _safe(row.get("EPS_Next_5Y_Pct"))
    if pd.notna(eps_5y):
        if eps_5y >= 16.0:
            e5_pts = 5.0
        elif eps_5y >= 10.0:
            e5_pts = _lerp_clamped(eps_5y, 10.0, 16.0, 3.8, 5.0)
        elif eps_5y > 0.0:
            e5_pts = _lerp_clamped(eps_5y, 0.0, 10.0, 0.5, 3.8)
        else:
            e5_pts = 0.0
    else:
        e5_pts = 1.5
    parts["eps_next_5y"] = round(e5_pts, 2)

    # 7. Forward EPS estimate trend / Fwd EPS > TTM EPS (5 pts)
    fwd_g = _implied_fwd_eps_growth_pct(row)
    if pd.notna(fwd_g):
        if fwd_g >= 15.0:
            fg_pts = 5.0
        elif fwd_g > 0.0:
            fg_pts = _lerp_clamped(fwd_g, 0.0, 15.0, 2.8, 5.0)
        elif fwd_g >= -5.0:
            fg_pts = _lerp_clamped(fwd_g, -5.0, 0.0, 0.0, 1.5)
        else:
            fg_pts = 0.0
    else:
        fg_pts = 1.5
    parts["fwd_eps_trend"] = round(fg_pts, 2)

    # 8. Healthy Debt/Liquidity (LT Debt/Eq <= 0.5, Total <= 1.0, Quick >= 1.0) (3 pts)
    lt_de = _safe(row.get("LT_Debt_Eq"))
    tot_de = _safe(row.get("Debt_Eq"))
    qr = _safe(row.get("Quick_Ratio"))
    net_debt_b = _safe(row.get("Net_Debt_B"))
    is_net_cash = pd.notna(net_debt_b) and net_debt_b <= 0.0

    p_lt = 1.0 if (pd.notna(lt_de) and lt_de <= 0.5) else (0.8 if is_net_cash else (0.5 if pd.notna(lt_de) and lt_de <= 1.0 else 0.0))
    p_tot = 1.0 if (pd.notna(tot_de) and tot_de <= 1.0) else (0.8 if is_net_cash else (0.5 if pd.notna(tot_de) and tot_de <= 1.6 else 0.0))
    p_qr = 1.0 if (pd.notna(qr) and qr >= 1.0) else (0.6 if (pd.notna(qr) and qr >= 0.8) or is_net_cash else 0.0)
    parts["debt_liquidity"] = round(min(3.0, p_lt + p_tot + p_qr), 2)

    # 9. 3-Year Shares Outstanding net reduction (3 pts)
    sh_chg = _safe(row.get("Shares_3Y_Change_Pct"))
    if pd.notna(sh_chg):
        if sh_chg <= -3.0:
            sh_pts = 3.0
        elif sh_chg < 0.0:
            sh_pts = _lerp_clamped(sh_chg, -3.0, 0.0, 3.0, 2.0)
        elif sh_chg <= 2.0:
            sh_pts = _lerp_clamped(sh_chg, 0.0, 2.0, 1.5, 0.4)
        else:
            sh_pts = 0.0
    else:
        sh_pts = 1.0
    parts["share_reduction_3y"] = round(sh_pts, 2)

    total = float(min(40.0, max(0.0, sum(parts.values()))))
    return round(total, 2), parts


def _score_quality_financial(row: pd.Series | dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Pure Financial Track Quality & Earnings Trend (40 pts max) per SPEC.md Section 4.1."""
    parts: dict[str, float] = {}

    # 1. ROE >= 12-15% (8 pts)
    roe = _safe(row.get("ROE_Pct"))
    if pd.notna(roe):
        if roe >= 15.0:
            roe_pts = 8.0
        elif roe >= 12.0:
            roe_pts = _lerp_clamped(roe, 12.0, 15.0, 6.5, 8.0)
        elif roe > 5.0:
            roe_pts = _lerp_clamped(roe, 5.0, 12.0, 1.5, 6.5)
        else:
            roe_pts = 0.0
    else:
        roe_pts = 3.0
    parts["roe"] = round(roe_pts, 2)

    # 2. ROA >= 1.0% & Net Margin (6 pts: 3.5 ROA + 2.5 Net Margin)
    roa = _safe(row.get("ROA_Pct"))
    nm = _safe(row.get("Profit_Margin_Pct"))
    roa_pts = 0.0
    if pd.notna(roa):
        if roa >= 1.4:
            roa_pts = 3.5
        elif roa >= 1.0:
            roa_pts = _lerp_clamped(roa, 1.0, 1.4, 2.8, 3.5)
        elif roa > 0.3:
            roa_pts = _lerp_clamped(roa, 0.3, 1.0, 0.5, 2.8)
    nm_pts = _lerp_clamped(nm, 8.0, 28.0, 0.5, 2.5) if pd.notna(nm) and nm > 0 else 0.0
    parts["roa_net_margin"] = round(roa_pts + nm_pts, 2)

    # 3. TTM Revenue & Net Income YoY growth (10 pts: 5 Rev + 5 NI)
    rev_yoy = _safe(row.get("Rev_YoY_Pct"))
    ni_yoy = _safe(row.get("NI_YoY_Pct"))
    r_pts = _lerp_clamped(rev_yoy, -3.0, 10.0, 0.5, 5.0) if pd.notna(rev_yoy) else 2.5
    if pd.notna(rev_yoy) and rev_yoy < -5.0:
        r_pts = 0.0
    n_pts = _lerp_clamped(ni_yoy, -5.0, 12.0, 0.5, 5.0) if pd.notna(ni_yoy) else 2.5
    if pd.notna(ni_yoy) and ni_yoy < -8.0:
        n_pts = 0.0
    parts["rev_ni_yoy"] = round(r_pts + n_pts, 2)

    # 4. Next 5Y EPS Growth (5 pts)
    eps_5y = _safe(row.get("EPS_Next_5Y_Pct"))
    e5_pts = _lerp_clamped(eps_5y, 2.0, 12.0, 1.0, 5.0) if pd.notna(eps_5y) and eps_5y > 0 else 0.0
    parts["eps_next_5y"] = round(e5_pts, 2)

    # 5. Forward EPS growth (5 pts)
    fwd_g = _implied_fwd_eps_growth_pct(row)
    fg_pts = _lerp_clamped(fwd_g, -4.0, 12.0, 0.5, 5.0) if pd.notna(fwd_g) else 2.0
    if pd.notna(fwd_g) and fwd_g < -6.0:
        fg_pts = 0.0
    parts["fwd_eps_trend"] = round(fg_pts, 2)

    # 6. 3-Year Share Buyback & Dividend stability (6 pts: 3.5 buyback + 2.5 dividend/capital return)
    sh_chg = _safe(row.get("Shares_3Y_Change_Pct"))
    div_pct = _safe(row.get("Dividend_Pct"))
    sh_pts = _lerp_clamped(-sh_chg, -1.0, 5.0, 0.5, 3.5) if pd.notna(sh_chg) else 1.5
    if pd.notna(div_pct) and div_pct >= 1.5:
        div_pts = 2.5
    elif pd.notna(div_pct) and div_pct > 0.0:
        div_pts = 1.8
    elif pd.notna(sh_chg) and sh_chg <= -2.0:
        # Non-dividend compounder returning capital purely via buybacks (e.g., BRK-B)
        div_pts = 2.2
    else:
        div_pts = 0.8
    parts["buyback_dividend_3y"] = round(min(6.0, sh_pts + div_pts), 2)

    total = float(min(40.0, max(0.0, sum(parts.values()))))
    return round(total, 2), parts


# ---------------------------------------------------------------------------
# Category 2: Historical Undervaluation (40 Points)
# ---------------------------------------------------------------------------
def _score_valuation_standard(row: pd.Series | dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Standard Track Historical Undervaluation (40 pts max) per SPEC.md Section 4.2."""
    parts: dict[str, float] = {}

    # 1. Discount vs 5Y Median PER (8 pts)
    parts["per_5y_discount"] = round(_score_discount_vs_median(row.get("PER_5Y_Discount_Pct"), 8.0), 2)

    # 2. Discount vs 1Y Median PER (4 pts)
    parts["per_1y_discount"] = round(_score_discount_vs_median(row.get("PER_1Y_Discount_Pct"), 4.0), 2)

    # 3. Discount vs 5Y Median EV/EBITDA (10 pts)
    parts["ev_ebitda_5y_discount"] = round(
        _score_discount_vs_median(row.get("EV_EBITDA_5Y_Discount_Pct"), 10.0), 2
    )

    # 4. P/FCF attractiveness & Bonus when PER > 5Y Median but EV/EBITDA < 5Y Median (6 pts)
    pfcf_disc = _safe(row.get("PFCF_5Y_Discount_Pct"))
    curr_pfcf = _safe(row.get("Current_PFCF"))
    if pd.notna(pfcf_disc):
        pfcf_pts = _score_discount_vs_median(pfcf_disc, 4.5)
    elif pd.notna(curr_pfcf) and curr_pfcf > 0:
        pfcf_pts = _lerp_clamped(35.0 - curr_pfcf, 0.0, 20.0, 0.5, 4.0)
    else:
        pfcf_pts = 0.0

    per_disc = _safe(row.get("PER_5Y_Discount_Pct"))
    ev_disc = _safe(row.get("EV_EBITDA_5Y_Discount_Pct"))
    hidden_cashflow_bonus = 0.0
    if pd.notna(per_disc) and pd.notna(ev_disc) and per_disc < 0.0 and ev_disc > 0.0:
        # Optical GAAP PER > 5Y Median while EV/EBITDA < 5Y Median (D&A / non-cash distortion bonus)
        hidden_cashflow_bonus = 2.0
    elif pd.notna(pfcf_disc) and pfcf_disc >= 10.0:
        hidden_cashflow_bonus = 1.5
    parts["pfcf_and_bonus"] = round(min(6.0, pfcf_pts + hidden_cashflow_bonus), 2)

    # 5. Fwd PER < TTM PER (4 pts)
    curr_pe = _safe(row.get("Current_PER"))
    fwd_pe = _safe(row.get("Fwd_PER"))
    if pd.notna(curr_pe) and pd.notna(fwd_pe) and curr_pe > 0 and fwd_pe > 0:
        pe_comp_pct = (1.0 - fwd_pe / curr_pe) * 100.0
        if pe_comp_pct >= 20.0:
            fpe_pts = 4.0
        elif pe_comp_pct > 0.0:
            fpe_pts = _lerp_clamped(pe_comp_pct, 0.0, 20.0, 2.0, 4.0)
        elif pe_comp_pct >= -8.0:
            fpe_pts = _lerp_clamped(pe_comp_pct, -8.0, 0.0, 0.0, 1.2)
        else:
            fpe_pts = 0.0
    else:
        fpe_pts = 0.0
    parts["fwd_per_vs_ttm"] = round(fpe_pts, 2)

    # 6. Fwd PEG <= 1.5 ~ 2.0 (8 pts)
    parts["fwd_peg"] = round(_score_fwd_peg(row.get("Fwd_PEG"), 8.0), 2)

    total = float(min(40.0, max(0.0, sum(parts.values()))))
    return round(total, 2), parts


def _score_valuation_financial(row: pd.Series | dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Pure Financial Track Historical Undervaluation (40 pts max) per SPEC.md Section 4.2."""
    parts: dict[str, float] = {}

    # 1. Discount vs 5Y / 1Y Median PER (12 pts: 8 pts 5Y + 4 pts 1Y)
    p5 = _score_discount_vs_median(row.get("PER_5Y_Discount_Pct"), 8.0)
    p1 = _score_discount_vs_median(row.get("PER_1Y_Discount_Pct"), 4.0)
    parts["per_5y_1y_discount"] = round(p5 + p1, 2)

    # 2. Discount vs 5Y Median PBR (16 pts: 12 pts 5Y PBR + 4 pts 1Y PBR)
    b5 = _score_discount_vs_median(row.get("PBR_5Y_Discount_Pct"), 12.0)
    b1 = _score_discount_vs_median(row.get("PBR_1Y_Discount_Pct"), 4.0)
    parts["pbr_5y_discount"] = round(b5 + b1, 2)

    # 3. Fwd PER & Fwd PEG (12 pts: 5 pts Fwd PER attractiveness + 7 pts Fwd PEG)
    curr_pe = _safe(row.get("Current_PER"))
    fwd_pe = _safe(row.get("Fwd_PER"))
    fpe_pts = 0.0
    if pd.notna(fwd_pe) and fwd_pe > 0:
        abs_pts = _lerp_clamped(20.0 - fwd_pe, 0.0, 10.0, 0.5, 3.0)
        comp_pts = 2.0 if (pd.notna(curr_pe) and curr_pe > 0 and fwd_pe < curr_pe) else 0.5
        fpe_pts = min(5.0, abs_pts + comp_pts)
    peg_pts = _score_fwd_peg(row.get("Fwd_PEG"), 7.0)
    parts["fwd_per_peg"] = round(min(12.0, fpe_pts + peg_pts), 2)

    total = float(min(40.0, max(0.0, sum(parts.values()))))
    return round(total, 2), parts


# ---------------------------------------------------------------------------
# Category 3: Technical Entry Timing (20 Points) — SPEC.md Section 4.3
# ---------------------------------------------------------------------------
def _score_technical_timing(row: pd.Series | dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Technical Entry Timing (20 pts max: 10 pts SMA 200 Proximity + 10 pts BB(40,2) %B)."""
    sma_diff = _safe(row.get("SMA_200_diff_pct"))
    pct_b = _safe(row.get("BB40_pct_b"))

    # SMA 200 Proximity (10 pts): <= -10% = 10; -10% to 0% = 6~9; 0% to +10% = 1~5; > +10% = 0
    if pd.isna(sma_diff):
        sma_pts = 0.0
    elif sma_diff <= -10.0:
        sma_pts = 10.0
    elif sma_diff <= 0.0:
        sma_pts = _lerp_clamped(sma_diff, -10.0, 0.0, 9.5, 6.0)
    elif sma_diff <= 10.0:
        sma_pts = _lerp_clamped(sma_diff, 0.0, 10.0, 5.0, 1.0)
    else:
        sma_pts = 0.0

    # Bollinger Band (40, 2) %B (10 pts): %B <= 0 = 10; 0 < %B <= 0.25 = 6~9; 0.25 < %B <= 0.50 = 2~5; > 0.50 = 0
    if pd.isna(pct_b):
        bb_pts = 0.0
    elif pct_b <= 0.0:
        bb_pts = 10.0
    elif pct_b <= 0.25:
        bb_pts = _lerp_clamped(pct_b, 0.0, 0.25, 9.5, 6.0)
    elif pct_b <= 0.50:
        bb_pts = _lerp_clamped(pct_b, 0.25, 0.50, 5.0, 2.0)
    else:
        bb_pts = 0.0

    parts = {
        "sma_200_pts": round(sma_pts, 2),
        "bb40_pct_b_pts": round(bb_pts, 2),
    }
    return round(sma_pts + bb_pts, 2), parts


# ---------------------------------------------------------------------------
# Warning Filter & Action Signal Classifier — SPEC.md Section 4
# ---------------------------------------------------------------------------
def _check_earnings_downtrend_warning(row: pd.Series | dict[str, Any], fin_track: bool) -> tuple[bool, str]:
    """Trigger ⚠️ 실적 하향 주의 if Revenue YoY < 0 AND Operating/Net Margin YoY < 0 AND Forward EPS declining."""
    rev_yoy = _safe(row.get("Rev_YoY_Pct"))
    om_diff = _safe(row.get("OM_YoY_Diff_Pct"))
    nm_diff = _safe(row.get("NM_YoY_Diff_Pct"))
    fwd_g = _implied_fwd_eps_growth_pct(row)

    rev_declining = pd.notna(rev_yoy) and rev_yoy < 0.0
    if fin_track:
        margin_declining = pd.notna(nm_diff) and nm_diff < 0.0
    else:
        margin_declining = (pd.notna(om_diff) and om_diff < 0.0) or (
            pd.isna(om_diff) and pd.notna(nm_diff) and nm_diff < 0.0
        )
    fwd_eps_declining = pd.notna(fwd_g) and fwd_g < 0.0

    if rev_declining and margin_declining and fwd_eps_declining:
        m_val = nm_diff if fin_track else (om_diff if pd.notna(om_diff) else nm_diff)
        reason = f"매출 역성장({rev_yoy:+.1f}%), 마진 하락({m_val:+.1f}%p), Fwd EPS 역성장({fwd_g:+.1f}%)"
        return True, reason
    return False, ""


def score_universe(
    metrics_df: pd.DataFrame,
    custom_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute 2-track 100-point scores, target entry prices, and action signal tags for the entire universe."""
    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame()

    df = metrics_df.copy()

    # Pre-compute sector median Gross & Operating Margins across Standard-track peers
    std_mask = ~df.apply(
        lambda r: is_financial_track(str(r.get("Ticker", "")), str(r.get("Sector", "")), str(r.get("Industry", ""))),
        axis=1,
    )
    sector_gm_medians = df.loc[std_mask].groupby("Sector")["Gross_Margin_Pct"].median().to_dict()
    sector_om_medians = df.loc[std_mask].groupby("Sector")["Oper_Margin_Pct"].median().to_dict()

    # Resolve category weights (default 40 / 40 / 20; normalized to 100 pts if sidebar sliders changed)
    w_cfg = dict(DEFAULT_CATEGORY_WEIGHTS)
    if custom_weights:
        for k in ("quality", "valuation", "timing"):
            if k in custom_weights and custom_weights[k] is not None:
                w_cfg[k] = max(0.0, float(custom_weights[k]))
    w_sum = w_cfg["quality"] + w_cfg["valuation"] + w_cfg["timing"]
    if w_sum <= 0:
        w_cfg = {"quality": 40.0, "valuation": 40.0, "timing": 20.0}
        w_sum = 100.0
    scale_q = (w_cfg["quality"] / w_sum * 100.0) / 40.0
    scale_v = (w_cfg["valuation"] / w_sum * 100.0) / 40.0
    scale_t = (w_cfg["timing"] / w_sum * 100.0) / 20.0

    quality_scores: list[float] = []
    valuation_scores: list[float] = []
    timing_scores: list[float] = []
    fundamental_scores: list[float] = []
    total_scores: list[float] = []
    tracks: list[str] = []
    warnings: list[bool] = []
    warning_reasons: list[str] = []
    breakdowns: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        fin_track = is_financial_track(
            str(row.get("Ticker", "")),
            str(row.get("Sector", "")),
            str(row.get("Industry", "")),
        )
        tracks.append("Financial" if fin_track else "Standard")

        if fin_track:
            q_raw, q_parts = _score_quality_financial(row)
            v_raw, v_parts = _score_valuation_financial(row)
        else:
            sec = str(row.get("Sector", ""))
            q_raw, q_parts = _score_quality_standard(
                row,
                sector_gm_med=sector_gm_medians.get(sec, np.nan),
                sector_om_med=sector_om_medians.get(sec, np.nan),
            )
            v_raw, v_parts = _score_valuation_standard(row)

        t_raw, t_parts = _score_technical_timing(row)
        is_warn, warn_msg = _check_earnings_downtrend_warning(row, fin_track=fin_track)

        fund_raw = round(q_raw + v_raw, 2)  # Base 80-point scale used for >=55/80 signal threshold
        weighted_total = round(q_raw * scale_q + v_raw * scale_v + t_raw * scale_t, 2)

        quality_scores.append(q_raw)
        valuation_scores.append(v_raw)
        timing_scores.append(t_raw)
        fundamental_scores.append(fund_raw)
        total_scores.append(weighted_total)
        warnings.append(is_warn)
        warning_reasons.append(warn_msg)
        breakdowns.append({"quality": q_parts, "valuation": v_parts, "timing": t_parts})

    df["Track"] = tracks
    df["Quality_Score"] = quality_scores
    df["Valuation_Score"] = valuation_scores
    df["Timing_Score"] = timing_scores
    df["Fundamental_Score"] = fundamental_scores
    df["Total_Score"] = total_scores
    df["Is_Earnings_Warning"] = warnings
    df["Warning_Reason"] = warning_reasons
    df["Score_Details"] = breakdowns

    # Mechanical Target Entry Prices (SMA 200, BB(40,2) Lower Band, and Strict Dual-Condition Trigger)
    df["Target_SMA200"] = df["SMA_200"].round(2)
    df["Target_BB40_Lower"] = df["BB40_lower"].round(2)
    df["Mechanical_Buy_Trigger"] = df[["Target_SMA200", "Target_BB40_Lower"]].min(axis=1).round(2)
    df["Distance_To_Trigger_Pct"] = np.where(
        (df["Close"] > 0) & (df["Mechanical_Buy_Trigger"] > 0),
        ((df["Mechanical_Buy_Trigger"] / df["Close"]) - 1.0) * 100.0,
        np.nan,
    ).round(2)

    # Action Signal Classification (SPEC.md Section 4)
    min_fund = SIGNAL_THRESHOLDS["strong_buy_min_fundamental"]  # 55.0 / 80
    max_pct_b = SIGNAL_THRESHOLDS["strong_buy_max_pct_b"]       # 0.15
    top_n = int(SIGNAL_THRESHOLDS["watchlist_top_n"])           # 5

    signals = pd.Series(ACTION_SIGNAL_LABELS["HOLD"], index=df.index, dtype="object")

    warn_mask = df["Is_Earnings_Warning"].fillna(False)
    signals.loc[warn_mask] = ACTION_SIGNAL_LABELS["WARNING"]

    strong_buy_mask = (
        (~warn_mask)
        & (df["Fundamental_Score"] >= min_fund)
        & (df["Close"] < df["SMA_200"])
        & (df["BB40_pct_b"] <= max_pct_b)
    )
    signals.loc[strong_buy_mask] = ACTION_SIGNAL_LABELS["STRONG_BUY"]

    # Top 5 Watchlist among non-warning stocks not yet in STRONG_BUY, ranked by (Quality + Valuation)
    watch_candidates = df.loc[(~warn_mask) & (~strong_buy_mask)].sort_values(
        by=["Fundamental_Score", "Total_Score"],
        ascending=[False, False],
    )
    top_watch_idx = watch_candidates.head(top_n).index
    signals.loc[top_watch_idx] = ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]

    df["Action_Signal"] = signals
    df = df.sort_values(by=["Total_Score", "Fundamental_Score"], ascending=[False, False]).reset_index(drop=True)
    df["Rank"] = np.arange(1, len(df) + 1)
    return df


if __name__ == "__main__":
    import time
    from stock_engine import build_universe_dataset
    from universe import build_universe

    t0 = time.perf_counter()
    _, u_df = build_universe(force_refresh=False)
    m_df, _ = build_universe_dataset(u_df, force_refresh=False)
    scored_df = score_universe(m_df)
    dt = time.perf_counter() - t0

    print("=" * 108)
    print(f"[US Value Screener] 45-Stock 2-Track Scoring Verification Complete ({dt:.2f}s)")
    print("Action Signal Counts:", scored_df["Action_Signal"].value_counts().to_dict())
    print("Financial Data Sources:", scored_df["Financial_Source"].value_counts().to_dict())
    print(
        "Null Score Check -> Total_Score NaNs:",
        int(scored_df["Total_Score"].isna().sum()),
        "| Target_SMA200 NaNs:",
        int(scored_df["Target_SMA200"].isna().sum()),
        "| Target_BB40_Lower NaNs:",
        int(scored_df["Target_BB40_Lower"].isna().sum()),
    )
    print("=" * 108)

    disp_cols = [
        "Rank",
        "Ticker",
        "Track",
        "Total_Score",
        "Quality_Score",
        "Valuation_Score",
        "Timing_Score",
        "Close",
        "Target_SMA200",
        "Target_BB40_Lower",
        "Current_PER",
        "PER_5Y_Median",
        "PER_5Y_Discount_Pct",
        "Action_Signal",
    ]
    print("\n[1] Top 10 Ranked Universe Stocks:")
    print(scored_df[disp_cols].head(10).to_string(index=False))

    print("\n[2] Actionable Strong Buy (🟢) & Top 5 Watchlist (👀) & Earnings Warnings (⚠️):")
    special = scored_df[scored_df["Action_Signal"] != ACTION_SIGNAL_LABELS["HOLD"]]
    print(special[disp_cols + ["Warning_Reason"]].to_string(index=False))

    print("\n[3] Pure Financial Track & Payment Exception Verification (JPM, BAC, BRK-B vs V, MA):")
    fin_check = scored_df[scored_df["Ticker"].isin(["JPM", "BAC", "BRK-B", "V", "MA"])]
    fin_cols = [
        "Ticker",
        "Track",
        "Financial_Source",
        "Quarters_Count",
        "Total_Score",
        "Quality_Score",
        "Valuation_Score",
        "Timing_Score",
        "Current_PER",
        "PER_5Y_Median",
        "Current_PBR",
        "PBR_5Y_Median",
        "Action_Signal",
    ]
    print(fin_check[fin_cols].to_string(index=False))

    print("\n[4] Foreign / ADR / Non-Standard Filer Fallback Verification (ASML, ARM, LIN, SHOP, SPCX):")
    adr_check = scored_df[scored_df["Ticker"].isin(["ASML", "ARM", "LIN", "SHOP", "SPCX"])]
    adr_cols = [
        "Ticker",
        "Financial_Source",
        "Quarters_Count",
        "Total_Score",
        "Quality_Score",
        "Valuation_Score",
        "Timing_Score",
        "Current_PER",
        "PER_5Y_Median",
        "Current_EV_EBITDA",
        "EV_EBITDA_5Y_Median",
        "Action_Signal",
    ]
    print(adr_check[adr_cols].to_string(index=False))
