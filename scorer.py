"""Two-Track 100-Point Quality, Historical Valuation & Technical Entry Timing Scoring Engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    ACTION_SIGNAL_LABELS,
    DEFAULT_CATEGORY_WEIGHTS,
    EXTREME_VAL_CURR_PER_MIN,
    EXTREME_VAL_EV_EBITDA_MIN,
    EXTREME_VAL_FWD_PER_MIN,
    EXTREME_VAL_HOT_BB_MIN,
    EXTREME_VAL_HOT_SMA200_DIFF_MIN,
    QUALITY_THRESHOLDS,
    SELL_SIGNAL_LABELS,
    SIGNAL_THRESHOLDS,
    VALUATION_BASELINE_CAP_FIN_PBR,
    VALUATION_BASELINE_CAP_FIN_PER,
    VALUATION_BASELINE_CAP_STD_EV_EBITDA,
    VALUATION_BASELINE_CAP_STD_PER,
    VALUATION_BASELINE_CAP_STD_PFCF,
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


def compute_effective_discount_pct(
    curr_mult: Any,
    med_mult: Any,
    raw_discount_pct: Any,
    baseline_cap: float,
) -> float:
    """Compute effective discount % after capping the historical median baseline at `baseline_cap`.

    Raw historical medians are preserved for display; scoring compares `curr_mult` against
    `min(med_mult, baseline_cap)` so ultra-high post-turnaround medians (e.g. 265x PER) cannot
    grant optical discount points to 140x+ stocks while truly cheap stocks (e.g. 15x vs 55x -> 45x cap)
    retain full discount points.
    """
    c = _safe(curr_mult)
    m = _safe(med_mult)
    r = _safe(raw_discount_pct)
    cap = float(baseline_cap)

    if pd.notna(c) and c > 0.0 and pd.notna(m) and m > 0.0:
        eff_base = min(float(m), cap)
        return round((1.0 - float(c) / eff_base) * 100.0, 2)

    if pd.notna(c) and c > 0.0 and pd.notna(r) and float(r) < 100.0:
        denom = 1.0 - float(r) / 100.0
        if denom > 1e-6:
            implied_med = float(c) / denom
            eff_base = min(implied_med, cap)
            return round((1.0 - float(c) / eff_base) * 100.0, 2)

    return r


def compute_effective_valuation_discounts(
    row: pd.Series | dict[str, Any],
    fin_track: bool | None = None,
) -> dict[str, float]:
    """Return baseline-capped effective discount percentages for Standard or Financial track."""
    if fin_track is None:
        tr = str(row.get("Track", "") or "")
        fin_track = (
            tr == "Financial"
            if tr in ("Financial", "Standard")
            else is_financial_track(str(row.get("Ticker", "")), str(row.get("Sector", "")), str(row.get("Industry", "")))
        )

    per_cap = VALUATION_BASELINE_CAP_FIN_PER if fin_track else VALUATION_BASELINE_CAP_STD_PER

    eff_p5 = _safe(row.get("Effective_PER_5Y_Discount_Pct"))
    if pd.isna(eff_p5):
        eff_p5 = compute_effective_discount_pct(
            row.get("Current_PER"),
            row.get("PER_5Y_Median"),
            row.get("PER_5Y_Discount_Pct"),
            per_cap,
        )

    eff_p1 = _safe(row.get("Effective_PER_1Y_Discount_Pct"))
    if pd.isna(eff_p1):
        eff_p1 = compute_effective_discount_pct(
            row.get("Current_PER"),
            row.get("PER_1Y_Median"),
            row.get("PER_1Y_Discount_Pct"),
            per_cap,
        )

    eff_ev5 = _safe(row.get("Effective_EV_EBITDA_5Y_Discount_Pct"))
    if pd.isna(eff_ev5):
        eff_ev5 = compute_effective_discount_pct(
            row.get("Current_EV_EBITDA"),
            row.get("EV_EBITDA_5Y_Median"),
            row.get("EV_EBITDA_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_STD_EV_EBITDA,
        )

    eff_pbr5 = _safe(row.get("Effective_PBR_5Y_Discount_Pct"))
    if pd.isna(eff_pbr5):
        eff_pbr5 = compute_effective_discount_pct(
            row.get("Current_PBR"),
            row.get("PBR_5Y_Median"),
            row.get("PBR_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_FIN_PBR,
        )

    eff_pbr1 = _safe(row.get("Effective_PBR_1Y_Discount_Pct"))
    if pd.isna(eff_pbr1):
        eff_pbr1 = compute_effective_discount_pct(
            row.get("Current_PBR"),
            row.get("PBR_1Y_Median"),
            row.get("PBR_1Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_FIN_PBR,
        )

    eff_pfcf5 = _safe(row.get("Effective_PFCF_5Y_Discount_Pct"))
    if pd.isna(eff_pfcf5):
        eff_pfcf5 = compute_effective_discount_pct(
            row.get("Current_PFCF"),
            row.get("PFCF_5Y_Median"),
            row.get("PFCF_5Y_Discount_Pct"),
            VALUATION_BASELINE_CAP_STD_PFCF,
        )

    return {
        "per_cap": per_cap,
        "ev_cap": VALUATION_BASELINE_CAP_STD_EV_EBITDA,
        "pbr_cap": VALUATION_BASELINE_CAP_FIN_PBR,
        "Effective_PER_5Y_Discount_Pct": eff_p5,
        "Effective_PER_1Y_Discount_Pct": eff_p1,
        "Effective_EV_EBITDA_5Y_Discount_Pct": eff_ev5,
        "Effective_PBR_5Y_Discount_Pct": eff_pbr5,
        "Effective_PBR_1Y_Discount_Pct": eff_pbr1,
        "Effective_PFCF_5Y_Discount_Pct": eff_pfcf5,
    }


def is_extreme_high_multiple(
    row: pd.Series | dict[str, Any],
    fin_track: bool | None = None,
) -> bool:
    """Detect extreme absolute valuation (`PER >= 80 & (Fwd_PER >= 45 or missing)` OR `EV/EBITDA >= 60`)."""
    if "Is_Extreme_Multiple" in row and pd.notna(row.get("Is_Extreme_Multiple")):
        return bool(row.get("Is_Extreme_Multiple"))

    if fin_track is None:
        tr = str(row.get("Track", "") or "")
        fin_track = (
            tr == "Financial"
            if tr in ("Financial", "Standard")
            else is_financial_track(str(row.get("Ticker", "")), str(row.get("Sector", "")), str(row.get("Industry", "")))
        )

    curr_pe = _safe(row.get("Current_PER"))
    fwd_pe = _safe(row.get("Fwd_PER"))
    curr_ev = _safe(row.get("Current_EV_EBITDA"))

    extreme_pe = bool(
        pd.notna(curr_pe)
        and curr_pe >= EXTREME_VAL_CURR_PER_MIN
        and (pd.isna(fwd_pe) or fwd_pe <= 0.0 or fwd_pe >= EXTREME_VAL_FWD_PER_MIN)
    )
    extreme_ev = bool((not fin_track) and pd.notna(curr_ev) and curr_ev >= EXTREME_VAL_EV_EBITDA_MIN)
    return bool(extreme_pe or extreme_ev)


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
# Phase 3-1: Valuation Regime Calibration (Derating Caution vs Rerating Growth)
# ---------------------------------------------------------------------------
VALUATION_REGIME_LABELS: dict[str, str] = {
    "DERATING_CAUTION": "성장 둔화 · 멀티플 재조정 주의",
    "RERATING_GROWTH": "이익 고성장 · 멀티플 재평가",
    "NORMAL": "",
}
DERATING_5Y_MULTIPLE_CAP_RATIO: float = 0.60


def evaluate_valuation_regime(
    row: pd.Series | dict[str, Any],
    q_raw: float | None = None,
    fin_track: bool | None = None,
    is_earnings_warning: bool | None = None,
) -> dict[str, Any]:
    """Classify a stock's 5Y multiple regime into `DERATING_CAUTION`, `RERATING_GROWTH`, or `NORMAL`.

    - `DERATING_CAUTION`: `PER_5Y_Discount_Pct >= 15.0%` AND expected forward earnings growth `< 8.0%`
      AND (forward growth <= 50% of historical 3~5Y growth OR `PER_1Y_Median` is >=25% below `PER_5Y_Median`).
      Applies a 60% cap to 5Y historical multiple discount points (4.8/8 and 6.0/10, or 7.2/12 PBR for financials).
    - `RERATING_GROWTH`: `-35.0% <= PER_5Y_Discount_Pct <= -15.0%` AND `Quality_Raw >= 30.0`
      AND (`Fwd_PEG <= 1.35` OR (`forward EPS growth >= 18.0%` & current operating margin > 5Y average))
      AND `BB40_pct_b < 0.85` (not technically overheated).
    """
    if fin_track is None:
        tr_str = str(row.get("Track", "") or "")
        if tr_str in ("Financial", "Standard"):
            fin_track = tr_str == "Financial"
        else:
            fin_track = is_financial_track(
                str(row.get("Ticker", "")),
                str(row.get("Sector", "")),
                str(row.get("Industry", "")),
            )

    if q_raw is not None and pd.notna(q_raw):
        q_raw_val = float(q_raw)
    else:
        q_raw_val = _safe(row.get("Quality_Raw"))
        if pd.isna(q_raw_val):
            q_raw_val = _safe(row.get("Quality_Score"))

    if is_earnings_warning is None:
        is_warn = bool(row.get("Is_Earnings_Warning", False))
    else:
        is_warn = bool(is_earnings_warning)

    per_disc = _safe(row.get("PER_5Y_Discount_Pct"))
    eff_disc_map = compute_effective_valuation_discounts(row, fin_track=fin_track)
    eff_per_disc = _safe(eff_disc_map["Effective_PER_5Y_Discount_Pct"])
    per_5y = _safe(row.get("PER_5Y_Median"))
    per_1y = _safe(row.get("PER_1Y_Median"))
    curr_pe = _safe(row.get("Current_PER"))
    fwd_pe = _safe(row.get("Fwd_PER"))

    pe_implied_g = (
        ((curr_pe / fwd_pe - 1.0) * 100.0)
        if (pd.notna(curr_pe) and pd.notna(fwd_pe) and curr_pe > 0.0 and fwd_pe > 0.0)
        else np.nan
    )
    eps_5y = _safe(row.get("EPS_Next_5Y_Pct"))
    implied_fwd_g = _implied_fwd_eps_growth_pct(row)

    # Expected forward earnings growth: prefer Next 5Y EPS growth, fallback to Trailing-vs-Forward PER implied growth
    if pd.notna(eps_5y):
        expected_fwd_g = float(eps_5y)
    elif pd.notna(pe_implied_g):
        expected_fwd_g = float(pe_implied_g)
    else:
        expected_fwd_g = float(implied_fwd_g) if pd.notna(implied_fwd_g) else np.nan

    hist_g = _safe(row.get("Hist_Growth_CAGR_Pct"))
    if pd.isna(hist_g):
        hist_cands = [
            float(v)
            for v in (_safe(row.get("Hist_EPS_CAGR_Pct")), _safe(row.get("Hist_Rev_CAGR_Pct")))
            if pd.notna(v)
        ]
        hist_g = max(hist_cands) if hist_cands else np.nan

    per_1y_vs_5y_chg = (
        ((per_1y / per_5y - 1.0) * 100.0)
        if (pd.notna(per_1y) and pd.notna(per_5y) and per_5y > 0.0)
        else np.nan
    )

    is_growth_halved = bool(
        pd.notna(hist_g) and hist_g > 0.0 and pd.notna(expected_fwd_g) and expected_fwd_g <= 0.5 * hist_g + 1e-9
    )
    is_1y_per_compressed = bool(pd.notna(per_1y_vs_5y_chg) and per_1y_vs_5y_chg <= -25.0 + 1e-9)

    # 1) Check DERATING_CAUTION (must also have a genuine baseline-capped effective discount >= 15%)
    if (
        pd.notna(per_disc)
        and per_disc >= 15.0
        and pd.notna(eff_per_disc)
        and eff_per_disc >= 15.0
        and pd.notna(expected_fwd_g)
        and expected_fwd_g < 8.0
        and (is_growth_halved or is_1y_per_compressed)
    ):
        cap_desc = "5Y PER·PBR 배점 60% 상한" if fin_track else "5Y PER·EV/EBITDA 배점 60% 상한"
        if is_growth_halved and is_1y_per_compressed:
            reason = (
                f"5년 중앙값 PER 대비 {per_disc:+.1f}% 할인 구간이나, 예상 EPS 성장률({expected_fwd_g:+.1f}%)이 "
                f"과거 3~5년 성장률({hist_g:+.1f}%)의 절반 이하로 둔화되고 최근 1년 중앙값 PER({per_1y:.1f}x)도 "
                f"5년 중앙값({per_5y:.1f}x)보다 {abs(per_1y_vs_5y_chg):.1f}% 낮아져 {cap_desc}을 적용했습니다."
            )
        elif is_1y_per_compressed:
            reason = (
                f"5년 중앙값 PER 대비 {per_disc:+.1f}% 할인 구간이나, 예상 EPS 성장률이 {expected_fwd_g:+.1f}%로 둔화되고 "
                f"최근 1년 중앙값 PER({per_1y:.1f}x)이 5년 중앙값({per_5y:.1f}x)보다 {abs(per_1y_vs_5y_chg):.1f}% 낮게 고착되어 "
                f"{cap_desc}을 적용했습니다."
            )
        else:
            reason = (
                f"5년 중앙값 PER 대비 {per_disc:+.1f}% 할인 구간이나, 예상 EPS 성장률({expected_fwd_g:+.1f}%)이 "
                f"과거 3~5년 성장률({hist_g:+.1f}%)의 절반 이하로 둔화되어 과거 고성장기 멀티플 착시 방지를 위해 "
                f"{cap_desc}을 적용했습니다."
            )
        return {
            "regime": "DERATING_CAUTION",
            "label": VALUATION_REGIME_LABELS["DERATING_CAUTION"],
            "tone": "YELLOW",
            "reason": reason,
            "expected_growth_pct": round(expected_fwd_g, 2),
            "hist_growth_pct": round(hist_g, 2) if pd.notna(hist_g) else None,
            "per_1y_vs_5y_change_pct": round(per_1y_vs_5y_chg, 2) if pd.notna(per_1y_vs_5y_chg) else None,
        }

    # 2) Check RERATING_GROWTH
    bb40 = _safe(row.get("BB40_pct_b"))
    not_bb_hot = bool(pd.isna(bb40) or bb40 < 0.85)
    peg = _safe(row.get("Fwd_PEG"))
    peg_ok = bool(pd.notna(peg) and 0.0 < peg <= 1.35)

    fwd_cands = [
        float(v)
        for v in (eps_5y, pe_implied_g, _safe(row.get("EPS_Next_Y_Pct")), implied_fwd_g)
        if pd.notna(v)
    ]
    max_fwd_g = max(fwd_cands) if fwd_cands else np.nan

    if fin_track:
        curr_m = _safe(row.get("Profit_Margin_Pct"))
        avg_m = _safe(row.get("NM_5Y_Mean_Pct"))
        m_diff_yoy = _safe(row.get("NM_YoY_Diff_Pct"))
    else:
        curr_m = _safe(row.get("Oper_Margin_Pct"))
        avg_m = _safe(row.get("OM_5Y_Mean_Pct"))
        m_diff_yoy = _safe(row.get("OM_YoY_Diff_Pct"))

    if pd.notna(curr_m) and pd.notna(avg_m):
        margin_above_5y = bool(curr_m > avg_m)
    elif pd.notna(m_diff_yoy):
        margin_above_5y = bool(m_diff_yoy > 0.0)
    else:
        margin_above_5y = False

    growth_margin_ok = bool(pd.notna(max_fwd_g) and max_fwd_g >= 18.0 and margin_above_5y)

    if (
        (not is_warn)
        and (not is_extreme_high_multiple(row, fin_track=fin_track))
        and pd.notna(per_disc)
        and (-35.0 <= per_disc <= -15.0)
        and pd.notna(q_raw_val)
        and q_raw_val >= 30.0
        and (peg_ok or growth_margin_ok)
        and not_bb_hot
    ):
        if peg_ok:
            reason = (
                f"5년 중앙값 PER 대비 {abs(per_disc):.1f}% 할증 구간이나, 우량도 원점수({q_raw_val:.1f}/40점)와 "
                f"성장 대비 밸류에이션(PEG {peg:.2f})이 뒷받침되고 단기 과열도 아니어서 고평가 경고 대신 정상 후보군으로 분류합니다."
            )
        else:
            reason = (
                f"5년 중앙값 PER 대비 {abs(per_disc):.1f}% 할증 구간이나, 우량도 원점수({q_raw_val:.1f}/40점)·"
                f"선행 EPS 고성장({max_fwd_g:+.1f}%)·마진 개선이 확인되고 단기 과열도 아니어서 고평가 경고 대신 정상 후보군으로 분류합니다."
            )
        return {
            "regime": "RERATING_GROWTH",
            "label": VALUATION_REGIME_LABELS["RERATING_GROWTH"],
            "tone": "BLUE",
            "reason": reason,
            "expected_growth_pct": round(max_fwd_g, 2) if pd.notna(max_fwd_g) else None,
            "hist_growth_pct": round(hist_g, 2) if pd.notna(hist_g) else None,
            "per_1y_vs_5y_change_pct": round(per_1y_vs_5y_chg, 2) if pd.notna(per_1y_vs_5y_chg) else None,
        }

    return {
        "regime": "NORMAL",
        "label": "",
        "tone": "NEUTRAL",
        "reason": "",
        "expected_growth_pct": round(expected_fwd_g, 2) if pd.notna(expected_fwd_g) else None,
        "hist_growth_pct": round(hist_g, 2) if pd.notna(hist_g) else None,
        "per_1y_vs_5y_change_pct": round(per_1y_vs_5y_chg, 2) if pd.notna(per_1y_vs_5y_chg) else None,
    }


# ---------------------------------------------------------------------------
# Category 2: Historical Undervaluation (40 Points)
# ---------------------------------------------------------------------------
def _score_valuation_standard(
    row: pd.Series | dict[str, Any],
    valuation_regime: str = "NORMAL",
    eff_discounts: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Standard Track Historical Undervaluation (40 pts max) with Valuation Baseline Caps (PER 45x, EV/EBITDA 35x)."""
    parts: dict[str, float] = {}
    is_derating = str(valuation_regime or "").upper() == "DERATING_CAUTION"
    eff = eff_discounts if isinstance(eff_discounts, dict) else compute_effective_valuation_discounts(row, fin_track=False)

    eff_p5 = eff["Effective_PER_5Y_Discount_Pct"]
    eff_p1 = eff["Effective_PER_1Y_Discount_Pct"]
    eff_ev5 = eff["Effective_EV_EBITDA_5Y_Discount_Pct"]
    eff_pfcf5 = eff["Effective_PFCF_5Y_Discount_Pct"]

    # 1. Discount vs 5Y Median PER (8 pts; baseline capped at 45.0x; 60% cap = max 4.8 pts when DERATING_CAUTION)
    raw_p5 = _score_discount_vs_median(eff_p5, 8.0)
    if is_derating:
        raw_p5 = min(raw_p5, 8.0 * DERATING_5Y_MULTIPLE_CAP_RATIO)
    parts["per_5y_discount"] = round(raw_p5, 2)

    # 2. Discount vs 1Y Median PER (4 pts; baseline capped at 45.0x; uncapped for derating)
    parts["per_1y_discount"] = round(_score_discount_vs_median(eff_p1, 4.0), 2)

    # 3. Discount vs 5Y Median EV/EBITDA (10 pts; baseline capped at 35.0x; 60% cap = max 6.0 pts when DERATING_CAUTION)
    raw_ev5 = _score_discount_vs_median(eff_ev5, 10.0)
    if is_derating:
        raw_ev5 = min(raw_ev5, 10.0 * DERATING_5Y_MULTIPLE_CAP_RATIO)
    parts["ev_ebitda_5y_discount"] = round(raw_ev5, 2)

    # 4. P/FCF attractiveness & Bonus when PER > 5Y Median but EV/EBITDA < 5Y Median (6 pts)
    curr_pfcf = _safe(row.get("Current_PFCF"))
    if pd.notna(eff_pfcf5):
        pfcf_pts = _score_discount_vs_median(eff_pfcf5, 4.5)
    elif pd.notna(curr_pfcf) and curr_pfcf > 0:
        pfcf_pts = _lerp_clamped(35.0 - curr_pfcf, 0.0, 20.0, 0.5, 4.0)
    else:
        pfcf_pts = 0.0

    hidden_cashflow_bonus = 0.0
    if pd.notna(eff_p5) and pd.notna(eff_ev5) and eff_p5 < 0.0 and eff_ev5 > 0.0:
        # Optical GAAP PER > 5Y Median while EV/EBITDA < 5Y Median (D&A / non-cash distortion bonus)
        hidden_cashflow_bonus = 2.0
    elif pd.notna(eff_pfcf5) and eff_pfcf5 >= 10.0:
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


def _score_valuation_financial(
    row: pd.Series | dict[str, Any],
    valuation_regime: str = "NORMAL",
    eff_discounts: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Pure Financial Track Historical Undervaluation (40 pts max) with Valuation Baseline Caps (PER 25x, PBR 3.5x)."""
    parts: dict[str, float] = {}
    is_derating = str(valuation_regime or "").upper() == "DERATING_CAUTION"
    eff = eff_discounts if isinstance(eff_discounts, dict) else compute_effective_valuation_discounts(row, fin_track=True)

    # 1. Discount vs 5Y / 1Y Median PER (12 pts: 8 pts 5Y [60% cap = max 4.8] + 4 pts 1Y [uncapped], baseline cap 25.0x)
    p5 = _score_discount_vs_median(eff["Effective_PER_5Y_Discount_Pct"], 8.0)
    if is_derating:
        p5 = min(p5, 8.0 * DERATING_5Y_MULTIPLE_CAP_RATIO)
    p1 = _score_discount_vs_median(eff["Effective_PER_1Y_Discount_Pct"], 4.0)
    parts["per_5y_1y_discount"] = round(p5 + p1, 2)

    # 2. Discount vs 5Y Median PBR (16 pts: 12 pts 5Y PBR [60% cap = max 7.2] + 4 pts 1Y PBR [uncapped], baseline cap 3.5x)
    b5 = _score_discount_vs_median(eff["Effective_PBR_5Y_Discount_Pct"], 12.0)
    if is_derating:
        b5 = min(b5, 12.0 * DERATING_5Y_MULTIPLE_CAP_RATIO)
    b1 = _score_discount_vs_median(eff["Effective_PBR_1Y_Discount_Pct"], 4.0)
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


BENTO_BUCKET_KEYS: tuple[str, ...] = (
    "STRONG_BUY",
    "FIRST_BUY",
    "QUALITY_WATCH",
    "NEUTRAL_HOLD",
    "OVERVALUED_HOT",
    "EARNINGS_WARNING",
)


def _is_overvalued_hot_candidate(
    row: pd.Series | dict[str, Any],
    fin_track: bool | None = None,
    val_regime: str | None = None,
) -> bool:
    """Return True if a non-Top-5 stock meets historical premium or upper-band technical overheat criteria."""
    if fin_track is None:
        fin_track = str(row.get("Track", "Standard")) == "Financial"

    bb40_pct_b = _safe(row.get("BB40_pct_b"))
    sma_diff = _safe(row.get("SMA_200_diff_pct"))
    per_disc = _safe(row.get("PER_5Y_Discount_Pct"))
    sec_disc = _safe(row.get("PBR_5Y_Discount_Pct")) if fin_track else _safe(row.get("EV_EBITDA_5Y_Discount_Pct"))

    if is_extreme_high_multiple(row, fin_track=fin_track):
        return bool(
            (pd.notna(bb40_pct_b) and bb40_pct_b >= EXTREME_VAL_HOT_BB_MIN)
            or (pd.notna(sma_diff) and sma_diff >= EXTREME_VAL_HOT_SMA200_DIFF_MIN)
            or (pd.notna(per_disc) and per_disc <= -15.0)
            or (pd.notna(sec_disc) and sec_disc <= -15.0)
        )

    val_raw = _safe(row.get("Valuation_Raw"))
    if pd.isna(val_raw):
        val_raw = _safe(row.get("Valuation_Score"))

    eff_reg = str(val_regime or row.get("Valuation_Regime") or "").strip().upper()
    if not eff_reg:
        eff_reg = str(evaluate_valuation_regime(row).get("regime", "NORMAL")).upper()

    is_extreme_5y_prem = pd.notna(per_disc) and per_disc < -35.0
    is_bb_hot = pd.notna(bb40_pct_b) and bb40_pct_b >= 0.85

    is_overvalued_5y = (
        (pd.notna(per_disc) and per_disc <= -15.0)
        or (pd.notna(sec_disc) and sec_disc <= -15.0)
        or (pd.notna(val_raw) and val_raw < 14.0)
    )
    is_tech_hot = is_bb_hot or (pd.notna(sma_diff) and sma_diff >= 15.0)
    is_rerating_exempt = (
        eff_reg == "RERATING_GROWTH"
        and (not is_extreme_5y_prem)
        and (not is_bb_hot)
    )
    return bool((not is_rerating_exempt) and (is_overvalued_5y or is_tech_hot))


def classify_bento_bucket(row: pd.Series | dict[str, Any]) -> str:
    """Classify a scored stock into 1 of 6 UI Bento summary buckets without changing core scoring."""
    sig = str(row.get("Action_Signal", "") or "")
    if bool(row.get("Is_Earnings_Warning", False)) or sig == ACTION_SIGNAL_LABELS["WARNING"] or "실적 하향 주의" in sig:
        return "EARNINGS_WARNING"

    track = str(row.get("Track", "Standard"))
    fin_track = track == "Financial"

    # Extreme absolute valuation guard (e.g. PLTR 146x PER / 158x EV/EBITDA):
    # - Upper technical overheat (`BB40_pct_b >= 0.85` or `SMA_200_diff_pct >= +25%`) or 5Y premium -> OVERVALUED_HOT
    # - Neutral / pullback chart -> NEUTRAL_HOLD (never QUALITY_WATCH / Top 5 / FIRST_BUY / STRONG_BUY)
    if is_extreme_high_multiple(row, fin_track=fin_track):
        return "OVERVALUED_HOT" if _is_overvalued_hot_candidate(row, fin_track=fin_track) else "NEUTRAL_HOLD"

    if sig == ACTION_SIGNAL_LABELS["STRONG_BUY"] or "강력 분할매수" in sig:
        return "STRONG_BUY"

    if sig == ACTION_SIGNAL_LABELS["FIRST_BUY"] or "1차 분할매수" in sig:
        return "FIRST_BUY"

    is_watch_top5 = (sig == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]) or ("Top 5" in sig)
    if (not is_watch_top5) and _is_overvalued_hot_candidate(row, fin_track=fin_track):
        return "OVERVALUED_HOT"

    fund_score = _safe(row.get("Fundamental_Score"))
    min_fund = float(SIGNAL_THRESHOLDS["strong_buy_min_fundamental"])
    if is_watch_top5 or (pd.notna(fund_score) and fund_score >= min_fund):
        return "QUALITY_WATCH"

    return "NEUTRAL_HOLD"


def _is_short_chart_rebound_confirmed(row: pd.Series | dict[str, Any]) -> bool:
    """Return True if a row's short-term chart state is `단기 반등 확인` (`REBOUND_CONFIRMED`)."""
    st_code = str(row.get("Short_Chart_Code") or "").strip().upper()
    if st_code:
        return st_code == "REBOUND_CONFIRMED"

    above_sma5 = bool(row.get("Above_SMA5", False))
    rsi_up = bool(row.get("RSI_Turning_Up", False))
    if not (above_sma5 and rsi_up):
        return False

    bb20 = _safe(row.get("BB20_pct_b"))
    rsi14 = _safe(row.get("Stock_RSI14"))
    if pd.notna(bb20) and bb20 >= 0.95 and pd.notna(rsi14) and rsi14 >= 70.0:
        return False
    if bool(row.get("Below_SMA5", False)) and bool(row.get("Below_SMA20", False)) and bool(row.get("MACD_Neg_Expanding", False)):
        return False
    return True


def _is_short_chart_falling_wait(row: pd.Series | dict[str, Any]) -> bool:
    """Return True if a row's short-term chart state is `하락 진행 중` (`FALLING_WAIT`)."""
    st_code = str(row.get("Short_Chart_Code") or "").strip().upper()
    if st_code:
        return st_code == "FALLING_WAIT"
    return bool(
        bool(row.get("Below_SMA5", False))
        and bool(row.get("Below_SMA20", False))
        and bool(row.get("MACD_Neg_Expanding", False))
    )


def _extract_eps_rev_and_fy1_target(
    row: pd.Series | dict[str, Any],
    rev_data: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    """Extract `(eps_rev_30d_pct, eps_rev_90d_pct, fy1_target_price)` from live `rev_data` or cached row fields."""
    rev30 = _safe(row.get("EPS_Rev_30D_Pct"))
    rev90 = _safe(row.get("EPS_Rev_90D_Pct"))
    fy1_target = _safe(row.get("Implied_FY1_Target_Price"))
    if pd.isna(fy1_target):
        fy1_target = _safe(row.get("FY1_Target_Price"))

    if isinstance(rev_data, dict):
        if rev_data.get("available"):
            v30 = rev_data.get("verdict_30d") or {}
            v90 = rev_data.get("verdict_90d") or {}
            d30 = _safe(v30.get("delta_eps_pct"))
            if pd.notna(d30):
                rev30 = d30
            elif "적자전환" in str(v30.get("delta_eps_display", "")):
                rev30 = -100.0

            d90 = _safe(v90.get("delta_eps_pct"))
            if pd.notna(d90):
                rev90 = d90
            elif "적자전환" in str(v90.get("delta_eps_display", "")):
                rev90 = -100.0

        cons_t = rev_data.get("consensus_target") or {}
        if isinstance(cons_t, dict):
            for p_item in cons_t.get("periods") or []:
                if isinstance(p_item, dict) and (p_item.get("period") == "FY1" or p_item.get("period_key") == "0y"):
                    imp_p = _safe(p_item.get("implied_price"))
                    if pd.notna(imp_p) and imp_p > 0:
                        fy1_target = imp_p
                    break

    return rev30, rev90, fy1_target


def evaluate_stock_sell_signal(
    row: pd.Series | dict[str, Any],
    macro_dash: dict[str, Any] | None = None,
    rev_data: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Classify individual stock into 4-stage hold/sell verdict (`Sell_Signal_Code`, `Sell_Signal_Label`, `Sell_Pct_Guide`, `Sell_Reason`).

    1) `SELL_FUNDAMENTAL_EXIT` (`실적 훼손 · 비중 축소/교체 50%+`):
       `Bento_Bucket in ("EARNINGS_WARNING", "VALUE_TRAP")` OR (`EPS 30d/90d revision <= -5.0%` & `Close < SMA_200`).
    2) `SELL_TRIM_10_20` (`분할 익절 · 비중 축소 10~20%`):
       (`Bento_Bucket == "OVERVALUED_HOT"` & `(BB(20,2) %B >= 0.85 OR Close < SMA_5)`)
       OR (`market_sell_mode == "DEFENSE_EARLY_10_15"` & `Close < SMA_50` & `Fundamental_Score < 55.0`).
       (During `PANIC_SELL_BLOCK_0`, pure trend-break selling is suppressed unless fundamental impairment.)
    3) `SELL_MINOR_5_10` (`소폭 익절 · 현금 충전 5~10% 이내`):
       Not fundamental exit, AND (`(BB(20,2) %B >= 0.90 & Stock RSI(14) >= 70)` OR `(Close >= FY1 Target Price & BB(20,2) %B >= 0.80)`).
    4) `HOLD_KEEP_0` (`보유 유지 · 0% 매도`):
       All remaining normal hold cases.
    """
    bucket = str(row.get("Bento_Bucket") or "").strip().upper()
    if not bucket:
        bucket = classify_bento_bucket(row)

    is_warn = bool(row.get("Is_Earnings_Warning", False)) or bucket in ("EARNINGS_WARNING", "VALUE_TRAP")

    close_v = _safe(row.get("Close"))
    sma200_v = _safe(row.get("Target_SMA200"))
    if pd.isna(sma200_v):
        sma200_v = _safe(row.get("SMA_200"))
    sma200_diff = _safe(row.get("SMA_200_diff_pct"))
    below_sma200 = bool(
        (pd.notna(close_v) and pd.notna(sma200_v) and close_v < sma200_v)
        or (pd.notna(sma200_diff) and sma200_diff < 0.0)
    )

    sma5_v = _safe(row.get("SMA_5"))
    if "Below_SMA5" in row and row.get("Below_SMA5") is not None and not pd.isna(row.get("Below_SMA5")):
        below_sma5 = bool(row.get("Below_SMA5"))
    elif pd.notna(close_v) and pd.notna(sma5_v):
        below_sma5 = bool(close_v < sma5_v)
    else:
        below_sma5 = False

    sma50_v = _safe(row.get("SMA_50"))
    if "Below_SMA50" in row and row.get("Below_SMA50") is not None and not pd.isna(row.get("Below_SMA50")):
        below_sma50 = bool(row.get("Below_SMA50"))
    elif pd.notna(close_v) and pd.notna(sma50_v):
        below_sma50 = bool(close_v < sma50_v)
    else:
        below_sma50 = False

    bb20 = _safe(row.get("BB20_pct_b"))
    rsi14 = _safe(row.get("Stock_RSI14"))
    fund_score = _safe(row.get("Fundamental_Score"))

    rev30, rev90, fy1_target = _extract_eps_rev_and_fy1_target(row, rev_data=rev_data)
    eps_cut_30 = pd.notna(rev30) and rev30 <= -5.0
    eps_cut_90 = pd.notna(rev90) and rev90 <= -5.0

    td_macro = (macro_dash or {}).get("tactical_details") or {} if isinstance(macro_dash, dict) else {}
    market_sell_mode = str(
        (macro_dash or {}).get("market_sell_mode")
        or td_macro.get("market_sell_mode")
        or ""
    ).strip().upper()
    is_panic_block = market_sell_mode == "PANIC_SELL_BLOCK_0"

    # 1) SELL_FUNDAMENTAL_EXIT
    if is_warn or ((eps_cut_30 or eps_cut_90) and below_sma200):
        if is_warn:
            w_rsn = str(row.get("Warning_Reason") or "매출·마진·선행 EPS 동반 역성장").strip()
            reason = f"실적 하향 주의({w_rsn}) 해당 — 보유 비중 축소 및 우량주 교체 우선"
        else:
            cut_str = f"30일 {rev30:+.1f}%" if eps_cut_30 else f"90일 {rev90:+.1f}%"
            reason = f"추정 EPS 급락({cut_str} ≤ -5.0%) 및 200일선 하회 동반 — 실적 훼손 경계 비중 축소"
        return {
            "Sell_Signal_Code": "SELL_FUNDAMENTAL_EXIT",
            "Sell_Signal_Label": SELL_SIGNAL_LABELS["SELL_FUNDAMENTAL_EXIT"],
            "Sell_Pct_Guide": "50%+ 비중 축소/교체",
            "Sell_Reason": reason,
            "Sell_Signal_Tone": "RED",
        }

    # 2) SELL_TRIM_10_20
    is_ov_upper = pd.notna(bb20) and bb20 >= 0.85
    is_ov_break = below_sma5 and (not is_panic_block)
    cond_ov_trim = (bucket == "OVERVALUED_HOT") and (is_ov_upper or is_ov_break)
    cond_def_early = (
        market_sell_mode == "DEFENSE_EARLY_10_15"
        and below_sma50
        and pd.notna(fund_score)
        and fund_score < 55.0
    )
    if cond_ov_trim or cond_def_early:
        if cond_ov_trim:
            sub_trigger = f"단기 BB(20,2) %B {bb20:.2f} 과열" if is_ov_upper else "고밸류 구간 5일선 하향 이탈"
            reason = f"고평가 · 과열 주의 구간에서 {sub_trigger} — 10~20% 분할 익절로 현금 확보 권장"
        else:
            reason = f"시장 하락 초입 방어 구간에서 50일선 하회 및 기본 가치점수({fund_score:.1f}/80점) 미달 — 10~20% 선제 축소"
        return {
            "Sell_Signal_Code": "SELL_TRIM_10_20",
            "Sell_Signal_Label": SELL_SIGNAL_LABELS["SELL_TRIM_10_20"],
            "Sell_Pct_Guide": "10~20% 분할 축소",
            "Sell_Reason": reason,
            "Sell_Signal_Tone": "ORANGE",
        }

    # 3) SELL_MINOR_5_10
    cond_short_hot = pd.notna(bb20) and bb20 >= 0.90 and pd.notna(rsi14) and rsi14 >= 70.0
    cond_fy1_reached = (
        pd.notna(fy1_target)
        and fy1_target > 0.0
        and pd.notna(close_v)
        and close_v >= fy1_target
        and pd.notna(bb20)
        and bb20 >= 0.80
    )
    if cond_short_hot or cond_fy1_reached:
        if cond_short_hot:
            reason = f"단기 볼린저 상단(%B {bb20:.2f} ≥ 0.90) 및 종목 RSI({rsi14:.1f} ≥ 70) 단기 과열 — 5~10% 소폭 익절 현금 충전"
        else:
            reason = f"올해(FY1) 예상 주가(${fy1_target:,.2f}) 도달 및 단기 밴드 상단(%B {bb20:.2f} ≥ 0.80) — 5~10% 소폭 익절"
        return {
            "Sell_Signal_Code": "SELL_MINOR_5_10",
            "Sell_Signal_Label": SELL_SIGNAL_LABELS["SELL_MINOR_5_10"],
            "Sell_Pct_Guide": "5~10% 이내 소폭 익절",
            "Sell_Reason": reason,
            "Sell_Signal_Tone": "YELLOW",
        }

    # 4) HOLD_KEEP_0
    if is_panic_block:
        hold_reason = "시장 깊은 하락(-12% 이하) 뒷북 손절 차단 구간 — 실적 훼손 없는 추세 이탈 매도를 억제하고 보유 유지"
    else:
        hold_reason = "실적 훼손 및 단기 과열 익절 기준 미해당 — 기존 우량주 보유 유지 (0% 매도)"
    return {
        "Sell_Signal_Code": "HOLD_KEEP_0",
        "Sell_Signal_Label": SELL_SIGNAL_LABELS["HOLD_KEEP_0"],
        "Sell_Pct_Guide": "0% 매도 · 보유 유지",
        "Sell_Reason": hold_reason,
        "Sell_Signal_Tone": "NEUTRAL",
    }


def _fmt_score_raw_num(val: Any, prefix: str = "", suffix: str = "", decimals: int = 1, signed: bool = False) -> str:
    f = _safe(val)
    if pd.isna(f):
        return "N/A"
    fmt = f"{f:+.{decimals}f}" if signed else f"{f:,.{decimals}f}"
    return f"{prefix}{fmt}{suffix}"


def build_score_breakdown(
    row: pd.Series | dict[str, Any],
    fin_track: bool,
    q_parts: dict[str, float],
    v_parts: dict[str, float],
    t_parts: dict[str, float],
    sector_gm_med: float = np.nan,
    sector_om_med: float = np.nan,
    scale_q: float = 1.0,
    scale_v: float = 1.0,
    scale_t: float = 1.0,
    target_q: float | None = None,
    target_v: float | None = None,
    target_t: float | None = None,
    valuation_regime: str | None = None,
) -> list[dict[str, Any]]:
    """Build 9 transparent score contribution items summing to 100 effective points."""
    eff_regime = str(valuation_regime or row.get("Valuation_Regime") or "NORMAL").strip().upper()
    is_derating = eff_regime == "DERATING_CAUTION"
    def _qp(k: str) -> float:
        return float(q_parts.get(k, 0.0) or 0.0)

    def _vp(k: str) -> float:
        return float(v_parts.get(k, 0.0) or 0.0)

    def _tp(k: str) -> float:
        return float(t_parts.get(k, 0.0) or 0.0)

    items: list[dict[str, Any]] = []

    if not fin_track:
        gm_txt = _fmt_score_raw_num(row.get("Gross_Margin_Pct"), suffix="%")
        om_txt = _fmt_score_raw_num(row.get("Oper_Margin_Pct"), suffix="%")
        roic_txt = _fmt_score_raw_num(row.get("ROIC_Pct"), suffix="%")
        roe_txt = _fmt_score_raw_num(row.get("ROE_Pct"), suffix="%")
        gm_b = _fmt_score_raw_num(sector_gm_med if pd.notna(sector_gm_med) else 45.0, suffix="%")
        om_b = _fmt_score_raw_num(sector_om_med if pd.notna(sector_om_med) else 20.0, suffix="%")
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "수익성·해자",
            "score": round(_qp("sector_margin_adv") + _qp("roic_roe"), 2),
            "max_score": 12.0,
            "raw_text": f"OM {om_txt} · ROIC {roic_txt}",
            "rule_tip": (
                f"섹터 대비 마진 우위 {_qp('sector_margin_adv'):.1f}/6점 (GM {gm_txt} vs 중앙 {gm_b}, OM {om_txt} vs 중앙 {om_b}) · "
                f"자본효율성 {_qp('roic_roe'):.1f}/6점 (ROIC {roic_txt} ≥12%, ROE {roe_txt} ≥15% 기준)"
            ),
        })

        rev_txt = _fmt_score_raw_num(row.get("Rev_YoY_Pct"), suffix="%", signed=True)
        gm_d = _fmt_score_raw_num(row.get("GM_YoY_Diff_Pct"), suffix="%p", signed=True)
        om_d = _fmt_score_raw_num(row.get("OM_YoY_Diff_Pct"), suffix="%p", signed=True)
        fcf_txt = _fmt_score_raw_num(row.get("TTM_FCF_B"), prefix="$", suffix="B")
        fcf_g = _fmt_score_raw_num(row.get("FCF_YoY_Pct"), suffix="%", signed=True)
        eb_g = _fmt_score_raw_num(row.get("EBITDA_YoY_Pct"), suffix="%", signed=True)
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "실적 3단계 추세",
            "score": round(_qp("rev_yoy") + _qp("margin_trend") + _qp("fcf_ebitda_growth"), 2),
            "max_score": 12.0,
            "raw_text": f"매출 {rev_txt} · FCF {fcf_txt}",
            "rule_tip": (
                f"TTM 매출 성장 {_qp('rev_yoy'):.1f}/4점 ({rev_txt}) · "
                f"마진 안정/확대 {_qp('margin_trend'):.1f}/4점 (GM {gm_d}, OM {om_d}) · "
                f"현금창출 {_qp('fcf_ebitda_growth'):.1f}/4점 (FCF {fcf_txt}, FCF YoY {fcf_g}, EBITDA YoY {eb_g})"
            ),
        })

        eps5_txt = _fmt_score_raw_num(row.get("EPS_Next_5Y_Pct"), suffix="%", signed=True)
        fwd_g = _implied_fwd_eps_growth_pct(row)
        fwd_g_txt = _fmt_score_raw_num(fwd_g, suffix="%", signed=True)
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "미래 성장·전망",
            "score": round(_qp("eps_next_5y") + _qp("fwd_eps_trend"), 2),
            "max_score": 10.0,
            "raw_text": f"5Y {eps5_txt} · Fwd {fwd_g_txt}",
            "rule_tip": (
                f"향후 5년 연평균 EPS 성장 {_qp('eps_next_5y'):.1f}/5점 ({eps5_txt}, ≥10% 고득점) · "
                f"선행 EPS 추세 {_qp('fwd_eps_trend'):.1f}/5점 (내년/선행 implied {fwd_g_txt}) — "
                "전년(TTM) 대비 선행 이익 성장 및 5년 장기 성장률 기준 (최근 30·90일 컨센서스 수정 추이는 하단 05 섹션 참고)"
            ),
        })

        de_val = _safe(row.get("Debt_Eq"))
        lt_de = _fmt_score_raw_num(row.get("LT_Debt_Eq"), suffix="x", decimals=2)
        de_txt = _fmt_score_raw_num(de_val, suffix="x", decimals=2)
        qr_txt = _fmt_score_raw_num(row.get("Quick_Ratio"), suffix="x", decimals=2)
        nd_val = _safe(row.get("Net_Debt_B"))
        sh_txt = _fmt_score_raw_num(row.get("Shares_3Y_Change_Pct"), suffix="%", signed=True)
        fin_pos = "순현금" if (pd.notna(nd_val) and nd_val <= 0) else f"D/E {de_txt}"
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "재무 체력·주주환원",
            "score": round(_qp("debt_liquidity") + _qp("share_reduction_3y"), 2),
            "max_score": 6.0,
            "raw_text": f"{fin_pos} · 주식수 {sh_txt}",
            "rule_tip": (
                f"부채·유동성 {_qp('debt_liquidity'):.1f}/3점 (장기D/E {lt_de} ≤0.5, 총D/E {de_txt} ≤1.0, 당좌비율 {qr_txt} ≥1.0) · "
                f"3년 발행주식수 변화 {_qp('share_reduction_3y'):.1f}/3점 ({sh_txt}, 감소 시 가점)"
            ),
        })

        eff_bd = compute_effective_valuation_discounts(row, fin_track=False)
        curr_pe_num = _safe(row.get("Current_PER"))
        curr_ev_num = _safe(row.get("Current_EV_EBITDA"))
        pe_over_cap = bool(pd.notna(curr_pe_num) and curr_pe_num > VALUATION_BASELINE_CAP_STD_PER)
        ev_over_cap = bool(pd.notna(curr_ev_num) and curr_ev_num > VALUATION_BASELINE_CAP_STD_EV_EBITDA)

        p5_txt = _fmt_score_raw_num(eff_bd["Effective_PER_5Y_Discount_Pct"], suffix="%", signed=True)
        p1_txt = _fmt_score_raw_num(eff_bd["Effective_PER_1Y_Discount_Pct"], suffix="%", signed=True)
        curr_pe = _fmt_score_raw_num(row.get("Current_PER"), suffix="x")
        med_pe5 = _fmt_score_raw_num(row.get("PER_5Y_Median"), suffix="x")
        p5_raw_disp = "평가상한(45x) 초과" if pe_over_cap else f"5Y {p5_txt} · 1Y {p1_txt}"
        p5_base_note = " (평가 기준선 상한 45.0x 캡 적용)" if (_safe(row.get("PER_5Y_Median")) > VALUATION_BASELINE_CAP_STD_PER) else ""
        p5_cap_note = " · [성장 둔화 · 멀티플 재조정 주의: 5Y PER 배점 60% 상한 캡(최대 4.8점) 적용]" if is_derating else ""
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "5Y·1Y PER 할인율",
            "score": round(_vp("per_5y_discount") + _vp("per_1y_discount"), 2),
            "max_score": 12.0,
            "raw_text": p5_raw_disp,
            "rule_tip": (
                f"5년 중앙값 PER 할인 {_vp('per_5y_discount'):.1f}/8점 (현재 {curr_pe} vs 5Y {med_pe5}{p5_base_note}, 실효 할인율 {p5_txt}) · "
                f"1년 중앙값 PER 할인 {_vp('per_1y_discount'):.1f}/4점 (실효 할인율 {p1_txt}, 양수=저평가){p5_cap_note}"
            ),
        })

        ev_d = _fmt_score_raw_num(eff_bd["Effective_EV_EBITDA_5Y_Discount_Pct"], suffix="%", signed=True)
        curr_ev = _fmt_score_raw_num(row.get("Current_EV_EBITDA"), suffix="x")
        med_ev5 = _fmt_score_raw_num(row.get("EV_EBITDA_5Y_Median"), suffix="x")
        pfcf_txt = _fmt_score_raw_num(row.get("Current_PFCF"), suffix="x")
        pfcf_d = _fmt_score_raw_num(eff_bd["Effective_PFCF_5Y_Discount_Pct"], suffix="%", signed=True)
        ev_raw_disp = "평가상한(35x) 초과" if ev_over_cap else f"EV {ev_d} · P/FCF {pfcf_txt}"
        ev_base_note = " (평가 기준선 상한 35.0x 캡 적용)" if (_safe(row.get("EV_EBITDA_5Y_Median")) > VALUATION_BASELINE_CAP_STD_EV_EBITDA) else ""
        ev5_cap_note = " · [성장 둔화 · 멀티플 재조정 주의: 5Y EV/EBITDA 배점 60% 상한 캡(최대 6.0점) 적용]" if is_derating else ""
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "현금흐름 할인율",
            "score": round(_vp("ev_ebitda_5y_discount") + _vp("pfcf_and_bonus"), 2),
            "max_score": 16.0,
            "raw_text": ev_raw_disp,
            "rule_tip": (
                f"5년 EV/EBITDA 할인 {_vp('ev_ebitda_5y_discount'):.1f}/10점 (현재 {curr_ev} vs 5Y {med_ev5}{ev_base_note}, 실효 할인율 {ev_d}) · "
                f"P/FCF 및 현금흐름 보너스 {_vp('pfcf_and_bonus'):.1f}/6점 (P/FCF {pfcf_txt}, 실효 할인율 {pfcf_d}){ev5_cap_note}"
            ),
        })

        fpe_txt = _fmt_score_raw_num(row.get("Fwd_PER"), suffix="x")
        peg_txt = _fmt_score_raw_num(row.get("Fwd_PEG"), decimals=2)
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "성장성 대비 가치",
            "score": round(_vp("fwd_per_vs_ttm") + _vp("fwd_peg"), 2),
            "max_score": 12.0,
            "raw_text": f"Fwd {fpe_txt} · PEG {peg_txt}",
            "rule_tip": (
                f"Fwd PER < TTM PER {_vp('fwd_per_vs_ttm'):.1f}/4점 (선행 {fpe_txt} vs 현재 {curr_pe}) · "
                f"Fwd PEG {_vp('fwd_peg'):.1f}/8점 ({peg_txt}, 1.5 이하 우수·2.0 이하 양호)"
            ),
        })
    else:
        roe_txt = _fmt_score_raw_num(row.get("ROE_Pct"), suffix="%")
        roa_txt = _fmt_score_raw_num(row.get("ROA_Pct"), suffix="%", decimals=2)
        nm_txt = _fmt_score_raw_num(row.get("Profit_Margin_Pct"), suffix="%")
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "자본 수익성",
            "score": round(_qp("roe") + _qp("roa_net_margin"), 2),
            "max_score": 14.0,
            "raw_text": f"ROE {roe_txt} · ROA {roa_txt}",
            "rule_tip": (
                f"금융주 ROE {_qp('roe'):.1f}/8점 ({roe_txt}, ≥12~15% 고득점) · "
                f"ROA·순이익률 {_qp('roa_net_margin'):.1f}/6점 (ROA {roa_txt} ≥1.0%, 순이익률 {nm_txt})"
            ),
        })

        rev_txt = _fmt_score_raw_num(row.get("Rev_YoY_Pct"), suffix="%", signed=True)
        ni_txt = _fmt_score_raw_num(row.get("NI_YoY_Pct"), suffix="%", signed=True)
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "매출·순이익 추세",
            "score": round(_qp("rev_ni_yoy"), 2),
            "max_score": 10.0,
            "raw_text": f"매출 {rev_txt} · 순익 {ni_txt}",
            "rule_tip": f"TTM 매출 YoY ({rev_txt}) 5점 + 순이익 YoY ({ni_txt}) 5점 합산 ({_qp('rev_ni_yoy'):.1f}/10점)",
        })

        eps5_txt = _fmt_score_raw_num(row.get("EPS_Next_5Y_Pct"), suffix="%", signed=True)
        fwd_g = _implied_fwd_eps_growth_pct(row)
        fwd_g_txt = _fmt_score_raw_num(fwd_g, suffix="%", signed=True)
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "미래 이익 전망",
            "score": round(_qp("eps_next_5y") + _qp("fwd_eps_trend"), 2),
            "max_score": 10.0,
            "raw_text": f"5Y {eps5_txt} · Fwd {fwd_g_txt}",
            "rule_tip": (
                f"향후 5년 EPS 성장률 {_qp('eps_next_5y'):.1f}/5점 ({eps5_txt}) · "
                f"선행 EPS 성장 추세 {_qp('fwd_eps_trend'):.1f}/5점 ({fwd_g_txt}) — "
                "전년(TTM) 대비 선행 이익 성장 및 5년 장기 성장률 기준 (최근 30·90일 컨센서스 수정 추이는 하단 05 섹션 참고)"
            ),
        })

        sh_txt = _fmt_score_raw_num(row.get("Shares_3Y_Change_Pct"), suffix="%", signed=True)
        div_txt = _fmt_score_raw_num(row.get("Dividend_Pct"), suffix="%", decimals=2)
        items.append({
            "category": "QUALITY",
            "category_label": "우량도",
            "label": "주주환원·배당",
            "score": round(_qp("buyback_dividend_3y"), 2),
            "max_score": 6.0,
            "raw_text": f"주식수 {sh_txt} · 배당 {div_txt}",
            "rule_tip": f"3년 자사주 소각({sh_txt}) 3.5점 + 배당수익률({div_txt}) 안정성 2.5점 합산 ({_qp('buyback_dividend_3y'):.1f}/6점)",
        })

        eff_fin_bd = compute_effective_valuation_discounts(row, fin_track=True)
        curr_pe_fin = _safe(row.get("Current_PER"))
        curr_pb_fin = _safe(row.get("Current_PBR"))
        pe_fin_over = bool(pd.notna(curr_pe_fin) and curr_pe_fin > VALUATION_BASELINE_CAP_FIN_PER)
        pb_fin_over = bool(pd.notna(curr_pb_fin) and curr_pb_fin > VALUATION_BASELINE_CAP_FIN_PBR)

        p5_txt = _fmt_score_raw_num(eff_fin_bd["Effective_PER_5Y_Discount_Pct"], suffix="%", signed=True)
        p1_txt = _fmt_score_raw_num(eff_fin_bd["Effective_PER_1Y_Discount_Pct"], suffix="%", signed=True)
        curr_pe = _fmt_score_raw_num(row.get("Current_PER"), suffix="x")
        med_pe5 = _fmt_score_raw_num(row.get("PER_5Y_Median"), suffix="x")
        p5_fin_cap_note = " · [성장 둔화 · 멀티플 재조정 주의: 5Y PER 배점 60% 상한 캡(최대 4.8점) 적용]" if is_derating else ""
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "5Y·1Y PER 할인율",
            "score": round(_vp("per_5y_1y_discount"), 2),
            "max_score": 12.0,
            "raw_text": "평가상한(25x) 초과" if pe_fin_over else f"5Y {p5_txt} · 1Y {p1_txt}",
            "rule_tip": f"5Y 중앙 PER 할인(8점, 현재 {curr_pe} vs 5Y {med_pe5}, 실효 {p5_txt}) + 1Y 중앙 PER 할인(4점, 실효 {p1_txt}){p5_fin_cap_note}",
        })

        b5_txt = _fmt_score_raw_num(eff_fin_bd["Effective_PBR_5Y_Discount_Pct"], suffix="%", signed=True)
        b1_txt = _fmt_score_raw_num(eff_fin_bd["Effective_PBR_1Y_Discount_Pct"], suffix="%", signed=True)
        curr_pb = _fmt_score_raw_num(row.get("Current_PBR"), suffix="x", decimals=2)
        med_pb5 = _fmt_score_raw_num(row.get("PBR_5Y_Median"), suffix="x", decimals=2)
        b5_fin_cap_note = " · [성장 둔화 · 멀티플 재조정 주의: 5Y PBR 배점 60% 상한 캡(최대 7.2점) 적용]" if is_derating else ""
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "자본가치(PBR) 할인율",
            "score": round(_vp("pbr_5y_discount"), 2),
            "max_score": 16.0,
            "raw_text": "평가상한(3.5x) 초과" if pb_fin_over else f"PBR {curr_pb} ({b5_txt})",
            "rule_tip": f"금융주 핵심 PBR 할인율: 5Y 중앙({med_pb5}) 대비 실효 {b5_txt} (12점) + 1Y 중앙 대비 실효 {b1_txt} (4점){b5_fin_cap_note}",
        })

        fpe_txt = _fmt_score_raw_num(row.get("Fwd_PER"), suffix="x")
        peg_txt = _fmt_score_raw_num(row.get("Fwd_PEG"), decimals=2)
        items.append({
            "category": "VALUATION",
            "category_label": "저평가도",
            "label": "성장성 대비 가치",
            "score": round(_vp("fwd_per_peg"), 2),
            "max_score": 12.0,
            "raw_text": f"Fwd {fpe_txt} · PEG {peg_txt}",
            "rule_tip": f"선행 PER 절대 매력·축소(5점, 현재 {fpe_txt}) + Fwd PEG 성장 대비 가치(7점, {peg_txt})",
        })

    # Category 3: Technical Proximity (Identical for Both Tracks: 10 + 10 = 20 pts)
    sma_diff_txt = _fmt_score_raw_num(row.get("SMA_200_diff_pct"), suffix="%", signed=True)
    sma_ref_val = row.get("Target_SMA200") if pd.notna(row.get("Target_SMA200")) else row.get("SMA_200")
    sma_price_txt = _fmt_score_raw_num(sma_ref_val, prefix="$", decimals=2)
    items.append({
        "category": "TIMING",
        "category_label": "목표가 근접도",
        "label": "200일선 이격도",
        "score": round(_tp("sma_200_pts"), 2),
        "max_score": 10.0,
        "raw_text": f"{sma_diff_txt} ({sma_price_txt})",
        "rule_tip": f"현재 200일선 {sma_price_txt} · 이격도 -10% 이하 10점 · -10~0% 6~9.5점 · 0~+10% 1~5점 · +10% 초과 0점",
    })

    pct_b_txt = _fmt_score_raw_num(row.get("BB40_pct_b"), decimals=2)
    bb_ref_val = row.get("Target_BB40_Lower") if pd.notna(row.get("Target_BB40_Lower")) else row.get("BB40_lower")
    bb_low_txt = _fmt_score_raw_num(bb_ref_val, prefix="$", decimals=2)
    items.append({
        "category": "TIMING",
        "category_label": "목표가 근접도",
        "label": "볼린저(40,2) 하단",
        "score": round(_tp("bb40_pct_b_pts"), 2),
        "max_score": 10.0,
        "raw_text": f"%B {pct_b_txt} ({bb_low_txt})",
        "rule_tip": f"현재 볼린저(40,2) 하단 {bb_low_txt} · %B ≤0.00 10점 · 0~0.25 6~9.5점 · 0.25~0.50 2~5점 · 0.50 초과 0점",
    })

    scale_map = {"QUALITY": float(scale_q), "VALUATION": float(scale_v), "TIMING": float(scale_t)}
    target_map = {"QUALITY": target_q, "VALUATION": target_v, "TIMING": target_t}

    for it in items:
        raw_sc = float(it["score"])
        raw_mx = float(it["max_score"])
        sc_mult = scale_map.get(str(it.get("category", "")), 1.0)
        it["raw_score"] = raw_sc
        it["raw_max_score"] = raw_mx
        it["score"] = round(raw_sc * sc_mult, 2)
        it["max_score"] = round(raw_mx * sc_mult, 2)

    # Absorb any ±0.01 rounding residual into an item with headroom so breakdown sum == category & total score
    for cat_key, tgt_val in target_map.items():
        if tgt_val is None:
            continue
        cat_items = [it for it in items if it.get("category") == cat_key]
        if not cat_items:
            continue
        curr_cat_sum = round(sum(float(it["score"]) for it in cat_items), 2)
        diff = round(float(tgt_val) - curr_cat_sum, 2)
        if abs(diff) > 0.0 and abs(diff) <= 0.05:
            step = 0.01 if diff > 0 else -0.01
            rem = diff
            for cand_it in reversed(cat_items):
                if abs(rem) < 1e-6:
                    break
                cur_s = float(cand_it["score"])
                max_s = float(cand_it["max_score"])
                while abs(rem) >= 0.005:
                    nxt_s = round(cur_s + step, 2)
                    if 0.0 <= nxt_s <= max_s:
                        cur_s = nxt_s
                        cand_it["score"] = cur_s
                        rem = round(rem - step, 2)
                    else:
                        break

    return items


def generate_rule_based_commentary(
    row: pd.Series | dict[str, Any],
    rev_data: dict[str, Any] | None = None,
) -> str:
    """Generate a natural 0-second 2-sentence Korean rule-based summary for the stock detail header."""
    track = str(row.get("Track", "Standard"))
    is_warn = bool(row.get("Is_Earnings_Warning", False))
    sig = str(row.get("Action_Signal", "") or "")

    dd = _safe(row.get("High_52W_Drawdown_Pct"))
    if pd.isna(dd):
        dd = _safe(row.get("High_52W_DD_Pct"))
    sma_diff = _safe(row.get("SMA_200_diff_pct"))
    per_disc = _safe(row.get("PER_5Y_Discount_Pct"))
    pbr_disc = _safe(row.get("PBR_5Y_Discount_Pct"))
    curr_pe = _safe(row.get("Current_PER"))
    curr_pbr = _safe(row.get("Current_PBR"))
    fin_track_c = track == "Financial"
    per_cap_c = VALUATION_BASELINE_CAP_FIN_PER if fin_track_c else VALUATION_BASELINE_CAP_STD_PER

    # Sentence 1: Price position + Historical valuation posture
    if pd.notna(dd):
        if dd <= -20.0:
            dd_phrase = f"52주 고점 대비 {dd:.1f}% 깊은 조정을 겪으며"
        elif dd <= -10.0:
            dd_phrase = f"52주 고점 대비 {dd:.1f}% 조정을 받은 상태로"
        elif dd <= -4.0:
            dd_phrase = f"52주 고점 대비 {dd:.1f}% 소폭 눌린 자리에서"
        else:
            dd_phrase = f"52주 고점 부근({dd:+.1f}%)의 강세 흐름을 유지하며"
    else:
        dd_phrase = "현재 주가 흐름을 유지하며"

    if pd.notna(sma_diff):
        sma_phrase = f"200일선보다 {abs(sma_diff):.1f}% {'아래' if sma_diff < 0 else '위'}에 위치해 있습니다"
    else:
        sma_phrase = "장기 추세선 부근에서 거래 중입니다"

    val_bits: list[str] = []
    if pd.notna(curr_pe) and curr_pe > per_cap_c:
        val_bits.append(f"현재 PER({curr_pe:.1f}x)이 평가상한({int(per_cap_c)}x)을 초과한 고밸류 구간")
    elif pd.notna(per_disc):
        if per_disc >= 10.0:
            val_bits.append(f"5년 중앙값 PER보다 {per_disc:.1f}% 저렴한 할인 구간")
        elif per_disc > 0.0:
            val_bits.append(f"5년 중앙값 PER 대비 {per_disc:.1f}% 소폭 할인")
        elif per_disc <= -15.0:
            val_bits.append(f"5년 중앙값 PER보다 {abs(per_disc):.1f}% 높은 프리미엄 구간")
        else:
            val_bits.append("5년 중앙값 PER 부근의 적정 수준")
    if fin_track_c and pd.notna(curr_pbr) and curr_pbr > VALUATION_BASELINE_CAP_FIN_PBR:
        val_bits.append(f"PBR은 평가상한({VALUATION_BASELINE_CAP_FIN_PBR:g}x) 초과")
    elif fin_track_c and pd.notna(pbr_disc):
        if pbr_disc >= 8.0:
            val_bits.append(f"PBR은 {pbr_disc:.1f}% 할인")
        elif pbr_disc <= -10.0:
            val_bits.append(f"PBR은 {abs(pbr_disc):.1f}% 할증")

    if val_bits:
        sent1 = f"{dd_phrase} {sma_phrase} ({', '.join(val_bits)})."
    else:
        sent1 = f"{dd_phrase} {sma_phrase}."

    # Sentence 2: Earnings health / warning + Forward EPS outlook & 05 30d revision harmony
    if is_warn:
        reason = str(row.get("Warning_Reason", "") or "매출·마진·선행 EPS 동반 둔화")
        sent2 = f"다만 {reason}로 실적 하향 주의 신호가 켜져 있어 성급한 저점 매수보다 본업 회복 여부 확인이 우선입니다."
        return f"{sent1} {sent2}"

    roe = _safe(row.get("ROE_Pct"))
    om = _safe(row.get("Oper_Margin_Pct"))
    de = _safe(row.get("Debt_Eq"))
    nd_b = _safe(row.get("Net_Debt_B"))
    eps5 = _safe(row.get("EPS_Next_5Y_Pct"))
    fwd_g = _implied_fwd_eps_growth_pct(row)

    health_parts: list[str] = []
    if track == "Financial":
        if pd.notna(roe):
            health_parts.append(f"ROE {roe:.1f}%")
    else:
        if pd.notna(om):
            health_parts.append(f"영업이익률 {om:.1f}%")
        if pd.notna(nd_b) and nd_b <= 0:
            health_parts.append("순현금 구조")
        elif pd.notna(de):
            if de <= 0.6:
                health_parts.append(f"낮은 부채비율(D/E {de:.2f}x)")
            elif de >= 1.5:
                health_parts.append(f"다소 높은 부채비율(D/E {de:.2f}x)")
            else:
                health_parts.append(f"양호한 부채비율(D/E {de:.2f}x)")

    prefix_health = f"{', '.join(health_parts)} 등 기초 체력이 확인되며, " if health_parts else ""

    # Harmonize Sentence 2 with Section 05 30-day consensus divergence verdict when available
    if isinstance(rev_data, dict) and rev_data.get("available"):
        v30 = rev_data.get("verdict_30d") or {}
        v_tone = str(v30.get("tone", ""))
        v_code = str(v30.get("code", ""))
        de_30 = _safe(v30.get("delta_eps_pct"))
        de_disp = str(v30.get("delta_eps_display") or (f"{de_30:+.1f}%" if pd.notna(de_30) else "변동 확인"))

        if v_tone == "RED" or v_code in ("DOWN_WITH_CUTS", "ESTIMATE_LEADING_DROP"):
            lead = f"{', '.join(health_parts)} 등 기초 체력은 유지되나 " if health_parts else ""
            sent2 = f"{lead}전년 대비 이익 수준과 별개로 최근 30일 컨센서스 추정치가 하향({de_disp})되고 있어 하단 05 섹션의 실적 추이 점검이 필요합니다."
            return f"{sent1} {sent2}"
        if v_code == "SOLID_EST_PRICE_DIP" or v_tone == "GREEN":
            sent2 = f"{prefix_health}최근 주가 조정에도 내년 이익 추정치는 견조하게 유지({de_disp})되어 실적 훼손 없는 가격 눌림에 가깝습니다."
            return f"{sent1} {sent2}"
        if v_code == "PRICE_AHEAD_OF_EST" or v_tone == "ORANGE":
            sent2 = f"{prefix_health}최근 주가가 이익 추정치 변화({de_disp})보다 빠르게 앞서 올라 단기 추격 매수보다 목표 매수가 대기가 유리합니다."
            return f"{sent1} {sent2}"

    prefix_health_std = f"{', '.join(health_parts)} 등 기초 체력이 확인되며 " if health_parts else ""
    growth_val = eps5 if pd.notna(eps5) else fwd_g
    if pd.notna(growth_val):
        growth_phrase = f"향후 연평균 EPS {growth_val:+.1f}% 성장이 기대되어" if pd.notna(eps5) else f"선행 EPS {growth_val:+.1f}% 변동이 예상되어"
    else:
        growth_phrase = "실적 체력이 유지되고 있어"

    if "강력 분할매수" in sig:
        act_phrase = "거시 환경 허용 시 핵심 목표 매수가 분할 진입을 검토할 구간입니다."
    elif "1차 분할매수" in sig:
        act_phrase = "우량 주도주 눌림목 지지 구간으로 권장 예산의 절반 규모 1차 분할 진입을 검토할 자리입니다."
    elif "Top 5" in sig or (pd.notna(_safe(row.get("Fundamental_Score"))) and _safe(row.get("Fundamental_Score")) >= float(SIGNAL_THRESHOLDS["strong_buy_min_fundamental"])):
        trig = _safe(row.get("Mechanical_Buy_Trigger"))
        trig_txt = f"(${trig:,.2f})" if pd.notna(trig) else ""
        act_phrase = f"조급한 추격보다 목표 매수가{trig_txt}까지 인내하며 대기하는 전략이 유리합니다."
    else:
        act_phrase = "추가 밸류에이션 할인 또는 목표 매수가 근접 시까지 보유·관망이 적절합니다."

    sent2 = f"{prefix_health_std}{growth_phrase} {act_phrase}"
    return f"{sent1} {sent2}"


def score_universe(
    metrics_df: pd.DataFrame,
    custom_weights: dict[str, float] | None = None,
    macro_dash: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute 2-track 100-point scores, target entry prices, 2-tier buy signals, and 4-stage stock sell verdicts."""
    if metrics_df is None or metrics_df.empty:
        return pd.DataFrame()

    df = metrics_df.copy()
    if "SMA_200" in df.columns:
        df["Target_SMA200"] = pd.to_numeric(df["SMA_200"], errors="coerce").round(2)
    if "BB40_lower" in df.columns:
        df["Target_BB40_Lower"] = pd.to_numeric(df["BB40_lower"], errors="coerce").round(2)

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
    eff_q_max = round(w_cfg["quality"] / w_sum * 100.0, 2)
    eff_v_max = round(w_cfg["valuation"] / w_sum * 100.0, 2)
    eff_t_max = round(100.0 - eff_q_max - eff_v_max, 2)
    is_custom_weights = bool(
        abs(eff_q_max - 40.0) >= 0.05
        or abs(eff_v_max - 40.0) >= 0.05
        or abs(eff_t_max - 20.0) >= 0.05
    )
    scale_q = eff_q_max / 40.0
    scale_v = eff_v_max / 40.0
    scale_t = eff_t_max / 20.0

    quality_raw_scores: list[float] = []
    valuation_raw_scores: list[float] = []
    timing_raw_scores: list[float] = []
    quality_scores: list[float] = []
    valuation_scores: list[float] = []
    timing_scores: list[float] = []
    fundamental_scores: list[float] = []
    total_scores: list[float] = []
    tracks: list[str] = []
    warnings: list[bool] = []
    warning_reasons: list[str] = []
    val_regimes: list[str] = []
    val_regime_labels: list[str] = []
    val_regime_tones: list[str] = []
    val_regime_reasons: list[str] = []
    eff_per_5y_discs: list[float] = []
    eff_per_1y_discs: list[float] = []
    eff_ev_5y_discs: list[float] = []
    eff_pbr_5y_discs: list[float] = []
    eff_pbr_1y_discs: list[float] = []
    extreme_mult_flags: list[bool] = []
    breakdowns: list[dict[str, Any]] = []
    score_breakdowns: list[list[dict[str, Any]]] = []

    for _, row in df.iterrows():
        fin_track = is_financial_track(
            str(row.get("Ticker", "")),
            str(row.get("Sector", "")),
            str(row.get("Industry", "")),
        )
        tracks.append("Financial" if fin_track else "Standard")

        sec_gm_med = np.nan
        sec_om_med = np.nan
        if fin_track:
            q_raw, q_parts = _score_quality_financial(row)
        else:
            sec = str(row.get("Sector", ""))
            sec_gm_med = sector_gm_medians.get(sec, np.nan)
            sec_om_med = sector_om_medians.get(sec, np.nan)
            q_raw, q_parts = _score_quality_standard(
                row,
                sector_gm_med=sec_gm_med,
                sector_om_med=sec_om_med,
            )

        eff_d = compute_effective_valuation_discounts(row, fin_track=fin_track)
        is_ext_mult = is_extreme_high_multiple(row, fin_track=fin_track)
        eff_per_5y_discs.append(eff_d["Effective_PER_5Y_Discount_Pct"])
        eff_per_1y_discs.append(eff_d["Effective_PER_1Y_Discount_Pct"])
        eff_ev_5y_discs.append(eff_d["Effective_EV_EBITDA_5Y_Discount_Pct"])
        eff_pbr_5y_discs.append(eff_d["Effective_PBR_5Y_Discount_Pct"])
        eff_pbr_1y_discs.append(eff_d["Effective_PBR_1Y_Discount_Pct"])
        extreme_mult_flags.append(is_ext_mult)

        is_warn, warn_msg = _check_earnings_downtrend_warning(row, fin_track=fin_track)
        reg_info = evaluate_valuation_regime(
            row=row,
            q_raw=q_raw,
            fin_track=fin_track,
            is_earnings_warning=is_warn,
        )
        v_regime = str(reg_info["regime"])

        if fin_track:
            v_raw, v_parts = _score_valuation_financial(row, valuation_regime=v_regime, eff_discounts=eff_d)
        else:
            v_raw, v_parts = _score_valuation_standard(row, valuation_regime=v_regime, eff_discounts=eff_d)

        t_raw, t_parts = _score_technical_timing(row)

        fund_raw = round(q_raw + v_raw, 2)  # Invariant base 80-point scale used for >=55/80 signal threshold
        q_scaled = round(q_raw * scale_q, 2)
        v_scaled = round(v_raw * scale_v, 2)
        t_scaled = round(t_raw * scale_t, 2)
        weighted_total = round(q_scaled + v_scaled + t_scaled, 2)

        quality_raw_scores.append(q_raw)
        valuation_raw_scores.append(v_raw)
        timing_raw_scores.append(t_raw)
        quality_scores.append(q_scaled)
        valuation_scores.append(v_scaled)
        timing_scores.append(t_scaled)
        fundamental_scores.append(fund_raw)
        total_scores.append(weighted_total)
        warnings.append(is_warn)
        warning_reasons.append(warn_msg)
        val_regimes.append(v_regime)
        val_regime_labels.append(str(reg_info["label"]))
        val_regime_tones.append(str(reg_info["tone"]))
        val_regime_reasons.append(str(reg_info["reason"]))
        breakdowns.append({"quality": q_parts, "valuation": v_parts, "timing": t_parts})
        score_breakdowns.append(
            build_score_breakdown(
                row=row,
                fin_track=fin_track,
                q_parts=q_parts,
                v_parts=v_parts,
                t_parts=t_parts,
                sector_gm_med=sec_gm_med,
                sector_om_med=sec_om_med,
                scale_q=scale_q,
                scale_v=scale_v,
                scale_t=scale_t,
                target_q=q_scaled,
                target_v=v_scaled,
                target_t=t_scaled,
                valuation_regime=v_regime,
            )
        )

    df["Track"] = tracks
    df["Quality_Raw"] = quality_raw_scores
    df["Valuation_Raw"] = valuation_raw_scores
    df["Timing_Raw"] = timing_raw_scores
    df["Quality_Score"] = quality_scores
    df["Valuation_Score"] = valuation_scores
    df["Timing_Score"] = timing_scores
    df["Quality_Max"] = eff_q_max
    df["Valuation_Max"] = eff_v_max
    df["Timing_Max"] = eff_t_max
    df["Is_Custom_Weights"] = is_custom_weights
    df["Fundamental_Score"] = fundamental_scores
    df["Total_Score"] = total_scores
    df["Is_Earnings_Warning"] = warnings
    df["Warning_Reason"] = warning_reasons
    df["Valuation_Regime"] = val_regimes
    df["Valuation_Regime_Label"] = val_regime_labels
    df["Valuation_Regime_Tone"] = val_regime_tones
    df["Valuation_Regime_Reason"] = val_regime_reasons
    df["Effective_PER_5Y_Discount_Pct"] = eff_per_5y_discs
    df["Effective_PER_1Y_Discount_Pct"] = eff_per_1y_discs
    df["Effective_EV_EBITDA_5Y_Discount_Pct"] = eff_ev_5y_discs
    df["Effective_PBR_5Y_Discount_Pct"] = eff_pbr_5y_discs
    df["Effective_PBR_1Y_Discount_Pct"] = eff_pbr_1y_discs
    df["Is_Extreme_Multiple"] = extreme_mult_flags
    df["Score_Details"] = breakdowns
    df["Score_Breakdown"] = score_breakdowns

    # Mechanical Target Entry Prices (SMA 200, BB(40,2) Lower Band, and Strict Dual-Condition Trigger)
    df["Target_SMA200"] = df["SMA_200"].round(2)
    df["Target_BB40_Lower"] = df["BB40_lower"].round(2)
    df["Mechanical_Buy_Trigger"] = df[["Target_SMA200", "Target_BB40_Lower"]].min(axis=1).round(2)
    df["Distance_To_Trigger_Pct"] = np.where(
        (df["Close"] > 0) & (df["Mechanical_Buy_Trigger"] > 0),
        ((df["Mechanical_Buy_Trigger"] / df["Close"]) - 1.0) * 100.0,
        np.nan,
    ).round(2)

    # Action Signal Classification (2-Tier Buy: STRONG_BUY + FIRST_BUY, plus WATCHLIST_TOP5)
    min_fund = float(SIGNAL_THRESHOLDS["strong_buy_min_fundamental"])           # 55.0 / 80
    max_pct_b = float(SIGNAL_THRESHOLDS["strong_buy_max_pct_b"])                # 0.20
    reb_sma_max = float(SIGNAL_THRESHOLDS["strong_buy_rebound_sma200_max"])     # -8.0
    reb_dd_max = float(SIGNAL_THRESHOLDS["strong_buy_rebound_dd52w_max"])       # -25.0
    reb_pct_b_max = float(SIGNAL_THRESHOLDS["strong_buy_rebound_max_pct_b"])    # 0.45

    first_min_fund = float(SIGNAL_THRESHOLDS["first_buy_min_fundamental"])      # 60.0 / 80
    first_sma_min = float(SIGNAL_THRESHOLDS["first_buy_sma200_min"])            # -3.0
    first_sma_max = float(SIGNAL_THRESHOLDS["first_buy_sma200_max"])            # +4.0
    first_bb20_max = float(SIGNAL_THRESHOLDS["first_buy_max_bb20_pct_b"])       # 0.20
    top_n = int(SIGNAL_THRESHOLDS["watchlist_top_n"])                           # 5

    signals = pd.Series(ACTION_SIGNAL_LABELS["HOLD"], index=df.index, dtype="object")

    warn_mask = df["Is_Earnings_Warning"].fillna(False).astype(bool)
    extreme_mask = df["Is_Extreme_Multiple"].fillna(False).astype(bool)
    signals.loc[warn_mask] = ACTION_SIGNAL_LABELS["WARNING"]

    sma_diff_s = pd.to_numeric(df["SMA_200_diff_pct"], errors="coerce") if "SMA_200_diff_pct" in df.columns else pd.Series(np.nan, index=df.index)
    bb40_s = pd.to_numeric(df["BB40_pct_b"], errors="coerce") if "BB40_pct_b" in df.columns else pd.Series(np.nan, index=df.index)
    bb20_s = pd.to_numeric(df["BB20_pct_b"], errors="coerce") if "BB20_pct_b" in df.columns else pd.Series(np.nan, index=df.index)
    dd52_col = "High_52W_Drawdown_Pct" if "High_52W_Drawdown_Pct" in df.columns else ("High_52W_DD_Pct" if "High_52W_DD_Pct" in df.columns else None)
    dd52_s = pd.to_numeric(df[dd52_col], errors="coerce") if dd52_col else pd.Series(np.nan, index=df.index)
    below_sma200_mask = ((df["Close"] < df["SMA_200"]) if {"Close", "SMA_200"}.issubset(df.columns) else pd.Series(False, index=df.index)) | (sma_diff_s < 0.0)

    rebound_confirmed_mask = pd.Series([_is_short_chart_rebound_confirmed(r) for _, r in df.iterrows()], index=df.index, dtype=bool)
    falling_wait_mask = pd.Series([_is_short_chart_falling_wait(r) for _, r in df.iterrows()], index=df.index, dtype=bool)
    overvalued_hot_mask = pd.Series([_is_overvalued_hot_candidate(r) for _, r in df.iterrows()], index=df.index, dtype=bool)

    eps_rev30_s = pd.to_numeric(df["EPS_Rev_30D_Pct"], errors="coerce") if "EPS_Rev_30D_Pct" in df.columns else pd.Series(np.nan, index=df.index)
    eps_rev90_s = pd.to_numeric(df["EPS_Rev_90D_Pct"], errors="coerce") if "EPS_Rev_90D_Pct" in df.columns else pd.Series(np.nan, index=df.index)
    severe_eps_cut_mask = (eps_rev30_s <= -5.0).fillna(False) | (eps_rev90_s <= -5.0).fillna(False)

    # 1) STRONG_BUY (`강력 분할매수 — 핵심 매수 구간`): Path 1 (BB40 <= 0.20 below SMA200) OR Path 2 (Deep pullback + Rebound confirmed)
    sb_path1 = below_sma200_mask & (bb40_s <= max_pct_b)
    sb_path2 = (
        ((sma_diff_s <= reb_sma_max) | (dd52_s <= reb_dd_max))
        & (bb40_s <= reb_pct_b_max)
        & rebound_confirmed_mask
        & (~severe_eps_cut_mask)
    )
    strong_buy_mask = (
        (~warn_mask)
        & (~extreme_mask)
        & (df["Fundamental_Score"] >= min_fund)
        & (sb_path1 | sb_path2)
    )
    signals.loc[strong_buy_mask] = ACTION_SIGNAL_LABELS["STRONG_BUY"]

    # 2) FIRST_BUY (`1차 분할매수 — 우량 주도주 눌림목`): Fundamental >= 60, SMA200 support [-3%, +4%] or BB20 <= 0.20, not falling
    first_buy_zone = ((sma_diff_s >= first_sma_min) & (sma_diff_s <= first_sma_max)) | (bb20_s <= first_bb20_max)
    first_buy_mask = (
        (~warn_mask)
        & (~extreme_mask)
        & (~strong_buy_mask)
        & (~overvalued_hot_mask)
        & (df["Fundamental_Score"] >= first_min_fund)
        & first_buy_zone
        & (~falling_wait_mask)
    )
    signals.loc[first_buy_mask] = ACTION_SIGNAL_LABELS["FIRST_BUY"]

    # 3) Top 5 Watchlist among non-warning, non-extreme-multiple quality stocks (Fundamental_Score >= 55) not yet in STRONG_BUY / FIRST_BUY
    watch_candidates = df.loc[
        (~warn_mask)
        & (~extreme_mask)
        & (~strong_buy_mask)
        & (~first_buy_mask)
        & (df["Fundamental_Score"] >= min_fund)
    ].sort_values(
        by=["Fundamental_Score", "Total_Score"],
        ascending=[False, False],
    )
    top_watch_idx = watch_candidates.head(top_n).index
    signals.loc[top_watch_idx] = ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]

    df["Action_Signal"] = signals
    df["Bento_Bucket"] = [classify_bento_bucket(r) for _, r in df.iterrows()]

    # 4) Individual Stock 4-Stage Hold/Sell Signal Verdict
    sell_verdicts = [evaluate_stock_sell_signal(r, macro_dash=macro_dash) for _, r in df.iterrows()]
    df["Sell_Signal_Code"] = [sv["Sell_Signal_Code"] for sv in sell_verdicts]
    df["Sell_Signal_Label"] = [sv["Sell_Signal_Label"] for sv in sell_verdicts]
    df["Sell_Pct_Guide"] = [sv["Sell_Pct_Guide"] for sv in sell_verdicts]
    df["Sell_Reason"] = [sv["Sell_Reason"] for sv in sell_verdicts]
    df["Sell_Signal_Tone"] = [sv["Sell_Signal_Tone"] for sv in sell_verdicts]

    df = df.sort_values(by=["Total_Score", "Fundamental_Score"], ascending=[False, False]).reset_index(drop=True)
    df["Rank"] = np.arange(1, len(df) + 1)
    return df


# ---------------------------------------------------------------------------
# Phase 3-3: Sector Concentration Detection & Diversified Top 5 Selection
# ---------------------------------------------------------------------------
def detect_sector_concentration(
    cards_df: pd.DataFrame | None,
    min_total: int = 3,
    min_same_sector: int = 3,
) -> dict[str, Any]:
    """Check if `>= min_same_sector` displayed cards share a single `Sector` (when `len >= min_total`)."""
    total_n = int(len(cards_df)) if isinstance(cards_df, pd.DataFrame) else 0
    empty_res: dict[str, Any] = {
        "is_concentrated": False,
        "sector": "",
        "count": 0,
        "total": total_n,
        "badge_text": "",
    }
    if cards_df is None or cards_df.empty or total_n < min_total or "Sector" not in cards_df.columns:
        return empty_res

    sec_series = cards_df["Sector"].fillna("Unknown").astype(str).str.strip()
    sec_series = sec_series[sec_series != ""]
    if sec_series.empty:
        return empty_res

    vc = sec_series.value_counts()
    top_sector = str(vc.index[0])
    top_count = int(vc.iloc[0])
    if top_count < min_same_sector:
        return empty_res

    return {
        "is_concentrated": True,
        "sector": top_sector,
        "count": top_count,
        "total": total_n,
        "badge_text": f"섹터 편중 알림 · {top_sector} {top_count}/{total_n}종목",
    }


def select_top_watchlist_stocks(
    scored_df: pd.DataFrame | None,
    top_n: int = 5,
    diversify_sectors: bool = False,
    max_per_sector: int = 2,
) -> pd.DataFrame:
    """Select Top 5 target-waiting undervalued quality stocks, optionally enforcing `<= max_per_sector` per Sector."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    extreme_m = (
        scored_df["Is_Extreme_Multiple"].fillna(False).astype(bool)
        if "Is_Extreme_Multiple" in scored_df.columns
        else pd.Series([is_extreme_high_multiple(r) for _, r in scored_df.iterrows()], index=scored_df.index, dtype=bool)
    )

    sort_cols = [c for c in ("Fundamental_Score", "Total_Score") if c in scored_df.columns]
    if not diversify_sectors:
        if "Action_Signal" in scored_df.columns:
            sub = scored_df[(scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WATCHLIST_TOP5"]) & (~extreme_m)].copy()
            if sort_cols:
                sub = sub.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
            return sub.head(top_n).copy()
        warn_m = scored_df["Is_Earnings_Warning"].fillna(False).astype(bool) if "Is_Earnings_Warning" in scored_df.columns else pd.Series(False, index=scored_df.index)
        sub = scored_df.loc[(~warn_m) & (~extreme_m)].copy()
        if sort_cols:
            sub = sub.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
        return sub.head(top_n).copy()

    # Diversified mode (`diversify_sectors=True`):
    # Candidate pool: Fundamental_Score >= 55, excluding earnings warnings (VALUE_TRAP), extreme multiples, and already-triggered STRONG_BUY
    min_fund = float(SIGNAL_THRESHOLDS["strong_buy_min_fundamental"])
    warn_mask = (
        scored_df["Is_Earnings_Warning"].fillna(False).astype(bool)
        if "Is_Earnings_Warning" in scored_df.columns
        else pd.Series(False, index=scored_df.index)
    )
    if "Action_Signal" in scored_df.columns:
        warn_mask = warn_mask | (scored_df["Action_Signal"] == ACTION_SIGNAL_LABELS["WARNING"])
        sb_mask = scored_df["Action_Signal"].isin(
            [ACTION_SIGNAL_LABELS["STRONG_BUY"], ACTION_SIGNAL_LABELS["FIRST_BUY"]]
        )
    else:
        sb_mask = pd.Series(False, index=scored_df.index)

    fund_vals = pd.to_numeric(scored_df["Fundamental_Score"], errors="coerce")
    pool = scored_df.loc[(~warn_mask) & (~extreme_m) & (~sb_mask) & (fund_vals >= min_fund)].copy()
    if sort_cols:
        pool = pool.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))

    picked_indices: list[Any] = []
    sector_counts: dict[str, int] = {}
    for idx, r in pool.iterrows():
        sec = str(r.get("Sector") or "Unknown").strip() or "Unknown"
        if sector_counts.get(sec, 0) >= max_per_sector:
            continue
        picked_indices.append(idx)
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if len(picked_indices) >= top_n:
            break

    return pool.loc[picked_indices].copy()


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
