"""
UpliftLens — Business Impact Simulation
=========================================
Translates predicted uplift scores into concrete business outcomes:
- Given a campaign budget → optimal targeting size
- Incremental conversions captured
- Campaign spend efficiency vs. naive targeting
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

log = logging.getLogger(__name__)


def simulate_campaign(
    uplift_scores: np.ndarray,
    y_true: np.ndarray,
    treatment: np.ndarray,
    cost_per_contact: float = 1.0,
    value_per_conversion: float = 10.0,
    budget: Optional[float] = None,
    targeting_fractions: Optional[list] = None,
) -> pd.DataFrame:
    """
    Simulate business outcomes at different targeting levels.

    For each targeting fraction (0% to 100%):
    - Rank customers by predicted uplift (descending)
    - Estimate incremental conversions
    - Compute spend, revenue, ROI

    Parameters
    ----------
    uplift_scores : np.ndarray - Predicted uplift per customer
    y_true : np.ndarray - Observed outcomes (for calibration)
    treatment : np.ndarray - Treatment indicators
    cost_per_contact : float - Marketing cost per contacted customer ($)
    value_per_conversion : float - Revenue per incremental conversion ($)
    budget : float, optional - If set, find the optimal targeting size within budget
    targeting_fractions : list, optional - Fractions to evaluate (default: 0.01 to 1.0)

    Returns
    -------
    DataFrame with simulation results at each targeting level
    """
    from src.evaluation.auuc import cumulative_gain_curve

    if targeting_fractions is None:
        targeting_fractions = np.linspace(0.01, 1.0, 100)

    n = len(uplift_scores)
    fracs, pct_captured, incr_conversions = cumulative_gain_curve(
        y_true, treatment, uplift_scores, n_bins=100
    )

    # Interpolate to targeting_fractions
    from numpy import interp
    pct_cap_interp = interp(targeting_fractions, fracs, pct_captured)
    incr_conv_interp = interp(targeting_fractions, fracs, incr_conversions)

    # Total incremental conversions if all targeted
    total_incremental = incr_conversions[-1]

    rows = []
    for frac, pct_cap, incr_conv in zip(targeting_fractions, pct_cap_interp, incr_conv_interp):
        n_targeted = int(frac * n)
        spend = n_targeted * cost_per_contact
        revenue = incr_conv * value_per_conversion
        roi = (revenue - spend) / max(spend, 1) * 100
        spend_efficiency = pct_cap / (frac * 100 + 1e-10)  # pct conversions per pct spend

        rows.append({
            "targeting_fraction": frac,
            "n_targeted": n_targeted,
            "spend": spend,
            "incremental_conversions": max(incr_conv, 0),
            "pct_incremental_captured": pct_cap,
            "revenue": max(revenue, 0),
            "profit": max(revenue - spend, -spend),
            "roi_pct": roi,
            "spend_efficiency": spend_efficiency,
        })

    df_sim = pd.DataFrame(rows)

    # Find optimal targeting fraction (max profit)
    best_idx = df_sim["profit"].idxmax()
    best_row = df_sim.loc[best_idx]

    # Naive: target everyone equally (random score)
    naive_spend = n * cost_per_contact
    naive_incremental = total_incremental  # same total but requires 100% spend
    naive_roi = (naive_incremental * value_per_conversion - naive_spend) / max(naive_spend, 1) * 100

    log.info("=" * 60)
    log.info("Business Impact Simulation")
    log.info("=" * 60)
    log.info(f"Total customers:          {n:,}")
    log.info(f"Total incremental convs:  {total_incremental:.1f}")
    log.info(f"Cost per contact:         ${cost_per_contact:.2f}")
    log.info(f"Value per conversion:     ${value_per_conversion:.2f}")
    log.info("-" * 60)
    log.info(f"Optimal targeting:        {best_row['targeting_fraction']:.0%} of customers")
    log.info(f"  Customers targeted:     {best_row['n_targeted']:,}")
    log.info(f"  Incremental conversions:{best_row['incremental_conversions']:.1f}")
    log.info(f"  % conversions captured: {best_row['pct_incremental_captured']:.1f}%")
    log.info(f"  Spend:                  ${best_row['spend']:,.0f}")
    log.info(f"  Revenue:                ${best_row['revenue']:,.0f}")
    log.info(f"  ROI:                    {best_row['roi_pct']:.1f}%")
    log.info("-" * 60)
    log.info(f"Naive (target all):       ROI = {naive_roi:.1f}%")
    spend_saved = (1 - best_row['targeting_fraction']) * 100
    log.info(f"Spend saved vs. naive:    {spend_saved:.1f}%")
    log.info("=" * 60)

    return df_sim


def optimal_budget_targeting(
    df_sim: pd.DataFrame,
    budget: float,
    cost_per_contact: float = 1.0,
) -> dict:
    """
    Given a fixed budget, find the best targeting strategy.

    Returns the simulation row closest to (but not exceeding) the budget.
    """
    affordable = df_sim[df_sim["spend"] <= budget]
    if affordable.empty:
        return {"error": f"Budget ${budget:,.0f} too small to target even 1% of customers."}

    best = affordable.loc[affordable["profit"].idxmax()]
    return best.to_dict()


def efficiency_report(
    df_sim: pd.DataFrame,
    uplift_threshold_fracs: list = (0.1, 0.2, 0.3, 0.4, 0.5),
) -> pd.DataFrame:
    """
    Print a clean efficiency comparison table at key targeting thresholds.

    Shows: % targeted → % conversions captured → spend saved
    """
    rows = []
    for frac in uplift_threshold_fracs:
        close = df_sim.iloc[(df_sim["targeting_fraction"] - frac).abs().argsort()[:1]]
        r = close.iloc[0]
        rows.append({
            "% population targeted": f"{r['targeting_fraction']:.0%}",
            "incremental conversions": f"{r['incremental_conversions']:.0f}",
            "% conversions captured": f"{r['pct_incremental_captured']:.1f}%",
            "spend vs. targeting all": f"{r['targeting_fraction']:.0%} of full budget",
            "ROI": f"{r['roi_pct']:.1f}%",
        })
    return pd.DataFrame(rows)
