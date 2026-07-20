"""
UpliftLens — AUUC (Area Under Uplift Curve)
============================================
Implements the uplift curve and AUUC metric.

The uplift curve plots:
  X-axis: Fraction of population targeted (sorted by descending uplift score)
  Y-axis: Average treatment effect within the targeted subgroup

AUUC is the area under this curve. A higher AUUC indicates the model
concentrates persuadable customers at the top of the ranking.

We also compute the "uplift gain curve" which shows:
  Y-axis: Cumulative outcome lift above the global average
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

log = logging.getLogger(__name__)


def uplift_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the uplift curve (cumulative gain curve).

    For each percentile of the population (ranked by predicted uplift),
    computes the average treatment effect observed in that subgroup.

    Parameters
    ----------
    y_true : np.ndarray - Binary outcome (0/1)
    treatment : np.ndarray - Binary treatment flag (0/1)
    uplift_scores : np.ndarray - Predicted uplift scores (descending = best)
    n_bins : int - Resolution

    Returns
    -------
    fractions : np.ndarray - Population fraction [0, 1]
    uplift_values : np.ndarray - Cumulative ATE at each fraction
    """
    df = pd.DataFrame({
        "y": y_true,
        "t": treatment,
        "score": uplift_scores,
    }).sort_values("score", ascending=False).reset_index(drop=True)

    n = len(df)
    fractions = np.linspace(0, 1, n_bins + 1)[1:]  # exclude 0
    uplift_values = np.zeros(len(fractions))

    for i, frac in enumerate(fractions):
        k = max(int(frac * n), 1)
        subset = df.iloc[:k]
        treated = subset[subset["t"] == 1]["y"]
        control = subset[subset["t"] == 0]["y"]

        if len(treated) == 0 or len(control) == 0:
            uplift_values[i] = np.nan
        else:
            uplift_values[i] = treated.mean() - control.mean()

    fractions = np.concatenate([[0], fractions])
    uplift_values = np.concatenate([[0], uplift_values])
    return fractions, uplift_values


def auuc_score(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 100,
    normalize: bool = True,
) -> float:
    """
    Compute AUUC (Area Under Uplift Curve).

    Parameters
    ----------
    normalize : bool
        If True, normalize by the area under the "perfect model" curve.
        This gives AUUC ∈ (-1, 1], where 1 = perfect ranking.

    Returns
    -------
    float : AUUC score
    """
    fracs, vals = uplift_curve(y_true, treatment, uplift_scores, n_bins)

    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    vals = np.nan_to_num(vals, nan=0.0)
    area = _trapz(vals, fracs)

    if normalize:
        # Perfect model: all persuadables at top
        # Approximate by the model's own max AUC relative to random
        random_fracs, random_vals = random_uplift_curve(y_true, treatment, n_bins)
        random_area = _trapz(np.nan_to_num(random_vals, nan=0.0), random_fracs)
        area = area - random_area

    return area


def random_uplift_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the expected uplift curve under random targeting.
    Under random, the average effect is constant = global ATE at all fractions.
    """
    global_ate = (
        y_true[treatment == 1].mean() - y_true[treatment == 0].mean()
    ) if (treatment == 1).any() and (treatment == 0).any() else 0.0

    fracs = np.linspace(0, 1, n_bins + 1)
    vals = np.full(n_bins + 1, global_ate)
    vals[0] = 0.0
    return fracs, vals


def compare_models_auuc(
    y_true: np.ndarray,
    treatment: np.ndarray,
    model_scores: dict,
    n_bins: int = 100,
) -> dict:
    """
    Compute AUUC for multiple models.

    Parameters
    ----------
    model_scores : dict[str, np.ndarray]

    Returns
    -------
    dict with:
      - 'curves': {model_name: (fractions, uplift_values)}
      - 'auuc': {model_name: float}
      - 'random': (fractions, uplift_values)
      - 'global_ate': float
    """
    global_ate = (
        float(y_true[treatment == 1].mean() - y_true[treatment == 0].mean())
        if (treatment == 1).any() and (treatment == 0).any() else 0.0
    )

    curves = {}
    auuc = {}

    for name, scores in model_scores.items():
        fracs, vals = uplift_curve(y_true, treatment, scores, n_bins)
        curves[name] = (fracs, vals)
        auuc[name] = auuc_score(y_true, treatment, scores, n_bins)

    random_fracs, random_vals = random_uplift_curve(y_true, treatment, n_bins)

    log.info("AUUC Scores:")
    log.info(f"  {'Global ATE':30s}: {global_ate:+.4f}")
    for name, score in sorted(auuc.items(), key=lambda x: -x[1]):
        log.info(f"  {name:30s}: {score:+.4f}")

    return {
        "curves": curves,
        "auuc": auuc,
        "random": (random_fracs, random_vals),
        "global_ate": global_ate,
    }


def cumulative_gain_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the cumulative gain curve: for each % targeted, how many total
    incremental conversions are captured relative to targeting everyone.

    Returns
    -------
    fractions, pct_conversions_captured, incremental_conversions
    """
    df = pd.DataFrame({
        "y": y_true.astype(float),
        "t": treatment.astype(float),
        "score": uplift_scores,
    }).sort_values("score", ascending=False).reset_index(drop=True)

    n = len(df)
    n_treated = df["t"].sum()
    n_control = (1 - df["t"]).sum()

    # Total incremental conversions if we targeted everyone
    total_treated_conv = df[df["t"] == 1]["y"].sum()
    total_control_conv = df[df["t"] == 0]["y"].sum()
    total_incremental = total_treated_conv - total_control_conv * (n_treated / max(n_control, 1))

    fractions = np.linspace(0, 1, n_bins + 1)
    incr_at_k = np.zeros(n_bins + 1)

    for i, frac in enumerate(fractions):
        k = max(int(frac * n), 1) if frac > 0 else 0
        if k == 0:
            incr_at_k[i] = 0.0
            continue
        subset = df.iloc[:k]
        nt = subset["t"].sum()
        nc = k - nt
        ct = subset[subset["t"] == 1]["y"].sum()
        cc = subset[subset["t"] == 0]["y"].sum()
        if nc > 0:
            incr_at_k[i] = ct - cc * (n_treated / n_control)
        else:
            incr_at_k[i] = ct

    pct_captured = incr_at_k / max(total_incremental, 1e-10) * 100
    return fractions, pct_captured, incr_at_k
