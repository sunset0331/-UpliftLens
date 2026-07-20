"""
UpliftLens — Qini Curve & Coefficient
======================================
Implements the Qini curve and Qini coefficient for evaluating uplift models.

The Qini curve plots:
  X-axis: Fraction of population targeted (sorted by descending predicted uplift)
  Y-axis: Cumulative incremental conversions (treated conversions - expected
          control conversions if same fraction treated)

The Qini coefficient is the area between the model curve and the random
targeting diagonal, normalized by the total possible area (the "perfect model").

Reference: Radcliffe (2007). "Using control groups to target on predicted lift:
           Building and assessing uplift models."
"""

import numpy as np
import pandas as pd
from typing import Optional
import logging

log = logging.getLogger(__name__)


def qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the Qini curve.

    Parameters
    ----------
    y_true : np.ndarray
        Binary outcome (0/1).
    treatment : np.ndarray
        Binary treatment flag (0=control, 1=treated).
    uplift_scores : np.ndarray
        Predicted uplift scores (higher = more likely to be persuadable).
    n_bins : int
        Number of percentile points to compute.

    Returns
    -------
    fractions : np.ndarray
        Cumulative fraction of population targeted [0, 1].
    qini_values : np.ndarray
        Cumulative incremental conversions at each fraction.
    """
    df = pd.DataFrame({
        "y": y_true,
        "t": treatment,
        "score": uplift_scores,
    }).sort_values("score", ascending=False).reset_index(drop=True)

    n = len(df)
    n_treated_total = df["t"].sum()
    n_control_total = (1 - df["t"]).sum()

    fractions = np.linspace(0, 1, n_bins + 1)
    qini_values = np.zeros(n_bins + 1)

    for i, frac in enumerate(fractions):
        k = max(int(frac * n), 1) if frac > 0 else 0
        if k == 0:
            qini_values[i] = 0.0
            continue
        subset = df.iloc[:k]
        n_t = subset["t"].sum()
        n_c = k - n_t

        conversions_treated = subset[subset["t"] == 1]["y"].sum()
        conversions_control = subset[subset["t"] == 0]["y"].sum()

        # Qini metric: treated conversions - expected control conversions
        # (scaled by the proportion of treated in the full set)
        if n_control_total > 0:
            qini_values[i] = (
                conversions_treated
                - conversions_control * (n_treated_total / n_control_total)
            )
        else:
            qini_values[i] = conversions_treated

    return fractions, qini_values


def random_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the random targeting Qini curve (diagonal baseline).

    Returns the expected Qini under random assignment of scores.
    """
    n = len(y_true)
    n_treated_total = treatment.sum()
    n_control_total = (1 - treatment).sum()
    total_incremental = (
        y_true[treatment == 1].sum()
        - y_true[treatment == 0].sum() * (n_treated_total / max(n_control_total, 1))
    )
    fractions = np.linspace(0, 1, n_bins + 1)
    qini_values = fractions * total_incremental
    return fractions, qini_values


def qini_coefficient(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 100,
) -> float:
    """
    Compute the Qini coefficient (area between model and random curves).

    A positive value means the model beats random targeting.
    Normalized by the number of bins for comparability.

    Returns
    -------
    float : Qini coefficient
    """
    fracs, model_qini = qini_curve(y_true, treatment, uplift_scores, n_bins)
    _, random_qini = random_qini_curve(y_true, treatment, n_bins)

    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    area_model = _trapz(model_qini, fracs)
    area_random = _trapz(random_qini, fracs)

    return area_model - area_random


def naive_response_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
    response_scores: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Qini curve for naive response-model targeting (ignores treatment heterogeneity).
    Used as a baseline comparison.
    """
    return qini_curve(y_true, treatment, response_scores, n_bins)


def compare_models_qini(
    y_true: np.ndarray,
    treatment: np.ndarray,
    model_scores: dict,
    n_bins: int = 100,
) -> dict:
    """
    Compute Qini curves and coefficients for multiple models.

    Parameters
    ----------
    model_scores : dict[str, np.ndarray]
        Mapping from model name to uplift score array.

    Returns
    -------
    dict with:
      - 'curves': {model_name: (fractions, qini_values)}
      - 'coefficients': {model_name: float}
      - 'random': (fractions, qini_values)
    """
    curves = {}
    coefficients = {}

    for name, scores in model_scores.items():
        fracs, vals = qini_curve(y_true, treatment, scores, n_bins)
        curves[name] = (fracs, vals)
        coefficients[name] = qini_coefficient(y_true, treatment, scores, n_bins)

    random_fracs, random_vals = random_qini_curve(y_true, treatment, n_bins)

    log.info("Qini Coefficients:")
    for name, coef in sorted(coefficients.items(), key=lambda x: -x[1]):
        log.info(f"  {name:30s}: {coef:+.4f}")

    return {
        "curves": curves,
        "coefficients": coefficients,
        "random": (random_fracs, random_vals),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.etl.bootstrap_data import generate_synthetic
    from src.models.t_learner import run_t_learner

    logging.basicConfig(level=logging.INFO)
    df = generate_synthetic(10_000)
    model, uplift = run_t_learner(df, save=False)

    coef = qini_coefficient(df["conversion"].values, df["treatment"].values, uplift)
    print(f"Qini coefficient (T-Learner): {coef:.4f}")
