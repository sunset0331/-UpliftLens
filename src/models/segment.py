"""
UpliftLens — Customer Segmentation
====================================
Assigns customers to the 4 classic uplift quadrants:

    ┌───────────────────────┬─────────────────────────────┐
    │  Segment              │  Characteristic              │
    ├───────────────────────┼─────────────────────────────┤
    │  Persuadables         │  High uplift, low baseline   │
    │  Sure Things          │  High baseline, low uplift   │
    │  Lost Causes          │  Low baseline, low uplift    │
    │  Sleeping Dogs        │  Negative uplift             │
    └───────────────────────┴─────────────────────────────┘

Segments are derived from the combination of:
  - Predicted uplift τ̂(x)
  - Baseline conversion probability μ̂₀(x)
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional

log = logging.getLogger(__name__)

SEGMENT_LABELS = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
SEGMENT_COLORS = {
    "Persuadable": "#22c55e",    # green — target these!
    "Sure Thing": "#3b82f6",     # blue — optional spend
    "Lost Cause": "#94a3b8",     # gray — skip
    "Sleeping Dog": "#ef4444",   # red — avoid
}
SEGMENT_DESCRIPTIONS = {
    "Persuadable": "Respond ONLY if treated. Best ROI — your primary targeting bucket.",
    "Sure Thing": "Would convert regardless. Wastes budget if targeted.",
    "Lost Cause": "Never convert, treated or not. Skip entirely.",
    "Sleeping Dog": "Convert LESS when treated. Actively avoid — you hurt them.",
}


def assign_segments(
    uplift: np.ndarray,
    baseline_prob: Optional[np.ndarray] = None,
    uplift_threshold: float = 0.0,
    baseline_threshold: Optional[float] = None,
) -> np.ndarray:
    """
    Assign each customer to a quadrant segment.

    Parameters
    ----------
    uplift : np.ndarray
        Predicted individual treatment effects τ̂(x).
    baseline_prob : np.ndarray, optional
        Predicted P(Y=1 | X, T=0). If None, only uses uplift sign.
    uplift_threshold : float
        Uplift cutoff separating positive/negative effect customers.
        Default 0.0 (sign-based).
    baseline_threshold : float, optional
        Baseline probability cutoff for high/low baseline split.
        If None, uses median of baseline_prob.

    Returns
    -------
    segments : np.ndarray of str, shape (n,)
        One of ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    """
    n = len(uplift)
    segments = np.empty(n, dtype=object)

    # Sleeping Dogs: negative predicted uplift
    sleeping_dog_mask = uplift < uplift_threshold

    if baseline_prob is not None:
        bt = baseline_threshold if baseline_threshold is not None else float(np.median(baseline_prob))
        high_baseline = baseline_prob >= bt
    else:
        high_baseline = np.zeros(n, dtype=bool)

    positive_uplift = ~sleeping_dog_mask

    # Quadrant assignment
    segments[positive_uplift & ~high_baseline] = "Persuadable"
    segments[positive_uplift & high_baseline] = "Sure Thing"
    segments[sleeping_dog_mask & ~high_baseline] = "Lost Cause"
    segments[sleeping_dog_mask & high_baseline] = "Sleeping Dog"

    counts = pd.Series(segments).value_counts()
    log.info(f"Segment breakdown:\n{counts.to_string()}")
    return segments


def segment_statistics(
    df: pd.DataFrame,
    segments: np.ndarray,
    outcome_col: str = "conversion",
    treatment_col: str = "treatment",
    uplift_col: str = "predicted_uplift",
) -> pd.DataFrame:
    """
    Compute summary statistics for each segment.

    Returns
    -------
    DataFrame with one row per segment, showing counts, conversion rates,
    average uplift, and percentage of population.
    """
    df = df.copy()
    df["_segment"] = segments
    if uplift_col in df.columns:
        uplift_series = df[uplift_col]
    else:
        uplift_series = pd.Series(np.zeros(len(df)), index=df.index)

    rows = []
    for seg in SEGMENT_LABELS:
        mask = df["_segment"] == seg
        sub = df[mask]
        n = mask.sum()
        if n == 0:
            rows.append({"segment": seg, "count": 0})
            continue

        treated = sub[sub[treatment_col] == 1]
        control = sub[sub[treatment_col] == 0]

        rows.append({
            "segment": seg,
            "count": n,
            "pct_of_population": n / len(df) * 100,
            "conversion_rate_treated": treated[outcome_col].mean() if len(treated) > 0 else np.nan,
            "conversion_rate_control": control[outcome_col].mean() if len(control) > 0 else np.nan,
            "avg_predicted_uplift": uplift_series[mask].mean(),
            "color": SEGMENT_COLORS[seg],
            "description": SEGMENT_DESCRIPTIONS[seg],
        })

    stats = pd.DataFrame(rows).set_index("segment")
    stats["naive_ate"] = stats["conversion_rate_treated"] - stats["conversion_rate_control"]
    return stats


def get_targeting_priority(segments: np.ndarray) -> np.ndarray:
    """
    Return a boolean mask: True = should be targeted (Persuadables only).
    Extend to include Sure Things if budget is unconstrained.
    """
    return segments == "Persuadable"


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    logging.basicConfig(level=logging.INFO)

    from src.etl.bootstrap_data import generate_synthetic
    from src.models.t_learner import run_t_learner

    df = generate_synthetic(n_samples=10_000)
    model, uplift = run_t_learner(df, save=False)
    baseline = model.predict_proba_control(df)

    segs = assign_segments(uplift, baseline_prob=baseline)
    stats = segment_statistics(df, segs)
    print(stats[["count", "pct_of_population", "conversion_rate_treated",
                  "conversion_rate_control", "naive_ate", "avg_predicted_uplift"]])
