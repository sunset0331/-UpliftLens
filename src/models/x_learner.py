"""
UpliftLens — X-Learner
======================
X-Learner (Künzel et al., 2019) for causal uplift modeling.

Stage 1: Train μ̂₀ and μ̂₁ (same as T-Learner)
Stage 2: Impute counterfactual treatment effects:
    D̃₁ᵢ = Yᵢ - μ̂₀(Xᵢ)    for treated units   ← observed outcome minus control prediction
    D̃₀ᵢ = μ̂₁(Xᵢ) - Yᵢ    for control units   ← treated prediction minus observed outcome
Stage 3: Fit two effect models (τ̂₁, τ̂₀) on these imputed residuals
Stage 4: Average with propensity score weights:
    τ̂(x) = g(x) · τ̂₀(x) + (1 - g(x)) · τ̂₁(x)
    where g(x) = P(T=1 | X=x)  (propensity score)

Reference: Künzel et al. (2019). "Metalearners for estimating heterogeneous
           treatment effects using machine learning."
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union

from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
import joblib

try:
    import lightgbm as lgb
    _DEFAULT_OUTCOME_MODEL = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
    )
    _DEFAULT_EFFECT_MODEL = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
    )
    _DEFAULT_PROPENSITY_MODEL = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.1, num_leaves=15, random_state=42, verbose=-1
    )
except ImportError:
    _DEFAULT_OUTCOME_MODEL = GradientBoostingClassifier(n_estimators=200, random_state=42)
    _DEFAULT_EFFECT_MODEL = GradientBoostingRegressor(n_estimators=200, random_state=42)
    _DEFAULT_PROPENSITY_MODEL = LogisticRegression(max_iter=500, random_state=42)

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class XLearner:
    """
    X-Learner: cross-fit uplift estimation with propensity weighting.

    Parameters
    ----------
    outcome_model : sklearn classifier
        Base model for Stage 1 outcome prediction (μ̂₀, μ̂₁).
    effect_model : sklearn regressor
        Base model for Stage 2 effect imputation (τ̂₀, τ̂₁).
    propensity_model : sklearn classifier
        Model for estimating treatment propensity g(x) = P(T=1|X=x).
    feature_cols : list[str], optional
        Feature columns. Inferred at fit time if None.
    """

    def __init__(
        self,
        outcome_model=None,
        effect_model=None,
        propensity_model=None,
        feature_cols: Optional[list] = None,
    ):
        self.outcome_model = outcome_model or _DEFAULT_OUTCOME_MODEL
        self.effect_model = effect_model or _DEFAULT_EFFECT_MODEL
        self.propensity_model = propensity_model or _DEFAULT_PROPENSITY_MODEL
        self.feature_cols = feature_cols
        self._is_fitted = False

    def fit(
        self,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
    ) -> "XLearner":
        """Fit the X-Learner in four stages."""
        if self.feature_cols is None:
            exclude = {treatment_col, outcome_col, "true_segment", "true_uplift"}
            self.feature_cols = [c for c in df.columns if c not in exclude]

        X = df[self.feature_cols].values
        T = df[treatment_col].values.astype(int)
        Y = df[outcome_col].values.astype(float)

        treated = T == 1
        control = T == 0

        log.info(
            f"X-Learner fit | Treated: {treated.sum():,} | Control: {control.sum():,}"
        )

        # ── Stage 1: Outcome models ───────────────────────────────────────────
        self.mu1_ = clone(self.outcome_model)
        self.mu0_ = clone(self.outcome_model)

        self.mu1_.fit(X[treated], Y[treated])
        self.mu0_.fit(X[control], Y[control])
        log.info("  Stage 1 complete: μ̂₁ and μ̂₀ fitted.")

        # ── Stage 2: Impute treatment effects ─────────────────────────────────
        # For treated units: D̃₁ = Y - μ̂₀(X)
        D1 = Y[treated] - self.mu0_.predict_proba(X[treated])[:, 1]
        # For control units: D̃₀ = μ̂₁(X) - Y
        D0 = self.mu1_.predict_proba(X[control])[:, 1] - Y[control]
        log.info(
            f"  Stage 2 | D̃₁ mean={D1.mean():.4f} | D̃₀ mean={D0.mean():.4f}"
        )

        # ── Stage 3: Fit effect models ────────────────────────────────────────
        self.tau1_ = clone(self.effect_model)
        self.tau0_ = clone(self.effect_model)

        self.tau1_.fit(X[treated], D1)
        self.tau0_.fit(X[control], D0)
        log.info("  Stage 3 complete: τ̂₁ and τ̂₀ fitted.")

        # ── Stage 4: Propensity model ─────────────────────────────────────────
        self.propensity_ = clone(self.propensity_model)
        self.propensity_.fit(X, T)
        log.info("  Stage 4 complete: propensity model fitted.")

        self._is_fitted = True
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict CATE τ̂(x) = g(x) · τ̂₀(x) + (1 - g(x)) · τ̂₁(x).

        Returns
        -------
        uplift : np.ndarray of shape (n_samples,)
        """
        self._check_fitted()
        X = df[self.feature_cols].values

        tau1 = self.tau1_.predict(X)
        tau0 = self.tau0_.predict(X)
        g = self.propensity_.predict_proba(X)[:, 1]   # P(T=1 | X)

        return g * tau0 + (1 - g) * tau1

    def predict_propensity(self, df: pd.DataFrame) -> np.ndarray:
        """Return estimated propensity scores P(T=1 | X)."""
        self._check_fitted()
        return self.propensity_.predict_proba(df[self.feature_cols].values)[:, 1]

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        path = Path(path) if path else MODELS_DIR / "x_learner.pkl"
        joblib.dump(self, path)
        log.info(f"X-Learner saved → {path}")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "XLearner":
        model = joblib.load(path)
        log.info(f"X-Learner loaded from {path}")
        return model

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before prediction.")

    def __repr__(self):
        return f"XLearner(fitted={self._is_fitted})"


# ── Convenience runner ────────────────────────────────────────────────────────

def run_x_learner(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    outcome_col: str = "conversion",
    save: bool = True,
) -> tuple[XLearner, np.ndarray]:
    """Fit an X-Learner and return (model, uplift_scores)."""
    model = XLearner()
    model.fit(df, treatment_col=treatment_col, outcome_col=outcome_col)
    uplift = model.predict_uplift(df)

    log.info(
        f"X-Learner uplift stats | "
        f"mean={uplift.mean():.4f} | std={uplift.std():.4f} | "
        f"min={uplift.min():.4f} | max={uplift.max():.4f}"
    )
    if save:
        model.save()
    return model, uplift


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.etl.bootstrap_data import generate_synthetic

    logging.basicConfig(level=logging.INFO)
    df = generate_synthetic(n_samples=20_000)
    model, uplift = run_x_learner(df)
    print(model)
    print(f"Sample uplift scores: {uplift[:5]}")
