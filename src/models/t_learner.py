"""
UpliftLens — T-Learner
======================
Two-model (T-Learner) approach for causal uplift modeling.

The T-Learner trains two separate outcome models:
    μ₁(x) = E[Y | X=x, T=1]   ← trained on treated group
    μ₀(x) = E[Y | X=x, T=0]   ← trained on control group

Predicted uplift (CATE):
    τ̂(x) = μ̂₁(x) - μ̂₀(x)
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union

from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
import joblib

try:
    import lightgbm as lgb
    _DEFAULT_MODEL = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
except ImportError:
    _DEFAULT_MODEL = GradientBoostingClassifier(n_estimators=200, random_state=42)

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class TLearner:
    """
    T-Learner: separate outcome models for treated and control groups.

    Parameters
    ----------
    base_model : sklearn estimator, optional
        Base classifier to use for both μ₁ and μ₀. Defaults to LightGBM.
    feature_cols : list[str], optional
        Feature column names. If None, inferred at fit time.
    """

    def __init__(
        self,
        base_model=None,
        feature_cols: Optional[list] = None,
    ):
        self.base_model = base_model if base_model is not None else _DEFAULT_MODEL
        self.feature_cols = feature_cols
        self.model_treated_ = None   # μ̂₁
        self.model_control_ = None   # μ̂₀
        self._is_fitted = False

    def fit(
        self,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
    ) -> "TLearner":
        """
        Fit separate outcome models on treated and control subgroups.

        Parameters
        ----------
        df : DataFrame with features, treatment, and outcome columns.
        treatment_col : column name for binary treatment flag (0/1).
        outcome_col : column name for binary outcome (0/1).
        """
        if self.feature_cols is None:
            exclude = {treatment_col, outcome_col, "true_segment", "true_uplift"}
            self.feature_cols = [c for c in df.columns if c not in exclude]

        X = df[self.feature_cols].values
        T = df[treatment_col].values
        Y = df[outcome_col].values

        treated_mask = T == 1
        control_mask = T == 0

        log.info(
            f"T-Learner fit | Treated: {treated_mask.sum():,} | Control: {control_mask.sum():,}"
        )

        self.model_treated_ = clone(self.base_model)
        self.model_control_ = clone(self.base_model)

        self.model_treated_.fit(X[treated_mask], Y[treated_mask])
        log.info("  μ̂₁ (treated model) fitted.")

        self.model_control_.fit(X[control_mask], Y[control_mask])
        log.info("  μ̂₀ (control model) fitted.")

        self._is_fitted = True
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict CATE (individual treatment effect) for each row.

        Returns
        -------
        uplift : np.ndarray of shape (n_samples,)
            τ̂(x) = μ̂₁(x) - μ̂₀(x)
        """
        self._check_fitted()
        X = df[self.feature_cols].values
        prob_treated = self.model_treated_.predict_proba(X)[:, 1]
        prob_control = self.model_control_.predict_proba(X)[:, 1]
        return prob_treated - prob_control

    def predict_proba_treated(self, df: pd.DataFrame) -> np.ndarray:
        """Predict P(Y=1 | X, T=1)."""
        self._check_fitted()
        return self.model_treated_.predict_proba(df[self.feature_cols].values)[:, 1]

    def predict_proba_control(self, df: pd.DataFrame) -> np.ndarray:
        """Predict P(Y=1 | X, T=0)."""
        self._check_fitted()
        return self.model_control_.predict_proba(df[self.feature_cols].values)[:, 1]

    def cross_validate(
        self,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
        cv: int = 5,
    ) -> dict:
        """Cross-validate both sub-models independently (for diagnostic purposes)."""
        if self.feature_cols is None:
            exclude = {treatment_col, outcome_col, "true_segment", "true_uplift"}
            self.feature_cols = [c for c in df.columns if c not in exclude]

        X = df[self.feature_cols].values
        T = df[treatment_col].values
        Y = df[outcome_col].values

        treated_mask = T == 1
        control_mask = T == 0

        scores_treated = cross_val_score(
            clone(self.base_model), X[treated_mask], Y[treated_mask],
            cv=cv, scoring="roc_auc"
        )
        scores_control = cross_val_score(
            clone(self.base_model), X[control_mask], Y[control_mask],
            cv=cv, scoring="roc_auc"
        )
        return {
            "treated_auc_mean": scores_treated.mean(),
            "treated_auc_std": scores_treated.std(),
            "control_auc_mean": scores_control.mean(),
            "control_auc_std": scores_control.std(),
        }

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Persist model to disk."""
        self._check_fitted()
        path = Path(path) if path else MODELS_DIR / "t_learner.pkl"
        joblib.dump(self, path)
        log.info(f"T-Learner saved → {path}")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TLearner":
        """Load model from disk."""
        model = joblib.load(path)
        log.info(f"T-Learner loaded from {path}")
        return model

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before prediction.")

    def __repr__(self):
        return (
            f"TLearner(base_model={self.base_model.__class__.__name__}, "
            f"fitted={self._is_fitted})"
        )


# ── Convenience runner ────────────────────────────────────────────────────────

def run_t_learner(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    outcome_col: str = "conversion",
    save: bool = True,
) -> tuple[TLearner, np.ndarray]:
    """
    Fit a T-Learner and return (model, uplift_scores).

    Parameters
    ----------
    df : full dataset (features + treatment + outcome)
    treatment_col, outcome_col : column names
    save : persist fitted model to outputs/models/

    Returns
    -------
    model : fitted TLearner
    uplift : np.ndarray of predicted uplifts for every row in df
    """
    model = TLearner()
    model.fit(df, treatment_col=treatment_col, outcome_col=outcome_col)
    uplift = model.predict_uplift(df)

    log.info(
        f"T-Learner uplift stats | "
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
    model, uplift = run_t_learner(df)
    print(model)
    print(f"Sample uplift scores: {uplift[:5]}")
