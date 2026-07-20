"""
UpliftLens — Uplift Tree
========================
Wrapper around causalml's UpliftTreeClassifier.

The Uplift Tree directly optimises a split criterion based on treatment effect
heterogeneity (KL divergence / Chi² between treated/control outcome distributions)
rather than minimising classification loss.

Falls back to a T-Learner with Decision Tree base if causalml is not installed.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union

import joblib

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

try:
    from causalml.inference.tree import UpliftTreeClassifier, UpliftRandomForestClassifier
    _CAUSALML_AVAILABLE = True
except ImportError:
    _CAUSALML_AVAILABLE = False
    log.warning(
        "causalml not found. UpliftTree will use a fallback "
        "sklearn Decision-Tree based T-Learner."
    )


class UpliftTree:
    """
    Uplift Tree / Uplift Random Forest classifier.

    Wraps causalml's UpliftTreeClassifier or UpliftRandomForestClassifier.
    If causalml is unavailable, falls back to an sklearn-based T-Learner
    using a Decision Tree as the base learner.

    Parameters
    ----------
    model_type : 'tree' | 'forest'
        Single tree or random forest of uplift trees.
    n_estimators : int
        Number of trees (only for 'forest').
    max_depth : int
        Maximum tree depth.
    min_samples_leaf : int
        Minimum samples per leaf node.
    evaluationFunction : str
        Split criterion ('KL', 'ED', 'Chi', 'CTS', 'DDP').
    """

    def __init__(
        self,
        model_type: str = "forest",
        n_estimators: int = 100,
        max_depth: int = 5,
        min_samples_leaf: int = 200,
        evaluationFunction: str = "KL",
        feature_cols: Optional[list] = None,
    ):
        self.model_type = model_type
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.evaluationFunction = evaluationFunction
        self.feature_cols = feature_cols
        self._is_fitted = False
        self._using_fallback = not _CAUSALML_AVAILABLE

    def _build_model(self):
        if not _CAUSALML_AVAILABLE:
            return None  # fallback built in fit()
        if self.model_type == "tree":
            return UpliftTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                evaluationFunction=self.evaluationFunction,
            )
        else:
            return UpliftRandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                evaluationFunction=self.evaluationFunction,
                random_state=42,
                n_jobs=-1,
            )

    def fit(
        self,
        df: pd.DataFrame,
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
    ) -> "UpliftTree":
        if self.feature_cols is None:
            exclude = {treatment_col, outcome_col, "true_segment", "true_uplift"}
            self.feature_cols = [c for c in df.columns if c not in exclude]

        X = df[self.feature_cols].values
        T = df[treatment_col].values.astype(int)
        Y = df[outcome_col].values.astype(int)

        log.info(
            f"UpliftTree fit | Type: {self.model_type} | causalml: {_CAUSALML_AVAILABLE} | "
            f"n={len(df):,}"
        )

        if _CAUSALML_AVAILABLE:
            treatment_str = np.where(T == 1, "treatment", "control")
            self.model_ = self._build_model()
            self.model_.fit(X, treatment_str, Y)
        else:
            # Fallback: Decision Tree T-Learner
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.base import clone

            base = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf)
            self._fallback_t1 = clone(base)
            self._fallback_t0 = clone(base)
            self._fallback_t1.fit(X[T == 1], Y[T == 1])
            self._fallback_t0.fit(X[T == 0], Y[T == 0])
            self.model_ = None

        self._is_fitted = True
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        X = df[self.feature_cols].values

        if _CAUSALML_AVAILABLE and self.model_ is not None:
            preds = self.model_.predict(X)
            # causalml returns array of shape (n, 2) → [control_prob, treatment_prob]
            if preds.ndim == 2:
                return preds[:, 1] - preds[:, 0]
            return preds
        else:
            p1 = self._fallback_t1.predict_proba(X)[:, 1]
            p0 = self._fallback_t0.predict_proba(X)[:, 1]
            return p1 - p0

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        self._check_fitted()
        path = Path(path) if path else MODELS_DIR / "uplift_tree.pkl"
        joblib.dump(self, path)
        log.info(f"UpliftTree saved → {path}")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "UpliftTree":
        return joblib.load(path)

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before prediction.")

    def __repr__(self):
        return (
            f"UpliftTree(type={self.model_type}, causalml={_CAUSALML_AVAILABLE}, "
            f"fitted={self._is_fitted})"
        )


def run_uplift_tree(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    outcome_col: str = "conversion",
    save: bool = True,
) -> tuple[UpliftTree, np.ndarray]:
    model = UpliftTree()
    model.fit(df, treatment_col=treatment_col, outcome_col=outcome_col)
    uplift = model.predict_uplift(df)

    log.info(
        f"UpliftTree uplift stats | "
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
    model, uplift = run_uplift_tree(df)
    print(model)
    print(f"Sample uplift scores: {uplift[:5]}")
