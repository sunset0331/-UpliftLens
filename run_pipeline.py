"""
UpliftLens — Full Pipeline Runner
===================================
Runs the entire uplift modeling pipeline end-to-end:
  1. Bootstrap data (Hillstrom or synthetic)
  2. Fit T-Learner, X-Learner, Uplift Tree
  3. Compute Qini curves and AUUC
  4. Segment customers into 4 quadrants
  5. Simulate business impact
  6. Save all metrics and charts to outputs/

Usage:
    python run_pipeline.py
    python run_pipeline.py --synthetic --n-samples 20000
    python run_pipeline.py --skip-tree  # faster, skips UpliftTree
"""

import sys
import argparse
import logging
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUTPUTS = ROOT / "outputs"
METRICS_DIR = OUTPUTS / "metrics"
CHARTS_DIR = OUTPUTS / "charts"
MODELS_DIR = OUTPUTS / "models"
for d in [METRICS_DIR, CHARTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--n-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-tree", action="store_true")
    args = parser.parse_args()

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 1: Loading data")
    log.info("=" * 60)

    from src.etl.bootstrap_data import (
        generate_synthetic, download_hillstrom, preprocess_hillstrom,
        preprocess_criteo, save_processed, PROCESSED_DIR, RAW_DIR
    )

    CRITEO_RAW = RAW_DIR / "criteo-uplift-v2.1.csv"

    if args.synthetic:
        df = generate_synthetic(n_samples=args.n_samples, seed=args.seed)
        save_processed(df, "synthetic")
        dataset_name = "synthetic"
    else:
        # Priority: criteo (if raw file exists) > hillstrom.csv > synthetic.csv > download
        criteo_processed = PROCESSED_DIR / "criteo.csv"
        if criteo_processed.exists():
            log.info(f"Loading existing processed Criteo data: {criteo_processed}")
            df = pd.read_csv(criteo_processed)
            dataset_name = "criteo"
        elif CRITEO_RAW.exists():
            log.info(f"Found Criteo raw file ({CRITEO_RAW.stat().st_size / 1e9:.1f} GB). Preprocessing 80%...")
            df = preprocess_criteo(str(CRITEO_RAW), sample_frac=0.80, outcome_col="visit")
            save_processed(df, "criteo")
            dataset_name = "criteo"
        else:
            # Check for existing processed data
            for candidate in ["hillstrom.csv", "synthetic.csv"]:
                path = PROCESSED_DIR / candidate
                if path.exists():
                    df = pd.read_csv(path)
                    dataset_name = candidate.replace(".csv", "")
                    log.info(f"Loaded existing: {path} ({len(df):,} rows)")
                    break
            else:
                try:
                    raw = download_hillstrom()
                    df = preprocess_hillstrom(raw)
                    save_processed(df, "hillstrom")
                    dataset_name = "hillstrom"
                except Exception as e:
                    log.warning(f"Hillstrom failed ({e}), falling back to synthetic")
                    df = generate_synthetic(n_samples=args.n_samples, seed=args.seed)
                    save_processed(df, "synthetic")
                    dataset_name = "synthetic"

    log.info(f"Dataset: {dataset_name} | Rows: {len(df):,}")
    log.info(f"Columns: {list(df.columns)}")
    log.info(f"Treatment rate: {df['treatment'].mean():.2%}")
    log.info(f"Conversion rate: {df['conversion'].mean():.2%}")
    ate_naive = df[df['treatment'] == 1]['conversion'].mean() - df[df['treatment'] == 0]['conversion'].mean()
    log.info(f"Naive ATE: {ate_naive:+.4f}")

    FEATURE_COLS = [c for c in df.columns if c not in
                    {"treatment", "conversion", "true_segment", "true_uplift",
                     "segment", "treatment_type", "visit", "spend"}]
    log.info(f"Features: {FEATURE_COLS}")

    y = df["conversion"].values
    t = df["treatment"].values

    # ── Step 2: Fit Models ────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 2: Fitting uplift models")
    log.info("=" * 60)

    from src.models.t_learner import TLearner, run_t_learner
    from src.models.x_learner import XLearner, run_x_learner

    # Tune LightGBM for large data + class imbalance
    try:
        import lightgbm as lgb
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        spw = n_neg / max(n_pos, 1)  # scale_pos_weight for imbalance
        log.info(f"Class balance: {n_pos:,} positive / {n_neg:,} negative | scale_pos_weight={spw:.1f}")

        if len(df) > 500_000:  # large dataset optimisations
            base_lgb = lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=200,
                scale_pos_weight=spw,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )
            log.info("Using large-dataset LightGBM config (n_estimators=500, num_leaves=63, n_jobs=-1)")
        else:
            base_lgb = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                scale_pos_weight=spw,
                random_state=42,
                verbose=-1,
            )
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        base_lgb = GradientBoostingClassifier(n_estimators=200, random_state=42)
        spw = 1.0

    # Pass tuned base model into learners
    t_model = TLearner(base_model=base_lgb)
    t_model.fit(df)
    t_uplift = t_model.predict_uplift(df)
    log.info(f"T-Learner uplift | mean={t_uplift.mean():.4f} | std={t_uplift.std():.4f}")
    t_model.save()

    x_model = XLearner(outcome_model=base_lgb)
    x_model.fit(df)
    x_uplift = x_model.predict_uplift(df)
    log.info(f"X-Learner uplift | mean={x_uplift.mean():.4f} | std={x_uplift.std():.4f}")
    x_model.save()

    model_scores = {
        "T-Learner": t_uplift,
        "X-Learner": x_uplift,
    }

    if not args.skip_tree:
        from src.models.uplift_tree import run_uplift_tree
        tree_model, tree_uplift = run_uplift_tree(df, save=True)
        model_scores["Uplift Tree"] = tree_uplift
    else:
        log.info("Skipping UpliftTree (--skip-tree flag set)")

    # Naive response baseline
    from sklearn.base import clone
    log.info("Fitting naive response model (baseline)...")
    naive_clf = clone(base_lgb)
    naive_clf.fit(df[FEATURE_COLS].values, y)
    naive_scores = naive_clf.predict_proba(df[FEATURE_COLS].values)[:, 1]
    model_scores["Naive Response"] = naive_scores

    # ── Step 3: Evaluation ────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 3: Computing evaluation metrics")
    log.info("=" * 60)

    from src.evaluation.qini import compare_models_qini
    from src.evaluation.auuc import compare_models_auuc

    qini_results = compare_models_qini(y, t, model_scores)
    auuc_results = compare_models_auuc(y, t, model_scores)

    # ── Step 4: Segmentation ──────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 4: Customer segmentation")
    log.info("=" * 60)

    from src.models.segment import assign_segments, segment_statistics

    baseline_prob = t_model.predict_proba_control(df)
    
    log.info("\n--- DEBUG: Segmentation Distributions ---")
    base_rate = y.mean()
    global_ate = y[t == 1].mean() - y[t == 0].mean()
    log.info(f"Actual global conversion rate: {base_rate:.4f} | True ATE: {global_ate:.4f}")
    
    # 1. Calibrate Baseline Threshold using percentiles
    # If 4.7% of people convert, only the top 4.7% of mu0 scores should be "High Baseline"
    calibrated_baseline_threshold = np.percentile(baseline_prob, 100 - (base_rate * 100))
    
    # 2. Calibrate Uplift Scores (mean shift)
    # scale_pos_weight artificially inflates absolute uplift to mean=0.12. 
    # We shift it down so its mean matches the true ATE (0.0103).
    calibrated_uplift = x_uplift - x_uplift.mean() + global_ate
    
    log.info(f"Calibrated baseline threshold (Top {base_rate*100:.1f}%): {calibrated_baseline_threshold:.4f}")
    log.info(f"Customers with calibrated_uplift > 0: {(calibrated_uplift > 0).mean() * 100:.2f}%")
    log.info("---------------------------------------")

    # Pass calibrated values for segment assignment
    segments = assign_segments(
        calibrated_uplift, 
        baseline_prob=baseline_prob, 
        baseline_threshold=calibrated_baseline_threshold
    )
    df["predicted_uplift"] = x_uplift  # Keep raw scores for ranking / business impact
    df["baseline_prob"] = baseline_prob
    df["segment"] = segments
    seg_stats = segment_statistics(df, segments, uplift_col="predicted_uplift")
    print("\nSegment Statistics:")
    print(seg_stats[[
        "count", "pct_of_population",
        "conversion_rate_treated", "conversion_rate_control",
        "naive_ate", "avg_predicted_uplift"
    ]].to_string())

    # ── Step 5: Business Impact ───────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 5: Business impact simulation")
    log.info("=" * 60)

    from src.evaluation.business_impact import simulate_campaign, efficiency_report

    df_sim = simulate_campaign(
        uplift_scores=x_uplift,
        y_true=y,
        treatment=t,
        cost_per_contact=2.0,
        value_per_conversion=25.0,
    )

    eff = efficiency_report(df_sim)
    print("\nEfficiency Report:")
    print(eff.to_string(index=False))

    # ── Step 6: Save Metrics ──────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STEP 6: Saving results")
    log.info("=" * 60)

    metrics = {
        "dataset": dataset_name,
        "n_samples": len(df),
        "treatment_rate": float(t.mean()),
        "conversion_rate": float(y.mean()),
        "naive_ate": float(ate_naive),
        "qini_coefficients": {k: float(v) for k, v in qini_results["coefficients"].items()},
        "auuc_scores": {k: float(v) for k, v in auuc_results["auuc"].items()},
        "global_ate": float(auuc_results["global_ate"]),
        "segment_counts": {
            seg: int((segments == seg).sum())
            for seg in ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
        },
        "segment_pct": {
            seg: float((segments == seg).mean() * 100)
            for seg in ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
        },
    }

    metrics_path = METRICS_DIR / "pipeline_results.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Metrics saved → {metrics_path}")

    # Save annotated dataset
    df.to_csv(CHARTS_DIR / "annotated_data.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("✅ PIPELINE COMPLETE")
    log.info("=" * 60)
    log.info(f"Dataset:       {dataset_name} ({len(df):,} rows)")
    log.info(f"Naive ATE:     {ate_naive:+.4f}")
    log.info("\nQini Coefficients:")
    for name, coef in sorted(qini_results["coefficients"].items(), key=lambda x: -x[1]):
        log.info(f"  {name:20s}: {coef:+.2f}")
    log.info("\nAUUC Scores:")
    for name, score in sorted(auuc_results["auuc"].items(), key=lambda x: -x[1]):
        log.info(f"  {name:20s}: {score:+.4f}")

    best_model = max(qini_results["coefficients"], key=qini_results["coefficients"].get)
    log.info(f"\n🏆 Best model: {best_model}")
    log.info(f"\nLaunch dashboard: streamlit run dashboards/app.py")
    log.info("=" * 60)

    return metrics


if __name__ == "__main__":
    main()
