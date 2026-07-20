"""
UpliftLens — Data Bootstrap
===========================
Downloads the Hillstrom Email Marketing dataset (65K rows) or generates a
synthetic dataset with heterogeneous treatment effects as a fallback.

Usage:
    python src/etl/bootstrap_data.py                    # Hillstrom (default)
    python src/etl/bootstrap_data.py --synthetic        # Synthetic only
    python src/etl/bootstrap_data.py --n-samples 50000  # Synthetic, custom size
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

HILLSTROM_URL = (
    "https://raw.githubusercontent.com/grf-labs/grf/master/r-package/grf/"
    "tests/testthat/examples/email_data.csv"
)
# Fallback URL (well-known Kevin Hillstrom dataset mirror)
HILLSTROM_FALLBACK_URL = (
    "https://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_"
    "DataMiningChallenge_2008.03.20.csv"
)

# ── Column constants ───────────────────────────────────────────────────────────
FEATURE_COLS = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
TREATMENT_COL = "treatment"
OUTCOME_COL = "conversion"


# ══════════════════════════════════════════════════════════════════════════════
#  Hillstrom Download
# ══════════════════════════════════════════════════════════════════════════════

def download_hillstrom() -> pd.DataFrame:
    """Attempt to download Hillstrom dataset; return DataFrame."""
    import requests

    raw_path = RAW_DIR / "hillstrom.csv"
    if raw_path.exists():
        log.info(f"Hillstrom dataset already exists at {raw_path}. Loading cached.")
        return pd.read_csv(raw_path)

    for url in [HILLSTROM_URL, HILLSTROM_FALLBACK_URL]:
        try:
            log.info(f"Downloading Hillstrom dataset from: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            raw_path.write_bytes(response.content)
            log.info(f"Saved to {raw_path}")
            return pd.read_csv(raw_path)
        except Exception as e:
            log.warning(f"Download from {url} failed: {e}")

    raise RuntimeError("Could not download Hillstrom dataset from any mirror. Use --synthetic flag.")


def preprocess_hillstrom(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise Hillstrom columns to a common schema."""
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    # ── Rename / map treatment ──────────────────────────────────────────────
    if "segment" in df.columns:
        # Original Hillstrom: 'No E-Mail', 'Mens E-Mail', 'Womens E-Mail'
        df["treatment"] = (df["segment"] != "No E-Mail").astype(int)
        df["treatment_type"] = df["segment"]
    elif "treatment" in df.columns:
        df["treatment"] = df["treatment"].astype(int)

    # ── Outcome ─────────────────────────────────────────────────────────────
    if "conversion" not in df.columns:
        df["conversion"] = (df.get("visit", 0) > 0).astype(int)

    # ── Encode categoricals ─────────────────────────────────────────────────
    if "zip_code" in df.columns:
        df["zip_code"] = df["zip_code"].astype("category").cat.codes
    if "channel" in df.columns:
        df["channel"] = df["channel"].astype("category").cat.codes

    # ── Drop rows with missing treatment / outcome ───────────────────────────
    df = df.dropna(subset=["treatment", "conversion"])
    log.info(
        f"Hillstrom: {len(df):,} rows | "
        f"Treatment rate: {df['treatment'].mean():.2%} | "
        f"Conversion rate: {df['conversion'].mean():.2%}"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Synthetic Data Generator
# ══════════════════════════════════════════════════════════════════════════════

def generate_synthetic(n_samples: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic customers with heterogeneous treatment effects:

    Segment proportions (roughly):
        Persuadables   ~30%  — respond only if treated
        Sure Things    ~20%  — respond regardless
        Lost Causes    ~30%  — never respond
        Sleeping Dogs  ~20%  — respond negatively to treatment

    Returns a DataFrame with features, treatment, conversion, and true_segment.
    """
    rng = np.random.default_rng(seed)
    n = n_samples

    log.info(f"Generating {n:,} synthetic samples (seed={seed}) …")

    # ── Features ─────────────────────────────────────────────────────────────
    recency = rng.integers(1, 52, size=n).astype(float)          # weeks since last purchase
    frequency = rng.integers(1, 20, size=n).astype(float)        # purchases in past year
    monetary = rng.exponential(scale=150, size=n).clip(5, 2000)  # avg order value
    age = rng.normal(42, 12, size=n).clip(18, 80)
    channel = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])  # web, mobile, store

    # ── Treatment assignment (randomized experiment) ─────────────────────────
    treatment = rng.binomial(1, 0.5, size=n)

    # ── True segment assignment ───────────────────────────────────────────────
    # Segment depends on customer characteristics (latent)
    score = (
        0.3 * (recency < 10).astype(float)
        + 0.3 * (frequency > 10).astype(float)
        + 0.2 * (monetary > 200).astype(float)
        + 0.2 * rng.uniform(0, 1, size=n)
    )
    segment_probs = np.column_stack([
        0.30 * (score > 0.5),         # Persuadable
        0.20 * (monetary > 300),      # Sure Thing
        0.30 * (score < 0.3),         # Lost Cause
        0.20 * (age > 55),            # Sleeping Dog
    ])
    # Normalise rows; assign segment by argmax with noise
    segment_probs = segment_probs + rng.uniform(0, 0.1, size=(n, 4))
    segment_probs /= segment_probs.sum(axis=1, keepdims=True)
    segment_idx = segment_probs.argmax(axis=1)
    segment_names = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    true_segment = np.array([segment_names[i] for i in segment_idx])

    # ── Potential outcomes ────────────────────────────────────────────────────
    base_prob = np.where(
        true_segment == "Sure Thing", 0.65,
        np.where(true_segment == "Persuadable", 0.10,
        np.where(true_segment == "Lost Cause", 0.04, 0.08))
    )
    treatment_effect = np.where(
        true_segment == "Persuadable", rng.uniform(0.30, 0.55, size=n),
        np.where(true_segment == "Sure Thing", rng.uniform(0.02, 0.08, size=n),
        np.where(true_segment == "Lost Cause", rng.uniform(-0.02, 0.02, size=n),
        rng.uniform(-0.20, -0.10, size=n)))    # Sleeping Dog: negative effect
    )

    prob_control = base_prob.clip(0.01, 0.99)
    prob_treated = (base_prob + treatment_effect).clip(0.01, 0.99)

    # Observe one potential outcome based on treatment
    conversion = np.where(
        treatment == 1,
        rng.binomial(1, prob_treated),
        rng.binomial(1, prob_control),
    )

    df = pd.DataFrame({
        "recency": recency,
        "frequency": frequency,
        "monetary": monetary,
        "age": age,
        "channel": channel,
        "treatment": treatment,
        "conversion": conversion,
        "true_segment": true_segment,
        "true_uplift": treatment_effect,   # ground truth (unknown in real life)
    })

    counts = df["true_segment"].value_counts()
    log.info(f"Synthetic segment breakdown:\n{counts.to_string()}")
    log.info(
        f"Synthetic: {len(df):,} rows | "
        f"Treatment rate: {df['treatment'].mean():.2%} | "
        f"Conversion rate: {df['conversion'].mean():.2%} | "
        f"True ATE: {treatment_effect.mean():.4f}"
    )
    return df

def preprocess_criteo(
    path: str,
    sample_frac: float = 0.80,
    outcome_col: str = "visit",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load and preprocess the Criteo Uplift v2.1 dataset.

    Key issues handled:
    - Data is sorted by treatment (first ~12M rows are all treated) → must shuffle
    - Treatment imbalance: 85% treated / 15% control → X-Learner handles this natively
    - Very low conversion rate (0.3%) → use 'visit' (4.7%) as outcome by default

    Parameters
    ----------
    path : str - path to criteo-uplift-v2.1.csv
    sample_frac : float - fraction of rows to use (0.8 = 11.2M rows)
    outcome_col : 'visit' or 'conversion'
    seed : int - random seed for reproducible shuffle
    """
    log.info(f"Loading Criteo dataset from {path} (sample_frac={sample_frac:.0%}) ...")
    log.info("This may take 1-2 minutes for 14M rows ...")

    df = pd.read_csv(path)
    log.info(f"Full dataset: {len(df):,} rows")

    # ── Shuffle (data is sorted by treatment!) ───────────────────────────────
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    log.info("Shuffled dataset.")

    # ── Sample ───────────────────────────────────────────────────────────────
    if sample_frac < 1.0:
        n = int(len(df) * sample_frac)
        df = df.iloc[:n]
        log.info(f"Sampled {sample_frac:.0%} → {len(df):,} rows")

    # ── Standardise column names ──────────────────────────────────────────────
    # Drop all outcome columns we DON'T want FIRST (avoids duplicate column names)
    cols_to_drop = [c for c in ["visit", "conversion", "exposure"] if c in df.columns and c != outcome_col]
    df = df.drop(columns=cols_to_drop)

    # Now rename the chosen outcome to "conversion"
    df = df.rename(columns={outcome_col: "conversion"})
    df["conversion"] = df["conversion"].astype(int)
    df["treatment"] = df["treatment"].astype(int)

    treat_rate = float(df["treatment"].mean())
    outcome_rate = float(df["conversion"].mean())
    ate = (float(df.loc[df["treatment"] == 1, "conversion"].mean())
           - float(df.loc[df["treatment"] == 0, "conversion"].mean()))
    log.info(
        f"Criteo: {len(df):,} rows | "
        f"Treatment rate: {treat_rate:.2%} | "
        f"Outcome ('{outcome_col}') rate: {outcome_rate:.3%} | "
        f"Naive ATE: {ate:+.5f}"
    )
    return df


def save_processed(df: pd.DataFrame, name: str) -> Path:
    out = PROCESSED_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    log.info(f"Processed data saved → {out}")
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="UpliftLens — data bootstrap")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data only")
    parser.add_argument("--n-samples", type=int, default=50_000, help="Synthetic sample size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if args.synthetic:
        df = generate_synthetic(n_samples=args.n_samples, seed=args.seed)
        save_processed(df, "synthetic")
        log.info("✓ Synthetic dataset ready.")
    else:
        try:
            df_raw = download_hillstrom()
            df = preprocess_hillstrom(df_raw)
            save_processed(df, "hillstrom")
            log.info("✓ Hillstrom dataset ready.")
        except Exception as e:
            log.warning(f"Hillstrom download failed: {e}")
            log.info("Falling back to synthetic data …")
            df = generate_synthetic(n_samples=args.n_samples, seed=args.seed)
            save_processed(df, "synthetic")
            log.info("✓ Synthetic dataset ready (fallback).")

    return df


if __name__ == "__main__":
    main()
