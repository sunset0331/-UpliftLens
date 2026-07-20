# Project Prompt: UpliftLens — Causal Uplift Modeling for Marketing Campaigns

## Prompt to give Claude Code / your coding assistant

```
Build an end-to-end causal uplift modeling system called "UpliftLens" with the
following requirements:

DATASET
- Use the Criteo Uplift Modeling dataset (public, ~25M rows, has treatment/control
  flags) OR the smaller Hillstrom Email Marketing dataset (easier to work with,
  well-documented, has treatment/control/outcome columns) — prefer Hillstrom for
  a first build given its manageable size.
- Include a bootstrap script with a synthetic-data fallback: simulate customers
  with features (recency, frequency, monetary value), a randomly assigned
  treatment flag (received campaign or not), and a synthetic outcome that depends
  on BOTH features and treatment with heterogeneous treatment effects baked in
  (so some segments respond well to treatment, others don't, some are "sleeping
  dogs" who respond negatively).

REPO STRUCTURE
upliftlens/
├── data/{raw,processed}/
├── notebooks/{eda, uplift_modeling, evaluation}/
├── src/
│   ├── etl/ (bootstrap_data.py with synthetic fallback)
│   ├── models/
│   │   ├── t_learner.py (two-model approach: separate model for treatment/control)
│   │   ├── x_learner.py (cross uplift learner)
│   │   └── uplift_tree.py (if using causalml or econml library's uplift tree)
│   └── evaluation/ (Qini curve, uplift curve, AUUC metric computation)
├── dashboards/ (Streamlit app)
├── outputs/{metrics, charts, insights}/
└── docs/

CORE PIPELINE
1. EDA: compare outcome rates between treatment and control groups overall (naive
   average treatment effect) vs. by segment — show why naive targeting misses
   heterogeneity
2. Implement at least two uplift modeling approaches:
   - T-Learner: train separate outcome models on treated and control groups,
     uplift = predicted_treated - predicted_control
   - X-Learner or S-Learner as a second comparison (use causalml or econml
     Python library rather than building from scratch, unless doing it manually
     for a deeper resume story)
3. Evaluate with uplift-specific metrics — NOT standard accuracy/F1, since this
   is fundamentally different from classification:
   - Qini curve and Qini coefficient
   - AUUC (Area Under Uplift Curve)
   - Compare against a "no targeting" and "naive response-model targeting" baseline
4. Segment customers into quadrants: Persuadables (respond only if treated),
   Sure Things (respond regardless), Lost Causes (never respond), Sleeping Dogs
   (respond negatively to treatment) — this segmentation itself is a strong
   resume talking point
5. Simulate business impact: "if we only targeted the top X% by predicted uplift,
   expected incremental conversions would be Y, saving Z% of campaign spend
   compared to targeting everyone"

DASHBOARD (Streamlit)
- Uplift curve visualization comparing model vs. random targeting
- Customer segment breakdown (the 4 quadrants) with counts and characteristics
- "What-if" simulator: given a campaign budget, show optimal targeting size and
  expected incremental lift

DELIVERABLES TO DOCUMENT IN README
- Qini coefficient / AUUC for each model approach, compared to random targeting
- The 4-quadrant segment sizes and their real average outcomes
- Estimated campaign efficiency gain (e.g., "captured 80% of incremental
  conversions while targeting only 40% of customers")

Write a polished README.md explaining causal uplift modeling in plain terms for
someone unfamiliar with it, then the methodology and results.
```

## Why this project is resume-strong
- Causal inference is rare on student resumes — most people show correlation-based prediction (churn, fraud, etc.), not treatment-effect estimation. This signals a genuinely more advanced statistical toolkit.
- Directly relevant to any role touching marketing analytics, growth, or experimentation — a common DS specialization at tech companies.

## Resume bullet to aim for (fill in real numbers once built)
> "Built a causal uplift modeling system (T-Learner/X-Learner) to identify customers whose behavior is actually changed by marketing treatment, achieving an AUUC of [X], and estimated a [Y]% improvement in campaign efficiency vs. naive response-model targeting."
