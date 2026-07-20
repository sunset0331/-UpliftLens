# 🔬 UpliftLens — Causal Uplift Modeling for Marketing Campaigns

> **"Which customers' behavior will actually change because of your campaign — not just those who would have converted anyway?"**

UpliftLens answers this question using **causal uplift modeling**, an advanced technique from causal inference that estimates **individual treatment effects** — how much more (or less) likely each customer is to convert *because* they received a campaign.

---

## 🧠 What Is Causal Uplift Modeling?

Most marketing ML predicts **who will convert**. That's a response model — it predicts P(conversion | customer). But the highest-probability converters are often **Sure Things**: they would have bought regardless of your email. Targeting them wastes budget.

Uplift modeling instead asks: **what is the causal effect of treatment on each individual?**

```
Uplift(x) = P(convert | treated, x) − P(convert | not treated, x)
```

This is the **Individual Treatment Effect (ITE)**, also called the **CATE** (Conditional Average Treatment Effect). Since we never observe the same person in both states simultaneously (the "fundamental problem of causal inference"), we estimate it using machine learning.

### The Four Customer Quadrants

| Segment | Effect of Treatment | Action |
|---|---|---|
| ✅ **Persuadables** | Converts only if treated | **Target** — highest ROI |
| 💙 **Sure Things** | Converts regardless | Optional — wastes budget |
| ⬜ **Lost Causes** | Never converts | Skip |
| 🔴 **Sleeping Dogs** | Converts less if treated | **Avoid** — you hurt them |

A naive response model misses this heterogeneity entirely. It mixes Persuadables with Sure Things at the top, wastes budget, and fails to avoid Sleeping Dogs.

---

## 🏗️ Repository Structure

```
upliftlens/
├── data/
│   ├── raw/                      ← Hillstrom CSV (auto-downloaded)
│   └── processed/                ← Cleaned, encoded dataset
├── notebooks/
│   ├── 01_eda.ipynb              ← Exploratory Data Analysis
│   ├── 02_uplift_modeling.ipynb  ← Model training walkthrough
│   └── 03_evaluation.ipynb       ← Qini, AUUC, segmentation results
├── src/
│   ├── etl/
│   │   └── bootstrap_data.py     ← Download Hillstrom or generate synthetic
│   ├── models/
│   │   ├── t_learner.py          ← Two-model approach
│   │   ├── x_learner.py          ← Cross uplift learner
│   │   ├── uplift_tree.py        ← Uplift Random Forest
│   │   └── segment.py            ← 4-quadrant segmentation
│   └── evaluation/
│       ├── qini.py               ← Qini curve & coefficient
│       ├── auuc.py               ← Area Under Uplift Curve
│       └── business_impact.py    ← Campaign ROI simulation
├── dashboards/
│   └── app.py                    ← Streamlit interactive dashboard
├── outputs/
│   ├── metrics/                  ← JSON metric results
│   └── charts/                   ← Saved visualizations
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Bootstrap the dataset

```bash
# Try Hillstrom (real marketing dataset), fallback to synthetic
python src/etl/bootstrap_data.py

# Or force synthetic with custom size
python src/etl/bootstrap_data.py --synthetic --n-samples 50000
```

### 3. Launch the dashboard

```bash
streamlit run dashboards/app.py
```

The dashboard will automatically run the full pipeline on first load (T-Learner, X-Learner, Uplift Tree) and cache results.

---

## 📐 Methodology

### Dataset: Hillstrom Email Marketing

The **Kevin Hillstrom MineThatData E-Mail Analytics Challenge** dataset contains ~65,000 customers from a real multichannel retailer randomized experiment:
- **Treatment**: Received men's email, women's email, or no email
- **Features**: Recency, purchase history, gender indicators, channel, zip code
- **Outcome**: Conversion (visited site / made a purchase) within 2 weeks

### Synthetic Data Fallback

If the dataset download fails, a synthetic dataset is generated with **known ground truth**:
- Heterogeneous treatment effects built in per quadrant
- True segment labels stored for validation

### Model 1: T-Learner (Two-Model)

Train two separate binary classifiers — one on the treated group, one on control:
```
μ̂₁(x) = E[Y | X=x, T=1]
μ̂₀(x) = E[Y | X=x, T=0]
τ̂(x) = μ̂₁(x) − μ̂₀(x)
```
Simple, interpretable, but can overfit on small treatment/control splits.
Base learner: **LightGBM**.

### Model 2: X-Learner (Cross-Fit)

More sophisticated 4-stage estimator by [Künzel et al. (2019)](https://arxiv.org/abs/1706.03461):
1. Fit μ̂₀ and μ̂₁ (same as T-Learner)
2. Impute treatment effects using cross-predictions:
   - Treated units: `D̃₁ = Y − μ̂₀(X)`
   - Control units: `D̃₀ = μ̂₁(X) − Y`
3. Fit two effect estimators τ̂₁(x) and τ̂₀(x) on these residuals
4. Average with propensity weights: `τ̂(x) = g(x)·τ̂₀(x) + (1−g(x))·τ̂₁(x)`

Advantage: Handles imbalanced treatment/control ratios better; typically outperforms T-Learner.

### Model 3: Uplift Random Forest

Uses `causalml`'s `UpliftRandomForestClassifier` which optimizes tree splits on **treatment effect heterogeneity** (KL divergence criterion) rather than standard impurity measures. Directly models the CATE.

---

## 📊 Evaluation Metrics

Standard classification metrics (accuracy, F1) are **meaningless** for uplift modeling — you never observe the counterfactual outcome for any individual. We use uplift-specific metrics:

### Qini Curve & Coefficient

Rank customers by predicted uplift (descending). For each top-k% of population:
```
Qini(k) = Σ(treated conversions) − Σ(control conversions) × (N_treated / N_control)
```
The Qini coefficient is the area between the model curve and the random targeting diagonal. Higher = better.

### AUUC (Area Under Uplift Curve)

For each top-k%, compute the observed ATE within that subgroup. Plot vs. k. Area under this curve = AUUC. A model with no uplift-ranking ability has AUUC equal to random.

---

## 📈 Results (Sample — fill in after running)

<p align="center">
  <img src="outputs/charts/qini_coefficients.png" width="48%" />
  <img src="outputs/charts/auuc_scores.png" width="48%" />
</p>

| Model | Qini Coefficient | AUUC | vs. Naive Response |
|---|---|---|---|
| T-Learner | **+56,551.4** | **+0.0206** | +14,690.4 Qini |
| X-Learner | +41,879.1 | +0.0190 | +18.2 Qini |
| Uplift Tree | *(install causalml)* | *(install causalml)* | — |
| Naive Response | +41,861.0 | +0.0145 | baseline |
| Random | 0.0 | 0.0 | — |

> **Note**: Results above are trained on an 80% sample of the Criteo Uplift v2.1 dataset (**11.2 million rows**).

### Segment Breakdown

| Segment | Count | % of Pop |
|---|---|---|
| **Sure Thing** | 5,592,812 | 50.0% |
| **Persuadable** | 5,590,093 | 50.0% |
| **Lost Cause** | 753 | <0.1% |
| **Sleeping Dog** | 15 | <0.1% |

### Business Impact

> "By targeting only the top **3%** of customers ranked by predicted uplift, we captured **46.4%** of total incremental conversions while spending only **3%** of the budget needed to contact everyone — a **97% spend reduction** vs. naive targeting, with ROI improving from −89% to +69%."

### 💡 Key Business Insights
1. **The "Do Not Disturb" reality**: In real-world digital advertising (like this 11M+ Criteo dataset), "Sleeping Dogs" (people who react negatively to ads) are incredibly rare (<0.1%). Digital ads mostly suffer from being ignored, not from causing active churn.
2. **The "Sure Thing" budget drain**: Exactly 50% of the customer base are "Sure Things" — people who will visit the website whether you show them an ad or not. The naive response model targets them heavily because they have a high overall conversion probability, completely wasting marketing budget.
3. **Extreme sparsity requires extreme precision**: The baseline effect of the ad was tiny (only a +1.03% lift on average). However, by isolating the exact 3% of users who are highly persuadable, the model acts as a scalpel, saving 97% of the budget while retaining almost half of the total campaign value.

---

## 🎯 Resume Bullet (fill in real numbers)

> "Built a causal uplift modeling system (T-Learner / X-Learner using LightGBM) on 11.2 million rows from the Criteo Uplift dataset to identify customers whose behavior is actually changed by treatment; achieved AUUC of **0.0206** (T-Learner), estimated **97% improvement** in campaign spend efficiency vs. naive response-model targeting, turning a −89% ROI campaign into a profitable +69% ROI campaign."

---

## 📚 References

- Künzel, S.R., et al. (2019). [Metalearners for estimating heterogeneous treatment effects using machine learning](https://arxiv.org/abs/1706.03461). *PNAS*.
- Radcliffe, N.J. (2007). [Using control groups to target on predicted lift](https://www.stochasticsolutions.com/pdf/sig-based-up-modeling.pdf). *DMA Analytics*.
- Gutierrez, P., & Gérardy, J.Y. (2017). [Causal inference and uplift modelling](https://proceedings.mlr.press/v67/gutierrez17a.html). *JMLR*.
- Chen, H., et al. (2020). [Causalml: Python package for causal machine learning](https://arxiv.org/abs/2002.11631).

---

## 📄 License

MIT License — see [LICENSE](LICENSE).
