# UpliftLens — Technical Methodology

## The Fundamental Problem of Causal Inference

For any individual customer `i`, we observe either their outcome under treatment (`Y_i(1)`) or under control (`Y_i(0)`), but **never both simultaneously**. The individual treatment effect is:

```
τᵢ = Y_i(1) − Y_i(0)
```

This is fundamentally unobservable for any single unit. We instead estimate the **Conditional Average Treatment Effect (CATE)**:

```
τ(x) = E[Y(1) − Y(0) | X = x]
```

Under **randomized experiment assumptions** (unconfoundedness, SUTVA), this reduces to:
```
τ(x) = E[Y | X=x, T=1] − E[Y | X=x, T=0]
```

## Meta-Learner Approaches

Meta-learners are frameworks that use standard supervised learning algorithms as sub-components to estimate CATEs.

### T-Learner (Two-model)

**Bias/variance**: Low bias if base learner is flexible, but can be high variance if treatment and control sub-samples are small.

**When to use**: Simple baseline; large balanced experiments.

### X-Learner (Cross-fit)

**Key advantage**: In step 2, we use the *opposite* group's model to compute counterfactual predictions, then fit effect estimators on these "pseudo-residuals." This makes X-Learner robust to **imbalanced treatment/control ratios**.

**Propensity weighting**: The final estimate `g(x)·τ̂₀(x) + (1-g(x))·τ̂₁(x)` upweights the estimate from the *smaller* group. In a balanced RCT, g ≈ 0.5 and the two are equal.

### Uplift Tree (Direct optimization)

Rather than converting a classification objective, the tree splits maximize the **treatment effect heterogeneity** using the KL divergence criterion:

```
KL(p_t || p_c) = p_t log(p_t / p_c) + (1-p_t) log((1-p_t)/(1-p_c))
```

where `p_t` and `p_c` are the conversion rates in the treated and control sub-group at each leaf.

## Qini Curve Details

The Qini curve was proposed by Radcliffe (2007). For a population sorted by predicted uplift score `ŝ(x)` in descending order:

```
Q(k) = nᵗₖ · (cᵗₖ/nᵗₖ − cᶜₖ/nᶜₖ · nᵗ/nᶜ)
```

where:
- `k` = fraction of population targeted
- `nᵗₖ`, `nᶜₖ` = number of treated / control in top-k
- `cᵗₖ`, `cᶜₖ` = conversions among treated / control in top-k
- `nᵗ`, `nᶜ` = total treated / control

The **Qini coefficient** is: `∫₀¹ Q(k) dk − ∫₀¹ Qrandom(k) dk`

## AUUC Details

AUUC = Area Under the Uplift Curve, where the uplift curve plots the **average treatment effect within the top-k% of customers** vs. k:

```
ATE(k) = E[Y | T=1, top-k%] − E[Y | T=0, top-k%]
```

AUUC = `∫₀¹ ATE(k) dk`

Normalized AUUC subtracts the area under random targeting (global ATE line).

## Segmentation Logic

Given predicted uplift `τ̂(x)` and baseline probability `μ̂₀(x)`:

```
Persuadable  ↔  τ̂(x) ≥ 0  AND  μ̂₀(x) < median(μ̂₀)
Sure Thing   ↔  τ̂(x) ≥ 0  AND  μ̂₀(x) ≥ median(μ̂₀)
Lost Cause   ↔  τ̂(x) < 0  AND  μ̂₀(x) < median(μ̂₀)
Sleeping Dog ↔  τ̂(x) < 0  AND  μ̂₀(x) ≥ median(μ̂₀)
```

The threshold of 0 for uplift is natural (positive vs. negative treatment effect). The median split on baseline separates high vs. low baseline responders.

## Causal Validity Assumptions

This analysis is valid under:
1. **Unconfoundedness** (ignorability): Treatment is independent of potential outcomes given observed covariates: `T ⊥ (Y(0), Y(1)) | X`
2. **Overlap** (positivity): `0 < P(T=1|X=x) < 1` for all x in the support.
3. **SUTVA**: No interference between units; only one version of treatment.

In a **randomized controlled experiment** (which both Hillstrom and the synthetic data simulate), all three assumptions hold by design. In observational data, additional deconfounding is required.
