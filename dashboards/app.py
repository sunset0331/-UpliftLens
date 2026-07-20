"""
UpliftLens — Streamlit Dashboard
==================================
A premium interactive dashboard for exploring causal uplift modeling results.

Run with:
    streamlit run dashboards/app.py

Pages:
    1. Overview         — Dataset summary, naive ATE, EDA
    2. Uplift Curves    — Qini & AUUC comparison across models + baselines
    3. Customer Segments — 4-quadrant breakdown with feature statistics
    4. What-If Simulator — Budget → optimal targeting → incremental lift
"""

import sys
from pathlib import Path

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging

logging.basicConfig(level=logging.WARNING)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UpliftLens | Causal Uplift Modeling",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #0a0f1e;
        --bg-card: #111827;
        --bg-card-hover: #1a2332;
        --border: #1e2d3d;
        --accent-blue: #3b82f6;
        --accent-purple: #8b5cf6;
        --accent-green: #22c55e;
        --accent-amber: #f59e0b;
        --accent-red: #ef4444;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #475569;
    }

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif !important;
    }

    .stApp {
        background: linear-gradient(135deg, #0a0f1e 0%, #0d1526 50%, #0a1628 100%);
    }

    /* Hide default Streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem !important; max-width: 1400px !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1526 0%, #0a0f1e 100%) !important;
        border-right: 1px solid #1e2d3d !important;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1a2332 100%);
        border: 1px solid #1e2d3d;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        border-radius: 16px 16px 0 0;
    }
    .metric-card.blue::before { background: linear-gradient(90deg, #3b82f6, #8b5cf6); }
    .metric-card.green::before { background: linear-gradient(90deg, #22c55e, #10b981); }
    .metric-card.amber::before { background: linear-gradient(90deg, #f59e0b, #ef4444); }
    .metric-card.purple::before { background: linear-gradient(90deg, #8b5cf6, #3b82f6); }

    .metric-card:hover {
        border-color: #3b82f6;
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(59, 130, 246, 0.15);
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #22c55e;
        margin-top: 0.25rem;
        font-weight: 500;
    }
    .metric-delta.negative { color: #ef4444; }

    /* Section headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 2rem 0 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #1e2d3d;
    }
    .section-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #f1f5f9;
    }
    .section-badge {
        background: linear-gradient(135deg, #3b82f6, #8b5cf6);
        color: white;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.05em;
    }

    /* Segment pills */
    .seg-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .seg-persuadable { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
    .seg-surething { background: rgba(59,130,246,0.15); color: #3b82f6; border: 1px solid rgba(59,130,246,0.3); }
    .seg-lostcause { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid rgba(148,163,184,0.3); }
    .seg-sleepingdog { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

    /* Info box */
    .info-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        font-size: 0.875rem;
        color: #93c5fd;
        line-height: 1.6;
    }

    /* Table */
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
    }
    .custom-table th {
        background: #1e2d3d;
        color: #94a3b8;
        text-transform: uppercase;
        font-size: 0.7rem;
        letter-spacing: 0.08em;
        padding: 0.75rem 1rem;
        text-align: left;
        font-weight: 600;
    }
    .custom-table td {
        padding: 0.75rem 1rem;
        border-bottom: 1px solid #1e2d3d;
        color: #e2e8f0;
    }
    .custom-table tr:last-child td { border-bottom: none; }
    .custom-table tr:hover td { background: rgba(255,255,255,0.02); }

    /* Slider override */
    .stSlider > div { padding: 0 !important; }

    /* Progress bar */
    .uplift-progress-bar {
        height: 8px;
        border-radius: 4px;
        background: #1e2d3d;
        overflow: hidden;
        margin-top: 0.25rem;
    }
    .uplift-progress-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #3b82f6, #22c55e);
        transition: width 0.5s ease;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Data & Model Loading (cached)
# ══════════════════════════════════════════════════════════════════════════════

PROCESSED_DIR = ROOT / "data" / "processed"

PLOT_COLORS = {
    "T-Learner": "#3b82f6",
    "X-Learner": "#8b5cf6",
    "Uplift Tree": "#22c55e",
    "Naive Response": "#f59e0b",
    "Random": "#475569",
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load processed dataset (Hillstrom or synthetic)."""
    for name in ["hillstrom.csv", "synthetic.csv"]:
        path = PROCESSED_DIR / name
        if path.exists():
            return pd.read_csv(path), name.replace(".csv", "")

    # Generate synthetic if nothing found
    from src.etl.bootstrap_data import generate_synthetic
    df = generate_synthetic(n_samples=50_000)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "synthetic.csv", index=False)
    return df, "synthetic"


@st.cache_resource(show_spinner=False)
def run_full_pipeline(dataset_name: str):
    """Run all models and evaluations, return results dict."""
    from src.etl.bootstrap_data import generate_synthetic
    from src.models.t_learner import run_t_learner
    from src.models.x_learner import run_x_learner
    from src.models.uplift_tree import run_uplift_tree
    from src.models.segment import assign_segments, segment_statistics
    from src.evaluation.qini import compare_models_qini
    from src.evaluation.auuc import compare_models_auuc
    from sklearn.ensemble import GradientBoostingClassifier

    df, _ = load_data()

    FEATURE_COLS = [c for c in df.columns if c not in
                    {"treatment", "conversion", "true_segment", "true_uplift",
                     "segment", "treatment_type", "visit", "spend"}]

    # ── Fit models ────────────────────────────────────────────────────────────
    t_model, t_uplift = run_t_learner(df, save=False)
    x_model, x_uplift = run_x_learner(df, save=False)
    tree_model, tree_uplift = run_uplift_tree(df, save=False)

    # Naive response model (no causal awareness — just predicts outcome)
    from sklearn.ensemble import GradientBoostingClassifier
    naive_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
    naive_clf.fit(df[FEATURE_COLS].values, df["conversion"].values)
    naive_scores = naive_clf.predict_proba(df[FEATURE_COLS].values)[:, 1]

    y = df["conversion"].values
    t = df["treatment"].values

    model_scores = {
        "T-Learner": t_uplift,
        "X-Learner": x_uplift,
        "Uplift Tree": tree_uplift,
        "Naive Response": naive_scores,
    }

    # ── Evaluation ────────────────────────────────────────────────────────────
    qini_results = compare_models_qini(y, t, model_scores)
    auuc_results = compare_models_auuc(y, t, model_scores)

    # ── Segmentation ──────────────────────────────────────────────────────────
    baseline_prob = t_model.predict_proba_control(df)
    segments = assign_segments(x_uplift, baseline_prob=baseline_prob)
    df["predicted_uplift"] = x_uplift
    df["baseline_prob"] = baseline_prob
    df["segment"] = segments
    seg_stats = segment_statistics(df, segments, uplift_col="predicted_uplift")

    return {
        "df": df,
        "feature_cols": FEATURE_COLS,
        "t_uplift": t_uplift,
        "x_uplift": x_uplift,
        "tree_uplift": tree_uplift,
        "naive_scores": naive_scores,
        "model_scores": model_scores,
        "qini_results": qini_results,
        "auuc_results": auuc_results,
        "segments": segments,
        "seg_stats": seg_stats,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding: 1rem 0; border-bottom: 1px solid #1e2d3d; margin-bottom: 1.5rem;">
        <div style="font-size: 1.5rem; font-weight: 700; color: #f1f5f9;">
            🔬 UpliftLens
        </div>
        <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem;">
            Causal Uplift Modeling
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["📊 Overview", "📈 Uplift Curves", "🧩 Customer Segments", "⚡ What-If Simulator"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 0.7rem; color: #475569; line-height: 1.6;">
        <b style="color: #64748b;">Models</b><br>
        • T-Learner (Two-model)<br>
        • X-Learner (Cross-fit)<br>
        • Uplift Tree<br>
        • Naive Response (baseline)<br><br>
        <b style="color: #64748b;">Metrics</b><br>
        • Qini Coefficient<br>
        • AUUC<br>
        • 4-Quadrant Segmentation
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Load Data & Run Pipeline
# ══════════════════════════════════════════════════════════════════════════════

with st.spinner("🚀 Running uplift pipeline... (first load only, ~60s)"):
    (df, dataset_name) = load_data()
    results = run_full_pipeline(dataset_name)

df = results["df"]


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1: Overview
# ══════════════════════════════════════════════════════════════════════════════

if page == "📊 Overview":
    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h1 style="font-size: 2rem; font-weight: 700; color: #f1f5f9; margin: 0;">
            Causal Uplift Modeling
        </h1>
        <p style="color: #94a3b8; margin: 0.5rem 0 0; font-size: 1rem;">
            Identifying customers whose behavior is <em>actually changed</em> by a campaign — not just those who would have converted anyway.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Key metrics
    y = df["conversion"].values
    t = df["treatment"].values
    ate = y[t == 1].mean() - y[t == 0].mean()
    n_persuadables = (results["segments"] == "Persuadable").sum()
    best_model = max(results["qini_results"]["coefficients"], key=results["qini_results"]["coefficients"].get)
    best_qini = results["qini_results"]["coefficients"][best_model]
    best_auuc = results["auuc_results"]["auuc"][best_model]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card blue">
            <div class="metric-label">Total Customers</div>
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-delta">Dataset: {dataset_name}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card green">
            <div class="metric-label">Naive ATE</div>
            <div class="metric-value">{ate:+.3f}</div>
            <div class="metric-delta">Treatment − Control conversion rate</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card purple">
            <div class="metric-label">Best Qini Coeff</div>
            <div class="metric-value">{best_qini:+.0f}</div>
            <div class="metric-delta">{best_model}</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card amber">
            <div class="metric-label">Persuadables</div>
            <div class="metric-value">{n_persuadables:,}</div>
            <div class="metric-delta">{n_persuadables/len(df):.0%} of population</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # EDA charts
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-header"><span class="section-title">Conversion Rates by Group</span><span class="section-badge">EDA</span></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        The <b>naive ATE</b> is the overall difference in conversion rate between treated and control.
        But this single number hides huge heterogeneity — some customers respond strongly, others not at all, some negatively.
        </div>""", unsafe_allow_html=True)

        treated_conv = y[t == 1].mean()
        control_conv = y[t == 0].mean()
        fig_conv = go.Figure(data=[
            go.Bar(
                x=["Control Group", "Treated Group"],
                y=[control_conv * 100, treated_conv * 100],
                marker_color=["#475569", "#3b82f6"],
                marker_line_color=["#64748b", "#60a5fa"],
                marker_line_width=1.5,
                text=[f"{control_conv:.1%}", f"{treated_conv:.1%}"],
                textposition="outside",
                textfont=dict(color="#f1f5f9", size=14, family="JetBrains Mono"),
            )
        ])
        fig_conv.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", family="Inter"),
            yaxis=dict(title="Conversion Rate (%)", gridcolor="#1e2d3d", zerolinecolor="#1e2d3d"),
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            margin=dict(t=20, b=20, l=20, r=20),
            height=280,
            showlegend=False,
            annotations=[dict(
                x=0.5, y=1.05, xref="paper", yref="paper",
                text=f"Naive ATE = {ate:+.3f} ({ate*100:+.1f} pp)",
                showarrow=False, font=dict(color="#22c55e", size=13, family="JetBrains Mono"),
            )],
        )
        st.plotly_chart(fig_conv, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header"><span class="section-title">Uplift Score Distribution</span><span class="section-badge">X-Learner</span></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        Predicted individual uplift scores from the X-Learner. Positive = treatment helps;
        negative = treatment hurts. The wide spread shows <b>heterogeneous treatment effects</b>.
        </div>""", unsafe_allow_html=True)

        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=results["x_uplift"],
            nbinsx=60,
            marker_color="#8b5cf6",
            marker_line_color="#a78bfa",
            marker_line_width=0.5,
            opacity=0.85,
            name="X-Learner Uplift",
        ))
        fig_hist.add_vline(x=0, line_dash="dash", line_color="#ef4444", line_width=2)
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8", family="Inter"),
            xaxis=dict(title="Predicted Uplift τ̂(x)", gridcolor="#1e2d3d"),
            yaxis=dict(title="Count", gridcolor="#1e2d3d"),
            margin=dict(t=20, b=20, l=20, r=20),
            height=280,
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # Why naive targeting misses heterogeneity
    st.markdown('<div class="section-header"><span class="section-title">Why Naive Targeting Fails</span><span class="section-badge">INSIGHT</span></div>', unsafe_allow_html=True)

    seg_counts = pd.Series(results["segments"]).value_counts()
    seg_order = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    seg_colors_list = ["#22c55e", "#3b82f6", "#94a3b8", "#ef4444"]

    fig_seg = go.Figure(data=[
        go.Pie(
            labels=seg_order,
            values=[seg_counts.get(s, 0) for s in seg_order],
            marker_colors=seg_colors_list,
            hole=0.55,
            textinfo="label+percent",
            textfont=dict(family="Inter", size=12),
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    ])
    fig_seg.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f1f5f9", family="Inter"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=300,
        showlegend=True,
        legend=dict(
            orientation="v",
            font=dict(color="#94a3b8"),
            bgcolor="rgba(0,0,0,0)",
        ),
        annotations=[dict(
            text="Segments", x=0.5, y=0.5, font_size=14,
            showarrow=False, font_color="#94a3b8",
        )],
    )

    col_pie, col_explain = st.columns([1, 1])
    with col_pie:
        st.plotly_chart(fig_seg, use_container_width=True)
    with col_explain:
        st.markdown("""
        <div style="padding: 1rem 0; line-height: 1.8;">
        <div style="margin-bottom: 1rem;">
            <span class="seg-pill seg-persuadable">✓ Persuadables</span>
            <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 0.4rem;">
            Respond <em>only</em> if treated. These are your gold. A naive response model mixes them with Sure Things.
            </div>
        </div>
        <div style="margin-bottom: 1rem;">
            <span class="seg-pill seg-surething">~ Sure Things</span>
            <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 0.4rem;">
            Would have converted anyway. Targeting wastes budget — high predicted response, low uplift.
            </div>
        </div>
        <div style="margin-bottom: 1rem;">
            <span class="seg-pill seg-lostcause">✗ Lost Causes</span>
            <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 0.4rem;">
            Never convert. Skip entirely.
            </div>
        </div>
        <div>
            <span class="seg-pill seg-sleepingdog">⚠ Sleeping Dogs</span>
            <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 0.4rem;">
            Actively hurt by treatment — they convert <em>less</em> if contacted. Avoid!
            </div>
        </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2: Uplift Curves
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Uplift Curves":
    st.markdown("""
    <h1 style="font-size: 2rem; font-weight: 700; color: #f1f5f9; margin-bottom: 0.5rem;">
        Uplift Model Evaluation
    </h1>
    <p style="color: #94a3b8; margin-bottom: 2rem;">
        Qini curves and AUUC scores comparing uplift models against baselines.
        Higher curves = better targeting efficiency.
    </p>
    """, unsafe_allow_html=True)

    # Qini coefficients as metric cards
    qini_coefs = results["qini_results"]["coefficients"]
    auuc_scores = results["auuc_results"]["auuc"]
    random_qini_coef = 0.0

    cols = st.columns(len(qini_coefs))
    color_classes = ["blue", "purple", "green", "amber"]
    for i, (name, coef) in enumerate(sorted(qini_coefs.items(), key=lambda x: -x[1])):
        with cols[i]:
            auuc = auuc_scores.get(name, 0)
            color_cls = color_classes[i % len(color_classes)]
            vs_random = coef - random_qini_coef
            st.markdown(f"""
            <div class="metric-card {color_cls}">
                <div class="metric-label">{name}</div>
                <div class="metric-value" style="font-size: 1.5rem;">{coef:+.1f}</div>
                <div class="metric-delta">Qini | AUUC: {auuc:+.4f}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📈 Qini Curve", "📊 Uplift Curve (AUUC)"])

    with tab1:
        st.markdown("""
        <div class="info-box">
        <b>Qini Curve</b>: For each fraction of customers targeted (ranked by predicted uplift, best first),
        shows cumulative <em>incremental</em> conversions = treated conversions minus expected control conversions.
        The diagonal is random targeting. Area between model curve and diagonal = Qini coefficient.
        </div>""", unsafe_allow_html=True)

        fig_qini = go.Figure()

        # Random baseline
        r_fracs, r_vals = results["qini_results"]["random"]
        fig_qini.add_trace(go.Scatter(
            x=r_fracs * 100, y=r_vals,
            mode="lines",
            name="Random",
            line=dict(color="#475569", dash="dash", width=2),
        ))

        for name, (fracs, vals) in results["qini_results"]["curves"].items():
            fig_qini.add_trace(go.Scatter(
                x=fracs * 100, y=vals,
                mode="lines",
                name=f"{name} (Q={qini_coefs[name]:+.1f})",
                line=dict(color=PLOT_COLORS[name], width=2.5),
                hovertemplate=f"<b>{name}</b><br>Targeted: %{{x:.1f}}%<br>Incremental: %{{y:.1f}}<extra></extra>",
            ))

        fig_qini.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.8)",
            font=dict(color="#94a3b8", family="Inter"),
            xaxis=dict(title="% Population Targeted", gridcolor="#1e2d3d", ticksuffix="%"),
            yaxis=dict(title="Cumulative Incremental Conversions", gridcolor="#1e2d3d"),
            legend=dict(
                bgcolor="rgba(17,24,39,0.9)",
                bordercolor="#1e2d3d",
                borderwidth=1,
                font=dict(color="#f1f5f9"),
            ),
            margin=dict(t=30, b=50, l=60, r=30),
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_qini, use_container_width=True)

    with tab2:
        st.markdown("""
        <div class="info-box">
        <b>Uplift Curve</b>: Shows the average treatment effect (ATE) within the top-k% of customers
        ranked by predicted uplift. For a perfect model, the top customers all show maximum ATE;
        the curve slopes downward as we include less persuadable customers.
        </div>""", unsafe_allow_html=True)

        fig_auuc = go.Figure()

        r_fracs, r_vals = results["auuc_results"]["random"]
        r_vals_clean = np.nan_to_num(r_vals, nan=0.0)
        fig_auuc.add_trace(go.Scatter(
            x=r_fracs * 100, y=r_vals_clean,
            mode="lines",
            name=f"Random (ATE={results['auuc_results']['global_ate']:.4f})",
            line=dict(color="#475569", dash="dash", width=2),
        ))

        for name, (fracs, vals) in results["auuc_results"]["curves"].items():
            vals_clean = np.nan_to_num(vals, nan=0.0)
            fig_auuc.add_trace(go.Scatter(
                x=fracs * 100, y=vals_clean,
                mode="lines",
                name=f"{name} (AUUC={auuc_scores[name]:+.4f})",
                line=dict(color=PLOT_COLORS[name], width=2.5),
                hovertemplate=f"<b>{name}</b><br>Targeted: %{{x:.1f}}%<br>ATE: %{{y:.4f}}<extra></extra>",
            ))

        fig_auuc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.8)",
            font=dict(color="#94a3b8", family="Inter"),
            xaxis=dict(title="% Population Targeted", gridcolor="#1e2d3d", ticksuffix="%"),
            yaxis=dict(title="Average Treatment Effect (ATE)", gridcolor="#1e2d3d", tickformat=".3f"),
            legend=dict(
                bgcolor="rgba(17,24,39,0.9)",
                bordercolor="#1e2d3d",
                borderwidth=1,
                font=dict(color="#f1f5f9"),
            ),
            margin=dict(t=30, b=50, l=70, r=30),
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_auuc, use_container_width=True)

    # Model comparison table
    st.markdown('<div class="section-header"><span class="section-title">Model Comparison</span></div>', unsafe_allow_html=True)

    comparison_rows = []
    for name in sorted(qini_coefs.keys(), key=lambda x: -qini_coefs[x]):
        comparison_rows.append({
            "Model": name,
            "Qini Coefficient": f"{qini_coefs[name]:+.2f}",
            "AUUC": f"{auuc_scores.get(name, 0):+.4f}",
            "vs. Random Qini": f"{qini_coefs[name] - random_qini_coef:+.2f}",
            "Rank": "🥇" if name == list(sorted(qini_coefs.keys(), key=lambda x: -qini_coefs[x]))[0]
                    else ("🥈" if name == list(sorted(qini_coefs.keys(), key=lambda x: -qini_coefs[x]))[1] else "")
        })

    comp_df = pd.DataFrame(comparison_rows)
    st.dataframe(
        comp_df.style.set_properties(**{
            "background-color": "#111827",
            "color": "#e2e8f0",
            "border-color": "#1e2d3d",
        }),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3: Customer Segments
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🧩 Customer Segments":
    st.markdown("""
    <h1 style="font-size: 2rem; font-weight: 700; color: #f1f5f9; margin-bottom: 0.5rem;">
        Customer Segments
    </h1>
    <p style="color: #94a3b8; margin-bottom: 2rem;">
        Four-quadrant segmentation based on predicted uplift and baseline response probability.
    </p>
    """, unsafe_allow_html=True)

    seg_stats = results["seg_stats"]
    seg_colors = {"Persuadable": "#22c55e", "Sure Thing": "#3b82f6",
                  "Lost Cause": "#94a3b8", "Sleeping Dog": "#ef4444"}

    # Segment metric cards
    seg_order = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    cols = st.columns(4)
    for i, seg in enumerate(seg_order):
        if seg not in seg_stats.index:
            continue
        row = seg_stats.loc[seg]
        color = seg_colors[seg]
        with cols[i]:
            conv_t = row.get("conversion_rate_treated", 0) or 0
            conv_c = row.get("conversion_rate_control", 0) or 0
            ate_seg = conv_t - conv_c
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #111827, #1a2332);
                        border: 1px solid {color}33; border-radius: 16px; padding: 1.25rem;
                        border-top: 3px solid {color}; text-align: center;">
                <div style="font-size: 0.7rem; font-weight: 600; color: {color};
                            text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem;">
                    {seg}
                </div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #f1f5f9;
                            font-family: 'JetBrains Mono', monospace;">
                    {int(row['count']):,}
                </div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem;">
                    {row['pct_of_population']:.1f}% of customers
                </div>
                <div style="margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid #1e2d3d;">
                    <div style="font-size: 0.7rem; color: #64748b;">Segment ATE</div>
                    <div style="font-size: 1rem; font-weight: 600; color: {color};
                                font-family: 'JetBrains Mono', monospace;">
                        {ate_seg:+.3f}
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2D scatter: uplift vs baseline
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown('<div class="section-header"><span class="section-title">Uplift × Baseline Space</span></div>', unsafe_allow_html=True)

        sample_df = df.sample(min(5000, len(df)), random_state=42)
        seg_color_list = [seg_colors.get(s, "#94a3b8") for s in sample_df["segment"]]

        fig_scatter = go.Figure()
        for seg in seg_order:
            mask = sample_df["segment"] == seg
            sub = sample_df[mask]
            fig_scatter.add_trace(go.Scatter(
                x=sub["baseline_prob"],
                y=sub["predicted_uplift"],
                mode="markers",
                name=seg,
                marker=dict(
                    color=seg_colors[seg],
                    size=4,
                    opacity=0.6,
                ),
                hovertemplate=f"<b>{seg}</b><br>Baseline: %{{x:.3f}}<br>Uplift: %{{y:.3f}}<extra></extra>",
            ))

        # Add quadrant lines
        median_baseline = float(df["baseline_prob"].median())
        fig_scatter.add_hline(y=0, line_color="#475569", line_dash="dash", line_width=1)
        fig_scatter.add_vline(x=median_baseline, line_color="#475569", line_dash="dash", line_width=1)

        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.8)",
            font=dict(color="#94a3b8", family="Inter"),
            xaxis=dict(title="Baseline Conversion Prob. P(Y=1|X,T=0)", gridcolor="#1e2d3d"),
            yaxis=dict(title="Predicted Uplift τ̂(x)", gridcolor="#1e2d3d"),
            legend=dict(
                bgcolor="rgba(17,24,39,0.9)",
                bordercolor="#1e2d3d",
                font=dict(color="#f1f5f9"),
            ),
            margin=dict(t=20, b=50, l=60, r=20),
            height=380,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header"><span class="section-title">Segment Stats</span></div>', unsafe_allow_html=True)
        for seg in seg_order:
            if seg not in seg_stats.index:
                continue
            row = seg_stats.loc[seg]
            color = seg_colors[seg]
            conv_t = row.get("conversion_rate_treated", 0) or 0
            conv_c = row.get("conversion_rate_control", 0) or 0
            from src.models.segment import SEGMENT_DESCRIPTIONS
            st.markdown(f"""
            <div style="background: #111827; border: 1px solid {color}22;
                        border-left: 3px solid {color}; border-radius: 8px;
                        padding: 0.85rem 1rem; margin-bottom: 0.75rem;">
                <div style="font-weight: 600; color: {color}; font-size: 0.85rem;">{seg}</div>
                <div style="color: #94a3b8; font-size: 0.75rem; margin: 0.25rem 0;">
                    {SEGMENT_DESCRIPTIONS[seg]}
                </div>
                <div style="display: flex; gap: 1.5rem; margin-top: 0.5rem; font-size: 0.75rem;">
                    <div><span style="color: #475569;">Treated CR: </span>
                         <span style="color: #f1f5f9; font-family: monospace;">{conv_t:.1%}</span></div>
                    <div><span style="color: #475569;">Control CR: </span>
                         <span style="color: #f1f5f9; font-family: monospace;">{conv_c:.1%}</span></div>
                </div>
            </div>""", unsafe_allow_html=True)

    # Conversion rate comparison by segment
    st.markdown('<div class="section-header"><span class="section-title">Conversion Rates by Segment</span></div>', unsafe_allow_html=True)

    seg_names_plot = []
    cr_treated_plot = []
    cr_control_plot = []
    for seg in seg_order:
        if seg not in seg_stats.index:
            continue
        row = seg_stats.loc[seg]
        seg_names_plot.append(seg)
        cr_treated_plot.append(row.get("conversion_rate_treated", 0) or 0)
        cr_control_plot.append(row.get("conversion_rate_control", 0) or 0)

    fig_cr = go.Figure(data=[
        go.Bar(name="Treated", x=seg_names_plot,
               y=[v * 100 for v in cr_treated_plot],
               marker_color="#3b82f6", marker_line_color="#60a5fa", marker_line_width=1),
        go.Bar(name="Control", x=seg_names_plot,
               y=[v * 100 for v in cr_control_plot],
               marker_color="#475569", marker_line_color="#64748b", marker_line_width=1),
    ])
    fig_cr.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.8)",
        font=dict(color="#94a3b8", family="Inter"),
        yaxis=dict(title="Conversion Rate (%)", gridcolor="#1e2d3d", ticksuffix="%"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        legend=dict(bgcolor="rgba(17,24,39,0.9)", bordercolor="#1e2d3d", font=dict(color="#f1f5f9")),
        margin=dict(t=20, b=20, l=60, r=20),
        height=280,
    )
    st.plotly_chart(fig_cr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4: What-If Simulator
# ══════════════════════════════════════════════════════════════════════════════

elif page == "⚡ What-If Simulator":
    from src.evaluation.business_impact import simulate_campaign, efficiency_report

    st.markdown("""
    <h1 style="font-size: 2rem; font-weight: 700; color: #f1f5f9; margin-bottom: 0.5rem;">
        Campaign ROI Simulator
    </h1>
    <p style="color: #94a3b8; margin-bottom: 2rem;">
        Given a campaign budget, find the optimal targeting size and estimate incremental conversions
        using the X-Learner's predicted uplift scores.
    </p>
    """, unsafe_allow_html=True)

    # Controls
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        cost_per_contact = st.slider(
            "Cost per contact ($)", min_value=0.5, max_value=20.0, value=2.0, step=0.5,
            help="Marketing cost to contact one customer."
        )
    with col_c2:
        value_per_conversion = st.slider(
            "Value per conversion ($)", min_value=5.0, max_value=200.0, value=25.0, step=5.0,
            help="Expected revenue from one incremental conversion."
        )
    with col_c3:
        budget = st.slider(
            "Total Budget ($)", min_value=1_000, max_value=int(len(df) * 5),
            value=int(len(df) * 0.4 * cost_per_contact),
            step=1_000,
            help="Total marketing budget for this campaign."
        )

    # Run simulation
    with st.spinner("Simulating campaign outcomes..."):
        df_sim = simulate_campaign(
            uplift_scores=results["x_uplift"],
            y_true=df["conversion"].values,
            treatment=df["treatment"].values,
            cost_per_contact=cost_per_contact,
            value_per_conversion=value_per_conversion,
        )

    # Find budget-constrained optimal
    affordable = df_sim[df_sim["spend"] <= budget]
    if affordable.empty:
        st.warning("Budget too low to target any meaningful fraction. Try increasing it.")
    else:
        best = affordable.loc[affordable["profit"].idxmax()]
        naive_profit = df_sim.iloc[-1]["revenue"] - df_sim.iloc[-1]["spend"]

        # Impact metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card green">
                <div class="metric-label">Optimal Targeting</div>
                <div class="metric-value">{best['targeting_fraction']:.0%}</div>
                <div class="metric-delta">of {len(df):,} customers</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card blue">
                <div class="metric-label">Incremental Conversions</div>
                <div class="metric-value">{best['incremental_conversions']:.0f}</div>
                <div class="metric-delta">{best['pct_incremental_captured']:.1f}% of total lift captured</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            spend_saved_pct = (1 - best['targeting_fraction']) * 100
            st.markdown(f"""
            <div class="metric-card amber">
                <div class="metric-label">Spend Saved vs. All</div>
                <div class="metric-value">{spend_saved_pct:.0f}%</div>
                <div class="metric-delta">${best['spend']:,.0f} vs ${df_sim.iloc[-1]['spend']:,.0f}</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            roi_improvement = best["roi_pct"] - df_sim.iloc[-1]["roi_pct"]
            st.markdown(f"""
            <div class="metric-card purple">
                <div class="metric-label">ROI</div>
                <div class="metric-value">{best['roi_pct']:.0f}%</div>
                <div class="metric-delta">{roi_improvement:+.0f}pp vs targeting all</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Main simulator chart
        st.markdown('<div class="section-header"><span class="section-title">Incremental Conversions vs. % Targeted</span></div>', unsafe_allow_html=True)

        fig_sim = make_subplots(specs=[[{"secondary_y": True}]])

        fig_sim.add_trace(go.Scatter(
            x=df_sim["targeting_fraction"] * 100,
            y=df_sim["incremental_conversions"],
            mode="lines",
            name="X-Learner Targeting",
            line=dict(color="#8b5cf6", width=3),
            fill="tozeroy",
            fillcolor="rgba(139,92,246,0.1)",
        ), secondary_y=False)

        fig_sim.add_trace(go.Scatter(
            x=df_sim["targeting_fraction"] * 100,
            y=df_sim["roi_pct"],
            mode="lines",
            name="ROI %",
            line=dict(color="#22c55e", width=2, dash="dot"),
        ), secondary_y=True)

        # Budget line
        budget_frac = best["targeting_fraction"] * 100
        fig_sim.add_vline(
            x=budget_frac,
            line_color="#f59e0b",
            line_dash="dash",
            line_width=2,
            annotation_text=f"Budget limit: {budget_frac:.0f}%",
            annotation_font_color="#f59e0b",
        )

        fig_sim.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.8)",
            font=dict(color="#94a3b8", family="Inter"),
            xaxis=dict(title="% Population Targeted", gridcolor="#1e2d3d", ticksuffix="%"),
            margin=dict(t=30, b=50, l=60, r=60),
            height=380,
            legend=dict(bgcolor="rgba(17,24,39,0.9)", bordercolor="#1e2d3d", font=dict(color="#f1f5f9")),
            hovermode="x unified",
        )
        fig_sim.update_yaxes(
            title_text="Incremental Conversions",
            gridcolor="#1e2d3d", secondary_y=False
        )
        fig_sim.update_yaxes(
            title_text="ROI %",
            gridcolor="rgba(0,0,0,0)",
            secondary_y=True,
            tickcolor="#22c55e",
            title_font_color="#22c55e",
        )
        st.plotly_chart(fig_sim, use_container_width=True)

        # Efficiency table
        st.markdown('<div class="section-header"><span class="section-title">Targeting Efficiency Breakdown</span></div>', unsafe_allow_html=True)
        eff_df = efficiency_report(df_sim)
        st.dataframe(
            eff_df.style.set_properties(**{"background-color": "#111827", "color": "#e2e8f0"}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(f"""
        <div class="info-box" style="margin-top: 1.5rem;">
        <b>Key Insight:</b> By targeting only the top <b>{best['targeting_fraction']:.0%}</b> of customers
        ranked by predicted uplift, we capture <b>{best['pct_incremental_captured']:.1f}%</b> of total
        incremental conversions while spending only <b>{best['targeting_fraction']:.0%}</b> of the budget
        needed to contact everyone — a <b>{spend_saved_pct:.0f}% spend reduction</b> vs. naive targeting.
        </div>""", unsafe_allow_html=True)
