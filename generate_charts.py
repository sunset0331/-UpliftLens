import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Setup paths
ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "outputs" / "metrics" / "pipeline_results.json"
CHARTS = ROOT / "outputs" / "charts"

# Read metrics
with open(METRICS, "r") as f:
    results = json.load(f)

qini = results["qini_coefficients"]
auuc = results["auuc_scores"]

# 1. Bar Chart for Qini Coefficients
plt.figure(figsize=(8, 5))
sns.set_theme(style="whitegrid")
models = list(qini.keys())
scores = list(qini.values())

ax = sns.barplot(x=scores, y=models, palette="Blues_d")
plt.title("Model Performance: Qini Coefficient", fontsize=14, pad=15)
plt.xlabel("Qini Coefficient (Higher is Better)")
plt.ylabel("")

# Add value labels
for i, v in enumerate(scores):
    ax.text(v + (max(scores) * 0.01), i, f"{v:,.0f}", va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(CHARTS / "qini_coefficients.png", dpi=300)
print(f"Saved {CHARTS / 'qini_coefficients.png'}")
plt.close()

# 2. Bar Chart for AUUC Scores
plt.figure(figsize=(8, 5))
models_auuc = list(auuc.keys())
scores_auuc = list(auuc.values())

ax = sns.barplot(x=scores_auuc, y=models_auuc, palette="Greens_d")
plt.title("Model Performance: Area Under Uplift Curve (AUUC)", fontsize=14, pad=15)
plt.xlabel("AUUC (Higher is Better)")
plt.ylabel("")

# Add value labels
for i, v in enumerate(scores_auuc):
    ax.text(v + (max(scores_auuc) * 0.01), i, f"{v:.4f}", va='center', fontweight='bold')

plt.tight_layout()
plt.savefig(CHARTS / "auuc_scores.png", dpi=300)
print(f"Saved {CHARTS / 'auuc_scores.png'}")
plt.close()
