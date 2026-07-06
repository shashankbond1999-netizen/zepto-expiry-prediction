import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

OUT_DIR = "/sessions/bold-upbeat-cray/mnt/outputs/zepto-expiry-prediction/"
df = pd.read_csv(OUT_DIR + "zepto_batch_risk_scores.csv")
fi = pd.read_csv(OUT_DIR + "feature_importance.csv")

plt.style.use("seaborn-v0_8-darkgrid")

# 1. Feature importance
fig, ax = plt.subplots(figsize=(7, 5))
top = fi.head(10).sort_values("importance")
ax.barh(top["feature"], top["importance"], color="#2E86AB")
ax.set_title("Top 10 Feature Importances - Waste Prediction Model")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_feature_importance.png", dpi=120)
plt.close()

# 2. Waste cost by risk tier
fig, ax = plt.subplots(figsize=(6, 4))
tier_cost = df.groupby("risk_tier", observed=True)["waste_cost"].sum().reindex(["Low", "Medium", "High"])
ax.bar(tier_cost.index, tier_cost.values, color=["#5B8C5A", "#F18F01", "#C73E1D"])
ax.set_title("Total Waste Cost by Predicted Risk Tier")
ax.set_ylabel("Waste Cost (Rs.)")
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_waste_cost_by_tier.png", dpi=120)
plt.close()

# 3. Waste rate by category
fig, ax = plt.subplots(figsize=(7, 4))
cat_waste = df.groupby("category")["waste_flag"].mean().sort_values(ascending=False) * 100
ax.barh(cat_waste.index, cat_waste.values, color="#A23B72")
ax.set_title("Actual Waste Rate by Category")
ax.set_xlabel("Waste Rate (%)")
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_waste_rate_by_category.png", dpi=120)
plt.close()

# 4. Sell-through % vs waste outcome (key driver visualization)
fig, ax = plt.subplots(figsize=(6, 5))
for flag, color, label in [(0, "#5B8C5A", "No Waste"), (1, "#C73E1D", "Waste")]:
    subset = df[df["waste_flag"] == flag]
    ax.scatter(subset["sell_through_pct"], subset["days_to_expiry"], s=8, alpha=0.35, color=color, label=label)
ax.set_xlabel("Sell-Through % at Inspection")
ax.set_ylabel("Days to Expiry at Inspection")
ax.set_title("Waste Outcome vs. Sell-Through % and Days to Expiry")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_sellthrough_vs_waste.png", dpi=120)
plt.close()

print("Charts saved: chart_feature_importance.png, chart_waste_cost_by_tier.png, chart_waste_rate_by_category.png, chart_sellthrough_vs_waste.png")
