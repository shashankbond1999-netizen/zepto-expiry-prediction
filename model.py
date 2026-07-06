"""
Zepto Expiry Prediction - ML Model
------------------------------------
Trains a classifier to predict whether a perishable batch will end up wasted
(waste_flag) using only features known at an early inspection point (not the
eventual outcome). Also fits a regression model for expected wasted_units.

Run: python3 model.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix,
                              mean_absolute_error, r2_score)

DATA_PATH = "/sessions/bold-upbeat-cray/mnt/outputs/zepto-expiry-prediction/zepto_batch_expiry_data.csv"
OUT_DIR = "/sessions/bold-upbeat-cray/mnt/outputs/zepto-expiry-prediction/"

df = pd.read_csv(DATA_PATH)

FEATURES_NUM = ["shelf_life_days", "unit_cost", "unit_price", "batch_qty",
                "days_since_received", "days_to_expiry", "current_stock",
                "cum_units_sold", "sell_through_pct", "avg_daily_velocity",
                "promo_active", "discount_pct"]
FEATURES_CAT = ["category", "city"]
TARGET_CLF = "waste_flag"
TARGET_REG = "wasted_units"

X = df[FEATURES_NUM + FEATURES_CAT]
y_clf = df[TARGET_CLF]
y_reg = df[TARGET_REG]

X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test = train_test_split(
    X, y_clf, y_reg, test_size=0.25, random_state=42, stratify=y_clf
)

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
], remainder="passthrough")

# --- Classification: will this batch waste? ---
clf_pipeline = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")),
])
clf_pipeline.fit(X_train, yclf_train)
yclf_pred = clf_pipeline.predict(X_test)
yclf_proba = clf_pipeline.predict_proba(X_test)[:, 1]

print("=" * 70)
print("CLASSIFICATION: Will this batch waste? (RandomForest)")
print("=" * 70)
print(classification_report(yclf_test, yclf_pred, target_names=["No Waste", "Waste"]))
print(f"ROC-AUC: {roc_auc_score(yclf_test, yclf_proba):.3f}")
print("Confusion matrix:\n", confusion_matrix(yclf_test, yclf_pred))

# Baseline: logistic regression for comparison / interpretability
logit_pipeline = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
logit_pipeline.fit(X_train, yclf_train)
logit_proba = logit_pipeline.predict_proba(X_test)[:, 1]
print(f"\nLogistic Regression ROC-AUC (baseline): {roc_auc_score(yclf_test, logit_proba):.3f}")

# Feature importance (RandomForest)
ohe_cols = clf_pipeline.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(FEATURES_CAT)
all_cols = list(ohe_cols) + FEATURES_NUM
importances = clf_pipeline.named_steps["model"].feature_importances_
fi = pd.DataFrame({"feature": all_cols, "importance": importances}).sort_values("importance", ascending=False)
print("\nTop 10 feature importances:")
print(fi.head(10).to_string(index=False))
fi.to_csv(OUT_DIR + "feature_importance.csv", index=False)

# --- Regression: how many units will be wasted? ---
reg_pipeline = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)),
])
reg_pipeline.fit(X_train, yreg_train)
yreg_pred = reg_pipeline.predict(X_test)
print("\n" + "=" * 70)
print("REGRESSION: How many units will waste? (RandomForest)")
print("=" * 70)
print(f"MAE: {mean_absolute_error(yreg_test, yreg_pred):.2f} units")
print(f"R^2: {r2_score(yreg_test, yreg_pred):.3f}")

# --- Score the full dataset with risk probabilities for a Power BI risk dashboard ---
df["predicted_waste_probability"] = clf_pipeline.predict_proba(X)[:, 1].round(3)
df["predicted_wasted_units"] = reg_pipeline.predict(X).round(1)
df["risk_tier"] = pd.cut(df["predicted_waste_probability"], bins=[0, 0.3, 0.6, 1.0],
                          labels=["Low", "Medium", "High"], include_lowest=True)

scored_path = OUT_DIR + "zepto_batch_risk_scores.csv"
df.to_csv(scored_path, index=False)
print(f"\nFull scored dataset (with risk tiers) exported to: {scored_path}")

print("\n--- Risk tier distribution ---")
print(df["risk_tier"].value_counts())

print("\n--- Estimated waste cost by risk tier (business validation) ---")
print(df.groupby("risk_tier", observed=True)["waste_cost"].agg(["count", "mean", "sum"]).round(1))
