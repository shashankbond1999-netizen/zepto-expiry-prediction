# Zepto Expiry Prediction

**Project type:** Perishable-goods waste/expiry-risk prediction (classification + regression)
**Tools:** Python (pandas, scikit-learn, matplotlib), SQL
**Skills demonstrated:** ML classification/regression, feature importance, model validation, SQL, risk-tier dashboarding

## 1. Business Problem

Perishables (produce, dairy, bakery, meat) are the highest-margin but highest-risk
category for a quick-commerce dark store — short shelf life means unsold stock
becomes pure write-off. This project predicts, **early in a batch's shelf life**,
whether it will end up wasted, and how many units, so ops teams can trigger
markdowns/promotions or redistribute stock *before* it's too late.

Key questions:
- Which batches are at high risk of expiring unsold, using only information
  available a few days before expiry (not hindsight)?
- What actually drives waste — slow sell-through, over-ordering, short shelf
  life, or lack of markdown activity?
- Does applying a promo/discount measurably reduce waste?
- Which categories/stores contribute the most waste cost?

## 2. Dataset

`zepto_batch_expiry_data.csv` — 9,000 synthetic batch records across 16 dark
stores (4 cities) and 7 perishable categories (Leafy Greens, Fruits, Dairy -
Milk, Dairy - Curd/Paneer, Bakery, Meat & Seafood, Fresh Juices).

**Synthetic by design, built with a real predictive setup in mind:** each batch
is simulated day-by-day across its full shelf life to determine the actual
outcome (did it waste, how much), then *snapshotted* at an early/mid-life
inspection point to produce the predictor features. This avoids the common
mistake of leaking future information into the model — the classifier only
ever sees what an ops dashboard would show in advance.

**Real-data alternative:** ["Grocery Inventory and Sales Dataset"](https://www.kaggle.com/datasets/salahuddinahmedshuvo/grocery-inventory-and-sales-dataset)
on Kaggle has stock/reorder/expiry-adjacent fields you could remap into this
schema for messier real-world data.

Predictor columns: `shelf_life_days, unit_cost, unit_price, batch_qty,
days_since_received, days_to_expiry, current_stock, cum_units_sold,
sell_through_pct, avg_daily_velocity, promo_active, discount_pct, category, city`
Label columns: `wasted_units, waste_flag, waste_cost`

## 3. Methodology

1. **Classification** (RandomForestClassifier, class-balanced) — predict
   `waste_flag` (will this batch waste at all?). Logistic Regression trained
   alongside as an interpretable baseline.
2. **Regression** (RandomForestRegressor) — predict `wasted_units` (how much?).
3. **Risk tiering** — convert predicted probability into Low/Medium/High risk
   tiers for an ops action worklist.
4. **Business validation** — check that high-risk-tier batches really do carry
   more actual waste cost (sanity check the model is learning something real,
   not just noise).

## 4. Results

- **Classifier ROC-AUC: 0.891** (Random Forest) vs. 0.880 (Logistic Regression
  baseline) — strong separation between will-waste and won't-waste batches.
- **Recall on the Waste class: 85%** — the model catches most batches that
  will actually waste, at the cost of some false alarms (58% precision),
  which is the right tradeoff for a waste-prevention alert (a false alarm just
  means an unnecessary markdown; a missed waste event is a full write-off).
- **Regression MAE: 1.57 units, R² 0.515** for predicting exact wasted-unit count.
- **Top predictive features:** `sell_through_pct` and `current_stock` dominate
  (as expected — a batch that hasn't sold through by the inspection point is
  the clearest waste signal), followed by `avg_daily_velocity`, `batch_qty`,
  and `days_to_expiry`.
- **Business validation passed:** batches flagged "High" risk carry an average
  waste cost of **Rs. 299/batch** vs. **Rs. 1.9/batch** for "Low" risk —
  a ~157x difference, confirming the model's risk tiers are actionable.
- Promo/discount activation is associated with meaningfully higher sell-through
  — supporting markdown-before-expiry as a real mitigation lever (see SQL
  query 4 and `chart_sellthrough_vs_waste.png`).

## 5. Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic batch-level data generator |
| `zepto_batch_expiry_data.csv` | Raw batch data (predictors + outcome) |
| `model.py` | Trains classifier + regressor, scores full dataset (run this after generate_data.py) |
| `zepto_batch_risk_scores.csv` | Every batch scored with risk probability + tier — **import into Power BI** |
| `feature_importance.csv` | Feature importance ranking |
| `charts.py` | Generates the 4 PNG charts |
| `chart_feature_importance.png` | Top 10 model features |
| `chart_waste_cost_by_tier.png` | Waste cost by risk tier (validation) |
| `chart_waste_rate_by_category.png` | Waste rate by category |
| `chart_sellthrough_vs_waste.png` | Sell-through % vs waste outcome scatter |
| `sql_queries.sql` | 6 SQL practice queries (validation, worklist, promo impact) |

## 6. How to build the Power BI dashboard

1. Import `zepto_batch_risk_scores.csv`.
2. Suggested visuals:
   - KPI cards: Total Waste Cost, High-Risk Batch Count, Avg Waste Rate
   - Bar: Waste cost by `risk_tier` (validates the model)
   - Bar: Waste rate by `category`
   - Table: High-risk, still-in-stock batches sorted by `predicted_waste_probability` (the daily ops action list)
   - Scatter: `sell_through_pct` vs `days_to_expiry`, colored by `waste_flag`
3. Suggested DAX measures:
   ```
   Total Waste Cost = SUM(zepto_batch_risk_scores[waste_cost])
   High Risk Batches = CALCULATE(COUNTROWS(zepto_batch_risk_scores), zepto_batch_risk_scores[risk_tier] = "High")
   Actual Waste Rate = AVERAGE(zepto_batch_risk_scores[waste_flag])
   ```

## 7. How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python3 generate_data.py   # creates zepto_batch_expiry_data.csv
python3 model.py           # trains models, creates zepto_batch_risk_scores.csv
python3 charts.py          # creates 4 PNG charts
```
