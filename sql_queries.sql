-- Zepto Expiry Prediction — SQL Practice Queries
-- Load zepto_batch_risk_scores.csv into a table named `batch_risk`

-- 1. Waste rate and waste cost by category
SELECT
    category,
    COUNT(*) AS total_batches,
    SUM(waste_flag) AS wasted_batches,
    ROUND(100.0 * SUM(waste_flag) / COUNT(*), 1) AS waste_rate_pct,
    ROUND(SUM(waste_cost), 0) AS total_waste_cost
FROM batch_risk
GROUP BY category
ORDER BY total_waste_cost DESC;

-- 2. Model validation: does predicted risk tier actually track with real waste cost?
SELECT
    risk_tier,
    COUNT(*) AS batches,
    ROUND(AVG(waste_flag) * 100, 1) AS actual_waste_rate_pct,
    ROUND(AVG(waste_cost), 1) AS avg_waste_cost,
    ROUND(SUM(waste_cost), 0) AS total_waste_cost
FROM batch_risk
GROUP BY risk_tier
ORDER BY CASE risk_tier WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 WHEN 'High' THEN 3 END;

-- 3. Store-level waste cost ranking
SELECT
    store_id,
    city,
    ROUND(SUM(waste_cost), 0) AS total_waste_cost,
    COUNT(*) AS batches,
    ROUND(100.0 * SUM(waste_flag) / COUNT(*), 1) AS waste_rate_pct
FROM batch_risk
GROUP BY store_id, city
ORDER BY total_waste_cost DESC
LIMIT 10;

-- 4. Does promo/discount actually reduce waste? (before/after comparison)
SELECT
    promo_active,
    ROUND(AVG(waste_flag) * 100, 1) AS waste_rate_pct,
    ROUND(AVG(sell_through_pct), 1) AS avg_sell_through_pct
FROM batch_risk
GROUP BY promo_active;

-- 5. High-risk batches currently in stock, ranked for action (ops worklist)
SELECT
    batch_id, store_id, category, days_to_expiry, current_stock,
    predicted_waste_probability, predicted_wasted_units
FROM batch_risk
WHERE risk_tier = 'High' AND current_stock > 0
ORDER BY predicted_waste_probability DESC
LIMIT 20;

-- 6. Shelf-life buckets vs waste rate (does shorter shelf life = more waste?)
SELECT
    shelf_life_days,
    COUNT(*) AS batches,
    ROUND(100.0 * SUM(waste_flag) / COUNT(*), 1) AS waste_rate_pct
FROM batch_risk
GROUP BY shelf_life_days
ORDER BY shelf_life_days;
