"""
Zepto Expiry Prediction - Synthetic Batch-Level Data Generator (v2)
------------------------------------------------------------------
Generates a batch-level perishable-inventory dataset in the style of Zepto
dark stores, for a waste/expiry-risk prediction portfolio project.

Design: for each batch we (a) fully simulate day-by-day sell-through across
its shelf life to determine the ACTUAL outcome (wasted_units, waste_flag),
then (b) snapshot the batch's state at an early/mid-life "inspection point"
(the features a real ops dashboard would have on hand) to use as predictors.

Why synthetic? Zepto doesn't publish real batch/expiry data. This keeps
class balance and causal structure (short remaining shelf life + weak
demand + no discount -> waste) realistic and explainable.

Real-data alternative: Kaggle "Grocery Inventory and Sales Dataset"
(salahuddinahmedshuvo) has expiry-adjacent fields you could remap into this
schema if you want messier real-world data instead.
"""
import numpy as np
import pandas as pd
from datetime import timedelta

np.random.seed(7)

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Pune"]
STORES_PER_CITY = 4
stores = [f"ZS{str(i+1).zfill(3)}" for i in range(len(CITIES) * STORES_PER_CITY)]
store_city_map = {}
i = 0
for city in CITIES:
    for _ in range(STORES_PER_CITY):
        store_city_map[stores[i]] = city
        i += 1

CATEGORIES = {
    "Leafy Greens":        {"shelf_life": 3, "velocity": (4, 12), "cost": (15, 35)},
    "Fruits":              {"shelf_life": 5, "velocity": (5, 15), "cost": (20, 80)},
    "Dairy - Milk":        {"shelf_life": 4, "velocity": (6, 18), "cost": (25, 60)},
    "Dairy - Curd/Paneer": {"shelf_life": 6, "velocity": (3, 10), "cost": (30, 90)},
    "Bakery":              {"shelf_life": 3, "velocity": (3, 9),  "cost": (20, 70)},
    "Meat & Seafood":      {"shelf_life": 2, "velocity": (2, 7),  "cost": (80, 300)},
    "Fresh Juices":        {"shelf_life": 4, "velocity": (2, 6),  "cost": (40, 120)},
}

n_batches = 9000
records = []
base_date = pd.Timestamp("2026-04-01")

for b in range(n_batches):
    cat = np.random.choice(list(CATEGORIES.keys()))
    cfg = CATEGORIES[cat]
    store = np.random.choice(stores)

    shelf_life = int(max(1, cfg["shelf_life"] + np.random.choice([-1, 0, 0, 1])))
    received_offset = int(np.random.randint(0, 75))
    received_date = base_date + timedelta(days=received_offset)
    expiry_date = received_date + timedelta(days=shelf_life)

    base_velocity = np.random.uniform(*cfg["velocity"])
    unit_cost = round(np.random.uniform(*cfg["cost"]), 2)
    unit_price = round(unit_cost * np.random.uniform(1.15, 1.4), 2)

    buffer_factor = np.random.normal(0.98, 0.22)
    buffer_factor = max(0.6, buffer_factor)
    batch_qty = max(5, int(round(base_velocity * shelf_life * buffer_factor)))

    remaining_stock = batch_qty
    daily_sold = []
    promo_started_day = None
    for day in range(shelf_life):
        days_to_expiry_today = shelf_life - day
        if promo_started_day is None:
            if days_to_expiry_today <= 1 or (day >= shelf_life - 2 and np.random.rand() < 0.35):
                promo_started_day = day
        on_promo = promo_started_day is not None and day >= promo_started_day
        discount_pct_today = np.random.choice([20, 30, 40]) if on_promo else 0
        discount_boost = 1 + (discount_pct_today / 100) * 1.3

        demand_today = max(0, np.random.normal(base_velocity, base_velocity * 0.35)) * discount_boost
        sold_today = min(remaining_stock, int(round(demand_today)))
        remaining_stock -= sold_today
        daily_sold.append(sold_today)
        if remaining_stock <= 0:
            break

    total_sold = sum(daily_sold)
    wasted_units = max(0, batch_qty - total_sold)
    waste_flag = 1 if wasted_units > 0 else 0
    waste_cost = round(wasted_units * unit_cost, 2)

    inspect_day = int(np.random.randint(0, max(1, shelf_life - 1)))
    inspect_day = min(inspect_day, len(daily_sold) - 1) if daily_sold else 0
    cum_sold_at_inspect = sum(daily_sold[:inspect_day + 1]) if daily_sold else 0
    current_stock_at_inspect = max(0, batch_qty - cum_sold_at_inspect)
    days_since_received = inspect_day + 1
    days_to_expiry_at_inspect = shelf_life - days_since_received
    velocity_so_far = round(cum_sold_at_inspect / max(1, days_since_received), 2)
    promo_active_at_inspect = 1 if (promo_started_day is not None and promo_started_day <= inspect_day) else 0
    discount_at_inspect = np.random.choice([20, 30, 40]) if promo_active_at_inspect else 0

    records.append({
        "batch_id": f"BATCH{b+1:06d}",
        "store_id": store,
        "city": store_city_map[store],
        "category": cat,
        "received_date": received_date.date().isoformat(),
        "expiry_date": expiry_date.date().isoformat(),
        "shelf_life_days": shelf_life,
        "unit_cost": unit_cost,
        "unit_price": unit_price,
        "batch_qty": batch_qty,
        "days_since_received": days_since_received,
        "days_to_expiry": max(0, days_to_expiry_at_inspect),
        "current_stock": current_stock_at_inspect,
        "cum_units_sold": cum_sold_at_inspect,
        "sell_through_pct": round(100 * cum_sold_at_inspect / batch_qty, 1),
        "avg_daily_velocity": velocity_so_far,
        "promo_active": promo_active_at_inspect,
        "discount_pct": discount_at_inspect,
        "wasted_units": wasted_units,
        "waste_flag": waste_flag,
        "waste_cost": waste_cost,
    })

df = pd.DataFrame(records)
out_path = "/sessions/bold-upbeat-cray/mnt/outputs/zepto-expiry-prediction/zepto_batch_expiry_data.csv"
df.to_csv(out_path, index=False)
print(f"Generated {len(df):,} batch records -> {out_path}")
print("\nWaste flag distribution:")
print(df["waste_flag"].value_counts(normalize=True).round(3))
print(f"\nTotal waste cost across all batches: Rs. {df['waste_cost'].sum():,.0f}")
print(df.head())
