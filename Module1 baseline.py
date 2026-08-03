"""
Module 1: Fair Fare Prediction + Price-Gap Flagging
=====================================================
Problem framing:
  Predict what a ride's fare SHOULD be based on real trip conditions
  (distance, time, weather, demand proxy, ride type). Compare against
  the ACTUAL charged fare. A large gap = potentially unjustified pricing,
  worth flagging and explaining.

This script:
  1. Loads and cleans the raw Kaggle rideshare_kaggle.csv
  2. Engineers features (time, demand proxy, weather, categorical encodings)
  3. Trains a baseline (Linear Regression) and a stronger model (XGBoost)
     to predict `price`
  4. Computes the price-gap layer: actual - predicted
  5. Flags high-gap rides and saves everything needed for Module 2 (SHAP)
"""

import os

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib

RAW_PATH = "rideshare_kaggle.csv"
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD + CLEAN
# ---------------------------------------------------------------------------
print("Loading data...")
df = pd.read_csv(RAW_PATH)
print(f"Raw shape: {df.shape}")

# Drop Taxi rows entirely: they're meter-priced, not algorithmically priced,
# and have no `price` value at all (confirmed: 100% of Taxi rows are null price).
df = df[df["name"] != "Taxi"].copy()
print(f"After dropping Taxi rows: {df.shape}")

# Sanity check: price should now have zero nulls
assert df["price"].isnull().sum() == 0, "Unexpected nulls remain in price!"

# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
print("Engineering features...")

# --- Time features ---
df["datetime"] = pd.to_datetime(df["datetime"])
df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek  # 0=Mon
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_night"] = df["hour"].apply(lambda h: 1 if (h >= 22 or h <= 5) else 0)
df["is_rush_hour"] = df["hour"].apply(lambda h: 1 if h in [7, 8, 9, 16, 17, 18] else 0)

# --- Demand proxy ---
# We don't have live driver-supply data, so we build a demand-density proxy:
# ride request count per (source zone, hour, day_of_week) bucket. This is a
# reasonable stand-in for "how much demand was happening in this zone at
# this time" and lets us test whether the model leans on it appropriately.
demand_proxy = (
    df.groupby(["source", "hour", "day_of_week"])
    .size()
    .reset_index(name="demand_density")
)
df = df.merge(demand_proxy, on=["source", "hour", "day_of_week"], how="left")

# --- Weather ---
# precipIntensity, precipProbability, humidity, temperature, windSpeed already
# numeric and clean (0 nulls). short_summary gives a categorical bucket.
weather_cols = [
    "temperature", "precipIntensity", "precipProbability",
    "humidity", "windSpeed", "cloudCover", "visibility",
]

# --- Ride-tier price normalization ---
# SHAP analysis (first pass) showed ride-tier (`name`) and `distance` completely
# dominate the model's decisions, drowning out weather/demand/time signal.
# That's expected -- a Black SUV costs more than UberPool, no surprise there --
# but it means the "gap" wasn't testing the fairness question we actually care
# about. Fix: give the model an explicit "expected price for this tier" baseline
# (price-per-mile averaged by tier, computed ONLY on a held-out fit split to
# avoid leakage) so it has to explain deviation FROM that baseline, not the
# tier itself. Weather/demand/time should now surface as the real signal.
df["price_per_mile"] = df["price"] / df["distance"].replace(0, np.nan)

tier_fit_df, _ = train_test_split(df, test_size=0.2, random_state=42)
tier_avg_ppm = tier_fit_df.groupby("name")["price_per_mile"].mean()
global_avg_ppm = tier_fit_df["price_per_mile"].mean()  # fallback for unseen tiers

df["tier_avg_price_per_mile"] = df["name"].map(tier_avg_ppm).fillna(global_avg_ppm)
df["tier_expected_price"] = df["distance"] * df["tier_avg_price_per_mile"]

# --- Categorical encoding ---
categorical_cols = ["cab_type", "name", "source", "destination", "short_summary"]
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# --- Assemble feature list ---
base_numeric = ["distance", "hour", "day_of_week", "is_weekend",
                 "is_night", "is_rush_hour", "demand_density",
                 "tier_expected_price"] + weather_cols

dummy_cols = [c for c in df_encoded.columns if any(
    c.startswith(prefix + "_") for prefix in categorical_cols
)]

feature_cols = base_numeric + dummy_cols
target_col = "price"

print(f"Total features: {len(feature_cols)}")

# ---------------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------
X = df_encoded[feature_cols]
y = df_encoded[target_col]

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df_encoded.index, test_size=0.2, random_state=42
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# 4. BASELINE: LINEAR REGRESSION
# ---------------------------------------------------------------------------
print("\n--- Baseline: Linear Regression ---")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)

lr_mae = mean_absolute_error(y_test, lr_preds)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2 = r2_score(y_test, lr_preds)
print(f"MAE:  {lr_mae:.3f}")
print(f"RMSE: {lr_rmse:.3f}")
print(f"R2:   {lr_r2:.3f}")

# ---------------------------------------------------------------------------
# 5. STRONGER MODEL: XGBOOST
# ---------------------------------------------------------------------------
print("\n--- Stronger Model: XGBoost ---")
xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)

xgb_mae = mean_absolute_error(y_test, xgb_preds)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
xgb_r2 = r2_score(y_test, xgb_preds)
print(f"MAE:  {xgb_mae:.3f}")
print(f"RMSE: {xgb_rmse:.3f}")
print(f"R2:   {xgb_r2:.3f}")

print("\n--- Model comparison ---")
print(f"{'Model':<20}{'MAE':>8}{'RMSE':>8}{'R2':>8}")
print(f"{'Linear Regression':<20}{lr_mae:>8.3f}{lr_rmse:>8.3f}{lr_r2:>8.3f}")
print(f"{'XGBoost':<20}{xgb_mae:>8.3f}{xgb_rmse:>8.3f}{xgb_r2:>8.3f}")

# ---------------------------------------------------------------------------
# 6. PRICE-GAP FLAGGING LAYER (using the stronger model's predictions)
# ---------------------------------------------------------------------------
print("\n--- Price-Gap Flagging Layer ---")
results = df.loc[idx_test, [
    "id", "cab_type", "name", "source", "destination",
    "distance", "hour", "day_of_week", "surge_multiplier", "short_summary"
]].copy()
results["actual_fare"] = y_test.values
results["predicted_fare"] = xgb_preds
results["gap"] = results["actual_fare"] - results["predicted_fare"]
results["gap_pct"] = results["gap"] / results["predicted_fare"] * 100

# Flag threshold: top 10% of positive gaps (fare much higher than expected)
flag_threshold = results["gap_pct"].quantile(0.90)
results["flagged_high_gap"] = results["gap_pct"] > flag_threshold

n_flagged = results["flagged_high_gap"].sum()
print(f"Flag threshold (90th percentile gap%): {flag_threshold:.1f}%")
print(f"Rides flagged: {n_flagged} ({n_flagged/len(results)*100:.1f}% of test set)")

# Quick look: what characterizes flagged rides vs. not?
print("\nFlagged vs non-flagged — mean feature comparison:")
compare_cols = ["distance", "surge_multiplier", "hour"]
print(results.groupby("flagged_high_gap")[compare_cols].mean())

print("\nFlagged rides by weather condition:")
print(results[results["flagged_high_gap"]]["short_summary"].value_counts(normalize=True).head())

# ---------------------------------------------------------------------------
# 7. SAVE ARTIFACTS FOR MODULE 2 (SHAP) AND MODULE 3 (serving API)
# ---------------------------------------------------------------------------
joblib.dump(xgb_model, f"{OUT_DIR}/xgb_fare_model.joblib")
joblib.dump(list(X_train.columns), f"{OUT_DIR}/feature_columns.joblib")
X_test.to_parquet(f"{OUT_DIR}/X_test.parquet")
results.to_parquet(f"{OUT_DIR}/gap_results.parquet")

# Lookups needed to build a feature vector for a brand-new, unseen ride at
# serving time (the API won't have the full training dataframe to compute
# these from, so we persist them here).
joblib.dump(tier_avg_ppm.to_dict(), f"{OUT_DIR}/tier_avg_ppm.joblib")
joblib.dump(float(global_avg_ppm), f"{OUT_DIR}/global_avg_ppm.joblib")
demand_lookup = demand_proxy.set_index(["source", "hour", "day_of_week"])["demand_density"].to_dict()
joblib.dump(demand_lookup, f"{OUT_DIR}/demand_lookup.joblib")
joblib.dump(int(df["demand_density"].median()), f"{OUT_DIR}/demand_default.joblib")
joblib.dump(sorted(df["source"].unique().tolist()), f"{OUT_DIR}/valid_zones.joblib")
joblib.dump(sorted(df["name"].unique().tolist()), f"{OUT_DIR}/valid_ride_types.joblib")
joblib.dump(sorted(df["short_summary"].unique().tolist()), f"{OUT_DIR}/valid_weather.joblib")
joblib.dump(float(flag_threshold), f"{OUT_DIR}/flag_threshold.joblib")

metrics = {
    "linear_regression": {"mae": lr_mae, "rmse": lr_rmse, "r2": lr_r2},
    "xgboost": {"mae": xgb_mae, "rmse": xgb_rmse, "r2": xgb_r2},
    "n_flagged": int(n_flagged),
    "flag_threshold_pct": float(flag_threshold),
    "total_test_rows": len(results),
}
import json
with open(f"{OUT_DIR}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved: xgb_fare_model.joblib, feature_columns.joblib, X_test.parquet, gap_results.parquet, metrics.json")
print("Module 1 complete.")