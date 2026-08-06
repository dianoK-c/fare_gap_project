"""
Module 4: ANN (Multi-Layer Perceptron) vs. XGBoost
=====================================================
Trains a feedforward neural network (2-3 dense layers, ReLU, backprop) on
the same feature set as Module 1, and compares it against the XGBoost model
on MAE / RMSE / R2.

Note on framework choice: this uses sklearn's MLPRegressor rather than
PyTorch/TensorFlow. It's a genuine dense-layer neural network trained via
backpropagation -- architecturally what was planned -- chosen here because
it requires no extra heavy dependencies. Swapping to PyTorch/TF later is a
drop-in replacement if you want that on your resume specifically; the
modeling logic (features, comparison, evaluation) stays identical.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
import time

OUT_DIR = "artifacts"

# ---------------------------------------------------------------------------
# 1. RELOAD THE SAME TRAIN/TEST SPLIT USED IN MODULE 1
# ---------------------------------------------------------------------------
# We reuse the saved X_test (already feature-engineered) and reconstruct
# X_train the same way Module 1 did, so the ANN sees an identical feature
# set and split -- a fair, apples-to-apples comparison against XGBoost.
print("Reloading data and rebuilding the same train/test split as Module 1...")

RAW_PATH = "rideshare_kaggle.csv"
df = pd.read_csv(RAW_PATH)
df = df[df["name"] != "Taxi"].copy()

df["datetime"] = pd.to_datetime(df["datetime"])
df["hour"] = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_night"] = df["hour"].apply(lambda h: 1 if (h >= 22 or h <= 5) else 0)
df["is_rush_hour"] = df["hour"].apply(lambda h: 1 if h in [7, 8, 9, 16, 17, 18] else 0)

demand_proxy = (
    df.groupby(["source", "hour", "day_of_week"]).size().reset_index(name="demand_density")
)
df = df.merge(demand_proxy, on=["source", "hour", "day_of_week"], how="left")

df["price_per_mile"] = df["price"] / df["distance"].replace(0, np.nan)
tier_fit_df, _ = train_test_split(df, test_size=0.2, random_state=42)
tier_avg_ppm = tier_fit_df.groupby("name")["price_per_mile"].mean()
global_avg_ppm = tier_fit_df["price_per_mile"].mean()
df["tier_avg_price_per_mile"] = df["name"].map(tier_avg_ppm).fillna(global_avg_ppm)
df["tier_expected_price"] = df["distance"] * df["tier_avg_price_per_mile"]

weather_cols = ["temperature", "precipIntensity", "precipProbability",
                 "humidity", "windSpeed", "cloudCover", "visibility"]
categorical_cols = ["cab_type", "name", "source", "destination", "short_summary"]
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

base_numeric = ["distance", "hour", "day_of_week", "is_weekend",
                 "is_night", "is_rush_hour", "demand_density",
                 "tier_expected_price"] + weather_cols
feature_cols = joblib.load(f"{OUT_DIR}/feature_columns.joblib")  # exact same column set/order as Module 1

X = df_encoded[feature_cols]
y = df_encoded["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# 2. SCALE FEATURES (ANNs are sensitive to feature scale, unlike tree models)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 3. TRAIN THE ANN (2 hidden dense layers)
# ---------------------------------------------------------------------------
print("\n--- Training ANN (MLPRegressor, 2 hidden layers: 64 -> 32) ---")
t0 = time.time()
ann = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=1e-4,             # L2 regularization
    batch_size=256,
    learning_rate_init=1e-3,
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=8,
    random_state=42,
    verbose=False,
)
ann.fit(X_train_scaled, y_train)
train_time = time.time() - t0
print(f"Training time: {train_time:.1f}s, stopped after {ann.n_iter_} iterations")

ann_preds = ann.predict(X_test_scaled)
ann_mae = mean_absolute_error(y_test, ann_preds)
ann_rmse = np.sqrt(mean_squared_error(y_test, ann_preds))
ann_r2 = r2_score(y_test, ann_preds)

print(f"MAE:  {ann_mae:.3f}")
print(f"RMSE: {ann_rmse:.3f}")
print(f"R2:   {ann_r2:.3f}")

# ---------------------------------------------------------------------------
# 4. COMPARE AGAINST MODULE 1's SAVED METRICS
# ---------------------------------------------------------------------------
with open(f"{OUT_DIR}/metrics.json") as f:
    prior_metrics = json.load(f)

print("\n--- Full model comparison ---")
print(f"{'Model':<20}{'MAE':>8}{'RMSE':>8}{'R2':>8}")
print(f"{'Linear Regression':<20}{prior_metrics['linear_regression']['mae']:>8.3f}"
      f"{prior_metrics['linear_regression']['rmse']:>8.3f}{prior_metrics['linear_regression']['r2']:>8.3f}")
print(f"{'XGBoost':<20}{prior_metrics['xgboost']['mae']:>8.3f}"
      f"{prior_metrics['xgboost']['rmse']:>8.3f}{prior_metrics['xgboost']['r2']:>8.3f}")
print(f"{'ANN (MLP)':<20}{ann_mae:>8.3f}{ann_rmse:>8.3f}{ann_r2:>8.3f}")

# ---------------------------------------------------------------------------
# 5. SAVE ARTIFACTS
# ---------------------------------------------------------------------------
joblib.dump(ann, f"{OUT_DIR}/ann_model.joblib")
joblib.dump(scaler, f"{OUT_DIR}/ann_scaler.joblib")

prior_metrics["ann_mlp"] = {
    "mae": ann_mae, "rmse": ann_rmse, "r2": ann_r2,
    "architecture": "64 -> 32 dense, ReLU, Adam",
    "train_time_sec": train_time,
    "n_iterations": int(ann.n_iter_),
}
with open(f"{OUT_DIR}/metrics.json", "w") as f:
    json.dump(prior_metrics, f, indent=2)

print("\nSaved: ann_model.joblib, ann_scaler.joblib, updated metrics.json")
print("Module 4 complete.")