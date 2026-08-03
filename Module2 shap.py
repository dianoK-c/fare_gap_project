"""
Module 2: SHAP Explanation Layer
=================================
Module 1 gave us a "gap" score (actual fare - predicted fare) and flagged
the top 10% of rides where fares are higher than expected. But a flag alone
isn't useful — a rider or reviewer needs to know WHY a ride was flagged.

This script:
  1. Loads the trained XGBoost model + test data + gap results from Module 1
  2. Computes SHAP values for every row in the test set
  3. For each FLAGGED ride, extracts the top features driving its prediction
  4. Aggregates: across all flagged rides, which features explain flags most?
  5. Builds a plain-language explanation generator for any single ride
"""

import pandas as pd
import numpy as np
import joblib
import shap
import json

OUT_DIR = "artifacts"

# ---------------------------------------------------------------------------
# 1. LOAD ARTIFACTS
# ---------------------------------------------------------------------------
print("Loading model and data...")
model = joblib.load(f"{OUT_DIR}/xgb_fare_model.joblib")
feature_cols = joblib.load(f"{OUT_DIR}/feature_columns.joblib")
X_test = pd.read_parquet(f"{OUT_DIR}/X_test.parquet")
results = pd.read_parquet(f"{OUT_DIR}/gap_results.parquet")

# Align indices (X_test and results share the same original row index)
X_test = X_test.loc[results.index]

print(f"Test set: {X_test.shape}")
print(f"Flagged rides: {results['flagged_high_gap'].sum()}")

# ---------------------------------------------------------------------------
# 2. COMPUTE SHAP VALUES
# ---------------------------------------------------------------------------
print("\nComputing SHAP values (TreeExplainer, fast for XGBoost)...")
explainer = shap.TreeExplainer(model)

# For speed on 127k rows, compute SHAP on flagged rides + a random sample of
# non-flagged rides for comparison baselines, rather than the full test set.
flagged_idx = results[results["flagged_high_gap"]].index
sample_nonflagged_idx = (
    results[~results["flagged_high_gap"]]
    .sample(n=5000, random_state=42)
    .index
)
shap_idx = flagged_idx.union(sample_nonflagged_idx)

X_shap = X_test.loc[shap_idx]
shap_values = explainer.shap_values(X_shap)

print(f"SHAP values computed for {X_shap.shape[0]} rows")

shap_df = pd.DataFrame(shap_values, columns=feature_cols, index=X_shap.index)

# ---------------------------------------------------------------------------
# 3. TOP FEATURES PER FLAGGED RIDE
# ---------------------------------------------------------------------------
def top_features_for_row(row_idx, shap_df, n=3):
    """Return the top-n features (by absolute SHAP value) pushing this
    ride's predicted fare up or down."""
    row = shap_df.loc[row_idx]
    top = row.abs().sort_values(ascending=False).head(n)
    return [(feat, row[feat]) for feat in top.index]

# ---------------------------------------------------------------------------
# 4. AGGREGATE: WHAT DRIVES FLAGS OVERALL?
# ---------------------------------------------------------------------------
print("\n--- Aggregate SHAP importance: flagged rides ---")
flagged_shap = shap_df.loc[shap_df.index.intersection(flagged_idx)]
mean_abs_shap_flagged = flagged_shap.abs().mean().sort_values(ascending=False)
print(mean_abs_shap_flagged.head(10))

print("\n--- Aggregate SHAP importance: non-flagged (comparison) ---")
nonflagged_shap = shap_df.loc[shap_df.index.intersection(sample_nonflagged_idx)]
mean_abs_shap_nonflagged = nonflagged_shap.abs().mean().sort_values(ascending=False)
print(mean_abs_shap_nonflagged.head(10))

# Feature importance DIFFERENCE: what matters more for flagged vs typical rides?
importance_diff = (mean_abs_shap_flagged - mean_abs_shap_nonflagged).sort_values(ascending=False)
print("\n--- Features that matter MORE for flagged rides than typical rides ---")
print(importance_diff.head(10))

# ---------------------------------------------------------------------------
# 5. PLAIN-LANGUAGE EXPLANATION GENERATOR
# ---------------------------------------------------------------------------
def explain_ride(row_idx, shap_df, results_df, n=3):
    """Generate a human-readable explanation for why a ride was flagged."""
    top_feats = top_features_for_row(row_idx, shap_df, n=n)
    ride = results_df.loc[row_idx]

    direction_map = {
        "demand_density": "high rider demand in this area/time",
        "precipIntensity": "rain",
        "precipProbability": "chance of rain",
        "is_night": "late-night timing",
        "is_rush_hour": "rush-hour timing",
        "is_weekend": "weekend timing",
        "distance": "trip distance",
        "humidity": "humidity levels",
        "cloudCover": "cloud cover",
        "windSpeed": "wind conditions",
        "surge_multiplier": "platform surge multiplier",
    }

    reasons = []
    for feat, val in top_feats:
        label = direction_map.get(feat, feat.replace("_", " "))
        direction = "pushed the fare up" if val > 0 else "pushed the fare down"
        reasons.append(f"{label} ({direction}, impact: {val:+.2f})")

    explanation = (
        f"Ride {ride['id'][:8]}... | Actual: ${ride['actual_fare']:.2f} | "
        f"Predicted: ${ride['predicted_fare']:.2f} | "
        f"Gap: {ride['gap_pct']:+.1f}%\n"
        f"Top drivers: {'; '.join(reasons)}"
    )
    return explanation

print("\n--- Example explanations for 5 flagged rides ---\n")
sample_flagged = flagged_idx[:5]
for idx in sample_flagged:
    print(explain_ride(idx, shap_df, results))
    print()

# ---------------------------------------------------------------------------
# 6. SAVE ARTIFACTS FOR MODULE 3 (serving API)
# ---------------------------------------------------------------------------
shap_df.to_parquet(f"{OUT_DIR}/shap_values.parquet")

summary = {
    "top_flagged_drivers": mean_abs_shap_flagged.head(10).to_dict(),
    "top_nonflagged_drivers": mean_abs_shap_nonflagged.head(10).to_dict(),
    "biggest_relative_drivers": importance_diff.head(10).to_dict(),
}
with open(f"{OUT_DIR}/shap_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Saved: shap_values.parquet, shap_summary.json")
print("Module 2 complete.")