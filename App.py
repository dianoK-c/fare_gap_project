"""
Module 3: Serving API
======================
Wraps the trained XGBoost fare model + SHAP explainer in a FastAPI service.

Endpoints:
  POST /predict   -> predicted "expected" fare for given ride conditions
  POST /explain   -> predicted fare + (optional) gap vs actual fare +
                      plain-language SHAP explanation of the top drivers
  GET  /metadata  -> valid categorical values, current flag threshold, model metrics

Run locally with:
    uvicorn App:app --reload --port 8000

Then open demo.html in a browser (it calls http://localhost:8000).
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import shap
import json
from typing import Optional

ART_DIR = "artifacts"

app = FastAPI(title="Fair Fare API", version="1.0")

# Allow the demo HTML page (served from file:// or any local origin) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# LOAD ARTIFACTS ONCE AT STARTUP
# ---------------------------------------------------------------------------
model = joblib.load(f"{ART_DIR}/xgb_fare_model.joblib")
feature_cols = joblib.load(f"{ART_DIR}/feature_columns.joblib")
tier_avg_ppm = joblib.load(f"{ART_DIR}/tier_avg_ppm.joblib")
global_avg_ppm = joblib.load(f"{ART_DIR}/global_avg_ppm.joblib")
demand_lookup = joblib.load(f"{ART_DIR}/demand_lookup.joblib")
demand_default = joblib.load(f"{ART_DIR}/demand_default.joblib")
valid_zones = joblib.load(f"{ART_DIR}/valid_zones.joblib")
valid_ride_types = joblib.load(f"{ART_DIR}/valid_ride_types.joblib")
valid_weather = joblib.load(f"{ART_DIR}/valid_weather.joblib")  # has leading/trailing spaces
flag_threshold = joblib.load(f"{ART_DIR}/flag_threshold.joblib")

with open(f"{ART_DIR}/metrics.json") as f:
    metrics = json.load(f)

explainer = shap.TreeExplainer(model)

weather_display_to_raw = {w.strip(): w for w in valid_weather}


# ---------------------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------------------------------
class RideInput(BaseModel):
    distance: float = Field(..., gt=0, description="Trip distance in miles")
    cab_type: str = Field(..., description="'Uber' or 'Lyft'")
    name: str = Field(..., description=f"Ride tier, one of: {valid_ride_types}")
    source: str = Field(..., description=f"Pickup zone, one of: {valid_zones}")
    destination: str = Field(..., description=f"Dropoff zone, one of: {valid_zones}")
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6, description="0=Monday ... 6=Sunday")
    temperature: float = 50.0
    precipIntensity: float = 0.0
    precipProbability: float = 0.0
    humidity: float = 0.6
    windSpeed: float = 5.0
    cloudCover: float = 0.5
    visibility: float = 10.0
    short_summary: str = Field(
        "Clear", description=f"Weather condition, one of: {list(weather_display_to_raw.keys())}"
    )
    actual_fare: Optional[float] = Field(
        None, description="If provided, computes the gap vs. the actual charged fare"
    )


class PredictResponse(BaseModel):
    predicted_fare: float
    tier_expected_price: float


class ExplainResponse(BaseModel):
    predicted_fare: float
    actual_fare: Optional[float]
    gap_pct: Optional[float]
    flagged_high_gap: Optional[bool]
    top_drivers: list
    explanation_text: str


# ---------------------------------------------------------------------------
# FEATURE BUILDING (must mirror module1_baseline.py exactly)
# ---------------------------------------------------------------------------
def build_feature_vector(ride: RideInput) -> pd.DataFrame:
    if ride.name not in valid_ride_types:
        raise HTTPException(400, f"Unknown ride type '{ride.name}'. Must be one of {valid_ride_types}")
    if ride.source not in valid_zones or ride.destination not in valid_zones:
        raise HTTPException(400, f"Unknown zone. Must be one of {valid_zones}")

    weather_raw = weather_display_to_raw.get(ride.short_summary.strip())
    if weather_raw is None:
        raise HTTPException(400, f"Unknown weather '{ride.short_summary}'. Must be one of {list(weather_display_to_raw.keys())}")

    is_weekend = int(ride.day_of_week >= 5)
    is_night = int(ride.hour >= 22 or ride.hour <= 5)
    is_rush_hour = int(ride.hour in [7, 8, 9, 16, 17, 18])

    demand_density = demand_lookup.get((ride.source, ride.hour, ride.day_of_week), demand_default)

    ppm = tier_avg_ppm.get(ride.name, global_avg_ppm)
    tier_expected_price = ride.distance * ppm

    row = {
        "distance": ride.distance,
        "hour": ride.hour,
        "day_of_week": ride.day_of_week,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "is_rush_hour": is_rush_hour,
        "demand_density": demand_density,
        "tier_expected_price": tier_expected_price,
        "temperature": ride.temperature,
        "precipIntensity": ride.precipIntensity,
        "precipProbability": ride.precipProbability,
        "humidity": ride.humidity,
        "windSpeed": ride.windSpeed,
        "cloudCover": ride.cloudCover,
        "visibility": ride.visibility,
    }

    # One-hot dummy columns: set the matching one to 1, rest default to 0
    for col in feature_cols:
        if col not in row:
            row[col] = 0

    cab_col = f"cab_type_{ride.cab_type}"
    name_col = f"name_{ride.name}"
    source_col = f"source_{ride.source}"
    dest_col = f"destination_{ride.destination}"
    weather_col = f"short_summary_{weather_raw}"

    for col in [cab_col, name_col, source_col, dest_col, weather_col]:
        if col in row:
            row[col] = 1
        # if col got drop_first'd away (i.e. it's the reference category),
        # leaving all dummies at 0 correctly represents that category.

    X = pd.DataFrame([row])[feature_cols]
    return X


DIRECTION_MAP = {
    "demand_density": "rider demand in this area/time",
    "precipIntensity": "rain intensity",
    "precipProbability": "chance of rain",
    "is_night": "late-night timing",
    "is_rush_hour": "rush-hour timing",
    "is_weekend": "weekend timing",
    "distance": "trip distance",
    "humidity": "humidity levels",
    "cloudCover": "cloud cover",
    "windSpeed": "wind conditions",
    "tier_expected_price": "ride-tier baseline pricing",
}


def explain_prediction(X: pd.DataFrame, n=3):
    shap_values = explainer.shap_values(X)[0]
    shap_series = pd.Series(shap_values, index=feature_cols)
    top = shap_series.abs().sort_values(ascending=False).head(n)
    drivers = []
    for feat in top.index:
        val = shap_series[feat]
        label = DIRECTION_MAP.get(feat, feat.replace("_", " "))
        drivers.append({
            "feature": label,
            "impact": round(float(val), 2),
            "direction": "increases fare" if val > 0 else "decreases fare",
        })
    return drivers


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------
@app.get("/metadata")
def get_metadata():
    return {
        "valid_ride_types": valid_ride_types,
        "valid_zones": valid_zones,
        "valid_weather": list(weather_display_to_raw.keys()),
        "flag_threshold_pct": flag_threshold,
        "model_metrics": metrics["xgboost"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(ride: RideInput):
    X = build_feature_vector(ride)
    pred = float(model.predict(X)[0])
    return PredictResponse(
        predicted_fare=round(pred, 2),
        tier_expected_price=round(float(X["tier_expected_price"].iloc[0]), 2),
    )


@app.post("/explain", response_model=ExplainResponse)
def explain(ride: RideInput):
    X = build_feature_vector(ride)
    pred = float(model.predict(X)[0])
    drivers = explain_prediction(X)

    gap_pct = None
    flagged = None
    if ride.actual_fare is not None:
        gap_pct = (ride.actual_fare - pred) / pred * 100
        flagged = gap_pct > flag_threshold

    reasons = "; ".join(f"{d['feature']} ({d['direction']}, impact {d['impact']:+.2f})" for d in drivers)
    if gap_pct is not None:
        text = (
            f"Predicted fair fare: ${pred:.2f}. Actual: ${ride.actual_fare:.2f} "
            f"({gap_pct:+.1f}% gap). "
            f"{'FLAGGED as unusually high given conditions. ' if flagged else 'Within normal range. '}"
            f"Top drivers of this prediction: {reasons}."
        )
    else:
        text = f"Predicted fair fare: ${pred:.2f}. Top drivers of this prediction: {reasons}."

    return ExplainResponse(
        predicted_fare=round(pred, 2),
        actual_fare=ride.actual_fare,
        gap_pct=round(gap_pct, 1) if gap_pct is not None else None,
        flagged_high_gap=flagged,
        top_drivers=drivers,
        explanation_text=text,
    )


@app.get("/")
def root():
    return {"status": "ok", "message": "Fair Fare API is running. See /docs for interactive API docs."}