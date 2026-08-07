# Fair Fare — Ride Pricing Transparency Tool

## Problem
When a ride's fare is unexpectedly high, riders have no way to tell if it's a
genuine demand/supply crunch or an unpredictable pricing algorithm. This
project builds a reference point: given a ride's real conditions (distance,
ride tier, location, time, weather), predict what the fare *should* be, then
compare it to what was actually charged. A large gap gets flagged and
explained.

## Dataset
[Uber & Lyft Boston rideshare dataset](https://www.kaggle.com/datasets/brllrb/uber-and-lyft-dataset-boston-ma)
(Kaggle, ~693K rows, Nov–Dec 2018). Not included in this repo — download
`rideshare_kaggle.csv` from Kaggle and place it wherever you point the
scripts (default path expected: `/mnt/user-data/uploads/rideshare_kaggle.csv`,
edit `RAW_PATH` in `module1_baseline.py` if running elsewhere).

## Pipeline

| Module | What it does |
|---|---|
| `module1_baseline.py` | Cleans data, engineers features (time, demand-density proxy, ride-tier price-per-mile baseline, weather), trains Linear Regression + XGBoost to predict fare, builds the price-gap flagging layer |
| `module2_shap.py` | Computes SHAP values, ranks which features actually drive flagged fares, generates plain-language explanations |
| `module4_ann.py` | Trains a feedforward neural network (MLP, 2 hidden dense layers) on the same features/split and compares it against XGBoost |
| `app.py` | FastAPI serving layer — `/predict`, `/explain`, `/metadata` endpoints |
| `demo.html` | Browser demo UI that calls the local API |

## Setup

```bash
pip install -r requirements.txt
```

Run in order:
```bash
python module1_baseline.py   # trains models, saves artifacts
python module2_shap.py       # computes SHAP explanations
python module4_ann.py        # trains + compares the ANN (optional, for the model comparison)
uvicorn app:app --reload --port 8000
```

Then open `demo.html` in a browser (it calls `http://localhost:8000`).

## Results

| Model | MAE | RMSE | R² | Train Time |
|---|---|---|---|---|
| Linear Regression | $1.69 | $2.81 | 0.909 | <1s |
| **XGBoost** | **$1.37** | **$2.49** | **0.929** | ~seconds |
| ANN (MLP, 64→32) | $1.40 | $2.55 | 0.926 | ~50s (29 epochs) |

10% of test-set rides (top decile by gap %) are flagged as unusually high
given ride conditions.

**On model choice:** the ANN comes close to XGBoost but doesn't beat it and
costs far more to train — consistent with well-known results that gradient
boosting typically matches or outperforms neural nets on structured/tabular
data. XGBoost was used for the production API accordingly.

Note: the ANN here is scikit-learn's `MLPRegressor` (dense layers, ReLU,
trained via backprop with Adam) rather than PyTorch/TensorFlow, due to disk
constraints in the build environment. Architecturally it's the same kind of
model; swapping in PyTorch/TF is a drop-in replacement if needed.

## Key finding (and an honest limitation)

SHAP analysis shows fare is explained almost entirely by **ride tier +
distance**, with **pickup/dropoff zone** as a modest secondary factor.
**Weather and demand-density contribute almost nothing** — they rank at the
bottom of feature importance, nowhere near influencing predictions
meaningfully.

This means the "gap" flag mostly captures ride-tier/location pricing
structure, not genuine demand-driven unfairness — a useful negative result,
not a failure. It's also a dataset limitation worth naming: this is a ~1-month
Boston snapshot, so weather/demand variance may simply be too limited here to
show an effect that could exist in a longer-running or larger dataset.

## What this demonstrates
- End-to-end pipeline: raw data → feature engineering → model comparison →
  explainability → served API
- Rigor over narrative: tested a hypothesis (weather/demand drive surge),
  found it didn't hold, and reported that honestly instead of forcing the
  story
- Real serving layer with input validation, not just a notebook

## Limitations
- Synthetic demand-density proxy (derived from request counts in this
  dataset), not real live driver-supply data
- `tier_expected_price` baseline computed from a held-out split to avoid
  leakage, but still a coarse per-tier average, not a true fare formula
- Small time window (Nov–Dec 2018) limits how much weather/demand variance
  the model could ever learn from