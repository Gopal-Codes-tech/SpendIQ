"""Train low / middle / high predictors and test them on later videos.

Target: log(3-day views) minus the creator's usual log views.
Run from the backend folder:  python ml/train_quantile.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 3  # must match prepare_data.py
BACKEND = Path(__file__).resolve().parents[1]
POSTS = BACKEND / "data" / "processed" / "posts.csv"
PREDICTIONS = BACKEND / "data" / "processed" / "test_predictions.csv"
MODEL = BACKEND / "ml" / "model" / "quantile_model.pkl"

FEATURES = ["category", "duration", "subscribers", "hour", "weekday",
            "history_count", "usual_log_views", "recent_log_views",
            "recent_change", "history_spread", "title_length",
            "title_hashtags", "title_question", "title_exclaim", "title_digits"]


def add_features(df):
    title = df["title"].fillna("").astype(str)
    df["title_length"] = title.str.len()
    df["title_hashtags"] = title.str.count("#")
    df["title_question"] = title.str.contains("?", regex=False).astype(int)
    df["title_exclaim"] = title.str.contains("!", regex=False).astype(int)
    df["title_digits"] = title.str.count(r"\d")
    df["recent_change"] = df["recent_log_views"] - df["usual_log_views"]
    return df


df = add_features(pd.read_csv(POSTS))
df["live_at"] = pd.to_datetime(df["live_at"], utc=True, format="ISO8601")
df = df.sort_values("live_at").reset_index(drop=True)

# Test on the newest quarter. Training may only use results already known then.
test_start = df["live_at"].quantile(0.75)
df["reach_gap"] = 0.0
known = df[df["live_at"] + pd.Timedelta(days=HORIZON) <= test_start]
test = df[df["live_at"] >= test_start].copy()
if len(known) < 300 or test.empty:
    raise SystemExit(f"Too little data: {len(known)} train, {len(test)} test.")

# The newest 25% of the training period is held back to calibrate the range.
cut = int(len(known) * 0.75)
train, calib = known.iloc[:cut], known.iloc[cut:]

models = {}
for q in (0.1, 0.5, 0.9):
    models[q] = HistGradientBoostingRegressor(
        loss="quantile", quantile=q, learning_rate=0.03, max_iter=300,
        max_leaf_nodes=15, min_samples_leaf=40, random_state=42
    ).fit(train[FEATURES], train["target"])

# Conformal calibration: widen (or narrow) the range using held-back errors.
miss = np.maximum(models[0.1].predict(calib[FEATURES]) - calib["target"],
                  calib["target"] - models[0.9].predict(calib[FEATURES]))
level = min(1.0, np.ceil((len(miss) + 1) * 0.8) / len(miss))
adjust = float(np.quantile(miss, level))

low = models[0.1].predict(test[FEATURES]) - adjust
mid = models[0.5].predict(test[FEATURES])
high = models[0.9].predict(test[FEATURES]) + adjust
low, high = np.minimum(low, mid), np.maximum(high, mid)


def to_views(change):
    return np.maximum(0, np.expm1(test["usual_log_views"] + change))


test["pred_low"] = to_views(low)
test["pred_mid"] = to_views(mid)
test["pred_high"] = to_views(high)

# Expected (average) views, which unlike the median counts the chance of a hit.
MEAN_FEATURES = FEATURES + ["reach_gap"]
for part in (train, calib, test):
    part_gap = np.log1p(part["subscribers"]) - part["usual_log_views"]
    part.loc[:, "reach_gap"] = part_gap
mean_model = HistGradientBoostingRegressor(
    loss="poisson", learning_rate=0.03, max_iter=200,
    max_leaf_nodes=15, min_samples_leaf=40, random_state=42
).fit(train[MEAN_FEATURES], np.exp(train["target"]).clip(upper=50))


def mean_views(part):
    return np.exp(part["usual_log_views"]) * mean_model.predict(part[MEAN_FEATURES])


test["pred_mean"] = mean_views(test)
calib = calib.copy()
for name, q in (("pred_low", 0.1), ("pred_mid", 0.5), ("pred_high", 0.9)):
    change = models[q].predict(calib[FEATURES]) + {0.1: -adjust, 0.5: 0, 0.9: adjust}[q]
    calib[name] = np.maximum(0, np.expm1(calib["usual_log_views"] + change))
calib["pred_mean"] = mean_views(calib)
calib.to_csv(PREDICTIONS.with_name("calib_predictions.csv"), index=False)

guesses = {"Our model": mid, "Creator recent median": np.zeros(len(test))}
if "recent_avg_views" in test:
    guesses["Creator recent average"] = (
        np.log1p(test["recent_avg_views"]) - test["usual_log_views"])

print(f"Train {len(train)} | Calibration {len(calib)} | Test {len(test)}")
print("Test starts:", test_start)
print("\nMethod                    log error   median error in views")
for name, guess in guesses.items():
    log_error = np.mean(np.abs(test["target"] - guess))
    view_error = np.median(np.abs(test["views"] - to_views(guess)))
    print(f"{name:<25} {log_error:>8.3f}   {view_error:>12.0f}")

inside = (test["target"] >= low) & (test["target"] <= high)
print(f"\n80% range coverage on later videos: {inside.mean() * 100:.1f}%")

MODEL.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"models": models, "adjust": adjust, "mean_model": mean_model, "features": FEATURES}, MODEL)
test.to_csv(PREDICTIONS, index=False)
print("Saved:", MODEL)