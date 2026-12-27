"""Project 2: predict tomorrow's maximum temperature in Lahore with a scikit-learn Pipeline.

Run it after main.py:  python train_model.py
"""

import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts as files instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from load import DATABASE_FILE, TABLE_NAME

OUTPUT_DIR = Path(__file__).parent / "outputs"
MODEL_FILE = OUTPUT_DIR / "random_forest.joblib"
TEST_YEAR = 2025  # train on 2020-2024, keep 2025 as the held-out test set

# What the model sees for each day
NUMERIC_FEATURES = ["temp_max", "temp_min", "rainfall", "humidity", "wind_speed", "temp_max_yesterday"]
CATEGORICAL_FEATURES = ["month", "season"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "temp_max_tomorrow"  # what the model predicts

# The hyperparameter values the search can try
PARAMETERS = {
    "forest__n_estimators": [100, 200, 300],
    "forest__max_depth": [None, 5, 10, 15],
    "forest__min_samples_split": [2, 5, 10],
    "forest__min_samples_leaf": [1, 2, 4, 8],
}


def load_data():
    """Read the clean data from SQLite and add the lag feature and the target."""
    connection = sqlite3.connect(DATABASE_FILE)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME} ORDER BY date", connection, parse_dates=["date"])
    connection.close()

    df["temp_max_yesterday"] = df["temp_max"].shift(1)  # lag feature: the day before
    df[TARGET] = df["temp_max"].shift(-1)               # target: the day after
    df = df.dropna(subset=[TARGET])  # the last day has no "tomorrow" to learn from
    return df


def build_pipeline():
    """Preprocessing + model in one Pipeline, so preprocessing is only ever fitted on training data."""
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # e.g. the first day has no "yesterday"
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("numbers", numbers, NUMERIC_FEATURES),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("forest", RandomForestRegressor(random_state=42)),
    ])


def scores(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": round(mean_absolute_error(actual, predicted), 3),
        "mse": round(mse, 3),
        "rmse": round(np.sqrt(mse), 3),
        "r2": round(r2_score(actual, predicted), 3),
    }


df = load_data()
train = df[df["date"].dt.year < TEST_YEAR]
test = df[df["date"].dt.year == TEST_YEAR]
print(f"Rows: {len(df)} | train (2020-2024): {len(train)} | test ({TEST_YEAR}): {len(test)}")

# Cross-validated hyperparameter search on the training years only.
# TimeSeriesSplit always validates on days that come after the days it trained on.
search = RandomizedSearchCV(
    build_pipeline(),
    PARAMETERS,
    n_iter=15,
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(train[FEATURES], train[TARGET])
best_cv_mae = -search.best_score_
print(f"Best CV MAE: {best_cv_mae:.2f} °C")
print("Best hyperparameters:", {name.replace("forest__", ""): value for name, value in search.best_params_.items()})

# Final check on the held-out test year, which the search never saw
test = test.copy()
test["predicted"] = search.predict(test[FEATURES])
test["baseline"] = test["temp_max"]  # naive guess: tomorrow will be as hot as today

results = pd.DataFrame([
    {"model": "Random Forest pipeline", **scores(test[TARGET], test["predicted"])},
    {"model": "Baseline (tomorrow = today)", **scores(test[TARGET], test["baseline"])},
])
print(f"\nTest results on {TEST_YEAR}:")
print(results.to_string(index=False))

# Save everything to outputs/ (overwritten on every run, so a rerun never adds duplicate rows)
OUTPUT_DIR.mkdir(exist_ok=True)
results.to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

predictions = pd.DataFrame({
    "date": (test["date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),  # the day being predicted
    "actual_temp_max": test[TARGET],
    "predicted_temp_max": test["predicted"].round(1),
    "baseline_temp_max": test["baseline"],
})
predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

cv_results = pd.DataFrame(search.cv_results_)
cv_table = pd.DataFrame({
    "rank": cv_results["rank_test_score"],
    "cv_mae": (-cv_results["mean_test_score"]).round(3),
    **{name.replace("param_forest__", ""): cv_results[name] for name in cv_results if name.startswith("param_")},
}).sort_values("rank")
cv_table.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)

# Actual vs predicted chart for the test year
fig, ax = plt.subplots(figsize=(11, 4.5))
dates = pd.to_datetime(predictions["date"])
ax.plot(dates, predictions["actual_temp_max"], color="#2a78d6", linewidth=1.5, label="Actual")
ax.plot(dates, predictions["predicted_temp_max"], color="#eb6834", linewidth=1.2, label="Predicted")
ax.set_title(f"Tomorrow's maximum temperature in Lahore: actual vs predicted ({TEST_YEAR})")
ax.set_ylabel("°C")
ax.grid(axis="y", color="#e1e0d9")
ax.spines[["top", "right"]].set_visible(False)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=120)

print(f"\nSaved test_metrics.csv, test_predictions.csv, cv_results.csv and actual_vs_predicted.png in {OUTPUT_DIR.name}/")

# Residuals (actual - predicted): the regression version of a confusion matrix
residuals = predictions["actual_temp_max"] - predictions["predicted_temp_max"]
print(f"Average residual: {residuals.mean():.2f} °C | within 2 °C: {(residuals.abs() <= 2).mean():.0%} of days")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(predictions["predicted_temp_max"], residuals, s=14, alpha=0.6, color="#2a78d6")
ax.axhline(0, color="#898781", linestyle="--", linewidth=1)
ax.set_title(f"Residuals on {TEST_YEAR}: points above 0 were hotter than predicted")
ax.set_xlabel("Predicted maximum temperature (°C)")
ax.set_ylabel("Actual - predicted (°C)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "residuals.png", dpi=120)

# Save the whole trained Pipeline (preprocessing + model), then load it back to prove it works
joblib.dump(search.best_estimator_, MODEL_FILE)
loaded_model = joblib.load(MODEL_FILE)
same = np.allclose(loaded_model.predict(test[FEATURES]), test["predicted"])
print(f"Saved the model as {MODEL_FILE.name}. Reloaded model gives the same predictions: {same}")
