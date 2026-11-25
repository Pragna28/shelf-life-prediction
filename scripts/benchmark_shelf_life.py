import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path("data/fruitlife")

manifest = pd.read_csv(ROOT / "manifest_v2_b6consensus.csv")
events = pd.read_csv(ROOT / "stage_event_intervals.csv")
env = pd.read_csv(ROOT / "environmental_covariates.csv")

events = events[
    (events["threshold"] == 3)
    & (events["stage_source"] == "consensus")
    & (events["censoring"] == "interval")
].copy()

events["total_days"] = (events["L"] + events["U"]) / 48

data = manifest.merge(
    events[["specimen_id", "total_days", "L"]],
    on="specimen_id",
    validate="many_to_one",
)

data = data.merge(
    env[["shot_id", "ambient_temp_c"]],
    on="shot_id",
    how="left",
    validate="one_to_one",
)

data = data[data["elapsed_hours"] < data["L"]].copy()

data["remaining_days"] = (
    data["total_days"] - data["elapsed_hours"] / 24
)

features = [
    "class",
    "storage",
    "ambient_temp_c",
    "elapsed_hours",
]

data = data.dropna(
    subset=features + ["remaining_days"]
)

data = data[data["remaining_days"] > 0].reset_index(drop=True)

y = data["remaining_days"]
groups = data["specimen_id"]

print("=== DATASET ===")
print("Observations:", len(data))
print("Specimens:", groups.nunique())

print("\n=== TEMPERATURE COVERAGE ===")
print(
    data.groupby(["class", "storage"])["ambient_temp_c"]
    .agg(["min", "max", "count"])
    .to_string()
)

candidates = [
    (
        "Original Random Forest",
        RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=1,
        ),
        False,
    ),
    (
        "Compact Random Forest",
        RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
        False,
    ),
    (
        "Extra Trees",
        ExtraTreesRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
        False,
    ),
    (
        "Gradient Boosting",
        GradientBoostingRegressor(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            loss="huber",
            random_state=42,
        ),
        False,
    ),
    (
        "Ridge",
        Ridge(alpha=1.0),
        False,
    ),
    (
        "Total Lifetime Random Forest",
        RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
        True,
    ),
    (
        "Total Lifetime Ridge",
        Ridge(alpha=1.0),
        True,
    ),
]

cv = GroupKFold(n_splits=6)

splits = list(
    cv.split(data[features], y, groups)
)

results = []

for name, regressor, total_mode in candidates:

    numeric = ["ambient_temp_c"]

    if not total_mode:
        numeric.append("elapsed_hours")

    cols = ["class", "storage"] + numeric

    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            ["class", "storage"],
        ),
        (
            "numeric",
            StandardScaler(),
            numeric,
        ),
    ])

    predictions = np.zeros(len(data))

    for train_idx, test_idx in splits:

        model = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("regressor", clone(regressor)),
        ])

        target = (
            data["total_days"] if total_mode else y
        )

        model.fit(
            data.iloc[train_idx][cols],
            target.iloc[train_idx],
        )

        pred = model.predict(
            data.iloc[test_idx][cols]
        )

        if total_mode:
            pred = pred - (
                data.iloc[test_idx]["elapsed_hours"]
                .to_numpy() / 24
            )

        predictions[test_idx] = np.maximum(0, pred)

    row = {
        "Model": name,
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y, predictions)
        ),
        "R2": r2_score(y, predictions),
    }

    results.append(row)

    print(
        f"\n{name}"
        f"\nMAE:  {row['MAE']:.4f}"
        f"\nRMSE: {row['RMSE']:.4f}"
        f"\nR2:   {row['R2']:.4f}"
    )

    for fruit in ["apple", "banana"]:
        mask = data["class"] == fruit
        print(
            f"{fruit} MAE:",
            round(
                mean_absolute_error(
                    y[mask], predictions[mask]
                ), 4
            ),
        )

report = pd.DataFrame(results).sort_values("MAE")

print("\n=== FINAL MODEL COMPARISON ===")
print(report.to_string(index=False))

print("\nBenchmark completed.")
print("Existing production model was not modified.")
