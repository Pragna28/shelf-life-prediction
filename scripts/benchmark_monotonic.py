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


def corrected_predict(model, row):
    elapsed = float(row["elapsed_hours"])

    hours = np.arange(
        0, np.floor(elapsed) + 1, dtype=float
    )

    batch = pd.DataFrame({
        "class": row["class"],
        "storage": row["storage"],
        "ambient_temp_c": row["ambient_temp_c"],
        "elapsed_hours": hours,
    })

    predictions = model.predict(batch)

    return max(0.0, float(np.min(predictions)))


preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        ["class", "storage"],
    ),
    (
        "numeric",
        "passthrough",
        ["ambient_temp_c", "elapsed_hours"],
    ),
])

cv = GroupKFold(n_splits=6)

original = np.zeros(len(data))
corrected = np.zeros(len(data))

for fold, (train_idx, test_idx) in enumerate(
    cv.split(data[features], y, groups), 1
):
    model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=1,
            ),
        ),
    ])

    model.fit(
        data.iloc[train_idx][features],
        y.iloc[train_idx],
    )

    original[test_idx] = np.maximum(
        0,
        model.predict(data.iloc[test_idx][features]),
    )

    for idx in test_idx:
        corrected[idx] = corrected_predict(
            model, data.iloc[idx]
        )

    print(f"Fold {fold}/6 completed", flush=True)


print("\n=== MONOTONIC BENCHMARK REPORT ===")

for name, predictions in [
    ("Original Random Forest", original),
    ("Monotonic Random Forest", corrected),
]:
    print(f"\n{name}")

    print("MAE:", round(
        mean_absolute_error(y, predictions), 4
    ))

    print("RMSE:", round(
        np.sqrt(mean_squared_error(y, predictions)), 4
    ))

    print("R2:", round(
        r2_score(y, predictions), 4
    ))

    for fruit in ["apple", "banana"]:
        mask = data["class"] == fruit

        print(f"{fruit} MAE:", round(
            mean_absolute_error(
                y[mask], predictions[mask]
            ), 4
        ))

print("\nProduction model unchanged.")
