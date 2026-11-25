from pathlib import Path

import math
import numpy as np
import joblib
import pandas as pd

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "shelf_life_rf.joblib"
)

SUPPORTED_FRUITS = {"apple", "banana"}
SUPPORTED_STORAGE = {"room", "shade", "sun"}

_model = None


def load_shelf_life_model():
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Shelf-life model not found: {MODEL_PATH}"
            )

        _model = joblib.load(MODEL_PATH)

    return _model


def predict_remaining_days(
    produce_type: str,
    storage: str,
    temperature: float,
    storage_days: float,
):
    produce_type = produce_type.lower().strip()
    storage = storage.lower().strip()

    if produce_type not in SUPPORTED_FRUITS:
        return None

    if storage not in SUPPORTED_STORAGE:
        return None

    if not (-20 <= temperature <= 60):
        return None

    if not math.isfinite(storage_days) or storage_days < 0:
        return None

    model = load_shelf_life_model()

    # Locate the final elapsed-time split in the fitted forest.
    preprocessor = model.steps[0][1]
    forest = model.steps[-1][1]

    feature_names = preprocessor.get_feature_names_out()
    elapsed_index = next(
        i for i, name in enumerate(feature_names)
        if name.endswith("__elapsed_hours")
    )

    last_split = max(
        (
            float(threshold)
            for tree in forest.estimators_
            for feature, threshold in zip(
                tree.tree_.feature,
                tree.tree_.threshold
            )
            if feature == elapsed_index
        ),
        default=0.0,
    )

    # Beyond the last elapsed-time split, the forest
    # cannot change its prediction with elapsed time.
    max_hour = max(0, math.ceil(last_split) + 1)

    elapsed_hour = min(
        math.floor(storage_days * 24),
        max_hour,
    )

    prediction = float("inf")

    # Bounded batch inference for memory efficiency.
    for start_hour in range(0, elapsed_hour + 1, 128):

        hours = np.arange(
            start_hour,
            min(start_hour + 128, elapsed_hour + 1),
            dtype=float,
        )

        features = pd.DataFrame({
            "class": produce_type,
            "storage": storage,
            "ambient_temp_c": temperature,
            "elapsed_hours": hours,
        })

        batch_predictions = model.predict(features)

        prediction = min(
            prediction,
            float(np.min(batch_predictions)),
        )

    return {
        "predicted_remaining_days": round(
            max(0.0, prediction), 1
        ),
        "estimation_method": "monotonic_random_forest_fruitlife",
        "shelf_life_model_status": "experimental",
        "validated": False,
        "prediction_target": (
            "Approximate days until FruitLife spoilage stage 3"
        ),
        "disclaimer": (
            "Experimental model trained on FruitLife observations. "
            "Not validated for food safety or general real-world "
            "shelf-life prediction. Humidity and visual freshness "
            "scores are not inputs to this regression model."
        ),
    }
