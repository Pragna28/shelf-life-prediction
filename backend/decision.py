import math

# Observed temperature ranges in the filtered
# FruitLife regression training dataset.
TEMPERATURE_COVERAGE = {
    "apple": {
        "room": (23.0, 23.0),
        "shade": (30.7, 46.0),
        "sun": (33.6, 46.0),
    },
    "banana": {
        "room": (23.0, 23.0),
        "shade": (30.1, 44.0),
        "sun": (30.4, 30.4),
    },
}

# Fruit-specific grouped cross-validation MAE
# from the baseline benchmark.
VALIDATION_MAE = {"apple": 1.4721, "banana": 0.3598}


def assess_shelf_life(
    produce_type,
    freshness_status,
    temperature,
    storage_days,
    storage_environment,
    regression_result,
):
    result = {
        "decision_status": "unavailable",
        "decision_message": "",
        "temperature_in_training_range": None,
        "training_temperature_range": None,
        "validation_mae_days": None,
        "predicted_remaining_days": None,
    }

    if freshness_status == "rotten":
        result["decision_status"] = "visual_spoilage"
        result["decision_message"] = (
            "Visible spoilage is suspected. "
            "Remaining shelf life cannot be reliably "
            "estimated from these inputs."
        )
        return result

    if produce_type not in TEMPERATURE_COVERAGE:
        result["decision_status"] = "unsupported_produce"
        result["decision_message"] = (
            "Visual freshness analysis is available, "
            "but this produce has no supported "
            "shelf-life regression model."
        )
        return result

    if storage_environment not in TEMPERATURE_COVERAGE[produce_type]:
        result["decision_status"] = "missing_storage"
        result["decision_message"] = (
            "Select a supported storage environment."
        )
        return result

    low, high = TEMPERATURE_COVERAGE[
        produce_type
    ][storage_environment]

    in_range = low <= temperature <= high

    result["temperature_in_training_range"] = in_range
    result["training_temperature_range"] = {
        "min_c": low,
        "max_c": high,
    }

    if not math.isfinite(storage_days) or storage_days < 0:
        result["decision_status"] = "invalid_duration"
        result["decision_message"] = (
            "Invalid storage duration."
        )
        return result

    if not regression_result:
        result["decision_message"] = (
            "Shelf-life regression is unavailable."
        )
        return result

    days = regression_result.get(
        "predicted_remaining_days"
    )

    if days is None or not math.isfinite(days):
        result["decision_message"] = (
            "A valid shelf-life estimate is unavailable."
        )
        return result

    result["predicted_remaining_days"] = max(0.0, days)
    result["validation_mae_days"] = VALIDATION_MAE.get(
        produce_type
    )

    if not in_range:
        result["decision_status"] = "outside_training_range"
        result["decision_message"] = (
            f"Temperature is outside the observed "
            f"training range ({low:g} to {high:g} C). "
            "This experimental estimate may be unreliable."
        )
    else:
        result["decision_status"] = "experimental_estimate"
        result["decision_message"] = (
            "Experimental estimate of time until "
            "spoilage stage 3. Temperature is within "
            "the observed training range. "
            "Not a food-safety assessment."
        )

    return result
