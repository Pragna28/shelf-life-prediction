import gc
from backend.vision import predict_freshness
from backend.decision import assess_shelf_life
import math

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import io
import os
from backend.shelf_life_model import predict_remaining_days
from backend.environment import (
    estimate_storage_demo,
    get_storage_recommendations
)

app = FastAPI(
    title="Shelf Life Prediction API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_ORIGINS",
            "http://localhost:5173"
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

# Limit PyTorch CPU threads to reduce memory usage.
SUPPORTED_PRODUCE = {"apple", "banana", "orange"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vision_model_loaded": True
    }

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    storage_days: float = Form(...),
    produce_type: str = Form(...),
    storage_environment: str | None = Form(None)
):
    produce_type = produce_type.lower().strip()

    if produce_type not in SUPPORTED_PRODUCE:
        raise HTTPException(
            status_code=422,
            detail="Supported produce: apple, banana, orange"
        )

    if not (-20 <= temperature <= 60):
        raise HTTPException(
            status_code=422,
            detail="Temperature must be between -20 and 60 C"
        )

    if not (0 <= humidity <= 100):
        raise HTTPException(
            status_code=422,
            detail="Humidity must be between 0 and 100%"
        )

    if not math.isfinite(storage_days) or storage_days < 0:
        raise HTTPException(
            status_code=422,
            detail="Storage days cannot be negative"
        )

    try:
        content = await image.read(1024 * 1024 + 1)

        if len(content) > 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds 1 MB limit"
            )

        with io.BytesIO(content) as buffer:
            with Image.open(buffer) as img:
                width, height = img.size

                if (
                    max(width, height) > 1024
                    or min(width, height) < 16
                    or max(width, height) / min(width, height) > 10
                ):
                    raise HTTPException(
                        status_code=422,
                        detail="Unsupported image dimensions"
                    )

                freshness_score = predict_freshness(img)

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="Invalid image file"
        )

    finally:
        content = None
        await image.close()
        gc.collect()

    freshness_status = (
        "fresh" if freshness_score >= 0.5 else "rotten"
    )

    environment_result = estimate_storage_demo(
        produce_type=produce_type,
        freshness_score=freshness_score,
        temperature=temperature,
        humidity=humidity,
        storage_days=storage_days
    )




    regression_result = None

    if storage_environment is not None:
        storage_environment = storage_environment.lower().strip()

        if storage_environment not in {"room", "shade", "sun"}:
            raise HTTPException(
                status_code=422,
                detail="Storage environment must be room, shade, or sun"
            )

        regression_result = predict_remaining_days(
            produce_type=produce_type,
            storage=storage_environment,
            temperature=temperature,
            storage_days=storage_days,
        )

    decision = assess_shelf_life(
        produce_type=produce_type,
        freshness_status=freshness_status,
        temperature=temperature,
        storage_days=storage_days,
        storage_environment=storage_environment,
        regression_result=regression_result,
    )

    return {
        **decision,
        "produce_type": produce_type,
        "freshness_score": round(freshness_score, 4),
        "freshness_status": freshness_status,
        "temperature_c": temperature,
        "humidity_percent": humidity,
        "storage_days": storage_days,

        "illustrative_remaining_days": (
            environment_result["illustrative_remaining_days"]
        ),
        "storage_reference": (
            environment_result["storage_reference"]
        ),
        "estimation_method": (
            regression_result["estimation_method"]
            if regression_result
            else environment_result["estimation_method"]
        ),
        "shelf_life_model_status": (
            "experimental"
            if decision["predicted_remaining_days"] is not None
            else "unavailable"
        ),
        "prediction_target": (
            regression_result["prediction_target"]
            if regression_result else None
        ),
        "storage_environment": storage_environment,
        "validated": False,

"recommendations": get_storage_recommendations(
    produce_type=produce_type,
    temperature=temperature,
    humidity=humidity,
    freshness_status=freshness_status
),
        "disclaimer": (
            regression_result["disclaimer"]
            if regression_result
            else environment_result["disclaimer"]
        )
    }