import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VISION_MODEL_PATH"] = (
    "backend/models/vision_model.onnx"
)

import sys
import time
import resource
from pathlib import Path

from fastapi.testclient import TestClient
from backend.main import app

def peak_memory():
    return resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024

image_bytes = Path(
    "frontend/src/assets/hero.png"
).read_bytes()

success = 0
failures = 0
durations = []

print("=== BACKEND STARTUP ===")
print("PyTorch loaded:", "torch" in sys.modules)
print("Startup peak RAM:", round(peak_memory(), 2), "MiB")

with TestClient(app) as client:

    health = client.get("/health")
    print("Health status:", health.status_code)
    print("Health response:", health.json())

    assert health.status_code == 200

    print("\n=== 20 CONSECUTIVE API PREDICTIONS ===")

    for i in range(20):
        produce = ["apple", "banana", "orange"][i % 3]
        temperature = 15 + (i % 15)
        humidity = 50 + (i % 40)
        days = i % 7

        start = time.perf_counter()

        response = client.post(
            "/predict",
            files={
                "image": (
                    "test.png",
                    image_bytes,
                    "image/png"
                )
            },
            data={
                "produce_type": produce,
                "temperature": str(temperature),
                "humidity": str(humidity),
                "storage_days": str(days),
                "storage_environment": "room"
            }
        )

        elapsed = time.perf_counter() - start
        durations.append(elapsed)

        if response.status_code == 200:
            result = response.json()
            success += 1

            print(
                f"Request {i+1:02d}/20 | "
                f"HTTP 200 | "
                f"{produce} | "
                f"Freshness: {result.get('freshness_score')} | "
                f"Days: {result.get('predicted_remaining_days')} | "
                f"{elapsed:.2f}s | "
                f"Peak RAM: {peak_memory():.2f} MiB"
            )
        else:
            failures += 1
            print(
                f"Request {i+1}: FAILED",
                response.status_code,
                response.text
            )

print("\n=== FINAL STRESS TEST REPORT ===")
print("Successful predictions:", success, "/ 20")
print("Failed predictions:", failures)
print("Average response time:",
      round(sum(durations) / len(durations), 3), "seconds")
print("Peak RAM:", round(peak_memory(), 2), "MiB")
print("Peak RAM:", round(peak_memory() * 1.048576, 2), "MB")
print("PyTorch loaded:", "torch" in sys.modules)
print("Torchvision loaded:", "torchvision" in sys.modules)

if success == 20 and peak_memory() * 1.048576 < 300:
    print("SUCCESS: All predictions passed within memory target.")
else:
    print("WARNING: Further optimization required.")
