import os
import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = os.getenv(
    "VISION_MODEL_PATH",
    "backend/models/vision_model.onnx"
)

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

def preprocess(image):
    with image.convert("RGB") as rgb:
        width, height = rgb.size

        if width <= height:
            new_width = 256
            new_height = int(256 * height / width)
        else:
            new_height = 256
            new_width = int(256 * width / height)

        with rgb.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        ) as resized:

            left = round((new_width - 224) / 2)
            top = round((new_height - 224) / 2)

            with resized.crop(
                (left, top, left + 224, top + 224)
            ) as cropped:

                array = np.asarray(
                    cropped,
                    dtype=np.float32
                ) / np.float32(255.0)

    array = (array - MEAN) / STD

    return np.ascontiguousarray(
        array.transpose(2, 0, 1)[None, ...]
    )

def predict_freshness(image):
    tensor = preprocess(image)

    logits = session.run(
        ["logits"],
        {"image": tensor}
    )[0]

    shifted = logits - np.max(
        logits, axis=1, keepdims=True
    )

    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(
        axis=1, keepdims=True
    )

    return float(probabilities[0, 1])
