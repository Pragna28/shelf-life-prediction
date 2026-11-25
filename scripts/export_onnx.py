from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
import onnx
import onnxruntime as ort
import numpy as np

torch.set_num_threads(1)
torch.manual_seed(42)

source = Path("backend/models/vision_model.pth")
target = Path("backend/models/vision_model.onnx")

print("=== LOADING ORIGINAL MODEL ===")

checkpoint = torch.load(
    source,
    map_location="cpu",
    weights_only=True
)

model = mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel, 2
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

dummy = torch.randn(1, 3, 224, 224)

print("=== EXPORTING TO ONNX ===")

with torch.no_grad():
    torch.onnx.export(
        model,
        dummy,
        str(target),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamo=False
    )

print("=== VALIDATING ONNX MODEL ===")

onnx_model = onnx.load(str(target))
onnx.checker.check_model(onnx_model)

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

session = ort.InferenceSession(
    str(target),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

print("=== PYTORCH VS ONNX COMPARISON ===")

with torch.inference_mode():
    torch_output = model(dummy).numpy()

onnx_output = session.run(
    ["logits"],
    {"image": dummy.numpy()}
)[0]

difference = np.max(
    np.abs(torch_output - onnx_output)
)

print("PyTorch output:", torch_output)
print("ONNX output:", onnx_output)
print("Maximum difference:", float(difference))

np.testing.assert_allclose(
    torch_output,
    onnx_output,
    rtol=1e-4,
    atol=1e-5
)

print("Original model size:",
      round(source.stat().st_size / 1024**2, 2), "MB")

print("ONNX model size:",
      round(target.stat().st_size / 1024**2, 2), "MB")

print("Original model preserved:", source.exists())

print("SUCCESS: ONNX conversion and numerical validation passed.")
