import torch
import numpy as np
import onnxruntime as ort

from app.model import SimpleClassifier


# Load PyTorch model
model = SimpleClassifier()

state_dict = torch.load(
    "artifacts/model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)

model.eval()


# Generate test input
x = torch.randn(5, 4)


# PyTorch prediction
with torch.inference_mode():

    pytorch_output = model(x).numpy()


# ONNX prediction
session = ort.InferenceSession(
    "artifacts/model.onnx",
    providers=["CPUExecutionProvider"]
)

onnx_output = session.run(
    None,
    {
        "features": x.numpy()
    }
)[0]


# Compare outputs
print("PyTorch output:")
print(pytorch_output)

print("\nONNX output:")
print(onnx_output)


# Calculate numerical difference
difference = np.max(
    np.abs(pytorch_output - onnx_output)
)

print("\nMaximum difference:", difference)


# Validate numerical equivalence
np.testing.assert_allclose(
    pytorch_output,
    onnx_output,
    rtol=1e-4,
    atol=1e-5
)

print("\nModel equivalence test passed.")