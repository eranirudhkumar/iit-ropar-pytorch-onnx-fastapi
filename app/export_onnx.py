import torch
import onnx

from app.model import SimpleClassifier


# 1. Load model architecture
model = SimpleClassifier()


# 2. Load trained weights
state_dict = torch.load(
    "artifacts/model.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)


# 3. Set evaluation mode
model.eval()


# 4. Create example input
dummy_input = torch.randn(1, 4)


# 5. Export model
onnx_program = torch.onnx.export(

    model,

    (dummy_input,),

    input_names=["features"],

    output_names=["logits"],

    dynamic_shapes={
        "x": {
            0: torch.export.Dim("batch_size")
        }
    },

    dynamo=True,

    verify=True,

    report=True,

    artifacts_dir="artifacts/export_report"
)


# 6. Save ONNX model
onnx_program.save("artifacts/model.onnx")


# 7. Validate ONNX model
onnx_model = onnx.load("artifacts/model.onnx")

onnx.checker.check_model(onnx_model)


print("ONNX export successful.")
print("ONNX model validation successful.")