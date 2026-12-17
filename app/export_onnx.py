# import torch
# import onnx

# from app.model import SimpleClassifier


# # 1. Load model architecture
# model = SimpleClassifier()


# # 2. Load trained weights
# state_dict = torch.load(
#     "artifacts/model.pth",
#     map_location="cpu",
#     weights_only=True
# )

# model.load_state_dict(state_dict)


# # 3. Set evaluation mode
# model.eval()


# # 4. Create example input
# dummy_input = torch.randn(1, 4)


# # 5. Export model
# onnx_program = torch.onnx.export(

#     model,

#     (dummy_input,),

#     input_names=["features"],

#     output_names=["logits"],

#     dynamic_shapes={
#         "x": {
#             0: torch.export.Dim("batch_size")
#         }
#     },

#     dynamo=True,

#     verify=True,

#     report=True,

#     artifacts_dir="artifacts/export_report"
# )


# # 6. Save ONNX model
# onnx_program.save("artifacts/model.onnx")


# # 7. Validate ONNX model
# onnx_model = onnx.load("artifacts/model.onnx")

# onnx.checker.check_model(onnx_model)


# print("ONNX export successful.")
# print("ONNX model validation successful.")






from pathlib import Path

import torch
import onnx

from app.model import SimpleClassifier


def export_model(
    model_path: str | Path = "artifacts/model.pth",
    output_path: str | Path = "artifacts/model.onnx",
    report_dir: str | Path = "artifacts/export_report"
):

    model_path = Path(model_path)

    output_path = Path(output_path)

    report_dir = Path(report_dir)

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model = SimpleClassifier()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    dummy_input = torch.randn(1, 4)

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

        artifacts_dir=str(report_dir)
    )

    onnx_program.save(str(output_path))

    onnx_model = onnx.load(str(output_path))

    onnx.checker.check_model(onnx_model)

    print("ONNX export successful.")

    print("ONNX model validation successful.")

    return output_path


if __name__ == "__main__":

    export_model()
