# import numpy as np
# import onnxruntime as ort


# # class ONNXModel:

# #     def __init__(self, model_path):

# #         self.session = ort.InferenceSession(

# #             model_path,

# #             providers=[
# #                 "CPUExecutionProvider"
# #             ]
# #         )

# from pathlib import Path

# import onnxruntime as ort


# class ONNXModel:

#     def __init__(self):

#         # Find project root
#         BASE_DIR = Path(__file__).resolve().parent.parent

#         # Construct absolute model path
#         MODEL_PATH = BASE_DIR / "artifacts" / "model.onnx"

#         # Validate model existence
#         if not MODEL_PATH.exists():
#             raise FileNotFoundError(
#                 f"ONNX model not found: {MODEL_PATH}"
#             )

#         # Load ONNX model
#         self.session = ort.InferenceSession(
#             str(MODEL_PATH),
#             providers=["CPUExecutionProvider"]
#         )


#     def predict(self, features):

#         # Convert input to NumPy
#         input_array = np.asarray(
#             features,
#             dtype=np.float32
#         )

#         # Add batch dimension
#         input_array = input_array.reshape(-1, 4)

#         # Get model input name
#         input_name = self.session.get_inputs()[0].name

#         # Execute model
#         outputs = self.session.run(

#             None,

#             {
#                 input_name: input_array
#             }
#         )

#         # Extract logits
#         logits = outputs[0]

#         # Get predicted classes
#         predictions = np.argmax(
#             logits,
#             axis=1
#         )

#         return predictions.tolist()





from pathlib import Path

import numpy as np
import onnxruntime as ort


# Resolve the default ONNX model path.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "model.onnx"
)


class ONNXModel:

    def __init__(
        self,
        model_path: str | Path | None = None
    ):

        # Allow an optional custom model path.
        self.model_path = Path(
            model_path or DEFAULT_MODEL_PATH
        ).expanduser().resolve()

        # Validate that the model file exists.
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {self.model_path}"
            )

        # Create the ONNX Runtime inference session.
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"]
        )

        # Cache the model input name.
        self.input_name = (
            self.session.get_inputs()[0].name
        )

    def predict(self, features):

        # Convert input into a float32 NumPy array.
        input_array = np.asarray(
            features,
            dtype=np.float32
        )

        # Validate the number of input values.
        if input_array.size == 0 or input_array.size % 4 != 0:
            raise ValueError(
                "Input must contain groups of four features."
            )

        # Reject NaN and infinity values.
        if not np.isfinite(input_array).all():
            raise ValueError(
                "Input features must contain finite numbers."
            )

        # Convert flat input into a batch of four features.
        input_array = input_array.reshape(-1, 4)

        # Execute ONNX Runtime inference.
        outputs = self.session.run(
            None,
            {
                self.input_name: input_array
            }
        )

        # Extract model logits.
        logits = outputs[0]

        # Convert logits into predicted class IDs.
        predictions = np.argmax(
            logits,
            axis=1
        )

        return predictions.tolist()
