import numpy as np
import onnxruntime as ort


# class ONNXModel:

#     def __init__(self, model_path):

#         self.session = ort.InferenceSession(

#             model_path,

#             providers=[
#                 "CPUExecutionProvider"
#             ]
#         )

from pathlib import Path

import onnxruntime as ort


class ONNXModel:

    def __init__(self):

        # Find project root
        BASE_DIR = Path(__file__).resolve().parent.parent

        # Construct absolute model path
        MODEL_PATH = BASE_DIR / "artifacts" / "model.onnx"

        # Validate model existence
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {MODEL_PATH}"
            )

        # Load ONNX model
        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"]
        )


    def predict(self, features):

        # Convert input to NumPy
        input_array = np.asarray(
            features,
            dtype=np.float32
        )

        # Add batch dimension
        input_array = input_array.reshape(-1, 4)

        # Get model input name
        input_name = self.session.get_inputs()[0].name

        # Execute model
        outputs = self.session.run(

            None,

            {
                input_name: input_array
            }
        )

        # Extract logits
        logits = outputs[0]

        # Get predicted classes
        predictions = np.argmax(
            logits,
            axis=1
        )

        return predictions.tolist()