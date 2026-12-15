# def main():
#     print("Hello from pytorch-onnx-fastapi!")


# if __name__ == "__main__":
#     main()


from fastapi import FastAPI, HTTPException

from app.inference import ONNXModel

from app.schemas import (
    PredictionRequest,
    PredictionResponse
)


# Create FastAPI application
app = FastAPI(
    title="PyTorch to ONNX API",
    version="1.0.0"
)


# Load model once during application startup

# model = ONNXModel(
#     "artifacts/model.onnx"
# )
model = ONNXModel()

# Health endpoint
@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "loaded"
    }


# Prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:

        prediction = model.predict(
            request.features
        )

        return {
            "prediction": prediction[0],
            "message": "Prediction successful"
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )