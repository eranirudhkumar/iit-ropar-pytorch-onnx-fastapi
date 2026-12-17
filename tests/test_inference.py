
import pytest

from app.inference import ONNXModel

from app.inference import (
    ONNXModel,
    DEFAULT_MODEL_PATH
)

@pytest.fixture(scope="module")
def model():

    return ONNXModel()


def test_real_model_loads(model):

    assert model.session is not None

    assert model.input_name == "features"


def test_real_model_prediction(model):

    predictions = model.predict(
        [1.0, 2.0, 3.0, 4.0]
    )

    assert isinstance(predictions, list)

    assert len(predictions) == 1

    assert predictions[0] in [0, 1]


def test_real_model_rejects_invalid_feature_count(model):

    with pytest.raises(ValueError):

        model.predict(
            [1.0, 2.0, 3.0]
        )


def test_real_model_rejects_non_finite_values(model):

    with pytest.raises(ValueError):

        model.predict(
            [1.0, 2.0, 3.0, float("nan")]
        )


def test_real_model_supports_batch_prediction(model):

    predictions = model.predict(
        [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0
        ]
    )

    assert len(predictions) == 2

    assert all(
        prediction in [0, 1]
        for prediction in predictions
    )


def test_missing_model_file_raises_error(tmp_path):

    missing_model_path = tmp_path / "missing_model.onnx"

    with pytest.raises(
        FileNotFoundError,
        match="ONNX model not found"
    ):
        ONNXModel(model_path=missing_model_path)


def test_custom_model_path_loads():

    custom_model_path = (
        DEFAULT_MODEL_PATH
    )

    model = ONNXModel(
        model_path=custom_model_path
    )

    assert model.model_path == custom_model_path.resolve()