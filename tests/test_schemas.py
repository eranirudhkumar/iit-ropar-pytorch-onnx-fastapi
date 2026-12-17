
import pytest

from pydantic import ValidationError

from app.schemas import PredictionRequest


def test_valid_request():

    request = PredictionRequest(
        features=[1.0, 2.0, 3.0, 4.0]
    )

    assert len(request.features) == 4


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_features_rejected(invalid_value):

    with pytest.raises(ValidationError):

        PredictionRequest(
            features=[
                1.0,
                2.0,
                3.0,
                invalid_value
            ]
        )


@pytest.mark.parametrize(
    "features",
    [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0]
    ]
)
def test_invalid_feature_length(features):

    with pytest.raises(ValidationError):

        PredictionRequest(
            features=features
        )


def test_unexpected_field_rejected():

    with pytest.raises(ValidationError):

        PredictionRequest(
            features=[1.0, 2.0, 3.0, 4.0],
            unexpected="value"
        )
