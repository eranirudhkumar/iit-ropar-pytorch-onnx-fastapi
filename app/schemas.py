# from pydantic import BaseModel, Field


# class PredictionRequest(BaseModel):

#     features: list[
#         float
#     ] = Field(
#         min_length=4,
#         max_length=4
#     )


# class PredictionResponse(BaseModel):

#     prediction: int

#     message: str



import math

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator
)


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    features: list[float] = Field(
        min_length=4,
        max_length=4,
        description="Exactly four numerical features"
    )

    @field_validator("features")
    @classmethod
    def validate_finite_features(
        cls,
        values: list[float]
    ) -> list[float]:

        if not all(
            math.isfinite(value)
            for value in values
        ):
            raise ValueError(
                "All features must be finite numbers."
            )

        return values


class PredictionResponse(BaseModel):

    prediction: int

    message: str
