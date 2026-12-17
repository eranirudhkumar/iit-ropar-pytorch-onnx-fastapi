import streamlit as st
from frontend.components.result_view import render_prediction_result


def test_render_class_zero_result():
    result = {
        "prediction": 0,
        "message": "Prediction successful"
    }

    features = [-1.0, -2.0, 3.0, 4.0]

    render_prediction_result(
        result=result,
        features=features
    )