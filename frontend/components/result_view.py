
import streamlit as st


def render_prediction_result(
    result: dict,
    features: list[float]
):

    prediction = result["prediction"]
    message = result["message"]

    st.divider()

    st.subheader("Prediction Result")

    st.success(message)

    st.metric(
        label="Predicted Class",
        value=prediction
    )

    if prediction == 1:

        st.info(
            "Class 1: Feature 1 + Feature 2 "
            "is greater than zero."
        )

    else:

        st.info(
            "Class 0: Feature 1 + Feature 2 "
            "is less than or equal to zero."
        )

    with st.expander("View API Response"):

        st.json(result)

    with st.expander("View Submitted Features"):

        st.json({
            "features": features
        })
