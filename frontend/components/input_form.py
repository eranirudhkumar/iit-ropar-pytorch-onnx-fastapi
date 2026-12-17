import streamlit as st


def render_input_form():

    st.subheader("Enter Model Features")

    with st.form("prediction_form"):

        feature_1 = st.number_input(
            "Feature 1",
            value=0.0,
            step=0.1,
            key="feature_1"
        )

        feature_2 = st.number_input(
            "Feature 2",
            value=0.0,
            step=0.1,
            key="feature_2"
        )

        feature_3 = st.number_input(
            "Feature 3",
            value=0.0,
            step=0.1,
            key="feature_3"
        )

        feature_4 = st.number_input(
            "Feature 4",
            value=0.0,
            step=0.1,
            key="feature_4"
        )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True,
            key="submit_prediction"
        )

    features = [
        feature_1,
        feature_2,
        feature_3,
        feature_4
    ]

    return submitted, features