"""ARTI-405 Assignment 4: Streamlit interface for the Assignment 3 classifier."""

import streamlit as st

from predictor import FEATURE_NAMES, load_model, predict_label


st.set_page_config(
    page_title="Breast Cancer Cell Classification",
    page_icon="🔬",
    layout="centered",
)


@st.cache_resource
def get_model():
    return load_model()


st.title("Breast Cancer Cell Classification")
st.write(
    "Enter the nine cell measurement scores to see how the model classifies "
    "a sample from the Breast Cancer Wisconsin (Original) dataset."
)
st.warning(
    "Educational demonstration only. This application is not a medical device, "
    "and its predictions must not be used for clinical diagnosis or treatment decisions."
)

try:
    model_bundle = get_model()
except (FileNotFoundError, ValueError, OSError, ImportError) as error:
    st.error(f"The trained model could not be loaded: {error}")
    st.stop()

st.subheader("Cell measurement inputs")
st.caption("Each measurement uses the same 1–10 scale as the dataset.")

with st.form("prediction_form"):
    values = {}
    columns = st.columns(3)
    for index, name in enumerate(FEATURE_NAMES):
        with columns[index % 3]:
            values[name] = st.number_input(
                label=name,
                min_value=1,
                max_value=10,
                value=1,
                step=1,
                key=f"feature_{index}",
            )
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    try:
        label = predict_label(values, model_bundle)
    except ValueError as error:
        st.error(f"Please check the input values: {error}")
    else:
        st.subheader("Prediction result")
        if label == "Benign":
            st.success(f"Predicted classification: {label}")
        else:
            st.warning(f"Predicted classification: {label}")
        st.caption(
            "This label is a model estimate based on historical cell measurements, "
            "not a diagnosis."
        )
        with st.expander("Review the values used"):
            for name in FEATURE_NAMES:
                st.write(f"{name}: {values[name]}")

st.divider()
st.caption(
    "ARTI-405 Assignment 4 | Model selected from Assignment 3: Logistic Regression. "
    "Preprocessing and feature order are saved with the model."
)
