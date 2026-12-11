"""Load the Assignment 3 classifier and prepare its nine input features."""

from pathlib import Path
from numbers import Integral

import joblib
import pandas as pd


FEATURE_NAMES = [
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
]

LABELS = {0: "Benign", 1: "Malignant"}
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


def load_model(path=MODEL_PATH):
    """Load the fitted model and preprocessing steps from Assignment 3."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path.name}")

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("model.pkl does not contain the expected model bundle.")
    if bundle.get("features") != FEATURE_NAMES:
        raise ValueError("The saved model uses a different feature order.")
    return bundle


def prepare_input(feature_values):
    """Check the input values and return columns in the training order."""
    if set(feature_values) != set(FEATURE_NAMES):
        raise ValueError("The input must contain exactly the nine required features.")

    ordered = {}
    for feature in FEATURE_NAMES:
        value = feature_values[feature]
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= 10:
            raise ValueError(f"{feature} must be a whole number from 1 to 10.")
        ordered[feature] = int(value)
    return pd.DataFrame([ordered], columns=FEATURE_NAMES)


def predict_label(feature_values, bundle=None):
    """Use the saved training-time preprocessing and classifier together."""
    bundle = load_model() if bundle is None else bundle
    row = prepare_input(feature_values)
    prediction = int(bundle["pipeline"].predict(row)[0])
    if prediction not in LABELS:
        raise ValueError("Unexpected prediction returned by the model.")
    return LABELS[prediction]
