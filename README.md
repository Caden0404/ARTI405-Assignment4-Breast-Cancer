# Breast Cancer Cell Classification | ARTI-405 Assignment 4

This Streamlit application uses the **Logistic Regression classifier selected in ARTI-405 Assignment 3** to classify nine cell-measurement inputs as **Benign** or **Malignant**. It is an educational demonstration, **not a clinical diagnostic tool**.

## Background and model selection

The previous assignment used the Breast Cancer Wisconsin (Original) dataset (699 records). We compared Logistic Regression, Decision Tree, and Random Forest models. Logistic Regression was selected because it had the highest **validation accuracy (96.19%)**. The recorded test accuracy was **95.24%**. Random Forest scored higher on the test set, but test results were not used to change the validation-based selection.

The classifier is based on **nine numeric inputs, each ranging from 1 to 10**:

1. Clump Thickness
2. Uniformity of Cell Size
3. Uniformity of Cell Shape
4. Marginal Adhesion
5. Single Epithelial Cell Size
6. Bare Nuclei
7. Bland Chromatin
8. Normal Nucleoli
9. Mitoses

The saved `model.pkl` includes the already-fitted median imputer, StandardScaler, and Logistic Regression model. These are the same preprocessing and training choices used in Assignment 3. The web application **loads the existing model rather than training a new one**.

## Files

| File | Use |
| --- | --- |
| `app.py` | Streamlit web interface with nine inputs and Predict button |
| `predictor.py` | Validates features and loads/runs the fitted model |
| `model.pkl` | Fitted model, imputer, scaler, and feature ordering |
| `requirements.txt` | Libraries needed for Streamlit Cloud and local use |
| `README.md` | These installation and usage instructions |
| `rebuild_model.py` | Optional: re-export the selected Assignment 3 model with the same code/settings |
| `data/breast_cancer_bd.csv` | Dataset used in Assignment 3, included for reproducibility |
| `tests/test_predictor.py` | Local checks of model loading, feature order, and predictions |

## Run locally

You need Python 3.12 (or a compatible recent Python version). In the folder containing `app.py`, run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, `py -m pip install -r requirements.txt` and `py -m streamlit run app.py` may be used instead.

Open the local address printed in your terminal (usually `http://localhost:8501`). Enter nine values between 1 and 10 and press **Predict**. The output is labeled **Benign** or **Malignant**, with a notice that it must not be used for diagnosis.

## Deploy on Streamlit Community Cloud

1. Upload the project files to a GitHub repository. The four required files are `app.py`, `model.pkl`, `requirements.txt`, and `README.md`; `predictor.py` is also necessary for this version of the application.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, then select the GitHub repository and `main` branch.
4. Set the application file to **`app.py`**. In Advanced settings choose **Python 3.12**.
5. Deploy the application and test at least two different input combinations.
6. Open the public app URL in an incognito/private window to verify access.

Do not upload passwords, access tokens, or patient information. This project does not collect names, contact details, or other personal health information; it only processes nine manual numeric inputs in the current session.

## Test the application

After installing `requirements-dev.txt`, run:

```bash
python -m pytest -q
```

The checks verify the input range, feature order, saved model, and both possible outputs. You can also run `python rebuild_model.py` if you need to recreate `model.pkl` from the original Assignment 3 dataset and model settings.

## Canvas submission checklist

- A full screenshot of the **deployed** web interface showing all nine features and a generated prediction.
- The public **Streamlit application URL**.
- The **GitHub repository URL** containing all required files.

The screenshot and URLs must come from the actual deployed application. A locally working app is not a substitute for the public deployment.

## Data and references

- Assignment 3: ARTI-405 Data Preprocessing and Model Selection.
- Dataset: Breast Cancer Wisconsin (Original), UCI Machine Learning Repository.
- scikit-learn: https://scikit-learn.org/
- Streamlit documentation: https://docs.streamlit.io/

## AI assistance acknowledgment

ChatGPT was used as a learning aid to review and explain sections of the code and to help with troubleshooting. The selected model, dataset, training settings, and evaluation values are based on the earlier Assignment 3 notebook and its recorded outputs. Review the implementation and follow the course policy on disclosing AI assistance.
