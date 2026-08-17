# Breast Cancer Classification — Wisconsin Diagnostic (Streamlit)

Baseline Logistic Regression vs a GridSearchCV-tuned
StandardScaler → PCA(10) → SVC(C=10) pipeline, with an interactive
predictive system. Educational demo — not a diagnostic tool.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

`breast_cancer_dataset.csv` must sit next to `app.py` (bundled here).

## Deploy free
Push this folder to GitHub, deploy on Streamlit Community Cloud
(share.streamlit.io) with `app.py` as the entry point.
