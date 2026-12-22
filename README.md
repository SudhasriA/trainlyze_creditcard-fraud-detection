# Credit Card Fraud Detection System

> **Week 2 Project — Trainlyze Machine Learning Internship**

A defensive machine learning web application built with **Streamlit** and **Logistic Regression** to detect fraudulent credit card transactions on highly skewed data.

## Deployed App

- **Live URL:** https://trainlyzecreditcard-fraud-detection-vwtsntohg79zvpkdb3zbub.streamlit.app/

## Methodology & Features

- **Distribution Skew Inspection:** Quantifies class imbalance (`1,289,169` legitimate vs. `7,506` fraudulent transactions; `171.8 : 1` ratio).
- **Under-Sampling Subsampling:** Stratified train/test split followed by random under-sampling of genuine transactions in the training set (`6,005` legitimate + `6,005` fraud) to prevent majority-class bias and data leakage.
- **Binary Classifier & Threshold Tuning:** `StandardScaler` + `LogisticRegression` pipeline with decision threshold optimization (`0.30`) for high fraud recall (`81.7%` recall, `18.32%` FNR, `0.8628` ROC-AUC).
- **Diagnostic Scorecard:** Evaluates precision, recall, F1-score, ROC-AUC, confusion matrix, and false negative rate (FNR) in [app.ipynb](app.ipynb).
- **Interactive Web App:** [app.py](app.py) computes geodesic distance (`geopy`), encodes categorical fields (`label_encoder.jb`), and predicts fraud probability against the tuned threshold (`threshold.jb`).

## Project Structure

- `app.py` — Streamlit application for transaction fraud prediction
- `app.ipynb` — End-to-end training, under-sampling, threshold tuning, and diagnostic scorecard notebook
- `fraud_detection_model.jb` — Trained `StandardScaler` + `LogisticRegression` pipeline
- `label_encoder.jb` — Saved categorical feature encoders (`merchant`, `category`, `gender`)
- `threshold.jb` — Optimized decision threshold (`0.30`)
- `dataset.csv` — Transaction dataset (tracked with Git LFS)
- `requirements.txt` — Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
