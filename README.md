# Credit Card Fraud Detection System

A machine learning web application built with **Streamlit** and **LightGBM** to predict whether a credit card transaction is **Fraudulent** or **Legitimate** based on transaction and geolocation details.

## Deployed App

- **Live URL:** _Pending Streamlit Community Cloud deployment_

## Features

- Interactive Streamlit web interface ([app.py](app.py))
- Geodesic distance calculation between cardholder coordinates and merchant coordinates using `geopy`
- Categorical feature encoding using a pre-trained `LabelEncoder` ([label_encoder.jb](label_encoder.jb))
- Fraud classification using a pre-trained LightGBM model ([fraud_detection_model.jb](fraud_detection_model.jb))

## Project Structure

- `app.py` — Streamlit application for transaction fraud prediction
- `app.ipynb` — Model training and experimentation notebook
- `fraud_detection_model.jb` — Trained LightGBM model
- `label_encoder.jb` — Saved categorical feature encoders (`merchant`, `category`, `gender`)
- `dataset.csv` — Transaction dataset (tracked with Git LFS)
- `requirements.txt` — Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
