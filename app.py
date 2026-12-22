import streamlit as st
import pandas as pd
import joblib
from geopy.distance import geodesic

model = joblib.load("fraud_detection_model.jb")
encoder = joblib.load("label_encoder.jb")
threshold = joblib.load("threshold.jb")
def haversine(lat1,lon1,lat2,lon2):
    return geodesic((lat1,lon1),(lat2,lon2)).km
st.title("Fraud Detection System")
st.write("Enter the Trasaction details Below")
merchant=st.text_input("Merchant Name")
category=st.text_input("Category")
amt=st.number_input("Transaction Amount",min_value=0.0,format="%.2f")
lat=st.number_input("Latitude", format="%.6f")
long=st.number_input("Longitude",format="%.6f")
merch_lat=st.number_input("Merchant Latitude", format="%.6f")
merch_long=st.number_input("Merchant Longitude", format="%.6f")
hour=st.slider("Transaction Hour",0,23,12)
day=st.slider("Transaction Day",1,12,6)
month=st.slider("Transaction Month",1,12,6)
gender=st.selectbox("Gender",["Male","Female"])
cc_num=st.text_input("Credit Card Number")
distance=haversine(lat,long,merch_lat,merch_long)
if st.button("Check For Fraud"):
    if merchant and category and cc_num:
        input_data=pd.DataFrame({
            'merchant': [merchant],
            'category': [category],
            'amt': [amt],
            'cc_num': [cc_num],
            'hour': [hour],
            'day': [day],
            'month': [month],
            'gender': [gender],
            'distance': [distance],
        })
        categorical_col = ['merchant','category','gender']
        for col in categorical_col:
            try:
                input_data[col]=encoder[col].transform(input_data[col])
            except ValueError:
                input_data[col]=-1
        input_data['cc_num']=input_data['cc_num'].apply(lambda x:hash(x)%(10**2))
        prob=model.predict_proba(input_data)[0][1]
        prediction=1 if prob>=threshold else 0
        result="Fraudulent Transaction" if prediction==1 else "Legitimate Transaction"
        st.subheader(f"Prediction: {result}")
        st.write(f"Fraud Probability: {prob:.2%} (Decision Threshold: {threshold:.2f})")
    else:
        st.error("Please fill all required fields")
        