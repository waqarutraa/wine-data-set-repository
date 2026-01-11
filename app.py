
import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_wine

# Load saved objects
model = joblib.load("wine_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

wine = load_wine()

st.title("🍷 Wine Classification App")
st.write("Enter wine chemical properties to predict the wine class (0, 1, or 2).")

inputs = []
for feature in wine.feature_names:
    value = st.number_input(feature, value=0.0)
    inputs.append(value)

if st.button("Predict Wine Class"):
    input_array = np.array(inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    input_pca = pca.transform(input_scaled)
    prediction = model.predict(input_pca)[0]

    st.success(f"✅ Predicted Wine Class: {prediction}")
