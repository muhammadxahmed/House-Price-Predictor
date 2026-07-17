"""
app.py
Streamlit GUI for the housing price predictor.

Run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

MODEL_PATH = "house_price_model.joblib"
FEATURES_PATH = "feature_names.joblib"

st.title("🏠 California House Price Predictor")
st.caption("Random Forest model trained on the California Housing dataset")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `python train.py` first, then restart this app.")
    st.stop()

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)

st.subheader("Enter house / block details")

col1, col2 = st.columns(2)
with col1:
    med_inc = st.slider("Median Income (in $10,000s)", 0.5, 15.0, 5.0, 0.1)
    house_age = st.slider("House Age (years)", 1, 52, 20)
    ave_rooms = st.slider("Average Rooms per Household", 1.0, 15.0, 5.5, 0.1)
    ave_bedrms = st.slider("Average Bedrooms per Household", 0.5, 5.0, 1.0, 0.1)
with col2:
    population = st.number_input("Block Population", 50, 40000, 1500)
    ave_occup = st.slider("Average Occupancy", 1.0, 10.0, 3.0, 0.1)
    latitude = st.slider("Latitude", 32.0, 42.0, 34.0, 0.1)
    longitude = st.slider("Longitude", -125.0, -114.0, -118.0, 0.1)

if st.button("Predict Price", type="primary"):
    input_data = np.array([[med_inc, house_age, ave_rooms, ave_bedrms,
                             population, ave_occup, latitude, longitude]])
    prediction = model.predict(input_data)[0]
    price = prediction * 100000

    st.success(f"### Estimated House Value: ${price:,.0f}")

    with st.expander("📊 Feature importance"):
        importances = model.feature_importances_
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
            st.write(f"**{name}**: {imp:.3f}")
