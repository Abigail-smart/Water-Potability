import streamlit as st
import pandas as pd
import joblib

model = joblib.load('best_random_forest_model.joblib')
scaler = joblib.load('scaler.joblib')

st.title("💧 Water Potability Predictor")
st.write("Enter the water quality parameters below to predict if the water is safe to drink.")

ph = st.slider("pH", 0.0, 14.0, 7.0)
hardness = st.number_input("Hardness", value=150.0)
solids = st.number_input("Solids", value=20000.0)
chloramines = st.number_input("Chloramines", value=7.0)
sulfate = st.number_input("Sulfate", value=333.0)
conductivity = st.number_input("Conductivity", value=400.0)
organic_carbon = st.number_input("Organic Carbon", value=14.0)
trihalomethanes = st.number_input("Trihalomethanes", value=66.0)
turbidity = st.number_input("Turbidity", value=3.9)

if st.button("Predict"):
    input_df = pd.DataFrame([[ph, hardness, solids, chloramines, sulfate,
                               conductivity, organic_carbon, trihalomethanes, turbidity]],
                            columns=['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
                                     'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'])

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success(f"✅ Water is **Potable** (Safe to drink) — Confidence: {probability:.1%}")
    else:
        st.error(f"❌ Water is **Not Potable** (Unsafe) — Potability probability: {probability:.1%}")