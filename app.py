import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.joblib")

st.title("Concrete Strength Predictor")

labels = ["Cement", "Slag", "Fly ash", "Water",
          "Superplasticizer", "Coarse aggregate",
          "Fine aggregate", "Age (days)"]
defaults = [350.0, 0.0, 0.0, 180.0, 5.0, 1000.0, 780.0, 28.0]

values = []
for label, default in zip(labels, defaults):
    values.append(st.number_input(label, min_value=0.0, value=default))

if st.button("Predict"):
    row = pd.DataFrame([values], columns=model.feature_names_in_)
    st.success(f"Strength: {model.predict(row)[0]:.1f} MPa")

st.caption("Ingredients in kg/m³. Estimate only, not a replacement for cube tests.")