import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "workspace" / "model.pkl"

saved = joblib.load(MODEL_PATH)
model = saved['model']
scaler = saved['scaler']
columns = saved['columns']

st.set_page_config(page_title="Insurance Charges Prediction")
st.title("💰 Insurance Charges Prediction")

age = st.number_input("Age", 18, 100, 30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
children = st.number_input("Children", 0, 10, 0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "age": age,
        "sex": 1 if sex == "male" else 0,
        "bmi": bmi,
        "children": children,
        "smoker": 1 if smoker == "yes" else 0,
        "region_northwest": 1 if region == "northwest" else 0,
        "region_southeast": 1 if region == "southeast" else 0,
        "region_southwest": 1 if region == "southwest" else 0
    }])

    input_df = input_df.reindex(columns=columns, fill_value=0)

    X_scaled = scaler.transform(input_df)
    prediction = model.predict(X_scaled)[0]

    st.success(f"💵 Predicted Charges: ${prediction:,.2f}")
