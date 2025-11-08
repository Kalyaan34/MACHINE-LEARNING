import streamlit as st
import joblib
import pandas as pd

# Load model + feature order
model = joblib.load("diabetes_binary_model.joblib")
features = joblib.load("model_features.joblib")

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

st.title("🔍 Diabetes Risk Prediction System")
st.write("Enter your details below to estimate your diabetes risk.")

# --- User Inputs ---
age = st.number_input("Age", min_value=10, max_value=100, value=30)

sex = st.selectbox("Sex", ("Female", "Male"))
sex = 1 if sex == "Male" else 0

height = st.number_input("Height (cm)", min_value=100, max_value=220, value=170)
weight = st.number_input("Weight (kg)", min_value=20, max_value=200, value=70)
waist = st.number_input("Waist (cm)", min_value=40, max_value=200, value=85)
hip = st.number_input("Hip (cm)", min_value=40, max_value=200, value=95)

# ✅ Updated FH_score UI (No confusion for user)
FH_option = st.selectbox(
    "Family History of Diabetes",
    [
        "No one in my family has diabetes",
        "Grandparents/relatives (but not parents or siblings) have diabetes",
        "One parent or one sibling has diabetes",
        "Both parents or multiple close relatives have diabetes"
    ]
)

FH_score_map = {
    "No one in my family has diabetes": 0,
    "Grandparents/relatives (but not parents or siblings) have diabetes": 1,
    "One parent or one sibling has diabetes": 2,
    "Both parents or multiple close relatives have diabetes": 3
}

FH_score = FH_score_map[FH_option]

# --- Derived features ---
height_m = height / 100
BMI = weight / (height_m ** 2)
waist_hip_ratio = waist / hip

input_data = pd.DataFrame([{
    "sex": sex,
    "age": age,
    "BMI": BMI,
    "waist_hip_ratio": waist_hip_ratio,
    "FH_score": FH_score
}])[features]

# --- Prediction ---
if st.button("Predict Risk"):
    prob = model.predict_proba(input_data)[0][1]
    risk_percent = round(prob * 100, 2)

    st.write(f"### 🔥 **Your Estimated Diabetes Risk: {risk_percent}%**")

    # Interpretation
    if risk_percent < 20:
        st.success("🟢 **Low Risk** — Maintain healthy habits.")
    elif risk_percent < 50:
        st.warning("🟡 **Moderate Risk** — Improve activity and diet.")
    else:
        st.error("🔴 **High Risk** — Medical consultation recommended.")
