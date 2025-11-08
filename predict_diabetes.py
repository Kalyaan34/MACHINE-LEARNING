import joblib
import pandas as pd

# Load model and feature order
model = joblib.load("diabetes_binary_model.joblib")
features = joblib.load("model_features.joblib")

def predict_risk(age, sex, height_cm, weight_kg, waist_cm, hip_cm, FH_score):
    # Calculate derived features
    height_m = height_cm / 100
    BMI = weight_kg / (height_m ** 2)
    waist_hip_ratio = waist_cm / hip_cm
    
    # Create input row
    x = pd.DataFrame([{
        "sex": sex,
        "age": age,
        "BMI": BMI,
        "waist_hip_ratio": waist_hip_ratio,
        "FH_score": FH_score
    }])[features]

    # Predict probability of diabetes (1 = diabetic)
    prob = model.predict_proba(x)[0][1]

    # Convert to % for display
    risk_percent = round(prob * 100, 2)
    return risk_percent

# Example test
if __name__ == "__main__":
    print(predict_risk(
        age=45,
        sex=0,
        height_cm=160,
        weight_kg=78,
        waist_cm=95,
        hip_cm=104,
        FH_score=2
    ))
