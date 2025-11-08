import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import joblib

# Load cleaned dataset
df = pd.read_csv("final_clean_dataset.csv")

features = ["sex","age","BMI","waist_hip_ratio","FH_score"]
target = "has_diabetes"

X = df[features]
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scale + Logistic Regression with class balance
pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=500, class_weight="balanced"))
])

pipeline.fit(X_train, y_train)

proba = pipeline.predict_proba(X_test)[:,1]
auc = roc_auc_score(y_test, proba)

print("✅ MODEL TRAINED SUCCESSFULLY")
print("AUC Score:", round(auc, 3))

joblib.dump(pipeline, "diabetes_risk_model.joblib")
joblib.dump(features, "model_features.joblib")

print("✅ Model Saved: diabetes_risk_model.joblib")
print("✅ Features Saved: model_features.joblib")
