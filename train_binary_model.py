import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
import joblib

# Load cleaned dataset
df = pd.read_csv("final_clean_dataset_binary_fixed.csv")

features = ["sex","age","BMI","waist_hip_ratio","FH_score"]
target = "has_diabetes"

X = df[features]

# ✅ Convert target to binary without altering original medical meaning
# 1 = Diabetes, 2/3 = Not Diabetes
y = df[target].replace({1:1, 2:0, 3:0}).astype(int)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Balanced logistic regression
pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=500, class_weight="balanced"))
])

pipeline.fit(X_train, y_train)

# Evaluate
proba = pipeline.predict_proba(X_test)[:,1]
auc = roc_auc_score(y_test, proba)

print("✅ BINARY MODEL TRAINED SUCCESSFULLY")
print("AUC Score:", round(auc, 3))
print("\nClassification Report:")
print(classification_report(y_test, pipeline.predict(X_test)))

# Save model and features
joblib.dump(pipeline, "diabetes_binary_model.joblib")
joblib.dump(features, "model_features.joblib")

print("\n✅ Saved: diabetes_binary_model.joblib + model_features.joblib")
