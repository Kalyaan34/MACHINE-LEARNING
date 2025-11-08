import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset
df = pd.read_csv("final_clean_dataset.csv")

features = ["sex","age","BMI","waist_hip_ratio","FH_score"]
target = "has_diabetes"   # This column contains 1,2,3 exactly as required

X = df[features]
y = df[target]

# Train-test split (stratified keeps class ratios correct)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Multi-class logistic regression (balanced = handle class imbalance)
pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        multi_class="ovr",   # one-vs-rest multi-class approach
        solver="lbfgs"
    ))
])

pipeline.fit(X_train, y_train)

# Evaluate
pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, pred)

print("✅ MODEL TRAINED SUCCESSFULLY")
print("Accuracy:", round(acc, 3))
print("\nClassification Report:")
print(classification_report(y_test, pred, target_names=[
    "Diabetes (1)", "No Diabetes (2)", "Pre-Diabetes (3)"
]))

# Save model and feature list
joblib.dump(pipeline, "diabetes_multiclass_model.joblib")
joblib.dump(features, "model_features.joblib")

print("\n✅ Saved diabetes_multiclass_model.joblib and model_features.joblib")
