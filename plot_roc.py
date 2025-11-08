import pandas as pd
import joblib
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Load model and data
model = joblib.load("diabetes_binary_model.joblib")
data = pd.read_csv("final_clean_dataset_binary_fixed.csv")

# Features used by model
features = joblib.load("model_features.joblib")  # ensures correct feature order

X = data[features]
y = data["has_diabetes"]

# Predict probabilities
y_proba = model.predict_proba(X)[:, 1]

# Compute ROC Curve
fpr, tpr, thresholds = roc_curve(y, y_proba)
auc = roc_auc_score(y, y_proba)

# Plot
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")  # diagonal reference line
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve - Diabetes Risk Prediction Model")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()
