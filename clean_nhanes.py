import pandas as pd

df = pd.read_csv("merged_raw.csv")

# Remove rows with missing essential values
df = df.dropna(subset=["age","sex","weight","height","waist","hip","systolic",
                       "diastolic","fasting_glucose","hba1c","hdl","triglycerides"])

# Convert diabetes diagnosis into binary target:
# 1 = has diabetes, 2 or 3 = no diabetes
df["has_diabetes"] = df["diabetes_status"].replace({1:1, 2:0, 3:0})

# Compute BMI and Waist-Hip Ratio
df["height_m"] = df["height"] / 100
df["BMI"] = df["weight"] / (df["height_m"]**2)
df["waist_hip_ratio"] = df["waist"] / df["hip"]

# Compute FH_score based on number of direct family members with diabetes
def compute_fh(row):
    count = 0
    if row.get("mother_diabetes") == 1: count += 1
    if row.get("father_diabetes") == 1: count += 1
    if row.get("siblings_diabetes") == 1: count += 1
    
    if count >= 2:
        return 3
    elif count == 1:
        return 2
    else:
        return 0

df["FH_score"] = df.apply(compute_fh, axis=1)

# Keep only the final clean training columns
final = df[[
    "has_diabetes",
    "sex","age","BMI","waist_hip_ratio","FH_score"
]].dropna()

# Save clean dataset
final.to_csv("final_clean_dataset.csv", index=False)

print("✅ Saved clean dataset → final_clean_dataset.csv")
print("Rows:", len(final))
