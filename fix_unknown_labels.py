import pandas as pd

df = pd.read_csv("final_clean_dataset_binary.csv")

# Replace unknown/missing diabetes labels (9) with 0 (not diabetic)
df["has_diabetes"] = df["has_diabetes"].replace({9:0})

df.to_csv("final_clean_dataset_binary_fixed.csv", index=False)
print("✅ Saved → final_clean_dataset_binary_fixed.csv")
print(sorted(df["has_diabetes"].unique()))
print(df["has_diabetes"].value_counts())
