import pandas as pd

df = pd.read_csv("final_clean_dataset.csv")

# Convert to binary target once and save permanently:
df["has_diabetes"] = df["has_diabetes"].replace({1:1, 2:0, 3:0}).astype(int)

df.to_csv("final_clean_dataset_binary.csv", index=False)
print("✅ Labels fixed and saved → final_clean_dataset_binary.csv")
