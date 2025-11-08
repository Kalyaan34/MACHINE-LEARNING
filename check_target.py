import pandas as pd

df = pd.read_csv("final_clean_dataset_binary.csv")
print(sorted(df["has_diabetes"].unique()))
print(df["has_diabetes"].value_counts())
