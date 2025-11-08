import pandas as pd
import pyreadstat
import os

DATA_PATH = r"C:\Users\kalya\OneDrive\Desktop\nhanes_data"

def load(file):
    df, meta = pyreadstat.read_xport(os.path.join(DATA_PATH, file))
    return df

print("Loading files...")

demo = load("P_DEMO.xpt")      # Age, Sex
bmx  = load("P_BMX.xpt")       # Height, Weight, Waist, Hip
bpx  = load("P_BPXO.xpt")      # BP
ghb  = load("P_GHB.xpt")       # HbA1c
glu  = load("P_GLU.xpt")       # Glucose
hdl  = load("P_HDL.xpt")       # HDL
tri  = load("P_TRIGLY.xpt")    # Triglycerides
mcq  = load("P_MCQ.xpt")       # Diabetes history

print("Merging files...")

df = demo.merge(bmx, on="SEQN") \
         .merge(bpx, on="SEQN") \
         .merge(ghb, on="SEQN") \
         .merge(glu, on="SEQN") \
         .merge(hdl, on="SEQN") \
         .merge(tri, on="SEQN") \
         .merge(mcq, on="SEQN")

# Rename columns to simpler names
df = df.rename(columns={
    "RIAGENDR":"sex",
    "RIDAGEYR":"age",
    "BMXWT":"weight",
    "BMXHT":"height",
    "BMXWAIST":"waist",
    "BMXHIP":"hip",
    "BPXOSY1":"systolic",
    "BPXODI1":"diastolic",
    "LBXGLU":"fasting_glucose",
    "LBXGH":"hba1c",
    "LBDHDD":"hdl",
    "LBXTR":"triglycerides",
    "MCQ010":"diabetes_status",
    "MCQ160B":"mother_diabetes",
    "MCQ160C":"father_diabetes",
    "MCQ160D":"siblings_diabetes"
})

print("✅ Merge complete.")
df.to_csv("merged_raw.csv", index=False)
print("✅ Saved as merged_raw.csv")
print("Rows:", len(df))
