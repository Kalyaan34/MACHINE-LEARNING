import pyreadstat

files = [
    "P_DEMO.xpt",
    "P_BMX.xpt",
    "P_BPXO.xpt",
    "P_GHB.xpt",
    "P_GLU.xpt",
    "P_HDL.xpt",
    "P_TRIGLY.xpt",
    "P_MCQ.xpt"
]

for f in files:
    print("\n====", f, "====")
    df, meta = pyreadstat.read_xport(f)
    print(df.columns.tolist())
