import pandas as pd

print("======================================")
print(" UNSW-NB15 vs CIC-IDS2017")
print(" FEATURE COMPARISON")
print("======================================")

# Load UNSW cleaned dataset
unsw = pd.read_csv(
    "data/processed/training_clean.csv",
    nrows=5
)

# Load CIC dataset
cic = pd.read_csv(
    "data/raw/cicids2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    nrows=5
)

unsw_columns = set(unsw.columns)
cic_columns = set(col.strip() for col in cic.columns)

print("\nUNSW columns:", len(unsw_columns))
print("CIC columns :", len(cic_columns))

print("\n======================================")
print("CURRENT COMMON FEATURES")
print("======================================")

common = {
    "dur": "Flow Duration",
    "sbytes": "Total Length of Fwd Packets",
    "dbytes": "Total Length of Bwd Packets",
    "spkts": "Total Fwd Packets",
    "dpkts": "Total Backward Packets",
    "swin": "Init_Win_bytes_forward",
    "dwin": "Init_Win_bytes_backward",
    "smean": "Avg Fwd Segment Size",
    "dmean": "Avg Bwd Segment Size"
}

for unsw_feature, cic_feature in common.items():

    if unsw_feature in unsw_columns and cic_feature in cic_columns:
        status = "VALID"
    else:
        status = "CHECK"

    print(f"{unsw_feature:10} -> {cic_feature:35} [{status}]")

print("\n======================================")
print("OTHER USEFUL UNSW FEATURES")
print("======================================")

for col in sorted(unsw_columns):
    if col not in ["attack_cat", "label", "id"]:
        print(col)

print("\n======================================")
print("CIC FEATURES")
print("======================================")

for col in sorted(cic_columns):
    if col != "Label":
        print(col)

print("\n======================================")
print("COMPARISON COMPLETED")
print("======================================")