import pandas as pd
import os
import numpy as np

print("======================================")
print(" CIC-IDS2017 COMMON FEATURE CLEANING")
print("======================================")

cic_folder = "data/raw/cicids2017"
output_folder = "data/processed/cic_common"

os.makedirs(output_folder, exist_ok=True)

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv"
]

# UNSW feature -> CIC feature
feature_mapping = {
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

for file in files:

    print("\nProcessing:", file)

    path = os.path.join(cic_folder, file)

    df = pd.read_csv(path)

    # Remove spaces from column names
    df.columns = df.columns.str.strip()

    cleaned = pd.DataFrame()

    # Map common features
    for unsw_feature, cic_feature in feature_mapping.items():

        if cic_feature not in df.columns:
            print("Missing feature:", cic_feature)
            continue

        cleaned[unsw_feature] = pd.to_numeric(
            df[cic_feature],
            errors="coerce"
        )

    # Convert Flow Duration:
    # CIC = microseconds
    # UNSW = seconds
    cleaned["dur"] = cleaned["dur"] / 1_000_000

    # Replace infinity values
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

    # Treat negative values as invalid
    for column in cleaned.columns:
        cleaned.loc[cleaned[column] < 0, column] = np.nan

    # Remove rows containing missing values
    before = len(cleaned)

    cleaned = cleaned.dropna()

    after = len(cleaned)

    print("Rows before cleaning:", before)
    print("Rows after cleaning :", after)
    print("Rows removed        :", before - after)

    # Add binary label
    if "Label" in df.columns:

        labels = df["Label"].astype(str).str.strip()

        cleaned["label"] = (
            labels.str.upper() != "BENIGN"
        ).astype(int)

    else:
        print("WARNING: Label column not found!")

    # Save cleaned file
    output_path = os.path.join(
        output_folder,
        file.replace(".csv", "_clean.csv")
    )

    cleaned.to_csv(output_path, index=False)

    print("Saved:", output_path)
    print("Final shape:", cleaned.shape)

print("\n======================================")
print("CIC CLEANING COMPLETED")
print("======================================")

print("\nCleaned files saved in:")
print(output_folder)