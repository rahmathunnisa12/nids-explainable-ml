import pandas as pd
import os

print("======================================")
print(" CIC-IDS2017 FEATURE DISTRIBUTION")
print(" ANALYSIS")
print("======================================")

cic_folder = "data/raw/cicids2017"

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
    "dur": " Flow Duration",
    "sbytes": "Total Length of Fwd Packets",
    "dbytes": " Total Length of Bwd Packets",
    "spkts": " Total Fwd Packets",
    "dpkts": " Total Backward Packets",
    "swin": "Init_Win_bytes_forward",
    "dwin": " Init_Win_bytes_backward",
    "smean": " Avg Fwd Segment Size",
    "dmean": " Avg Bwd Segment Size"
}

print("\nChecking feature distributions...\n")

results = []

for file in files:

    path = os.path.join(cic_folder, file)

    print("Reading:", file)

    df = pd.read_csv(path)

    # Remove spaces from column names
    df.columns = df.columns.str.strip()

    for unsw_feature, cic_feature in feature_mapping.items():

        cic_column = cic_feature.strip()

        if cic_column not in df.columns:
            print("Missing:", cic_column)
            continue

        series = pd.to_numeric(df[cic_column], errors="coerce")

        results.append({
            "File": file,
            "UNSW_Feature": unsw_feature,
            "CIC_Feature": cic_column,
            "Mean": series.mean(),
            "Std": series.std(),
            "Min": series.min(),
            "Max": series.max(),
            "Missing": series.isna().sum()
        })

print("\n======================================")
print("DISTRIBUTION SUMMARY")
print("======================================")

results_df = pd.DataFrame(results)

pd.set_option("display.max_rows", 100)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)

print(results_df)

os.makedirs("reports/figures", exist_ok=True)

output_file = "reports/figures/cic_feature_distributions.csv"

results_df.to_csv(output_file, index=False)

print("\n======================================")
print("ANALYSIS COMPLETED")
print("======================================")

print("\nSaved:")
print(output_file)