import pandas as pd
import os

print("======================================")
print(" CIC-IDS2017 FEATURE ANALYSIS")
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

print("\nChecking CIC-IDS2017 files...\n")

all_columns = set()

for file in files:

    path = os.path.join(cic_folder, file)

    print("Reading:", file)

    df = pd.read_csv(path, nrows=5)

    print("Columns:", len(df.columns))

    for col in df.columns:
        all_columns.add(col.strip())

print("\n======================================")
print("TOTAL UNIQUE CIC FEATURES")
print("======================================")

print("Total columns:", len(all_columns))

print("\nCIC feature names:\n")

for i, col in enumerate(sorted(all_columns), start=1):
    print(f"{i}. {col}")

print("\n======================================")
print("FEATURE ANALYSIS COMPLETED")
print("======================================")