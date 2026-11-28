import pandas as pd
import os

folder = "data/processed/cic_common"

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_clean.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_clean.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX_clean.csv",
    "Monday-WorkingHours.pcap_ISCX_clean.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX_clean.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX_clean.csv",
    "Tuesday-WorkingHours.pcap_ISCX_clean.csv",
    "Wednesday-workingHours.pcap_ISCX_clean.csv"
]

print("======================================")
print(" CLEANED CIC LABEL ANALYSIS")
print("======================================")

total_normal = 0
total_attack = 0

for file in files:

    path = os.path.join(folder, file)

    df = pd.read_csv(path)

    normal = (df["label"] == 0).sum()
    attack = (df["label"] == 1).sum()

    total_normal += normal
    total_attack += attack

    print("\n", file)
    print("Total rows :", len(df))
    print("Normal     :", normal)
    print("Attack     :", attack)

print("\n======================================")
print(" OVERALL CLEANED CIC DATA")
print("======================================")

print("Total rows :", total_normal + total_attack)
print("Normal     :", total_normal)
print("Attack     :", total_attack)

print("\nNormal % :", round(
    total_normal / (total_normal + total_attack) * 100, 2
))

print("Attack % :", round(
    total_attack / (total_normal + total_attack) * 100, 2
))

print("\nLabel analysis completed!")