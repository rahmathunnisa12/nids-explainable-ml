
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw" / "bot_iot"

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError("BoT-IoT CSV files not found.")

for file in files:

    print("\n" + "=" * 65)
    print("DATASET:", file.name)
    print("=" * 65)

    total_rows = 0

    attack_counts = Counter()
    category_counts = Counter()
    subcategory_counts = Counter()
    protocol_counts = Counter()
    missing_counts = Counter()
    infinite_counts = Counter()

    columns = pd.read_csv(file, nrows=0).columns.tolist()

    for chunk in pd.read_csv(
        file,
        chunksize=100000,
        low_memory=False
    ):

        total_rows += len(chunk)

        attack_counts.update(
            chunk["attack"].value_counts(dropna=False).to_dict()
        )

        category_counts.update(
            chunk["category"].value_counts(dropna=False).to_dict()
        )

        subcategory_counts.update(
            chunk["subcategory"].value_counts(dropna=False).to_dict()
        )

        protocol_counts.update(
            chunk["proto"].value_counts(dropna=False).to_dict()
        )

        missing_counts.update(
            chunk.isna().sum().to_dict()
        )

        numeric = chunk.select_dtypes(include="number")

        infinite_counts.update(
            np.isinf(numeric).sum().to_dict()
        )

        print(
            f"Processed {total_rows:,} records",
            end="\r"
        )

    print("\n\n===== DATASET INFORMATION =====")

    print("Total records:", f"{total_rows:,}")
    print("Total columns:", len(columns))

    print("\n===== COLUMN NAMES =====")

    for column in columns:
        print(column)

    print("\n===== BINARY CLASS DISTRIBUTION =====")

    for label, count in attack_counts.items():

        percentage = count / total_rows * 100

        print(
            f"Label {label}: "
            f"{count:,} ({percentage:.4f}%)"
        )

    print("\n===== ATTACK CATEGORIES =====")

    for category, count in category_counts.most_common():

        print(f"{category}: {count:,}")

    print("\n===== ATTACK SUBCATEGORIES =====")

    for category, count in subcategory_counts.most_common():

        print(f"{category}: {count:,}")

    print("\n===== NETWORK PROTOCOLS =====")

    for protocol, count in protocol_counts.most_common():

        print(f"{protocol}: {count:,}")

    print("\n===== MISSING VALUES =====")

    missing = {
        key: value
        for key, value in missing_counts.items()
        if value > 0
    }

    print(missing if missing else "No missing values")

    print("\n===== INFINITE VALUES =====")

    infinite = {
        key: value
        for key, value in infinite_counts.items()
        if value > 0
    }

    print(infinite if infinite else "No infinite values")

    print("\nDataset analysis completed.")

print("\n" + "=" * 65)
print("ALL BOT-IOT DATASETS ANALYZED SUCCESSFULLY")
print("=" * 65)

