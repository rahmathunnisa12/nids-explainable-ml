
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw" / "bot_iot"
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "bot_iot"
MODEL_DIR = BASE_DIR / "models" / "bot_iot"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "seq",
    "stddev",
    "N_IN_Conn_P_SrcIP",
    "min",
    "state_number",
    "mean",
    "N_IN_Conn_P_DstIP",
    "drate",
    "srate",
    "max"
]

# Exclude sequence number to reduce
# dataset-specific memorization.
FEATURES.remove("seq")

TARGETS = ["attack", "category", "subcategory"]

files = {
    "train": RAW_DIR /
    "UNSW_2018_IoT_Botnet_Final_10_best_Training.csv",

    "test": RAW_DIR /
    "UNSW_2018_IoT_Botnet_Final_10_best_Testing.csv"
}

for split, file in files.items():

    print("\n" + "=" * 60)
    print("PROCESSING:", split.upper())
    print("=" * 60)

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(
        file,
        usecols=FEATURES + TARGETS,
        low_memory=False
    )

    original_rows = len(df)

    print("Original records:", original_rows)

    # Convert features into numerical values
    for column in FEATURES:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Handle infinite values
    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Validate binary labels
    df["attack"] = pd.to_numeric(
        df["attack"],
        errors="coerce"
    )

    df = df[df["attack"].isin([0, 1])]

    # Remove invalid records
    df = df.dropna(
        subset=FEATURES + ["attack", "category"]
    ).copy()

    if df.empty:
        raise ValueError("No valid records remaining.")

    df["attack"] = df["attack"].astype(int)

    # Standardize category labels
    df["category"] = (
        df["category"].astype(str).str.strip()
    )

    df.loc[
        df["attack"] == 0,
        "category"
    ] = "Normal"

    # Separate inputs and outputs
    X = df[FEATURES]

    y_binary = df["attack"]

    y_multiclass = df["category"]

    # Save processed files
    X.to_csv(
        PROCESSED_DIR / f"X_{split}.csv",
        index=False
    )

    y_binary.to_csv(
        PROCESSED_DIR / f"y_{split}.csv",
        index=False
    )

    y_multiclass.to_csv(
        PROCESSED_DIR / f"y_{split}_multiclass.csv",
        index=False
    )

    df[TARGETS].to_csv(
        PROCESSED_DIR / f"{split}_labels.csv",
        index=False
    )

    print("Valid records:", len(df))
    print("Removed records:", original_rows - len(df))
    print("Input features:", X.shape[1])

    print("\nBinary distribution:")
    print(y_binary.value_counts())

    print("\nMulticlass distribution:")
    print(y_multiclass.value_counts())

    print("\nMissing feature values:")
    print(X.isna().sum().sum())

    if y_binary.nunique() < 2:
        raise ValueError(
            f"{split} does not contain both binary classes."
        )

    print("\nFiles saved successfully.")

# Save preprocessing configuration
preprocessor = {
    "dataset": "BoT-IoT",
    "feature_columns": FEATURES,
    "binary_target": "attack",
    "multiclass_target": "category"
}

joblib.dump(
    preprocessor,
    MODEL_DIR / "bot_iot_preprocessor.pkl"
)

print("\n" + "=" * 60)
print("BOT-IOT PREPROCESSING COMPLETED")
print("=" * 60)

print("Total input features:", len(FEATURES))
print("Features:", FEATURES)
print("Processed files:", PROCESSED_DIR)
print("Preprocessor:", MODEL_DIR)
