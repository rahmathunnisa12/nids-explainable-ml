import pandas as pd
import glob
import os

RAW_FOLDER = "data/raw"
OUTPUT_FOLDER = "data/processed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Read feature names
features_file = os.path.join(
    RAW_FOLDER,
    "NUSW-NB15_features.csv"
)

features = pd.read_csv(
    features_file,
    encoding="latin1"
)

column_names = features["Name"].tolist()

print("Number of features:", len(column_names))

# Find raw dataset files
files = sorted(
    glob.glob(
        os.path.join(RAW_FOLDER, "UNSW-NB15_*.csv")
    )
)

print("\nFiles found:")
for file in files:
    print(file)

# Process each raw file
for file in files:

    print("\nProcessing:", file)

    df = pd.read_csv(
        file,
        header=None,
        names=column_names,
        low_memory=False
    )

    # Clean column names
    df.columns = df.columns.str.strip()

    # Fix attack category name
    if "attack_cat" in df.columns:
        df["attack_cat"] = (
            df["attack_cat"]
            .astype("string")
            .str.strip()
            .replace({
                "Backdoors": "Backdoor"
            })
        )

    # Convert Label to numeric
    df["Label"] = pd.to_numeric(
        df["Label"],
        errors="coerce"
    )

    # Remove invalid Label rows
    df = df.dropna(subset=["Label"])

    # Save processed file
    filename = os.path.basename(file)

    output_file = os.path.join(
        OUTPUT_FOLDER,
        "processed_" + filename
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("Saved:", output_file)
    print("Shape:", df.shape)

print("\nPreprocessing completed successfully!")