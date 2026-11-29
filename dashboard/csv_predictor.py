
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

PREPROCESSOR_PATH = (
    BASE_DIR / "models" / "unsw_preprocessor.pkl"
)

preprocessor = joblib.load(PREPROCESSOR_PATH)

encoder = preprocessor["encoder"]

categorical_columns = preprocessor["categorical_columns"]

numerical_columns = preprocessor["numerical_columns"]

feature_columns = preprocessor["feature_columns"]


def preprocess_uploaded_data(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found.")

    if df.empty:
        raise ValueError("The uploaded CSV file is empty.")

    # Remove optional ID and target columns
    df = df.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    # Already encoded CSV
    if set(df.columns) == set(feature_columns):

        processed = df[feature_columns].apply(
            pd.to_numeric,
            errors="raise"
        )

        input_type = "Processed CSV"

    else:

        # Raw UNSW-NB15 compatible CSV
        required_columns = (
            numerical_columns + categorical_columns
        )

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing required features: "
                + ", ".join(missing_columns)
            )

        unexpected = [
            col for col in df.columns
            if col not in required_columns
        ]

        if unexpected:
            raise ValueError(
                "Unexpected features: "
                + ", ".join(unexpected)
            )

        numerical_data = df[numerical_columns].apply(
            pd.to_numeric,
            errors="raise"
        )

        categorical_data = df[categorical_columns]

        if categorical_data.isna().any().any():
            raise ValueError(
                "Missing categorical values found."
            )

        encoded_data = encoder.transform(
            categorical_data
        )

        encoded_df = pd.DataFrame(
            encoded_data,
            columns=encoder.get_feature_names_out(
                categorical_columns
            ),
            index=df.index
        )

        processed = pd.concat(
            [numerical_data, encoded_df],
            axis=1
        )

        processed = processed[feature_columns]

        input_type = "Raw CSV"

    # Validate all numerical values
    if not np.isfinite(
        processed.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "CSV contains missing or infinite values."
        )

    return processed, input_type

# ==========================================
# BOT-IOT CSV PREPROCESSING
# ==========================================

BOT_IOT_FEATURES = [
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


def preprocess_bot_iot_data(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names found."
        )

    if df.empty:
        raise ValueError(
            "The uploaded CSV file is empty."
        )

    missing = [
        col for col in BOT_IOT_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing BoT-IoT features: "
            + ", ".join(missing)
        )

    optional_columns = [
        "id",
        "pkSeqID",
        "proto",
        "saddr",
        "sport",
        "daddr",
        "dport",
        "seq",
        "attack",
        "category",
        "subcategory"
    ]

    unexpected = [
        col for col in df.columns
        if col not in BOT_IOT_FEATURES
        and col not in optional_columns
    ]

    if unexpected:
        raise ValueError(
            "Unexpected columns: "
            + ", ".join(unexpected)
        )

    input_type = (
        "Processed CSV"
        if set(df.columns) == set(BOT_IOT_FEATURES)
        else "Raw CSV"
    )

    processed = df[BOT_IOT_FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(
        processed.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "CSV contains missing or infinite values."
        )

    return processed, input_type


# ==========================================
# DATASET-SPECIFIC CSV PREPROCESSING
# ==========================================

def preprocess_dataset_csv(df, dataset_id="unsw"):

    if dataset_id == "unsw":
        return preprocess_uploaded_data(df)

    if dataset_id == "bot_iot":
        return preprocess_bot_iot_data(df)

    raise ValueError("Unsupported dataset.")