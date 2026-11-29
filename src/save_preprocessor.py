
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# Load original cleaned training data
print("Loading training data...")

train = pd.read_csv(DATA_DIR / "training_clean.csv")

# Remove target columns
X_train = train.drop(columns=["label", "attack_cat"])

# Categorical features
categorical_columns = ["proto", "service", "state"]

numerical_columns = [
    col for col in X_train.columns
    if col not in categorical_columns
]

# Reconstruct original encoder
print("Reconstructing encoder...")

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

encoder.fit(X_train[categorical_columns])

encoded_columns = list(
    encoder.get_feature_names_out(categorical_columns)
)

feature_columns = numerical_columns + encoded_columns

# Load existing trained models
binary_model = joblib.load(
    MODEL_DIR / "random_forest.pkl"
)

multiclass_model = joblib.load(
    MODEL_DIR / "random_forest_multiclass_improved.pkl"
)

# Verify feature compatibility
binary_features = list(binary_model.feature_names_in_)
multiclass_features = list(
    multiclass_model.feature_names_in_
)

if feature_columns != binary_features:
    raise ValueError(
        "Encoder features do not match binary model."
    )

if feature_columns != multiclass_features:
    raise ValueError(
        "Encoder features do not match multiclass model."
    )

# Verify reconstructed encoder against existing test data
raw_test = pd.read_csv(DATA_DIR / "testing_clean.csv")
saved_test = pd.read_csv(DATA_DIR / "X_test.csv")

encoded_test = pd.DataFrame(
    encoder.transform(raw_test[categorical_columns]),
    columns=encoded_columns,
    index=raw_test.index
)

reconstructed_test = pd.concat(
    [raw_test[numerical_columns], encoded_test],
    axis=1
)

if list(saved_test.columns) != feature_columns:
    raise ValueError("Saved test feature names do not match.")

if reconstructed_test.shape != saved_test.shape:
    raise ValueError("Test data shapes do not match.")

if not np.allclose(
    reconstructed_test.to_numpy(dtype=float),
    saved_test.to_numpy(dtype=float),
    equal_nan=True
):
    raise ValueError("Reconstructed test values do not match.")

# Save preprocessing configuration
preprocessor = {
    "encoder": encoder,
    "categorical_columns": categorical_columns,
    "numerical_columns": numerical_columns,
    "feature_columns": feature_columns
}

output_path = MODEL_DIR / "unsw_preprocessor.pkl"

joblib.dump(preprocessor, output_path)

print("\n" + "=" * 50)
print("PREPROCESSOR CREATED SUCCESSFULLY")
print("=" * 50)

print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))
print("Encoded features:", len(encoded_columns))
print("Total model features:", len(feature_columns))
print("Binary model compatibility: PASSED")
print("Multiclass model compatibility: PASSED")
print("Test data verification: PASSED")
print("Saved to:", output_path)
