import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder

# Input files
TRAIN_FILE = "data/processed/training_clean.csv"
TEST_FILE = "data/processed/testing_clean.csv"

# Output folder
OUTPUT_FOLDER = "data/processed"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Loading cleaned datasets...")

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

print("Training shape:", train.shape)
print("Testing shape :", test.shape)

# Separate target
y_train = train["label"]
y_test = test["label"]

# Remove target columns
X_train = train.drop(columns=["label", "attack_cat"])
X_test = test.drop(columns=["label", "attack_cat"])

# Categorical columns
categorical_columns = ["proto", "service", "state"]

print("\nCategorical columns:", categorical_columns)

# One-hot encoding
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_cat = encoder.fit_transform(
    X_train[categorical_columns]
)

X_test_cat = encoder.transform(
    X_test[categorical_columns]
)

# Convert encoded data into DataFrames
encoded_columns = encoder.get_feature_names_out(
    categorical_columns
)

X_train_cat = pd.DataFrame(
    X_train_cat,
    columns=encoded_columns,
    index=X_train.index
)

X_test_cat = pd.DataFrame(
    X_test_cat,
    columns=encoded_columns,
    index=X_test.index
)

# Remove original categorical columns
X_train = X_train.drop(columns=categorical_columns)
X_test = X_test.drop(columns=categorical_columns)

# Combine numerical + encoded categorical features
X_train = pd.concat([X_train, X_train_cat], axis=1)
X_test = pd.concat([X_test, X_test_cat], axis=1)

print("\nFinal feature shapes:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

# Save processed ML datasets
X_train.to_csv(
    os.path.join(OUTPUT_FOLDER, "X_train.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(OUTPUT_FOLDER, "X_test.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(OUTPUT_FOLDER, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(OUTPUT_FOLDER, "y_test.csv"),
    index=False
)

print("\nEncoding completed successfully!")

print("\nSaved files:")
print("X_train.csv")
print("X_test.csv")
print("y_train.csv")
print("y_test.csv")