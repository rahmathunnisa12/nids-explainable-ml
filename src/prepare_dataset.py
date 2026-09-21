import pandas as pd
import os

# File paths
TRAIN_FILE = "data/raw/UNSW_NB15_training-set.csv"
TEST_FILE = "data/raw/UNSW_NB15_testing-set.csv"

# Output folder
OUTPUT_FOLDER = "data/processed"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Loading training data...")
train = pd.read_csv(TRAIN_FILE)

print("Loading testing data...")
test = pd.read_csv(TEST_FILE)

print("\nOriginal shapes:")
print("Training:", train.shape)
print("Testing :", test.shape)

# Clean column names
train.columns = train.columns.str.strip()
test.columns = test.columns.str.strip()

# Remove unnecessary column if present
for df in [train, test]:
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

# Convert attack category to string
train["attack_cat"] = train["attack_cat"].astype(str).str.strip()
test["attack_cat"] = test["attack_cat"].astype(str).str.strip()

# Save cleaned datasets
train_output = os.path.join(
    OUTPUT_FOLDER,
    "training_clean.csv"
)

test_output = os.path.join(
    OUTPUT_FOLDER,
    "testing_clean.csv"
)

train.to_csv(train_output, index=False)
test.to_csv(test_output, index=False)

print("\nCleaned datasets saved successfully!")
print("Training:", train_output)
print("Testing :", test_output)

print("\nFinal shapes:")
print("Training:", train.shape)
print("Testing :", test.shape)