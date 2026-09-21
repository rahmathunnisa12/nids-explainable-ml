import pandas as pd
import os

print("Loading cleaned datasets...")

train = pd.read_csv("data/processed/training_clean.csv")
test = pd.read_csv("data/processed/testing_clean.csv")

print("Training shape:", train.shape)
print("Testing shape :", test.shape)

# Remove rows without attack category
train = train.dropna(subset=["attack_cat"])
test = test.dropna(subset=["attack_cat"])

# Normalize attack category names
train["attack_cat"] = train["attack_cat"].astype(str).str.strip()
test["attack_cat"] = test["attack_cat"].astype(str).str.strip()

# Convert Backdoors to Backdoor for consistency
train["attack_cat"] = train["attack_cat"].replace(
    {"Backdoors": "Backdoor"}
)

test["attack_cat"] = test["attack_cat"].replace(
    {"Backdoors": "Backdoor"}
)

# Create output folder
os.makedirs("data/processed", exist_ok=True)

# Save multiclass datasets
train.to_csv(
    "data/processed/multiclass_training.csv",
    index=False
)

test.to_csv(
    "data/processed/multiclass_testing.csv",
    index=False
)

print("\nMulticlass datasets saved successfully!")

print("Training:", train.shape)
print("Testing :", test.shape)

print("\nAttack categories:")
print(train["attack_cat"].value_counts())

print("\nMulticlass preparation completed successfully!")