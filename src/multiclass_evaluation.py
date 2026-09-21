import pandas as pd
import joblib
import os

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report


print("Loading multiclass data and model...")

# Load test data
test = pd.read_csv("data/processed/multiclass_testing.csv")

# Load trained Random Forest multiclass model
model = joblib.load("models/random_forest_multiclass.pkl")

print("Test data shape:", test.shape)
print("Model loaded successfully!")

# Prepare test features
X_test = test.drop(columns=["attack_cat", "label"])
y_test = test["attack_cat"]

# One-hot encode categorical columns
categorical_columns = ["proto", "service", "state"]

X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)

# Get training feature columns from model
X_test = X_test.reindex(
    columns=model.feature_names_in_,
    fill_value=0
)

print("Test features:", X_test.shape)

# Prediction
print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")

# Classification report
print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# Create output directory
os.makedirs("reports/figures", exist_ok=True)

# Class labels
class_names = model.classes_

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(12, 10))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=45
)

plt.title("Multiclass Random Forest Confusion Matrix")
plt.tight_layout()

output_file = "reports/figures/multiclass_confusion_matrix.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved:")
print(output_file)

print("\nMulticlass evaluation completed successfully!")