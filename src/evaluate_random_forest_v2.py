import os
import joblib
import pandas as pd

from sklearn.metrics import (
accuracy_score,
classification_report,
confusion_matrix
)

# Project main folder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# File paths

X_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "X_test.csv")
Y_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "y_test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_v2.pkl")

# Load model and original test data

print("Loading new model and original test dataset...")

model = joblib.load(MODEL_PATH)
X_test = pd.read_csv(X_TEST_PATH)
y_test = pd.read_csv(Y_TEST_PATH).squeeze()

print("Test features shape:", X_test.shape)
print("Test labels shape:", y_test.shape)

# Predict test data

print("\nEvaluating model on original test dataset...")
y_pred = model.predict(X_test)

# Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\n========== FINAL TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
classification_report(
y_test,
y_pred,
labels=[0, 1],
target_names=["Normal", "Attack"],
zero_division=0
)
)

print("Confusion Matrix (Normal, Attack):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nEvaluation completed.")
print("No dataset or model files were modified.")
