
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project root folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
X_PATH = os.path.join(BASE_DIR, "data", "processed", "X_train.csv")
Y_PATH = os.path.join(BASE_DIR, "data", "processed", "y_train.csv")

# New model path - original model will not be overwritten
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_v2.pkl")

# Load training data
print("Loading training data...")

X = pd.read_csv(X_PATH)
y = pd.read_csv(Y_PATH).squeeze()

print("Features shape:", X.shape)
print("Labels shape:", y.shape)

# Split training data into 80% training and 20% validation
X_train_new, X_val, y_train_new, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nNew training rows:", X_train_new.shape[0])
print("Validation rows:", X_val.shape[0])

# Create a new Random Forest model
print("\nTraining new Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# Train only on the new training split
model.fit(X_train_new, y_train_new)

# Predict validation data
y_pred = model.predict(X_val)

# Evaluate
accuracy = accuracy_score(y_val, y_pred)

print("\n========== VALIDATION RESULTS ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=["Normal", "Attack"]))

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save new model separately
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print("\nNew model saved successfully!")
print("Model path:", MODEL_PATH)
print("\nOriginal random_forest.pkl was not modified.")

