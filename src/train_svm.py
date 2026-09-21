import pandas as pd
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("Loading training and testing data...")

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Original training data:", X_train.shape)
print("Original testing data :", X_test.shape)

# SVM is computationally expensive.
# Use a reproducible subset for training.
SVM_TRAIN_SIZE = 20000

train_sample = X_train.sample(
    n=SVM_TRAIN_SIZE,
    random_state=42
)

y_train_sample = y_train.loc[train_sample.index]

print("\nSVM training subset:", train_sample.shape)

# Scale features
print("\nScaling features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(train_sample)
X_test_scaled = scaler.transform(X_test)

print("Scaling completed!")

# Train SVM
print("\nTraining SVM...")

model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    random_state=42
)

model.fit(X_train_scaled, y_train_sample)

print("SVM training completed!")

# Predictions
print("\nMaking predictions...")

y_pred = model.predict(X_test_scaled)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n===== SVM RESULTS =====")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Attack"],
    zero_division=0
))

# Save model and scaler
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/svm.pkl"
)

joblib.dump(
    scaler,
    "models/svm_scaler.pkl"
)

print("\nSaved:")
print("models/svm.pkl")
print("models/svm_scaler.pkl")