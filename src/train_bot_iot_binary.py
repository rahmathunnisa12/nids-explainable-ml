
from pathlib import Path
import time

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "bot_iot"
MODEL_DIR = BASE_DIR / "models" / "bot_iot"
REPORT_DIR = BASE_DIR / "reports" / "bot_iot"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading BoT-IoT training data...")

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv",
    dtype=np.float32
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
).squeeze("columns")

if len(X_train) != len(y_train):
    raise ValueError("Training data length mismatch.")

print("Original training shape:", X_train.shape)

# Handle extreme class imbalance
normal_indices = y_train[y_train == 0].index

attack_indices = y_train[y_train == 1].sample(
    n=min(100000, int((y_train == 1).sum())),
    random_state=42
).index

selected_indices = normal_indices.append(
    attack_indices
)

X_train = X_train.loc[selected_indices].copy()
y_train = y_train.loc[selected_indices].copy()

print("\nSelected training distribution:")
print(y_train.value_counts())

print("\nTraining Random Forest...")

start_time = time.time()

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed!")
print("Training time:", round(training_time, 2), "seconds")

# Release training data before loading test data
del X_train, y_train

print("\nLoading complete testing dataset...")

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv",
    dtype=np.float32
)

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze("columns")

if len(X_test) != len(y_test):
    raise ValueError("Testing data length mismatch.")

print("Testing shape:", X_test.shape)

print("\nMaking predictions...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

matrix = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

print("\n" + "=" * 60)
print("BOT-IOT RANDOM FOREST RESULTS")
print("=" * 60)

print(f"Accuracy          : {accuracy:.6f}")
print(f"Balanced Accuracy : {balanced_accuracy:.6f}")
print(f"Attack Precision  : {precision:.6f}")
print(f"Attack Recall     : {recall:.6f}")
print(f"Attack F1 Score   : {f1:.6f}")
print(f"Macro F1 Score    : {macro_f1:.6f}")

print("\nCONFUSION MATRIX:")
print(matrix)

print("\nCLASSIFICATION REPORT:")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Attack"],
    digits=6,
    zero_division=0
)

print(report)

# Save trained model
model_path = MODEL_DIR / "random_forest_binary.pkl"

joblib.dump(model, model_path)

# Save evaluation metrics
results = pd.DataFrame([{
    "Dataset": "BoT-IoT",
    "Model": "Random Forest",
    "Accuracy": accuracy,
    "Balanced Accuracy": balanced_accuracy,
    "Attack Precision": precision,
    "Attack Recall": recall,
    "Attack F1": f1,
    "Macro F1": macro_f1,
    "Training Time": training_time
}])

results.to_csv(
    REPORT_DIR / "binary_rf_results.csv",
    index=False
)

# Save confusion matrix
pd.DataFrame(
    matrix,
    index=["Actual Normal", "Actual Attack"],
    columns=["Predicted Normal", "Predicted Attack"]
).to_csv(
    REPORT_DIR / "binary_rf_confusion_matrix.csv"
)

# Save classification report
(REPORT_DIR / "binary_rf_report.txt").write_text(
    report,
    encoding="utf-8"
)

# Save feature importance
importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "binary_rf_feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))

print("\nModel saved:", model_path)
print("Reports saved:", REPORT_DIR)

print("\nBOT-IOT BINARY TRAINING COMPLETED")
