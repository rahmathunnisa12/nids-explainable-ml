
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

CLASSES = [
    "Normal",
    "DDoS",
    "DoS",
    "Reconnaissance",
    "Theft"
]

print("Loading multiclass training data...")

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv",
    dtype=np.float32
)

y_train = pd.read_csv(
    DATA_DIR / "y_train_multiclass.csv"
).squeeze("columns")

if len(X_train) != len(y_train):
    raise ValueError("Training data length mismatch.")

if set(y_train.unique()) != set(CLASSES):
    raise ValueError("Unexpected training classes.")

print("Original training shape:", X_train.shape)

print("\nOriginal class distribution:")
print(y_train.value_counts())

# Controlled undersampling
selected_indices = []

for category in CLASSES:

    category_rows = y_train[y_train == category]

    sample_size = min(50000, len(category_rows))

    sampled = category_rows.sample(
        n=sample_size,
        random_state=42
    )

    selected_indices.extend(sampled.index.tolist())

X_train = X_train.loc[selected_indices].copy()
y_train = y_train.loc[selected_indices].copy()

print("\nSelected training distribution:")
print(y_train.value_counts())

print("\nTraining multiclass Random Forest...")

start_time = time.time()

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed!")
print("Training time:", round(training_time, 2), "seconds")

del X_train, y_train

# Load full test dataset
print("\nLoading complete testing dataset...")

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv",
    dtype=np.float32
)

y_test = pd.read_csv(
    DATA_DIR / "y_test_multiclass.csv"
).squeeze("columns")

if len(X_test) != len(y_test):
    raise ValueError("Testing data length mismatch.")

if set(y_test.unique()) != set(CLASSES):
    raise ValueError("Unexpected testing classes.")

print("Testing shape:", X_test.shape)

print("\nMaking multiclass predictions...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

macro_precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASSES
)

print("\n" + "=" * 60)
print("BOT-IOT MULTICLASS RANDOM FOREST RESULTS")
print("=" * 60)

print(f"Accuracy          : {accuracy:.6f}")
print(f"Balanced Accuracy : {balanced_accuracy:.6f}")
print(f"Macro Precision   : {macro_precision:.6f}")
print(f"Macro Recall      : {macro_recall:.6f}")
print(f"Macro F1 Score    : {macro_f1:.6f}")
print(f"Weighted F1 Score : {weighted_f1:.6f}")

matrix_df = pd.DataFrame(
    matrix,
    index=CLASSES,
    columns=CLASSES
)

print("\nCONFUSION MATRIX:")
print(matrix_df)

report = classification_report(
    y_test,
    y_pred,
    labels=CLASSES,
    digits=6,
    zero_division=0
)

print("\nCLASSIFICATION REPORT:")
print(report)

# Save trained model
model_path = (
    MODEL_DIR / "random_forest_multiclass.pkl"
)

joblib.dump(model, model_path)

# Save evaluation results
results = pd.DataFrame([{
    "Dataset": "BoT-IoT",
    "Model": "Random Forest",
    "Accuracy": accuracy,
    "Balanced Accuracy": balanced_accuracy,
    "Macro Precision": macro_precision,
    "Macro Recall": macro_recall,
    "Macro F1": macro_f1,
    "Weighted F1": weighted_f1,
    "Training Time": training_time
}])

results.to_csv(
    REPORT_DIR / "multiclass_rf_results.csv",
    index=False
)

matrix_df.to_csv(
    REPORT_DIR / "multiclass_rf_confusion_matrix.csv"
)

(REPORT_DIR / "multiclass_rf_report.txt").write_text(
    report,
    encoding="utf-8"
)

# Save individual class metrics
report_dict = classification_report(
    y_test,
    y_pred,
    labels=CLASSES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    REPORT_DIR / "multiclass_rf_class_metrics.csv"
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
    REPORT_DIR / "multiclass_rf_feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))

print("\nModel saved:", model_path)
print("Reports saved:", REPORT_DIR)

print("\nBOT-IOT MULTICLASS TRAINING COMPLETED")
