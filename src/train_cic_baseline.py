import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("======================================")
print(" CIC -> CIC BASELINE")
print("======================================")

# --------------------------------------
# 1. Load cleaned CIC files
# --------------------------------------

folder = "data/processed/cic_common"

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_clean.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_clean.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX_clean.csv",
    "Monday-WorkingHours.pcap_ISCX_clean.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX_clean.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX_clean.csv",
    "Tuesday-WorkingHours.pcap_ISCX_clean.csv",
    "Wednesday-workingHours.pcap_ISCX_clean.csv"
]

dataframes = []

print("\nLoading CIC files...")

for file in files:

    path = os.path.join(folder, file)

    df = pd.read_csv(path)

    print(file, "->", df.shape)

    dataframes.append(df)


# --------------------------------------
# 2. Combine all CIC data
# --------------------------------------

print("\nCombining CIC datasets...")

data = pd.concat(
    dataframes,
    ignore_index=True
)

print("Combined shape:", data.shape)


# --------------------------------------
# 3. Define features
# --------------------------------------

features = [
    "dur",
    "sbytes",
    "dbytes",
    "spkts",
    "dpkts",
    "swin",
    "dwin",
    "smean",
    "dmean"
]

X = data[features].copy()

y = data["label"].astype(int)


# --------------------------------------
# 4. Clean numeric values
# --------------------------------------

print("\nCleaning features...")

for column in features:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(
    X.median()
)

print("Feature matrix:", X.shape)


# --------------------------------------
# 5. Train/Test split
# --------------------------------------

print("\nSplitting CIC dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# --------------------------------------
# 6. Train Random Forest
# --------------------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# --------------------------------------
# 7. Prediction
# --------------------------------------

print("\nPredicting...")

y_pred = model.predict(X_test)


# --------------------------------------
# 8. Evaluation
# --------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\n======================================")
print(" CIC -> CIC RESULTS")
print("======================================")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------
# 9. Save model
# --------------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model_path = "models/cic_baseline_rf.pkl"

joblib.dump(
    model,
    model_path
)

print("\nModel saved:")
print(model_path)


# --------------------------------------
# 10. Save results
# --------------------------------------

os.makedirs(
    "reports/figures",
    exist_ok=True
)

results = pd.DataFrame([{
    "Model": "CIC -> CIC Random Forest",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}])

result_path = (
    "reports/figures/"
    "cic_baseline_results.csv"
)

results.to_csv(
    result_path,
    index=False
)

print("\nResults saved:")
print(result_path)

print("\n======================================")
print(" CIC -> CIC COMPLETED")
print("======================================")