import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("===== COMMON-FEATURE CROSS-DATASET VALIDATION =====")

# ---------------------------------------------------------
# 1. Load UNSW-NB15 training data
# ---------------------------------------------------------

print("\nLoading UNSW-NB15 training data...")

unsw_train = pd.read_csv(
    "data/processed/training_clean.csv"
)

print("UNSW training shape:", unsw_train.shape)


# ---------------------------------------------------------
# 2. Select verified common features
# ---------------------------------------------------------

unsw_features = [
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

print("\nCommon features:")
for feature in unsw_features:
    print("-", feature)


# ---------------------------------------------------------
# 3. Prepare UNSW training data
# ---------------------------------------------------------

X_train = unsw_train[unsw_features].copy()
y_train = unsw_train["label"].astype(int)

# Make sure all values are numeric
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_train = X_train.fillna(0)

print("\nUNSW feature matrix:", X_train.shape)
print("UNSW labels:", y_train.shape)


# ---------------------------------------------------------
# 4. Train separate cross-dataset Random Forest
# ---------------------------------------------------------

print("\nTraining cross-dataset Random Forest...")

cross_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

cross_model.fit(X_train, y_train)

print("Cross-dataset model trained successfully!")


# ---------------------------------------------------------
# 5. Save model
# ---------------------------------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/cross_dataset_common_rf.pkl"

joblib.dump(
    cross_model,
    model_path
)

print("\nModel saved:")
print(model_path)


# ---------------------------------------------------------
# 6. CIC-IDS2017 files
# ---------------------------------------------------------

cic_folder = "data/raw/cicids2017"

cic_files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv"
]


# ---------------------------------------------------------
# 7. CIC → UNSW feature mapping
# ---------------------------------------------------------

cic_mapping = {
    "dur": " Flow Duration",
    "sbytes": "Total Length of Fwd Packets",
    "dbytes": " Total Length of Bwd Packets",
    "spkts": " Total Fwd Packets",
    "dpkts": " Total Backward Packets",
    "swin": "Init_Win_bytes_forward",
    "dwin": " Init_Win_bytes_backward",
    "smean": " Avg Fwd Segment Size",
    "dmean": " Avg Bwd Segment Size"
}


# ---------------------------------------------------------
# 8. Process CIC files one by one
# ---------------------------------------------------------

total_cm = [[0, 0], [0, 0]]

all_results = []

print("\n===== PROCESSING CIC-IDS2017 =====")

for file_name in cic_files:

    file_path = os.path.join(cic_folder, file_name)

    print("\nProcessing:")
    print(file_name)

    df = pd.read_csv(file_path)

    print("Rows:", len(df))

    # Remove spaces from column names
    df.columns = df.columns.str.strip()

    # -----------------------------------------------------
    # Create CIC feature matrix
    # -----------------------------------------------------

    X_cic = pd.DataFrame()

    for unsw_feature, cic_feature in cic_mapping.items():

        clean_cic_feature = cic_feature.strip()

        if clean_cic_feature in df.columns:

            X_cic[unsw_feature] = pd.to_numeric(
                df[clean_cic_feature],
                errors="coerce"
            )

        else:

            print(
                "WARNING: Missing CIC feature:",
                clean_cic_feature
            )

            X_cic[unsw_feature] = 0


    # -----------------------------------------------------
    # Convert CIC duration from microseconds to seconds
    # -----------------------------------------------------

    X_cic["dur"] = X_cic["dur"] / 1_000_000


    # -----------------------------------------------------
    # Clean invalid values
    # -----------------------------------------------------

    X_cic = X_cic.replace(
        [float("inf"), float("-inf")],
        0
    )

    X_cic = X_cic.fillna(0)


    # -----------------------------------------------------
    # CIC binary labels
    # -----------------------------------------------------

    labels = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    y_cic = (labels != "BENIGN").astype(int)


    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    predictions = cross_model.predict(X_cic)


    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    accuracy = accuracy_score(
        y_cic,
        predictions
    )

    precision = precision_score(
        y_cic,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_cic,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_cic,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y_cic,
        predictions,
        labels=[0, 1]
    )


    # -----------------------------------------------------
    # Add confusion matrix
    # -----------------------------------------------------

    total_cm[0][0] += cm[0][0]
    total_cm[0][1] += cm[0][1]
    total_cm[1][0] += cm[1][0]
    total_cm[1][1] += cm[1][1]


    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("Confusion Matrix:")
    print(cm)


    # -----------------------------------------------------
    # Store results
    # -----------------------------------------------------

    all_results.append({
        "Dataset": file_name,
        "Rows": len(df),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# ---------------------------------------------------------
# 9. Save results
# ---------------------------------------------------------

os.makedirs(
    "reports/figures",
    exist_ok=True
)

results_df = pd.DataFrame(all_results)

results_path = (
    "reports/figures/"
    "cross_dataset_common_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ---------------------------------------------------------
# 10. Overall confusion matrix
# ---------------------------------------------------------

print("\n===== OVERALL CROSS-DATASET RESULTS =====")

print("Total Confusion Matrix:")
print(total_cm)

tn = total_cm[0][0]
fp = total_cm[0][1]
fn = total_cm[1][0]
tp = total_cm[1][1]

total = tn + fp + fn + tp

overall_accuracy = (
    (tn + tp) / total
    if total > 0 else 0
)

overall_precision = (
    tp / (tp + fp)
    if (tp + fp) > 0 else 0
)

overall_recall = (
    tp / (tp + fn)
    if (tp + fn) > 0 else 0
)

overall_f1 = (
    2 * overall_precision * overall_recall
    / (overall_precision + overall_recall)
    if (overall_precision + overall_recall) > 0 else 0
)


print(
    "Overall Accuracy :",
    round(overall_accuracy, 4)
)

print(
    "Overall Precision:",
    round(overall_precision, 4)
)

print(
    "Overall Recall   :",
    round(overall_recall, 4)
)

print(
    "Overall F1 Score :",
    round(overall_f1, 4)
)


# ---------------------------------------------------------
# 11. Save overall results
# ---------------------------------------------------------

overall_df = pd.DataFrame([{
    "Dataset": "CIC-IDS2017 Overall",
    "Rows": total,
    "Accuracy": overall_accuracy,
    "Precision": overall_precision,
    "Recall": overall_recall,
    "F1 Score": overall_f1
}])

final_results = pd.concat(
    [results_df, overall_df],
    ignore_index=True
)

final_results.to_csv(
    results_path,
    index=False
)


print("\nResults saved:")
print(results_path)

print("\n===== CROSS-DATASET VALIDATION COMPLETED =====")