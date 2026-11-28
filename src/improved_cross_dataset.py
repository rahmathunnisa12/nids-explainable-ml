import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


print("======================================")
print(" IMPROVED CROSS-DATASET VALIDATION")
print("======================================")

# --------------------------------------------------
# 1. UNSW TRAINING DATA
# --------------------------------------------------

print("\nLoading UNSW training data...")

unsw_path = "data/processed/training_clean.csv"

unsw = pd.read_csv(unsw_path)

print("UNSW shape:", unsw.shape)


# --------------------------------------------------
# 2. COMMON FEATURES
# --------------------------------------------------

common_features = [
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
print(common_features)


# --------------------------------------------------
# 3. CLEAN UNSW FEATURES
# --------------------------------------------------

X_train = unsw[common_features].copy()

y_train = unsw["label"].astype(int)


# Convert everything to numeric
for column in common_features:
    X_train[column] = pd.to_numeric(
        X_train[column],
        errors="coerce"
    )


# Replace infinity
X_train = X_train.replace(
    [np.inf, -np.inf],
    np.nan
)


# Replace invalid negative values
for column in common_features:
    X_train.loc[
        X_train[column] < 0,
        column
    ] = np.nan


# Fill missing values using median
X_train = X_train.fillna(
    X_train.median()
)


print("\nUNSW training features:", X_train.shape)


# --------------------------------------------------
# 4. TRAIN IMPROVED RANDOM FOREST
# --------------------------------------------------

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

model.fit(X_train, y_train)

print("Model training completed!")


# --------------------------------------------------
# 5. SAVE MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/improved_cross_dataset_rf.pkl"

joblib.dump(
    model,
    model_path
)

print("Model saved:")
print(model_path)


# --------------------------------------------------
# 6. CIC DATA
# --------------------------------------------------

cic_folder = "data/processed/cic_common"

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


results = []

total_y_true = []
total_y_pred = []


# --------------------------------------------------
# 7. TEST ON CIC FILES
# --------------------------------------------------

for file in files:

    print("\n--------------------------------------")
    print("Testing:", file)
    print("--------------------------------------")

    path = os.path.join(
        cic_folder,
        file
    )

    cic = pd.read_csv(path)

    print("Rows:", len(cic))


    # Check required features
    missing_features = [
        feature
        for feature in common_features
        if feature not in cic.columns
    ]

    if missing_features:

        print(
            "Missing features:",
            missing_features
        )

        continue


    X_test = cic[common_features].copy()

    y_test = cic["label"].astype(int)


    # Convert to numeric
    for column in common_features:

        X_test[column] = pd.to_numeric(
            X_test[column],
            errors="coerce"
        )


    # Replace infinity
    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )


    # Negative values already removed during
    # CIC cleaning, but check again safely
    for column in common_features:

        X_test.loc[
            X_test[column] < 0,
            column
        ] = np.nan


    # Use UNSW training medians
    # to avoid using CIC statistics
    for column in common_features:

        X_test[column] = X_test[column].fillna(
            X_train[column].median()
        )


    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    y_pred = model.predict(X_test)


    # Metrics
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


    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(cm)


    results.append({
        "Dataset": file,
        "Rows": len(cic),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


    total_y_true.extend(
        y_test.tolist()
    )

    total_y_pred.extend(
        y_pred.tolist()
    )


# --------------------------------------------------
# 8. OVERALL RESULTS
# --------------------------------------------------

print("\n======================================")
print(" OVERALL IMPROVED RESULTS")
print("======================================")


overall_accuracy = accuracy_score(
    total_y_true,
    total_y_pred
)

overall_precision = precision_score(
    total_y_true,
    total_y_pred,
    zero_division=0
)

overall_recall = recall_score(
    total_y_true,
    total_y_pred,
    zero_division=0
)

overall_f1 = f1_score(
    total_y_true,
    total_y_pred,
    zero_division=0
)

overall_cm = confusion_matrix(
    total_y_true,
    total_y_pred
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

print("\nOverall Confusion Matrix:")
print(overall_cm)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

os.makedirs(
    "reports/figures",
    exist_ok=True
)

results_df = pd.DataFrame(results)

overall_row = pd.DataFrame([{
    "Dataset": "OVERALL",
    "Rows": len(total_y_true),
    "Accuracy": overall_accuracy,
    "Precision": overall_precision,
    "Recall": overall_recall,
    "F1 Score": overall_f1
}])

final_results = pd.concat(
    [results_df, overall_row],
    ignore_index=True
)

output_file = (
    "reports/figures/"
    "improved_cross_dataset_results.csv"
)

final_results.to_csv(
    output_file,
    index=False
)


print("\nResults saved:")
print(output_file)

print("\n======================================")
print(" IMPROVED CROSS-DATASET COMPLETED")
print("======================================")