import pandas as pd
import joblib
import os

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("======================================")
print(" IMPROVED SVM HYPERPARAMETER TESTING")
print("======================================")

# Load encoded dataset
print("\nLoading data...")

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

print("Original training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# --------------------------------------------------
# Use a larger training sample
# --------------------------------------------------

sample_size = 50000

if len(X_train) > sample_size:
    X_train_sample = X_train.sample(
        n=sample_size,
        random_state=42
    )

    y_train_sample = y_train[
        X_train_sample.index
    ]

else:
    X_train_sample = X_train
    y_train_sample = y_train

print("\nSVM training samples:", len(X_train_sample))

# --------------------------------------------------
# Scaling
# --------------------------------------------------

print("\nScaling data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train_sample
)

X_test_scaled = scaler.transform(
    X_test
)

print("Scaling completed!")

# --------------------------------------------------
# Hyperparameters
# --------------------------------------------------

settings = [
    {"C": 0.1, "gamma": "scale"},
    {"C": 1, "gamma": "scale"},
    {"C": 10, "gamma": "scale"},
    {"C": 100, "gamma": "scale"},
]

results = []

# --------------------------------------------------
# Train and evaluate each SVM
# --------------------------------------------------

for setting in settings:

    C_value = setting["C"]
    gamma_value = setting["gamma"]

    print("\n--------------------------------------")
    print("Testing C =", C_value)
    print("Gamma =", gamma_value)
    print("--------------------------------------")

    model = SVC(
        kernel="rbf",
        C=C_value,
        gamma=gamma_value,
        random_state=42
    )

    model.fit(
        X_train_scaled,
        y_train_sample
    )

    print("Prediction started...")

    y_pred = model.predict(
        X_test_scaled
    )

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
        "C": C_value,
        "Gamma": gamma_value,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# --------------------------------------------------
# Results comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n======================================")
print(" SVM HYPERPARAMETER RESULTS")
print("======================================")

print(
    results_df.to_string(index=False)
)

# --------------------------------------------------
# Select best by F1
# --------------------------------------------------

best_index = results_df["F1 Score"].idxmax()

best_result = results_df.loc[
    best_index
]

print("\n======================================")
print(" BEST SVM RESULT")
print("======================================")

print(
    "Best C       :",
    best_result["C"]
)

print(
    "Best Gamma   :",
    best_result["Gamma"]
)

print(
    "Accuracy     :",
    round(best_result["Accuracy"], 4)
)

print(
    "Precision    :",
    round(best_result["Precision"], 4)
)

print(
    "Recall       :",
    round(best_result["Recall"], 4)
)

print(
    "F1 Score     :",
    round(best_result["F1 Score"], 4)
)

# --------------------------------------------------
# Save comparison
# --------------------------------------------------

os.makedirs(
    "reports/figures",
    exist_ok=True
)

result_path = (
    "reports/figures/"
    "improved_svm_results.csv"
)

results_df.to_csv(
    result_path,
    index=False
)

print("\nResults saved:")
print(result_path)

print("\n======================================")
print(" IMPROVED SVM TESTING COMPLETED")
print("======================================")