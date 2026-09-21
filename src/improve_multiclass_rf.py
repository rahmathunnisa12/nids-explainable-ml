
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report


print("Loading multiclass datasets...")

# Load datasets
train = pd.read_csv("data/processed/multiclass_training.csv")
test = pd.read_csv("data/processed/multiclass_testing.csv")

print("Training shape:", train.shape)
print("Testing shape :", test.shape)


# Separate features and target
X_train = train.drop(columns=["attack_cat", "label"])
y_train = train["attack_cat"]

X_test = test.drop(columns=["attack_cat", "label"])
y_test = test["attack_cat"]


# Categorical columns
categorical_columns = [
    "proto",
    "service",
    "state"
]


print("\nEncoding categorical features...")

# One-hot encoding
X_train = pd.get_dummies(
    X_train,
    columns=categorical_columns
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)

# Make test columns exactly match training columns
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)


# -------------------------------------------------
# IMPROVED RANDOM FOREST
# -------------------------------------------------

print("\nTraining improved Random Forest...")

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

print("Training completed!")


# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")


# -------------------------------------------------
# OVERALL METRICS
# -------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n===== IMPROVED MULTICLASS RANDOM FOREST =====")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))


# -------------------------------------------------
# CLASSIFICATION REPORT
# -------------------------------------------------

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------

os.makedirs("models", exist_ok=True)

model_file = "models/random_forest_multiclass_improved.pkl"

joblib.dump(
    model,
    model_file
)

print("\nImproved model saved:")
print(model_file)


# -------------------------------------------------
# SAVE RESULTS
# -------------------------------------------------

results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1 Score"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

results_file = "reports/figures/improved_multiclass_results.csv"

os.makedirs("reports/figures", exist_ok=True)

results.to_csv(
    results_file,
    index=False
)

print("\nResults saved:")
print(results_file)

print("\nImproved multiclass Random Forest completed successfully!")