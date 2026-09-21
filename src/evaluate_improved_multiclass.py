import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


print("Loading test data and improved model...")

# Load test dataset
test = pd.read_csv(
    "data/processed/multiclass_testing.csv"
)

# Load improved model
model = joblib.load(
    "models/random_forest_multiclass_improved.pkl"
)

print("Test data shape:", test.shape)
print("Improved model loaded successfully!")


# Separate features and target
X_test = test.drop(
    columns=["attack_cat", "label"]
)

y_test = test["attack_cat"]


# Categorical columns
categorical_columns = [
    "proto",
    "service",
    "state"
]


# One-hot encoding
X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)


# Match training columns used by improved model
X_test = X_test.reindex(
    columns=model.feature_names_in_,
    fill_value=0
)

print("Test features:", X_test.shape)


# Predictions
print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")


# Classification report
print("\n===== IMPROVED MODEL CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# Output directory
os.makedirs(
    "reports/figures",
    exist_ok=True
)


# ------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------

class_names = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

print("\n===== IMPROVED MODEL CONFUSION MATRIX =====")
print(cm)


# Plot confusion matrix
fig, ax = plt.subplots(
    figsize=(12, 10)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=45
)

plt.title(
    "Improved Random Forest - Multiclass Confusion Matrix"
)

plt.tight_layout()


confusion_file = (
    "reports/figures/"
    "improved_multiclass_confusion_matrix.png"
)

plt.savefig(
    confusion_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nImproved confusion matrix saved:")
print(confusion_file)


# ------------------------------------------------
# PER-CLASS PERFORMANCE
# ------------------------------------------------

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

precision = []
recall = []
f1_score = []

for class_name in class_names:

    precision.append(
        report[class_name]["precision"]
    )

    recall.append(
        report[class_name]["recall"]
    )

    f1_score.append(
        report[class_name]["f1-score"]
    )


# Performance dataframe
performance = pd.DataFrame({
    "Class": class_names,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1_score
})


print("\n===== IMPROVED PER-CLASS PERFORMANCE =====")
print(
    performance.to_string(
        index=False
    )
)


# Save CSV
performance_file = (
    "reports/figures/"
    "improved_multiclass_performance.csv"
)

performance.to_csv(
    performance_file,
    index=False
)

print("\nPerformance data saved:")
print(performance_file)


# ------------------------------------------------
# PERFORMANCE GRAPH
# ------------------------------------------------

plt.figure(
    figsize=(14, 8)
)

x = range(len(class_names))

width = 0.25

plt.bar(
    [i - width for i in x],
    precision,
    width=width,
    label="Precision"
)

plt.bar(
    x,
    recall,
    width=width,
    label="Recall"
)

plt.bar(
    [i + width for i in x],
    f1_score,
    width=width,
    label="F1 Score"
)

plt.xticks(
    x,
    class_names,
    rotation=45,
    ha="right"
)

plt.ylim(
    0,
    1.05
)

plt.xlabel(
    "Attack / Traffic Class"
)

plt.ylabel(
    "Score"
)

plt.title(
    "Improved Random Forest - Per-Class Performance"
)

plt.legend()

plt.tight_layout()


performance_image = (
    "reports/figures/"
    "improved_multiclass_performance.png"
)

plt.savefig(
    performance_image,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nPerformance graph saved:")
print(performance_image)

print(
    "\nImproved multiclass evaluation "
    "completed successfully!"
)