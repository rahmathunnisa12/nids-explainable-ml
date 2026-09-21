import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import classification_report


print("Loading multiclass test data and model...")

# Load test dataset
test = pd.read_csv("data/processed/multiclass_testing.csv")

# Load trained multiclass Random Forest
model = joblib.load("models/random_forest_multiclass.pkl")

print("Test data shape:", test.shape)
print("Model loaded successfully!")


# Separate features and target
X_test = test.drop(columns=["attack_cat", "label"])
y_test = test["attack_cat"]


# One-hot encode categorical features
categorical_columns = ["proto", "service", "state"]

X_test = pd.get_dummies(
    X_test,
    columns=categorical_columns
)


# Make feature columns exactly match the trained model
X_test = X_test.reindex(
    columns=model.feature_names_in_,
    fill_value=0
)

print("Test features:", X_test.shape)


# Generate predictions
print("\nGenerating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")


# Generate classification report
report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)


# Get class names
class_names = model.classes_


# Extract metrics
precision = []
recall = []
f1_score = []

for class_name in class_names:
    precision.append(report[class_name]["precision"])
    recall.append(report[class_name]["recall"])
    f1_score.append(report[class_name]["f1-score"])


# Create output folder
os.makedirs("reports/figures", exist_ok=True)


# Create DataFrame
performance = pd.DataFrame({
    "Class": class_names,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1_score
})


print("\n===== PER-CLASS PERFORMANCE =====")
print(performance.to_string(index=False))


# Save performance data
csv_file = "reports/figures/multiclass_performance.csv"

performance.to_csv(
    csv_file,
    index=False
)

print("\nPerformance data saved:")
print(csv_file)


# Create bar chart
plt.figure(figsize=(14, 8))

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

plt.ylim(0, 1.05)

plt.xlabel("Attack / Traffic Class")
plt.ylabel("Score")

plt.title(
    "Multiclass Random Forest - Per-Class Performance"
)

plt.legend()

plt.tight_layout()


# Save graph
image_file = "reports/figures/multiclass_per_class_performance.png"

plt.savefig(
    image_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nPerformance graph saved:")
print(image_file)

print("\nMulticlass performance evaluation completed successfully!")