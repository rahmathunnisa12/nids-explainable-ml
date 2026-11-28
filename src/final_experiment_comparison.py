import pandas as pd
import os
import matplotlib.pyplot as plt

print("======================================")
print(" FINAL EXPERIMENT COMPARISON")
print("======================================")

# --------------------------------------------------
# Final experiment results
# --------------------------------------------------

results = pd.DataFrame({
    "Experiment": [
        "UNSW -> UNSW",
        "UNSW -> CIC Baseline",
        "UNSW -> CIC Improved",
        "CIC -> CIC"
    ],

    "Accuracy": [
        89.25,
        38.48,
        53.04,
        99.68
    ],

    "Precision": [
        85.10,
        13.81,
        34.84,
        99.41
    ],

    "Recall": [
        97.57,
        40.49,
        57.37,
        99.58
    ],

    "F1 Score": [
        90.91,
        20.59,
        43.35,
        99.50
    ]
})


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n===== FINAL EXPERIMENT RESULTS =====\n")

print(
    results.to_string(index=False)
)


# --------------------------------------------------
# Calculate cross-dataset improvement
# --------------------------------------------------

baseline_accuracy = 38.48
improved_accuracy = 53.04

improvement = (
    improved_accuracy -
    baseline_accuracy
)

print("\n======================================")
print(" CROSS-DATASET IMPROVEMENT")
print("======================================")

print(
    "Baseline Accuracy :",
    baseline_accuracy,
    "%"
)

print(
    "Improved Accuracy :",
    improved_accuracy,
    "%"
)

print(
    "Improvement       : +",
    round(improvement, 2),
    "percentage points"
)


# --------------------------------------------------
# Save CSV
# --------------------------------------------------

os.makedirs(
    "reports/figures",
    exist_ok=True
)

csv_path = (
    "reports/figures/"
    "final_experiment_comparison.csv"
)

results.to_csv(
    csv_path,
    index=False
)

print("\nFinal comparison saved:")
print(csv_path)


# --------------------------------------------------
# Create Accuracy Chart
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Experiment"],
    results["Accuracy"]
)

plt.xlabel("Experiment")
plt.ylabel("Accuracy (%)")
plt.title(
    "Final Experiment Accuracy Comparison"
)

plt.ylim(0, 100)

plt.xticks(
    rotation=15
)

plt.tight_layout()

chart_path = (
    "reports/figures/"
    "final_experiment_accuracy.png"
)

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Accuracy chart saved:")
print(chart_path)


# --------------------------------------------------
# Create Metric Comparison Chart
# --------------------------------------------------

results_plot = results.set_index(
    "Experiment"
)

results_plot[
    ["Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.xlabel("Experiment")
plt.ylabel("Score (%)")

plt.title(
    "Final Experiment Metric Comparison"
)

plt.ylim(0, 100)

plt.xticks(
    rotation=15
)

plt.legend()

plt.tight_layout()

metric_chart_path = (
    "reports/figures/"
    "final_experiment_metrics.png"
)

plt.savefig(
    metric_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Metric comparison chart saved:")
print(metric_chart_path)


print("\n======================================")
print(" FINAL COMPARISON COMPLETED")
print("======================================")