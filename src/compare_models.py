import pandas as pd
import matplotlib.pyplot as plt
import os

# Model results from our actual experiments
results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "XGBoost",
        "MLP",
        "SVM"
    ],
    "Accuracy": [
        0.8925,
        0.8766,
        0.8637,
        0.8132
    ],
    "Precision": [
        0.8510,
        0.8248,
        0.8159,
        0.7479
    ],
    "Recall": [
        0.9757,
        0.9852,
        0.9718,
        0.9967
    ],
    "F1 Score": [
        0.9091,
        0.8979,
        0.8871,
        0.8546
    ]
})

print("===== MODEL COMPARISON =====")
print(results.to_string(index=False))

# Create figures folder
os.makedirs("reports/figures", exist_ok=True)

metrics = [
    ("Accuracy", "Model Accuracy Comparison", "accuracy_comparison.png"),
    ("Precision", "Model Precision Comparison", "precision_comparison.png"),
    ("Recall", "Model Recall Comparison", "recall_comparison.png"),
    ("F1 Score", "Model F1 Score Comparison", "f1_comparison.png")
]

for metric, title, filename in metrics:

    plt.figure(figsize=(8, 5))

    plt.bar(
        results["Model"],
        results[metric]
    )

    plt.title(title)
    plt.ylabel(metric)
    plt.ylim(0, 1)

    for i, value in enumerate(results[metric]):
        plt.text(
            i,
            value + 0.02,
            f"{value:.2%}",
            ha="center"
        )

    plt.tight_layout()

    output_path = os.path.join(
        "reports/figures",
        filename
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved:", output_path)

print("\nModel comparison completed successfully!")