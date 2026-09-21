import pandas as pd
import os

print("Creating final model results summary...")

results = {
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
    "F1_Score": [
        0.9091,
        0.8979,
        0.8871,
        0.8546
    ]
}

df = pd.DataFrame(results)

# Convert values to percentages
df["Accuracy"] = (df["Accuracy"] * 100).round(2)
df["Precision"] = (df["Precision"] * 100).round(2)
df["Recall"] = (df["Recall"] * 100).round(2)
df["F1_Score"] = (df["F1_Score"] * 100).round(2)

os.makedirs("reports/figures", exist_ok=True)

output_file = "reports/figures/final_model_results.csv"

df.to_csv(output_file, index=False)

print("\n===== FINAL MODEL RESULTS =====")
print(df.to_string(index=False))

print("\nSaved successfully:")
print(output_file)

print("\nFinal results summary completed successfully!")