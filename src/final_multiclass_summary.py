import pandas as pd
import os

print("Creating final multiclass results summary...")

results = {
    "Model": [
        "Original Multiclass Random Forest",
        "Improved Multiclass Random Forest"
    ],
    "Accuracy": [
        69.14,
        74.99
    ],
    "Precision": [
        85.79,
        83.74
    ],
    "Recall": [
        69.14,
        74.99
    ],
    "F1_Score": [
        74.17,
        78.42
    ]
}

df = pd.DataFrame(results)

os.makedirs("reports/figures", exist_ok=True)

output_file = "reports/figures/final_multiclass_results.csv"

df.to_csv(output_file, index=False)

print("\n===== FINAL MULTICLASS RESULTS =====")
print(df.to_string(index=False))

print("\nAccuracy improvement:")
print("69.14% -> 74.99%")
print("Improvement: +5.85 percentage points")

print("\nSaved successfully:")
print(output_file)

print("\nFinal multiclass summary completed successfully!")