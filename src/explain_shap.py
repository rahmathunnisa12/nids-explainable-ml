import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

print("Loading data and model...")

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")

# Load trained Random Forest model
model = joblib.load("models/random_forest.pkl")

print("X_test shape:", X_test.shape)
print("Model loaded successfully!")

# Use a small sample for SHAP
X_sample = X_test.sample(50, random_state=42)

print("Calculating SHAP values...")
print("Sample size:", X_sample.shape)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_sample)

print("SHAP calculation completed!")

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# SHAP summary plot
plt.figure()

if isinstance(shap_values, list):
    shap.summary_plot(
        shap_values[1],
        X_sample,
        show=False
    )
else:
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

plt.tight_layout()

output_file = "reports/figures/shap_summary.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary saved:")
print(output_file)

print("SHAP explanation completed successfully!")