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
import numpy as np

attack_index = list(model.classes_).index(1)

if isinstance(shap_values, list):
    attack_shap = shap_values[attack_index]
elif np.asarray(shap_values).ndim == 3:
    attack_shap = shap_values[:, :, attack_index]
else:
    attack_shap = shap_values

shap.summary_plot(
    attack_shap,
    X_sample,
    max_display=15,
    plot_size=(10, 6),
    show=False
)

plt.title("SHAP Analysis - Attack Classification")
plt.tight_layout()


from pathlib import Path

output_file = str(
    Path(__file__).resolve().parent.parent
    / "reports"
    / "figures"
    / "shap_summary_new.png"
)

plt.savefig(
    output_file,
    format="png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("SHAP summary saved:")
print(output_file)

print("SHAP explanation completed successfully!")