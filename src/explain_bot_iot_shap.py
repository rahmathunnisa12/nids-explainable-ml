
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "bot_iot"
MODEL_DIR = BASE_DIR / "models" / "bot_iot"
FIGURE_DIR = BASE_DIR / "reports" / "bot_iot" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading BoT-IoT Random Forest model...")

model = joblib.load(
    MODEL_DIR / "random_forest_binary.pkl"
)

print("Loading testing dataset...")

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv",
    dtype=np.float32
)

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze("columns")

if len(X_test) != len(y_test):
    raise ValueError("Test data length mismatch.")

# Verify feature compatibility
if list(X_test.columns) != list(model.feature_names_in_):
    raise ValueError("Model feature mismatch.")

# Include both normal and attack traffic
normal_indices = y_test[y_test == 0].sample(
    n=min(50, int((y_test == 0).sum())),
    random_state=42
).index

attack_indices = y_test[y_test == 1].sample(
    n=min(50, int((y_test == 1).sum())),
    random_state=42
).index

indices = normal_indices.append(attack_indices)

X_sample = X_test.loc[indices].copy()

print("Selected explanation records:", len(X_sample))

print("Initializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_sample)

attack_index = list(model.classes_).index(1)

# Support different SHAP output formats
if isinstance(shap_values, list):

    attack_shap = shap_values[attack_index]

elif np.asarray(shap_values).ndim == 3:

    attack_shap = shap_values[:, :, attack_index]

else:

    attack_shap = np.asarray(shap_values)

if attack_shap.shape != X_sample.shape:
    raise ValueError("Unexpected SHAP output shape.")

# SHAP summary plot
plt.close("all")

shap.summary_plot(
    attack_shap,
    X_sample,
    max_display=9,
    plot_size=(10, 6),
    show=False
)

plt.title("BoT-IoT - SHAP Attack Explanation")

plt.tight_layout()

summary_path = FIGURE_DIR / "shap_summary.png"

plt.savefig(
    summary_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close("all")

# SHAP global feature importance
shap.summary_plot(
    attack_shap,
    X_sample,
    plot_type="bar",
    max_display=9,
    plot_size=(10, 6),
    show=False
)

plt.title("BoT-IoT - SHAP Feature Importance")

plt.tight_layout()

importance_path = FIGURE_DIR / "shap_importance.png"

plt.savefig(
    importance_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close("all")

# Save numerical feature contributions
importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean Absolute SHAP": np.abs(
        attack_shap
    ).mean(axis=0)
})

importance = importance.sort_values(
    "Mean Absolute SHAP",
    ascending=False
)

importance.to_csv(
    FIGURE_DIR / "shap_importance.csv",
    index=False
)

print("\nSHAP FEATURE IMPORTANCE:")
print(importance.to_string(index=False))

print("\nSummary plot:", summary_path)
print("Importance plot:", importance_path)

print("\nBOT-IOT SHAP COMPLETED SUCCESSFULLY")
