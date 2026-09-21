import pandas as pd
import joblib
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
import os

print("Loading data and model...")

# Load training and test data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

# Load Random Forest model
model = joblib.load("models/random_forest.pkl")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("Model loaded successfully!")

# Create LIME explainer
explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=["Normal", "Attack"],
    mode="classification",
    random_state=42
)

# Select one test sample
sample_index = 0
sample = X_test.iloc[sample_index].values

print("Explaining one test sample...")
print("Sample index:", sample_index)

# Generate explanation
explanation = explainer.explain_instance(
    sample,
    model.predict_proba,
    num_features=10
)

print("LIME explanation completed!")

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# Save explanation as HTML
html_file = "reports/figures/lime_explanation.html"
explanation.save_to_file(html_file)

print("LIME explanation saved:")
print(html_file)

# Save explanation as image
plt.figure(figsize=(10, 6))

fig = explanation.as_pyplot_figure()

plt.tight_layout()

image_file = "reports/figures/lime_explanation.png"

plt.savefig(
    image_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("LIME image saved:")
print(image_file)

print("LIME explainability completed successfully!")