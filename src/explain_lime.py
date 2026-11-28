import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data and model...")

# Load a limited training dataset
X_train = pd.read_csv(
    BASE_DIR / "data/processed/X_train.csv",
    nrows=5000
)

X_test = pd.read_csv(
    BASE_DIR / "data/processed/X_test.csv"
)

# Load Random Forest model
model = joblib.load(
    BASE_DIR / "models/random_forest.pkl"
)

# Match the model's feature order
feature_names = list(model.feature_names_in_)

X_train = X_train[feature_names]
X_test = X_test[feature_names]

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("Model loaded successfully!")

class_names = [
    "Attack" if label == 1 else "Normal"
    for label in model.classes_
]

attack_index = list(model.classes_).index(1)

# Create LIME explainer
explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=feature_names,
    class_names=class_names,
    mode="classification",
    random_state=42
)

# Preserve feature names during prediction
def predict_proba(values):
    frame = pd.DataFrame(
        values,
        columns=feature_names
    )
    return model.predict_proba(frame)

# Select test record
sample_index = 0
sample = X_test.iloc[sample_index].values

print("Explaining one test sample...")
print("Sample index:", sample_index)

# Generate explanation
explanation = explainer.explain_instance(
    sample,
    predict_proba,
    labels=(attack_index,),
    num_features=10,
    num_samples=5000
)

print("LIME explanation completed!")

# Save HTML report
html_file = REPORT_DIR / "lime_explanation_new.html"

explanation.save_to_file(
    str(html_file),
    labels=(attack_index,)
)

print("LIME HTML saved:")
print(html_file)

# Save explanation image
fig = explanation.as_pyplot_figure(
    label=attack_index
)

fig.set_size_inches(10, 6)
fig.tight_layout()

image_file = REPORT_DIR / "lime_explanation_new.png"

fig.savefig(
    str(image_file),
    format="png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("LIME image saved:")
print(image_file)

print("LIME explainability completed successfully!")