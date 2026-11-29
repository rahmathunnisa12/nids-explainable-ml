
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "bot_iot"
MODEL_DIR = BASE_DIR / "models" / "bot_iot"
FIGURE_DIR = BASE_DIR / "reports" / "bot_iot" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Random Forest model...")

model = joblib.load(
    MODEL_DIR / "random_forest_binary.pkl"
)

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv",
    dtype=np.float32
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
).squeeze("columns")

if len(X_train) != len(y_train):
    raise ValueError("Training data length mismatch.")

# Select background data
normal_indices = y_train[y_train == 0].index

attack_indices = y_train[y_train == 1].sample(
    n=min(5000, int((y_train == 1).sum())),
    random_state=42
).index

indices = normal_indices.append(attack_indices)

background = X_train.loc[indices].copy()

del X_train, y_train

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv",
    dtype=np.float32
)

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze("columns")

if len(X_test) != len(y_test):
    raise ValueError("Test data length mismatch.")

feature_names = list(model.feature_names_in_)

if list(X_test.columns) != feature_names:
    raise ValueError("Model feature mismatch.")

if list(background.columns) != feature_names:
    raise ValueError("Background feature mismatch.")

class_names = [
    "Normal" if c == 0 else "Attack"
    for c in model.classes_
]

attack_index = list(model.classes_).index(1)

print("Initializing LIME explainer...")

explainer = LimeTabularExplainer(
    training_data=background.to_numpy(),
    feature_names=feature_names,
    class_names=class_names,
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

def predict_proba(values):

    frame = pd.DataFrame(
        values,
        columns=feature_names
    )

    return model.predict_proba(frame)


# Explain the first actual normal and attack record
records = {
    "normal": int(y_test[y_test == 0].index[0]),
    "attack": int(y_test[y_test == 1].index[0])
}

for name, index in records.items():

    print("\nExplaining:", name.upper())
    print("Record index:", index)

    row = X_test.iloc[index]

    prediction = model.predict(
        X_test.iloc[[index]]
    )[0]

    probabilities = model.predict_proba(
        X_test.iloc[[index]]
    )[0]

    explanation = explainer.explain_instance(
        row.to_numpy(),
        predict_proba,
        labels=(attack_index,),
        num_features=9,
        num_samples=5000
    )

    html_path = (
        FIGURE_DIR / f"lime_{name}.html"
    )

    explanation.save_to_file(str(html_path))

    figure = explanation.as_pyplot_figure(
        label=attack_index
    )

    figure.set_size_inches(10, 6)

    figure.suptitle(
        f"BoT-IoT LIME - Record {index}"
    )

    figure.tight_layout()

    image_path = (
        FIGURE_DIR / f"lime_{name}.png"
    )

    figure.savefig(
        image_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Actual:", class_names[
        list(model.classes_).index(y_test.iloc[index])
    ])

    print("Prediction:", class_names[
        list(model.classes_).index(prediction)
    ])

    print(
        "Attack probability:",
        round(probabilities[attack_index] * 100, 2),
        "%"
    )

    print("Local fidelity:", explanation.score)

    print("\nFeature contributions:")

    contributions = explanation.as_list(
        label=attack_index
    )

    for feature, weight in contributions:

        print(feature, ":", round(weight, 6))

    pd.DataFrame(
        contributions,
        columns=["Feature", "Contribution"]
    ).to_csv(
        FIGURE_DIR / f"lime_{name}.csv",
        index=False
    )

    print("HTML saved:", html_path)
    print("Image saved:", image_path)

print("\nBOT-IOT LIME COMPLETED SUCCESSFULLY")
