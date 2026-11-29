
from pathlib import Path
import time
import gc

import pandas as pd
import numpy as np
import joblib

from xgboost import XGBClassifier

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "bot_iot"
MODEL_DIR = BASE_DIR / "models" / "bot_iot"
REPORT_DIR = BASE_DIR / "reports" / "bot_iot"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "Normal",
    "DDoS",
    "DoS",
    "Reconnaissance",
    "Theft"
]


def compare_models(task):

    print("\n" + "=" * 60)
    print("CLASSIFICATION:", task.upper())
    print("=" * 60)

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv",
        dtype=np.float32
    )

    if task == "binary":

        y_train = pd.read_csv(
            DATA_DIR / "y_train.csv"
        ).squeeze("columns")

        normal_indices = y_train[
            y_train == 0
        ].index

        attack_indices = y_train[
            y_train == 1
        ].sample(
            n=min(100000, int((y_train == 1).sum())),
            random_state=42
        ).index

        indices = normal_indices.append(
            attack_indices
        )

        test_label_file = "y_test.csv"

    else:

        y_train = pd.read_csv(
            DATA_DIR / "y_train_multiclass.csv"
        ).squeeze("columns")

        indices = []

        for category in CLASSES:

            rows = y_train[y_train == category]

            sampled = rows.sample(
                n=min(50000, len(rows)),
                random_state=42
            )

            indices.extend(sampled.index.tolist())

        test_label_file = "y_test_multiclass.csv"

    X_train = X_train.loc[indices].copy()
    y_train = y_train.loc[indices].copy()

    print("\nTraining distribution:")
    print(y_train.value_counts())

    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv",
        dtype=np.float32
    )

    y_test = pd.read_csv(
        DATA_DIR / test_label_file
    ).squeeze("columns")

    # Encode target labels
    label_encoder = LabelEncoder()

    y_train_encoded = label_encoder.fit_transform(
        y_train
    )

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train_encoded
    )

    models = {

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            random_state=42,
            n_jobs=2,
            eval_metric=(
                "logloss" if task == "binary"
                else "mlogloss"
            )
        ),

        "MLP": Pipeline([
            ("scaler", StandardScaler()),

            ("classifier", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=100,
                random_state=42,
                batch_size=256
            ))
        ])
    }

    # Include existing Random Forest results
    rf_results = pd.read_csv(
        REPORT_DIR / f"{task}_rf_results.csv"
    )

    results = rf_results.to_dict("records")

    for name, model in models.items():

        print("\n" + "-" * 60)
        print("TRAINING:", name)
        print("-" * 60)

        start = time.time()

        if name == "XGBoost":

            model.fit(
                X_train,
                y_train_encoded,
                sample_weight=weights
            )

        else:

            model.fit(
                X_train,
                y_train_encoded,
                classifier__sample_weight=weights
            )

        training_time = time.time() - start

        print("Training completed.")
        print("Training time:", round(training_time, 2))

        encoded_predictions = model.predict(
            X_test
        ).astype(int)

        y_pred = label_encoder.inverse_transform(
            encoded_predictions
        )

        accuracy = accuracy_score(y_test, y_pred)

        balanced_accuracy = balanced_accuracy_score(
            y_test, y_pred
        )

        macro_f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        result = {
            "Dataset": "BoT-IoT",
            "Model": name,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "Macro F1": macro_f1,
            "Training Time": training_time
        }

        if task == "binary":

            result["Attack Precision"] = precision_score(
                y_test, y_pred, zero_division=0
            )

            result["Attack Recall"] = recall_score(
                y_test, y_pred, zero_division=0
            )

            result["Attack F1"] = f1_score(
                y_test, y_pred, zero_division=0
            )

            labels = [0, 1]

        else:

            result["Macro Precision"] = precision_score(
                y_test, y_pred,
                average="macro",
                zero_division=0
            )

            result["Macro Recall"] = recall_score(
                y_test, y_pred,
                average="macro",
                zero_division=0
            )

            result["Weighted F1"] = f1_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )

            labels = CLASSES

        results.append(result)

        print("\nAccuracy:", accuracy)
        print("Balanced accuracy:", balanced_accuracy)
        print("Macro F1:", macro_f1)

        report = classification_report(
            y_test,
            y_pred,
            labels=labels,
            digits=6,
            zero_division=0
        )

        print("\nClassification report:")
        print(report)

        filename = name.lower()

        joblib.dump(
            {
                "model": model,
                "label_encoder": label_encoder,
                "feature_columns": X_train.columns.tolist()
            },
            MODEL_DIR / f"{filename}_{task}.pkl"
        )

        matrix = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        ).to_csv(
            REPORT_DIR /
            f"{task}_{filename}_confusion_matrix.csv"
        )

        (
            REPORT_DIR / f"{task}_{filename}_report.txt"
        ).write_text(
            report,
            encoding="utf-8"
        )

        print("Model and reports saved.")

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "Macro F1",
        ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / f"{task}_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print(task.upper(), "MODEL COMPARISON")
    print("=" * 60)

    print(comparison.to_string(index=False))

    del X_train, X_test, y_train, y_test, models

    gc.collect()


compare_models("binary")

compare_models("multiclass")

print("\n" + "=" * 60)
print("ALL BOT-IOT MODEL COMPARISONS COMPLETED")
print("=" * 60)
