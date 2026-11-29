import numpy as np
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "unsw": {
        "name": "UNSW-NB15",
        "data_dir": BASE_DIR / "data" / "processed",
        "binary_model": BASE_DIR / "models" / "random_forest.pkl",
        "multiclass_model": BASE_DIR / "models" / "random_forest_multiclass_improved.pkl",
        "preprocessor": BASE_DIR / "models" / "unsw_preprocessor.pkl",
        "report_dir": BASE_DIR / "reports",
        "figure_dir": BASE_DIR / "reports" / "figures",
        "features": 194,
        "categories": [
            "Normal",
            "Analysis",
            "Backdoor",
            "DoS",
            "Exploits",
            "Fuzzers",
            "Generic",
            "Reconnaissance",
            "Shellcode",
            "Worms"
        ]
    },

    "bot_iot": {
        "name": "BoT-IoT",
        "data_dir": BASE_DIR / "data" / "processed" / "bot_iot",
        "binary_model": BASE_DIR / "models" / "bot_iot" / "random_forest_binary.pkl",
        "multiclass_model": BASE_DIR / "models" / "bot_iot" / "random_forest_multiclass.pkl",
        "preprocessor": BASE_DIR / "models" / "bot_iot" / "bot_iot_preprocessor.pkl",
        "report_dir": BASE_DIR / "reports" / "bot_iot",
        "figure_dir": BASE_DIR / "reports" / "bot_iot" / "figures",
        "features": 9,
        "categories": [
            "Normal",
            "DDoS",
            "DoS",
            "Reconnaissance",
            "Theft"
        ]
    }
}


def get_dataset_config(dataset_id="unsw"):

    if dataset_id not in DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_id}"
        )

    return DATASETS[dataset_id]


def get_available_datasets():

    datasets = []

    for dataset_id, config in DATASETS.items():

        required_files = [
            config["binary_model"],
            config["multiclass_model"],
            config["preprocessor"],
            config["data_dir"] / "X_test.csv",
            config["data_dir"] / "y_test.csv"
        ]

        missing_files = [
            str(path.relative_to(BASE_DIR))
            for path in required_files
            if not path.is_file()
        ]

        datasets.append({
            "id": dataset_id,
            "name": config["name"],
            "features": config["features"],
            "categories": config["categories"],
            "available": not missing_files,
            "missing_files": missing_files
        })

    return datasets


@lru_cache(maxsize=1)
def load_dataset_models(dataset_id):

    config = get_dataset_config(dataset_id)

    binary_model = joblib.load(
        config["binary_model"]
    )

    multiclass_model = joblib.load(
        config["multiclass_model"]
    )

    binary_features = list(
        binary_model.feature_names_in_
    )

    multiclass_features = list(
        multiclass_model.feature_names_in_
    )

    if binary_features != multiclass_features:
        raise ValueError("Model feature mismatch.")

    if len(binary_features) != config["features"]:
        raise ValueError("Unexpected feature count.")

    return binary_model, multiclass_model


def get_dataset_statistics(dataset_id):

    config = get_dataset_config(dataset_id)

    labels = pd.read_csv(
        config["data_dir"] / "y_test.csv"
    ).squeeze("columns")

    labels = pd.to_numeric(
        labels,
        errors="raise"
    )

    if not labels.isin([0, 1]).all():
        raise ValueError("Invalid binary labels.")

    total = len(labels)

    if total == 0:
        raise ValueError("Empty testing dataset.")

    normal = int((labels == 0).sum())

    attack = int((labels == 1).sum())

    return {
        "dataset_id": dataset_id,
        "dataset_name": config["name"],
        "total_records": total,
        "normal_records": normal,
        "attack_records": attack,
        "normal_percentage": round(
            normal / total * 100, 4
        ),
        "attack_percentage": round(
            attack / total * 100, 4
        ),
        "features": config["features"],
        "category_count": len(
            config["categories"]
        )
    }

@lru_cache(maxsize=1)
def load_bot_iot_prediction_data():

    config = get_dataset_config("bot_iot")

    binary_model, multiclass_model = (
        load_dataset_models("bot_iot")
    )

    data_dir = config["data_dir"]

    X_test = pd.read_csv(
        data_dir / "X_test.csv",
        dtype="float32"
    )

    y_test = pd.read_csv(
        data_dir / "y_test.csv"
    ).squeeze("columns")

    categories = pd.read_csv(
        data_dir / "y_test_multiclass.csv"
    )["category"]

    expected_features = list(
        binary_model.feature_names_in_
    )

    if list(X_test.columns) != expected_features:
        raise ValueError("BoT-IoT feature mismatch.")

    if not (
        len(X_test) == len(y_test) == len(categories)
    ):
        raise ValueError("BoT-IoT dataset length mismatch.")

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Invalid BoT-IoT feature values.")

    if not y_test.isin([0, 1]).all():
        raise ValueError("Invalid binary labels.")

    if not categories.isin(config["categories"]).all():
        raise ValueError("Invalid attack categories.")

    return (
        binary_model,
        multiclass_model,
        X_test,
        y_test,
        categories
    )


def get_bot_iot_metrics():

    config = get_dataset_config("bot_iot")

    report_dir = config["report_dir"]

    results = pd.read_csv(
        report_dir / "binary_rf_results.csv"
    ).iloc[0]

    matrix = pd.read_csv(
        report_dir / "binary_rf_confusion_matrix.csv",
        index_col=0
    ).to_numpy().astype(int)

    tn, fp, fn, tp = matrix.ravel()

    def divide(a, b):
        return float(a / b) if b else 0.0

    def class_metrics(precision, recall, support):

        return {
            "precision": precision,
            "recall": recall,
            "f1-score": divide(
                2 * precision * recall,
                precision + recall
            ),
            "support": int(support)
        }

    normal = class_metrics(
        divide(tn, tn + fn),
        divide(tn, tn + fp),
        tn + fp
    )

    attack = class_metrics(
        divide(tp, tp + fp),
        divide(tp, tp + fn),
        tp + fn
    )

    total = int(matrix.sum())

    macro = {
        key: (normal[key] + attack[key]) / 2
        for key in ["precision", "recall", "f1-score"]
    }

    macro["support"] = total

    weighted = {
        key: divide(
            normal[key] * normal["support"] +
            attack[key] * attack["support"],
            total
        )
        for key in ["precision", "recall", "f1-score"]
    }

    weighted["support"] = total

    return {
        "status": "success",
        "dataset_id": "bot_iot",
        "dataset_name": "BoT-IoT",
        "model": "Random Forest",
        "accuracy": float(results["Accuracy"]),
        "precision": float(results["Attack Precision"]),
        "recall": float(results["Attack Recall"]),
        "f1_score": float(results["Attack F1"]),
        "balanced_accuracy": float(
            results["Balanced Accuracy"]
        ),
        "macro_f1": float(results["Macro F1"]),
        "confusion_matrix": matrix.tolist(),
        "classification_report": {
            "Normal": normal,
            "Attack": attack,
            "accuracy": float(results["Accuracy"]),
            "macro avg": macro,
            "weighted avg": weighted
        },
        "total_records": total,
        "note": (
            "BoT-IoT binary Random Forest evaluation. "
            "The dataset is highly imbalanced. "
            "Consider Balanced Accuracy and Macro F1 "
            "alongside overall accuracy."
        )
    }



if __name__ == "__main__":

    print("\n===== AVAILABLE DATASETS =====")

    for dataset in get_available_datasets():

        print("\nDataset:", dataset["name"])
        print("ID:", dataset["id"])
        print("Available:", dataset["available"])
        print("Features:", dataset["features"])

        if dataset["available"]:

            stats = get_dataset_statistics(
                dataset["id"]
            )

            for key, value in stats.items():
                print(f"{key}: {value}")

        else:

            print(
                "Missing files:",
                dataset["missing_files"]
            )

    print("\nDATASET MANAGER TEST COMPLETED")
