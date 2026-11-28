#!/usr/bin/env python3
"""
compare_models.py - Compare the trained NIDS models on one shared test set.

Models (read only):
    models/random_forest.pkl
    models/xgboost.pkl
    models/mlp.pkl

Test data (read only):
    data/processed/X_test.csv
    data/processed/y_test.csv

Output:
    reports/model_comparison.csv

Task definition
---------------
Binary intrusion detection. Label 0 = Normal, label 1 = Attack, and
"Attack" is the positive class for Precision / Recall / F1.
If y_test.csv contains strings instead of 0/1 ("Normal", "Attack", ...),
"Normal"/"Benign" map to 0 and every other string maps to 1.

Run from anywhere:
    python compare_models.py
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"[ERROR] Missing required package: {exc.name}. "
        "Install with: pip install numpy pandas scikit-learn joblib xgboost"
    )

try:
    import joblib
except ImportError:  # joblib ships with scikit-learn, but stay safe
    joblib = None


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
MODEL_FILES = {
    "Random Forest": Path("models") / "random_forest.pkl",
    "XGBoost": Path("models") / "xgboost.pkl",
    "MLP": Path("models") / "mlp.pkl",
}
X_TEST_FILE = Path("data") / "processed" / "X_test.csv"
Y_TEST_FILE = Path("data") / "processed" / "y_test.csv"
OUTPUT_FILE = Path("reports") / "model_comparison.csv"

POSITIVE_LABEL = 1          # Attack
N_TIMING_RUNS = 3           # prediction is timed this many times, mean is reported
NORMAL_STRINGS = {"normal", "benign", "legitimate", "0", "0.0", "false"}
LABEL_COLUMN_CANDIDATES = ("label", "Label", "attack", "target", "y")


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def find_project_root() -> Path:
    """Walk up from this file until a folder containing models/ and data/processed/ is found."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "models").is_dir() and (candidate / "data" / "processed").is_dir():
            return candidate
    return here


# --------------------------------------------------------------------------- #
# Data loading and validation
# --------------------------------------------------------------------------- #
def _looks_numeric(name: object) -> bool:
    try:
        float(str(name))
        return True
    except ValueError:
        return False


def load_features(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")
    try:
        X = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read {path}: {exc}") from exc

    # A header-less CSV would have its first data row swallowed as column names.
    if X.shape[1] > 0 and all(_looks_numeric(c) for c in X.columns):
        print("[INFO] X_test.csv appears to have no header row; re-reading without header.")
        X = pd.read_csv(path, header=None)

    if X.empty:
        raise ValueError(f"{path} contains no rows.")

    bad_cols = X.select_dtypes(exclude=[np.number, bool]).columns.tolist()
    if bad_cols:
        raise ValueError(
            f"X_test has non-numeric columns (models expect encoded numeric input): {bad_cols[:10]}"
        )

    values = X.to_numpy(dtype=float)
    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    if n_nan or n_inf:
        print(f"[WARN] X_test contains {n_nan} NaN and {n_inf} infinite values (file is not modified).")
    return X


def load_labels(path: Path) -> pd.Series:
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read {path}: {exc}") from exc

    if df.shape[1] == 1:
        if _looks_numeric(df.columns[0]):
            print("[INFO] y_test.csv appears to have no header row; re-reading without header.")
            df = pd.read_csv(path, header=None)
        return df.iloc[:, 0]

    for col in LABEL_COLUMN_CANDIDATES:
        if col in df.columns:
            print(f"[INFO] y_test.csv has {df.shape[1]} columns; using column '{col}'.")
            return df[col]
    raise ValueError(
        f"y_test.csv has {df.shape[1]} columns {list(df.columns)[:8]} and none of "
        f"{LABEL_COLUMN_CANDIDATES} was found. Expected a single label column."
    )


def to_binary(values, name: str) -> np.ndarray:
    """Convert labels or predictions to a 0/1 integer array (1 = Attack)."""
    s = pd.Series(np.asarray(values).ravel())
    if s.isna().any():
        raise ValueError(f"{name} contains {int(s.isna().sum())} missing values.")

    if pd.api.types.is_bool_dtype(s):
        return s.astype(int).to_numpy()

    if pd.api.types.is_numeric_dtype(s):
        unique = set(pd.unique(s))
        if not unique <= {0, 1}:
            raise ValueError(
                f"{name} has numeric values {sorted(unique)[:10]}; expected binary 0/1. "
                "A multiclass target is not supported by this binary comparison."
            )
        return s.astype(int).to_numpy()

    lowered = s.astype(str).str.strip().str.lower()
    return np.where(lowered.isin(NORMAL_STRINGS), 0, 1).astype(int)


def verify_labels(y_raw: pd.Series, n_rows: int) -> np.ndarray:
    if len(y_raw) != n_rows:
        raise ValueError(
            f"Row count mismatch: X_test has {n_rows} rows but y_test has {len(y_raw)}."
        )
    y = to_binary(y_raw, "y_test")

    print("Label encoding check (y_test):")
    print(f"  raw dtype        : {y_raw.dtype}")
    print(f"  raw unique values: {sorted(map(str, pd.unique(y_raw)))[:10]}")
    counts = pd.Series(y).value_counts().reindex([0, 1], fill_value=0)
    print(f"  encoded Normal(0): {counts[0]:,} ({counts[0] / len(y):.2%})")
    print(f"  encoded Attack(1): {counts[1]:,} ({counts[1] / len(y):.2%})")
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError("y_test contains only one class; metrics would be meaningless.")
    return y


# --------------------------------------------------------------------------- #
# Model loading and compatibility checks
# --------------------------------------------------------------------------- #
def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    errors = []
    obj = None
    # Only load model files you trust: pickle can execute arbitrary code.
    if joblib is not None:
        try:
            obj = joblib.load(path)
        except Exception as exc:
            errors.append(f"joblib: {exc}")
    if obj is None:
        try:
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
        except Exception as exc:
            errors.append(f"pickle: {exc}")
    if obj is None:
        raise RuntimeError(f"Could not load {path} ({'; '.join(errors)})")

    if isinstance(obj, dict) and "model" in obj:
        obj = obj["model"]
    if not hasattr(obj, "predict"):
        raise TypeError(
            f"Loaded object of type {type(obj).__name__} has no predict() method."
        )
    return obj


def _is_booster(model) -> bool:
    return type(model).__name__ == "Booster"


def expected_features(model):
    """Return (feature_names or None, n_features or None) expected by the model."""
    names = getattr(model, "feature_names_in_", None)
    if names is None and _is_booster(model):
        names = model.feature_names
    if names is None and hasattr(model, "get_booster"):
        try:
            names = model.get_booster().feature_names
        except Exception:
            names = None

    n_features = getattr(model, "n_features_in_", None)
    if n_features is None and names is not None:
        n_features = len(names)
    if n_features is None and _is_booster(model):
        try:
            n_features = model.num_features()
        except Exception:
            pass
    if n_features is None and hasattr(model, "get_booster"):
        try:
            n_features = model.get_booster().num_features()
        except Exception:
            pass
    return (list(names) if names is not None else None), n_features


def check_model_labels(model) -> None:
    """Verify the model's class encoding matches the 0 = Normal / 1 = Attack convention."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        print("  label encoding : model exposes no classes_ (assuming 0 = Normal, 1 = Attack)")
        return
    classes = list(classes)
    if len(classes) != 2:
        raise ValueError(
            f"Model has {len(classes)} classes {classes[:10]}; this script compares "
            "binary (Normal vs Attack) models only."
        )
    mapped = to_binary(classes, "model.classes_")
    if sorted(mapped.tolist()) != [0, 1]:
        raise ValueError(f"Model classes {classes} do not map to one Normal and one Attack class.")
    print(f"  label encoding : classes_ = {classes} -> {mapped.tolist()}  (OK)")


def prepare_features(model, X: pd.DataFrame):
    """Return input aligned to the model's training features (the CSV is never modified)."""
    names, n_expected = expected_features(model)

    if names is not None:
        missing = [c for c in names if c not in X.columns]
        if missing:
            raise ValueError(
                f"{len(missing)} feature(s) the model needs are missing from X_test, "
                f"e.g. {missing[:5]}"
            )
        extra = [c for c in X.columns if c not in set(names)]
        if extra:
            print(f"  features       : ignoring {len(extra)} extra X_test column(s), e.g. {extra[:3]}")
        if list(X.columns) != names:
            print("  features       : column order differs from training; reordering in memory")
        print(f"  features       : {len(names)} named features match  (OK)")
        return X[names]

    if n_expected is not None:
        if X.shape[1] != n_expected:
            raise ValueError(
                f"Feature count mismatch: model expects {n_expected}, X_test has {X.shape[1]}."
            )
        print(f"  features       : {n_expected} features match by count  (OK)")
    else:
        print("  features       : model does not report its feature count; cannot verify")
    return X.to_numpy()


def predict_raw(model, X_input):
    if _is_booster(model):
        import xgboost as xgb  # imported lazily; only needed for a raw Booster
        return model.predict(xgb.DMatrix(X_input))
    return model.predict(X_input)


def predictions_to_binary(raw) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim == 2:
        arr = arr.argmax(axis=1) if arr.shape[1] > 1 else arr.ravel()
    if arr.dtype.kind == "f" and not np.all(np.isin(arr, [0.0, 1.0])):
        arr = (arr >= 0.5).astype(int)  # probabilities -> labels
    return to_binary(arr, "predictions")


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_model(name: str, path: Path, X: pd.DataFrame, y_true: np.ndarray) -> dict:
    print(f"\n--- {name} ({path.name}) ---")
    model = load_model(path)
    print(f"  model type     : {type(model).__name__}")
    check_model_labels(model)
    X_input = prepare_features(model, X)

    times = []
    raw = None
    for _ in range(N_TIMING_RUNS):
        start = time.perf_counter()
        raw = predict_raw(model, X_input)
        times.append(time.perf_counter() - start)
    y_pred = predictions_to_binary(raw)

    if len(y_pred) != len(y_true):
        raise ValueError(
            f"Model returned {len(y_pred)} predictions for {len(y_true)} samples."
        )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    mean_time = float(np.mean(times))

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Attack Precision": precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "Attack Recall": recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "Attack F1": f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Prediction Time (s)": mean_time,
        "Time per 1000 samples (ms)": mean_time / len(y_true) * 1000 * 1000,
        "Samples": int(len(y_true)),
        "Status": "OK",
    }
    print(f"  prediction time: {mean_time:.4f}s (mean of {N_TIMING_RUNS} runs)")
    return result


def failed_row(name: str, message: str) -> dict:
    return {
        "Model": name,
        "Accuracy": np.nan,
        "Attack Precision": np.nan,
        "Attack Recall": np.nan,
        "Attack F1": np.nan,
        "TN": np.nan,
        "FP": np.nan,
        "FN": np.nan,
        "TP": np.nan,
        "Prediction Time (s)": np.nan,
        "Time per 1000 samples (ms)": np.nan,
        "Samples": np.nan,
        "Status": f"FAILED: {message}",
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_comparison(results: pd.DataFrame) -> None:
    ok = results[results["Status"] == "OK"]
    if ok.empty:
        return

    display = pd.DataFrame(
        {
            "Model": ok["Model"],
            "Accuracy": ok["Accuracy"].map("{:.2%}".format),
            "Attack Precision": ok["Attack Precision"].map("{:.2%}".format),
            "Attack Recall": ok["Attack Recall"].map("{:.2%}".format),
            "Attack F1": ok["Attack F1"].map("{:.2%}".format),
            "Pred Time (s)": ok["Prediction Time (s)"].map("{:.4f}".format),
            "ms / 1000 samples": ok["Time per 1000 samples (ms)"].map("{:.3f}".format),
        }
    )
    line = "=" * 100
    print(f"\n{line}\nMODEL COMPARISON  ({int(ok['Samples'].iloc[0]):,} test samples, Attack = positive class)\n{line}")
    print(display.to_string(index=False))
    print(line)

    print("\nConfusion matrices (rows = actual, columns = predicted):")
    for _, row in ok.iterrows():
        cm = pd.DataFrame(
            [[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]],
            index=["Actual Normal", "Actual Attack"],
            columns=["Predicted Normal", "Predicted Attack"],
        )
        print(f"\n{row['Model']}")
        print(cm.to_string())

    best_f1 = ok.loc[ok["Attack F1"].idxmax()]
    best_recall = ok.loc[ok["Attack Recall"].idxmax()]
    fastest = ok.loc[ok["Prediction Time (s)"].idxmin()]
    print("\nSummary:")
    print(f"  Best Attack F1     : {best_f1['Model']} ({best_f1['Attack F1']:.2%})")
    print(f"  Best Attack Recall : {best_recall['Model']} ({best_recall['Attack Recall']:.2%})")
    print(f"  Fastest prediction : {fastest['Model']} ({fastest['Prediction Time (s)']:.4f}s)")


def save_results(results: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        results.round(6).to_csv(path, index=False)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write {path}. Close it if it is open in another program. ({exc})"
        ) from exc
    except OSError as exc:
        raise OSError(f"Could not save results to {path}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    root = find_project_root()
    print(f"Project root: {root}")

    try:
        X = load_features(root / X_TEST_FILE)
        y_raw = load_labels(root / Y_TEST_FILE)
        print(f"\nLoaded X_test: {X.shape[0]:,} rows x {X.shape[1]} features")
        y_true = verify_labels(y_raw, len(X))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # hide library version warnings from unpickled models
        for name, rel_path in MODEL_FILES.items():
            try:
                rows.append(evaluate_model(name, root / rel_path, X, y_true))
            except Exception as exc:  # keep going so one bad model doesn't block the rest
                print(f"  [ERROR] {name}: {exc}", file=sys.stderr)
                rows.append(failed_row(name, str(exc)))

    results = pd.DataFrame(rows)
    print_comparison(results)

    failed = results[results["Status"] != "OK"]
    if not failed.empty:
        print("\nModels that could not be evaluated:")
        for _, row in failed.iterrows():
            print(f"  - {row['Model']}: {row['Status']}")

    try:
        save_results(results, root / OUTPUT_FILE)
        print(f"\nResults saved to: {root / OUTPUT_FILE}")
    except OSError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    return 0 if failed.empty else (1 if len(failed) == len(results) else 0)


if __name__ == "__main__":
    sys.exit(main())