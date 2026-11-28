
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask,
    jsonify,
    request,
    send_file,
    redirect,
    session
)

from auth import (
    init_auth,
    csrf_is_valid,
    get_db,
    save_user_prediction
)
from contextlib import closing
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DASHBOARD_DIR.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"
CLEAN_TEST_PATH = DATA_DIR / "testing_clean.csv"

MODEL_PATH = MODEL_DIR / "random_forest.pkl"
MULTICLASS_MODEL_PATH = (
    MODEL_DIR / "random_forest_multiclass_improved.pkl"
)

XGBOOST_MODEL_PATH = MODEL_DIR / "xgboost.pkl"
MLP_MODEL_PATH = MODEL_DIR / "mlp.pkl"

COMPARISON_CSV = REPORT_DIR / "model_comparison.csv"

app = Flask(__name__)
init_auth(app)

model = None
multiclass_model = None

X_test = None
y_test = None
clean_test = None

load_errors = []


# ============================================================
# LOAD MODELS AND DATA
# ============================================================

def load_dashboard_data():
    global model, multiclass_model
    global X_test, y_test, clean_test

    load_errors.clear()

    # Binary model
    try:
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            print("Binary Random Forest model loaded.")
        else:
            model = None
            load_errors.append("Binary model file not found.")
    except Exception as error:
        model = None
        load_errors.append(f"Binary model loading error: {error}")

    # Multiclass model
    try:
        if MULTICLASS_MODEL_PATH.exists():
            multiclass_model = joblib.load(
                MULTICLASS_MODEL_PATH
            )
            print("Multiclass model loaded.")
        else:
            multiclass_model = None
            load_errors.append(
                "Multiclass model file not found."
            )
    except Exception as error:
        multiclass_model = None
        load_errors.append(
            f"Multiclass model loading error: {error}"
        )

    # Test features
    try:
        X_test = pd.read_csv(X_TEST_PATH)
        print("Test data loaded:", X_test.shape)
    except Exception as error:
        X_test = None
        load_errors.append(f"Test data loading error: {error}")

    # Binary labels
    try:
        labels = pd.read_csv(Y_TEST_PATH)

        label_column = (
            "label"
            if "label" in labels.columns
            else labels.columns[0]
        )

        y_test = pd.to_numeric(
            labels[label_column],
            errors="coerce",
        ).reset_index(drop=True)

        print("Test labels loaded:", len(y_test))

    except Exception as error:
        y_test = None
        load_errors.append(f"Label loading error: {error}")

    # Original clean test data
    try:
        clean_test = pd.read_csv(CLEAN_TEST_PATH)
        print("Clean test data loaded:", clean_test.shape)
    except Exception as error:
        clean_test = None
        load_errors.append(
            f"Clean test data loading error: {error}"
        )

    print("Dashboard data loading completed.")

    if load_errors:
        print("Warnings:", load_errors)


load_dashboard_data()


# ============================================================
# COMMON HELPERS
# ============================================================

def make_error(message, status_code=400, **extra):
    response = {
        "status": "error",
        "message": str(message),
    }
    response.update(extra)

    return jsonify(response), status_code


def get_category_column(dataframe):
    if dataframe is None:
        return None

    for column in (
        "attack_cat",
        "attack_category",
        "category",
    ):
        if column in dataframe.columns:
            return column

    return None


def get_actual_category(index):
    """Read the original dataset category for this record."""

    if clean_test is None:
        return None

    if index < 0 or index >= len(clean_test):
        return None

    column = get_category_column(clean_test)

    if column is None:
        return None

    value = clean_test.iloc[index][column]

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in ("", "nan", "none", "null"):
        return None

    return value


def get_actual_label(index):
    if y_test is None or index >= len(y_test):
        return None

    value = y_test.iloc[index]

    if pd.isna(value):
        return None

    return "Attack" if int(value) == 1 else "Normal"


def get_model_input(sample, target_model):
    """
    Align columns by name when the model stores feature names.
    Otherwise, use the existing feature order only when the
    expected feature count matches.
    """

    expected = getattr(
        target_model,
        "n_features_in_",
        None,
    )

    feature_names = getattr(
        target_model,
        "feature_names_in_",
        None,
    )

    if feature_names is not None:
        names = list(feature_names)

        missing = [
            name for name in names
            if name not in sample.columns
        ]

        if missing:
            return None, (
                "Model input features are missing: "
                + ", ".join(map(str, missing[:10]))
            )

        return sample.loc[:, names], None

    if expected is not None and int(expected) != sample.shape[1]:
        return None, (
            f"Model requires {int(expected)} features, "
            f"but the test dataset contains {sample.shape[1]}."
        )

    return sample, None


def get_multiclass_prediction(sample):
    """
    Return a category only if multiclass prediction succeeds.
    """

    if multiclass_model is None:
        return {
            "available": False,
            "category": None,
            "confidence_percentage": None,
            "reason": "Multiclass model is not loaded.",
        }

    model_input, input_error = get_model_input(
        sample,
        multiclass_model,
    )

    if input_error:
        return {
            "available": False,
            "category": None,
            "confidence_percentage": None,
            "reason": input_error,
        }

    try:
        value = multiclass_model.predict(model_input)[0]

        confidence = None

        if hasattr(multiclass_model, "predict_proba"):
            probabilities = multiclass_model.predict_proba(
                model_input
            )[0]

            confidence = round(
                float(np.max(probabilities)) * 100,
                2,
            )

        return {
            "available": True,
            "category": str(value),
            "confidence_percentage": confidence,
            "reason": None,
        }

    except Exception as error:
        app.logger.exception(
            "Multiclass prediction failed"
        )

        return {
            "available": False,
            "category": None,
            "confidence_percentage": None,
            "reason": str(error),
        }


def get_valid_binary_data():
    if X_test is None or y_test is None:
        raise ValueError(
            "Test features or labels are unavailable."
        )

    labels = pd.to_numeric(
        y_test,
        errors="coerce",
    )

    valid = labels.isin([0, 1])

    features = X_test.loc[valid].reset_index(drop=True)
    targets = labels.loc[valid].astype(int).reset_index(drop=True)

    if len(features) != len(targets):
        raise ValueError(
            "Feature and label row counts do not match."
        )

    return features, targets


# ============================================================
# WEB PAGES
# ============================================================
# ==========================================
# AUTHENTICATION PAGE ROUTES
# ==========================================

@app.route("/login")
def login_page():

    if session.get("user_id"):
        return redirect("/")

    return send_file(
        DASHBOARD_DIR / "login.html"
    )


@app.route("/signup")
def signup_page():

    if session.get("user_id"):
        return redirect("/")

    return send_file(
        DASHBOARD_DIR / "signup.html"
    )


@app.route("/auth.css")
def authentication_css():

    return send_file(
        DASHBOARD_DIR / "auth.css",
        mimetype="text/css"
    )


@app.route("/auth.js")
def authentication_js():

    return send_file(
        DASHBOARD_DIR / "auth.js",
        mimetype="application/javascript"
    )


# ==========================================
# DASHBOARD AND API ACCESS PROTECTION
# ==========================================

@app.before_request
def protect_dashboard():

    public_paths = {
        "/login",
        "/signup",
        "/auth.css",
        "/auth.js",
        "/api/auth/csrf",
        "/api/auth/login",
        "/api/auth/signup"
    }

    if request.path in public_paths:
        return None

    user_id = session.get("user_id")

    if user_id:

        with closing(get_db()) as connection:

            user = connection.execute(
                "SELECT id FROM users WHERE id = ?",
                (user_id,)
            ).fetchone()

        if user is None:

            session.clear()

            user_id = None

    if not user_id:

        if request.path.startswith("/api/"):

            return jsonify({
                "status": "error",
                "message": "Authentication required."
            }), 401

        return redirect("/login")

    # Protect authenticated POST requests

    if request.method in {
        "POST", "PUT", "PATCH", "DELETE"
    }:

        if not csrf_is_valid():

            return jsonify({
                "status": "error",
                "message": "Invalid security token."
            }), 400

    return None


# ==========================================
# PREVENT CACHING OF PRIVATE DATA
# ==========================================

@app.after_request
def authentication_headers(response):

    response.headers["X-Content-Type-Options"] = (
        "nosniff"
    )

    response.headers["X-Frame-Options"] = (
        "DENY"
    )

    response.headers["Referrer-Policy"] = (
        "same-origin"
    )

    if (
        request.path.startswith("/api/")
        or request.path in {
            "/", "/login", "/signup"
        }
    ):

        response.headers["Cache-Control"] = (
            "no-store"
        )

    return response


# ==========================================
# END OF AUTHENTICATION ROUTES
# ==========================================
@app.route("/")
def home():
    file_path = DASHBOARD_DIR / "index.html"

    if not file_path.exists():
        return "index.html not found.", 404

    return send_file(file_path)


@app.route("/style.css")
def stylesheet():
    file_path = DASHBOARD_DIR / "style.css"

    if not file_path.exists():
        return "style.css not found.", 404

    return send_file(file_path, mimetype="text/css")


@app.route("/app.js")
def javascript():
    file_path = DASHBOARD_DIR / "app.js"

    if not file_path.exists():
        return "app.js not found.", 404

    return send_file(
        file_path,
        mimetype="application/javascript",
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "dataset_loaded": X_test is not None,
        "labels_loaded": y_test is not None,
        "model_loaded": model is not None,
        "multiclass_model_loaded": (
            multiclass_model is not None
        ),
        "clean_data_loaded": clean_test is not None,
        "total_test_rows": (
            len(X_test) if X_test is not None else 0
        ),
        "feature_count": (
            int(X_test.shape[1])
            if X_test is not None else 0
        ),
        "errors": load_errors,
    })


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.route("/api/model-info")
def model_info():
    if model is None:
        return make_error(
            "Binary Random Forest model is not loaded.",
            503,
        )

    return jsonify({
        "status": "success",
        "model_name": "Random Forest",
        "model_type": type(model).__name__,
        "feature_count": int(
            getattr(model, "n_features_in_", 0)
        ),
        "dataset": "UNSW-NB15",
        "multiclass_model_available": (
            multiclass_model is not None
        ),
        "multiclass_model_type": (
            type(multiclass_model).__name__
            if multiclass_model is not None else None
        ),
    })


# ============================================================
# OVERVIEW / STATS
# ============================================================

@app.route("/api/overview")
@app.route("/api/stats")
def overview():
    if X_test is None or y_test is None:
        return make_error(
            "Test data or labels are unavailable.",
            503,
        )

    labels = pd.to_numeric(y_test, errors="coerce")
    valid_labels = labels[labels.isin([0, 1])].astype(int)

    normal_count = int((valid_labels == 0).sum())
    attack_count = int((valid_labels == 1).sum())
    total = len(valid_labels)

    return jsonify({
        "status": "success",
        "dataset": "UNSW-NB15",
        "total_records": total,
        "total_test_rows": len(X_test),
        "feature_count": int(X_test.shape[1]),
        "normal_count": normal_count,
        "attack_count": attack_count,
        "normal_percentage": (
            round(normal_count * 100 / total, 2)
            if total else 0
        ),
        "attack_percentage": (
            round(attack_count * 100 / total, 2)
            if total else 0
        ),
        "source": "Ground-truth test labels",
    })


# ============================================================
# MODEL METRICS
# ============================================================

@app.route("/api/metrics")
def metrics():
    if model is None:
        return make_error(
            "Random Forest model is unavailable.",
            503,
        )

    try:
        X_eval, y_true = get_valid_binary_data()
        model_input, input_error = get_model_input(
            X_eval,
            model,
        )

        if input_error:
            return make_error(input_error, 500)

        y_pred = np.asarray(
            model.predict(model_input)
        ).astype(int)

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            output_dict=True,
            zero_division=0,
        )

        return jsonify({
            "status": "success",
            "model_name": "Random Forest",
            "accuracy": round(
                accuracy_score(y_true, y_pred) * 100, 2
            ),
            "precision": round(
                precision_score(
                    y_true, y_pred, zero_division=0
                ) * 100, 2
            ),
            "recall": round(
                recall_score(
                    y_true, y_pred, zero_division=0
                ) * 100, 2
            ),
            "f1_score": round(
                f1_score(
                    y_true, y_pred, zero_division=0
                ) * 100, 2
            ),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "evaluated_rows": len(y_true),
        })

    except Exception as error:
        app.logger.exception("Metrics calculation failed")
        return make_error(str(error), 500)


# ============================================================
# TRAFFIC ANALYTICS
# ============================================================

@app.route("/api/traffic")
@app.route("/api/traffic-analytics")
def traffic():

    if clean_test is None:
        return make_error(
            "testing_clean.csv could not be loaded.",
            503
        )

    column = get_category_column(clean_test)

    if column is None:
        return make_error(
            "Attack category column was not found.",
            404,
            available_columns=list(clean_test.columns)
        )

    # Read pagination and search parameters
    try:
        page = int(request.args.get("page", 1))
        page_size = int(request.args.get("page_size", 10))

    except (TypeError, ValueError):
        return make_error(
            "Invalid pagination parameters.",
            400
        )

    if page < 1 or page_size < 1 or page_size > 100:
        return make_error(
            "Page must be positive and page_size must be between 1 and 100.",
            400
        )

    search = request.args.get("search", "").strip()

    if len(search) > 200:
        return make_error(
            "Search text is too long.",
            400
        )

    # Preserve full dataset statistics for charts
    counts = (
        clean_test[column]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
    )

    preferred_columns = [
        "id",
        "proto",
        "service",
        "state",
        "dur",
        "sbytes",
        "attack_cat",
        "label"
    ]

    available_columns = [
        col for col in preferred_columns
        if col in clean_test.columns
    ]

    if column not in available_columns:
        available_columns.append(column)

    filtered = clean_test

    # Case-insensitive search across the full dataset
    if search:

        mask = pd.Series(
            False,
            index=clean_test.index
        )

        for col in available_columns:

            mask = mask | (
                clean_test[col]
                .fillna("")
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False,
                    na=False
                )
            )

        filtered = clean_test.loc[mask]

    total_records = len(clean_test)

    filtered_records = len(filtered)

    total_pages = max(
        1,
        (filtered_records + page_size - 1) // page_size
    )

    page = min(page, total_pages)

    start = (page - 1) * page_size

    end = start + page_size

    records = filtered[available_columns].iloc[start:end]

    import json

    return jsonify({

        "status": "success",

        "category_column": column,

        "categories": {
            str(name): int(count)
            for name, count in counts.items()
        },

        "total_records": total_records,

        "filtered_records": filtered_records,

        "returned_records": len(records),

        "page": page,

        "page_size": page_size,

        "total_pages": total_pages,

        "search": search,

        "has_previous": page > 1,

        "has_next": page < total_pages,

        "records": json.loads(
            records.to_json(orient="records")
        )

    })
# ============================================================
# PREDICTION
# ============================================================
def get_security_details(prediction, category):
    security_map = {
        "normal": (
            "Low",
            "No intrusion detected by the model.",
            "Continue routine network monitoring."
        ),
        "analysis": (
            "Medium",
            "Potential network analysis activity.",
            "Review network logs and unusual connections."
        ),
        "fuzzers": (
            "Medium",
            "Unexpected or malformed network inputs detected.",
            "Validate inputs and update vulnerable services."
        ),
        "reconnaissance": (
            "Medium",
            "Potential network discovery activity.",
            "Review scanning activity and firewall rules."
        ),
        "backdoor": (
            "High",
            "Potential unauthorized access mechanism.",
            "Investigate and isolate affected systems."
        ),
        "dos": (
            "High",
            "Potential denial-of-service activity.",
            "Enable rate limiting and review traffic sources."
        ),
        "exploits": (
            "High",
            "Potential exploitation of a vulnerability.",
            "Investigate affected services and apply security patches."
        ),
        "generic": (
            "High",
            "Potential generic network attack.",
            "Investigate suspicious traffic and review security controls."
        ),
        "shellcode": (
            "High",
            "Potential malicious code execution activity.",
            "Isolate affected systems and perform security scans."
        ),
        "worms": (
            "High",
            "Potential self-propagating malware activity.",
            "Isolate affected devices and investigate malware spread."
        )
    }

    key = str(category).strip().lower()

    if prediction == "Normal":
        key = "normal"
    elif key == "normal":
        key = "unknown"

    severity, description, recommendation = security_map.get(
        key,
        (
            "Unknown",
            "Attack category could not be reliably identified.",
            "Perform further security investigation."
        )
    )

    return {
        "severity": severity,
        "description": description,
        "recommendation": recommendation
    }
@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None or X_test is None:
        return make_error(
            "Model or test dataset is unavailable.",
            503,
        )

    payload = request.get_json(silent=True) or {}

    raw_index = payload.get("index", 0)

    try:
        if isinstance(raw_index, bool):
            raise ValueError

        index = int(raw_index)

        if str(raw_index).strip() not in {
            str(index),
            f"{index}.0",
        }:
            raise ValueError

    except (TypeError, ValueError):
        return make_error(
            "index must be an integer.",
            400,
        )

    if index < 0 or index >= len(X_test):
        return make_error(
            f"index must be between 0 and {len(X_test) - 1}.",
            400,
        )

    try:
        sample = X_test.iloc[[index]]
        model_input, input_error = get_model_input(
            sample,
            model,
        )

        if input_error:
            return make_error(input_error, 500)

        predicted_code = int(model.predict(model_input)[0])

        prediction_name = (
            "Attack" if predicted_code == 1 else "Normal"
        )

        confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                model_input
            )[0]

            confidence = round(
                float(np.max(probabilities)) * 100,
                2,
            )

        actual_label = get_actual_label(index)
        actual_category = get_actual_category(index)

        # Predict category separately from the binary label.
        if prediction_name == "Normal":
            category_result = {
                "available": True,
                "category": "Normal",
                "confidence_percentage": confidence,
                "reason": None,
            }
        else:
            category_result = get_multiclass_prediction(
                sample
            )

        predicted_category = category_result["category"]
        security_details = get_security_details(
            prediction_name,
            predicted_category
        )
         # Save prediction under the logged-in account

        history_id = save_user_prediction(
            session["user_id"],
            {
                "index": index,
                "prediction": prediction_name,
                "attack_category": predicted_category,
                "confidence_percentage": confidence,
                "severity": security_details["severity"],
                "actual_label": actual_label,
                "actual_category": actual_category,
                "recommendation": security_details["recommendation"]
            }
        )
        return jsonify({
                    # Save prediction under the logged-in account

            "status": "success",
            "index": index,
            "prediction": prediction_name,
            "prediction_code": predicted_code,
            "confidence_percentage": confidence,
            "actual_label": actual_label,
            "actual_category": actual_category,
            "attack_category": predicted_category,
            "severity": security_details["severity"],
            "description": security_details["description"],
            "recommendation": security_details["recommendation"],
            "category_confidence_percentage": (
                category_result["confidence_percentage"]
            ),
            "category_prediction_available": (
                category_result["available"]
            ),
            "category_prediction_reason": (
                category_result["reason"]
            ),
            "feature_count": int(sample.shape[1]),
            "model": "Random Forest",
            "category_model": (
                type(multiclass_model).__name__
                if multiclass_model is not None else None
            ),
            "note": (
                "Confidence is the model's probability estimate, "
                "not a guarantee that the prediction is correct."
            ),
        })

    except Exception as error:
        app.logger.exception("Prediction failed")
        return make_error(str(error), 500)


# ============================================================
# EXPLAINABLE AI / FEATURE IMPORTANCE
# ============================================================
# ============================================================
# DYNAMIC LIME EXPLANATION
# ============================================================

from threading import Lock
from pathlib import Path

lime_explainer = None
lime_lock = Lock()


@app.route("/api/explain/lime", methods=["POST"])
def dynamic_lime():

    global lime_explainer

    if model is None or X_test is None:
        return make_error(
            "Model or test dataset is unavailable.",
            503
        )

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return make_error("Invalid JSON request.", 400)

    raw_index = payload.get("index", 0)

    try:
        if isinstance(raw_index, bool):
            raise ValueError

        index = int(raw_index)

        if str(raw_index).strip() not in {
            str(index), f"{index}.0"
        }:
            raise ValueError

    except (TypeError, ValueError):
        return make_error(
            "Index must be an integer.",
            400
        )

    if index < 0 or index >= len(X_test):
        return make_error(
            f"Index must be between 0 and {len(X_test) - 1}.",
            400
        )

    if not lime_lock.acquire(blocking=False):
        return make_error(
            "Another LIME explanation is running. Try again shortly.",
            429
        )

    try:
        from lime.lime_tabular import LimeTabularExplainer

        feature_names = list(model.feature_names_in_)

        class_names = [
            "Attack" if label == 1 else "Normal"
            for label in model.classes_
        ]

        attack_index = list(model.classes_).index(1)

        # Initialize the explainer only once
        if lime_explainer is None:

            training_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "processed"
                / "X_train.csv"
            )

            training_data = pd.read_csv(
                training_path,
                nrows=5000
            )

            training_data = training_data[feature_names]

            lime_explainer = LimeTabularExplainer(
                training_data.values,
                feature_names=feature_names,
                class_names=class_names,
                mode="classification",
                random_state=42
            )

        sample = X_test.iloc[[index]][feature_names]

        probabilities = model.predict_proba(sample)[0]

        prediction_code = int(model.predict(sample)[0])

        prediction = (
            "Attack" if prediction_code == 1
            else "Normal"
        )

        def predict_probability(values):

            frame = pd.DataFrame(
                values,
                columns=feature_names
            )

            return model.predict_proba(frame)

        explanation = lime_explainer.explain_instance(
            sample.iloc[0].values,
            predict_probability,
            labels=(attack_index,),
            num_features=10,
            num_samples=2000
        )

        features = []

        for feature, weight in explanation.as_list(
            label=attack_index
        ):

            features.append({
                "feature": str(feature),
                "weight": round(float(weight), 6),
                "direction": (
                    "Supports Attack" if weight > 0
                    else "Supports Normal" if weight < 0
                    else "Neutral"
                )
            })

        return jsonify({
            "status": "success",
            "method": "LIME",
            "model": "Random Forest",
            "index": index,
            "prediction": prediction,
            "confidence_percentage": round(
                float(np.max(probabilities)) * 100,
                2
            ),
            "attack_probability_percentage": round(
                float(probabilities[attack_index]) * 100,
                2
            ),
            "actual_label": get_actual_label(index),
            "features": features,
            "feature_count": len(features),
            "local_fidelity": round(
                float(explanation.score),
                4
            ),
            "note": (
                "LIME provides an approximate local "
                "explanation of the binary Attack class."
            )
        })

    except Exception:
        app.logger.exception(
            "Dynamic LIME explanation failed"
        )

        return make_error(
            "Dynamic LIME explanation failed.",
            500
        )

    finally:
        lime_lock.release()
# ============================================================
# DYNAMIC SHAP EXPLANATION
# ============================================================

shap_explainer = None


@app.route("/api/explain/shap", methods=["POST"])
def dynamic_shap():

    global shap_explainer

    if model is None or X_test is None:
        return make_error(
            "Model or test dataset is unavailable.",
            503
        )

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return make_error("Invalid JSON request.", 400)

    raw_index = payload.get("index", 0)

    try:
        if isinstance(raw_index, bool):
            raise ValueError

        index = int(raw_index)

        if str(raw_index).strip() not in {
            str(index), f"{index}.0"
        }:
            raise ValueError

    except (TypeError, ValueError):
        return make_error(
            "Index must be an integer.",
            400
        )

    if index < 0 or index >= len(X_test):
        return make_error(
            f"Index must be between 0 and {len(X_test) - 1}.",
            400
        )

    # Share the existing LIME lock to prevent
    # simultaneous explanation calculations.
    if not lime_lock.acquire(blocking=False):
        return make_error(
            "Another explanation is running. Try again shortly.",
            429
        )

    try:
        import shap

        feature_names = list(model.feature_names_in_)

        attack_index = list(model.classes_).index(1)

        sample = X_test.iloc[[index]][feature_names]

        # Initialize SHAP only once
        if shap_explainer is None:
            shap_explainer = shap.TreeExplainer(model)

        shap_values = shap_explainer.shap_values(sample)

        # Support different SHAP output formats
        if isinstance(shap_values, list):

            values = np.asarray(
                shap_values[attack_index]
            )[0]

        elif np.asarray(shap_values).ndim == 3:

            values = np.asarray(
                shap_values
            )[0, :, attack_index]

        else:

            values = np.asarray(shap_values)[0]

        base_value = float(
            np.asarray(
                shap_explainer.expected_value
            ).reshape(-1)[attack_index]
        )

        probabilities = model.predict_proba(sample)[0]

        prediction_code = int(model.predict(sample)[0])

        prediction = (
            "Attack" if prediction_code == 1
            else "Normal"
        )

        # Select the 15 most influential features
        order = np.argsort(
            np.abs(values)
        )[::-1][:15]

        features = []

        for i in order:

            weight = float(values[i])

            features.append({
                "feature": str(feature_names[i]),
                "feature_value": float(sample.iloc[0, i]),
                "weight": round(weight, 6),
                "direction": (
                    "Supports Attack" if weight > 0
                    else "Supports Normal" if weight < 0
                    else "Neutral"
                )
            })

        return jsonify({
            "status": "success",
            "method": "SHAP",
            "model": "Random Forest",
            "index": index,
            "prediction": prediction,
            "actual_label": get_actual_label(index),

            "confidence_percentage": round(
                float(np.max(probabilities)) * 100,
                2
            ),

            "attack_probability_percentage": round(
                float(probabilities[attack_index]) * 100,
                2
            ),

            "base_value": round(base_value, 6),

            "total_shap_contribution": round(
                float(np.sum(values)), 6
            ),

            "reconstructed_attack_probability": round(
                base_value + float(np.sum(values)),
                6
            ),

            "feature_count": len(features),
            "features": features,

            "note": (
                "Positive SHAP values increase the "
                "Attack class probability. Negative "
                "values decrease it. Only the top 15 "
                "features are displayed."
            )
        })

    except Exception:

        app.logger.exception(
            "Dynamic SHAP explanation failed"
        )

        return make_error(
            "Dynamic SHAP explanation failed.",
            500
        )

    finally:

        lime_lock.release()
@app.route("/api/explain")
@app.route("/api/feature-importance")
def explain():
    if model is None:
        return make_error(
            "Model is not loaded.",
            503,
        )

    importances = getattr(
        model,
        "feature_importances_",
        None,
    )

    if importances is None:
        return make_error(
            "Feature importance is unavailable for this model.",
            400,
        )

    names = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if names is None or len(names) != len(importances):
        names = [
            f"Feature {index + 1}"
            for index in range(len(importances))
        ]

    order = np.argsort(importances)[::-1][:20]

    features = [
        {
            "feature": str(names[i]),
            "importance": round(float(importances[i]), 6),
            "importance_percentage": round(
                float(importances[i]) * 100, 2
            ),
        }
        for i in order
    ]

    return jsonify({
        "status": "success",
        "method": "Random Forest feature importance",
        "features": features,
        "count": len(features),
    })


# ============================================================
# MODEL COMPARISON
# ============================================================

@app.route("/api/model-comparison")
def model_comparison():
    if not COMPARISON_CSV.exists():
        return make_error(
            "reports/model_comparison.csv not found.",
            404,
        )

    try:
        dataframe = pd.read_csv(
            COMPARISON_CSV
        ).replace({np.nan: None})

        return jsonify({
            "status": "success",
            "model_count": len(dataframe),
            "models": dataframe.to_dict(orient="records"),
        })

    except Exception as error:
        app.logger.exception(
            "Model comparison loading failed"
        )
        return make_error(str(error), 500)


@app.route("/api/model-comparison/download")
def download_model_comparison():
    if not COMPARISON_CSV.exists():
        return make_error(
            "Model comparison file not found.",
            404,
        )

    return send_file(
        COMPARISON_CSV,
        as_attachment=True,
        download_name="model_comparison.csv",
    )


# ============================================================
# AVAILABLE MODELS
# ============================================================

@app.route("/api/available-models")
def available_models():
    candidates = {
        "Random Forest": MODEL_PATH,
        "Random Forest Multiclass": MULTICLASS_MODEL_PATH,
        "XGBoost": XGBOOST_MODEL_PATH,
        "MLP": MLP_MODEL_PATH,
    }

    return jsonify({
        "status": "success",
        "models": [
            {
                "name": name,
                "file": path.name,
                "available": path.exists(),
            }
            for name, path in candidates.items()
        ],
    })


# ============================================================
# DOWNLOAD TEST DATA
# ============================================================

@app.route("/api/download/test-data")
def download_test_data():
    if not X_TEST_PATH.exists():
        return make_error(
            "X_test.csv not found.",
            404,
        )

    return send_file(
        X_TEST_PATH,
        as_attachment=True,
        download_name="X_test.csv",
    )


# ============================================================
# ROUTE LIST
# ============================================================

@app.route("/api/routes")
def list_routes():
    routes = []

    for rule in app.url_map.iter_rules():
        if rule.endpoint == "static":
            continue

        routes.append({
            "path": str(rule),
            "methods": sorted(
                method for method in rule.methods
                if method not in {"HEAD", "OPTIONS"}
            ),
        })

    return jsonify({
        "status": "success",
        "count": len(routes),
        "routes": routes,
    })


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "status": "error",
        "message": "Requested route was not found.",
        "path": request.path,
        "method": request.method,
        "hint": "Open /api/routes to check available endpoints.",
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        "status": "error",
        "message": "HTTP method is not supported for this route.",
        "path": request.path,
        "method": request.method,
    }), 405


# ============================================================
# START SERVER
# ============================================================
from pathlib import Path
from flask import send_from_directory

XAI_REPORTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "reports" / "figures"
)

@app.route("/api/xai/<filename>")
def serve_xai_report(filename):
    allowed_files = {
    "shap_summary.png",
    "shap_summary_new.png",
    "lime_explanation.png",
    "lime_explanation.html",
    "lime_explanation_new.png",
    "lime_explanation_new.html"
}
    
        

    if filename not in allowed_files:
        return jsonify({"error": "Report not found"}), 404

    return send_from_directory(
        XAI_REPORTS_DIR,
        filename
    )
if __name__ == "__main__":
    print("Starting NIDS Dashboard...")
    print("Dashboard: http://127.0.0.1:8000")
    print("Health: http://127.0.0.1:8000/api/health")
    print("Routes: http://127.0.0.1:8000/api/routes")

    app.run(
        host="127.0.0.1",
        port=8000,
        debug=False,
    )

