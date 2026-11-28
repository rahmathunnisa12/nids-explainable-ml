
from flask import Flask, jsonify, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest.pkl"
)

MULTICLASS_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "random_forest_multiclass_improved.pkl"
)

TEST_DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "X_test.csv"
)


# ==================================================
# LOAD MODELS AND TEST DATA
# ==================================================

model = joblib.load(MODEL_PATH)
multiclass_model = joblib.load(MULTICLASS_MODEL_PATH)
test_data = pd.read_csv(TEST_DATA_PATH)

print("Binary Random Forest model loaded successfully!")
print("Binary model features:", model.n_features_in_)

print("Multiclass Random Forest model loaded successfully!")
print("Attack classes:", list(multiclass_model.classes_))

print("X_test dataset loaded successfully!")
print("X_test shape:", test_data.shape)


# ==================================================
# HELPER FUNCTION: BINARY PREDICTION
# ==================================================

def get_binary_prediction(features):
    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities)) * 100

    result = "Attack" if prediction == 1 else "Normal"

    return {
        "prediction": result,
        "prediction_code": prediction,
        "confidence": round(confidence, 2)
    }


# ==================================================
# HOME API
# ==================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "NIDS Backend is running"
    })


# ==================================================
# MODEL INFORMATION API
# ==================================================

@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "status": "success",
        "binary_model": "Random Forest",
        "multiclass_model": "Random Forest",
        "expected_features": int(model.n_features_in_),
        "attack_classes": [str(c) for c in multiclass_model.classes_],
        "test_rows": len(test_data),
        "test_features": test_data.shape[1]
    })


# ==================================================
# BINARY PREDICTION API
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Please provide JSON data"
            }), 400

        features = data.get("features")

        if not isinstance(features, list):
            return jsonify({
                "status": "error",
                "message": "Please provide a numeric 'features' list"
            }), 400

        if len(features) != model.n_features_in_:
            return jsonify({
                "status": "error",
                "message": (
                    f"Expected {model.n_features_in_} features, "
                    f"but received {len(features)}"
                )
            }), 400

        features = [float(value) for value in features]
        input_data = pd.DataFrame(
            [features],
            columns=model.feature_names_in_
        )

        result = get_binary_prediction(input_data)

        return jsonify({
            "status": "success",
            **result,
            "message": "Binary prediction completed successfully"
        })

    except (ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "All feature values must be numeric"
        }), 400

    except Exception as e:
        app.logger.exception("Binary prediction failed")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ==================================================
# BINARY PREDICTION USING TEST DATA
# ==================================================

@app.route("/predict-test", methods=["POST"])
def predict_test():
    try:
        data = request.get_json(silent=True) or {}
        index = int(data.get("index", 0))

        if index < 0 or index >= len(test_data):
            return jsonify({
                "status": "error",
                "message": (
                    f"Invalid index. Use 0 to {len(test_data) - 1}"
                )
            }), 400

        row = test_data.iloc[[index]]

        if list(row.columns) != list(model.feature_names_in_):
            return jsonify({
                "status": "error",
                "message": "Test data features do not match binary model"
            }), 500

        result = get_binary_prediction(row)

        return jsonify({
            "status": "success",
            **result,
            "row_index": index,
            "total_test_rows": len(test_data),
            "message": "Binary test prediction completed successfully"
        })

    except (ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "Index must be an integer"
        }), 400

    except Exception as e:
        app.logger.exception("Binary test prediction failed")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ==================================================
# MULTICLASS ATTACK PREDICTION API
# ==================================================

@app.route("/predict-multiclass-test", methods=["POST"])
def predict_multiclass_test():
    try:
        data = request.get_json(silent=True) or {}
        index = int(data.get("index", 0))

        if index < 0 or index >= len(test_data):
            return jsonify({
                "status": "error",
                "message": (
                    f"Invalid index. Use 0 to {len(test_data) - 1}"
                )
            }), 400

        row = test_data.iloc[[index]]

        if list(row.columns) != list(multiclass_model.feature_names_in_):
            return jsonify({
                "status": "error",
                "message": "Test data features do not match multiclass model"
            }), 500

        prediction = multiclass_model.predict(row)[0]
        probabilities = multiclass_model.predict_proba(row)[0]
        confidence = float(max(probabilities)) * 100

        return jsonify({
            "status": "success",
            "attack_type": str(prediction),
            "confidence": round(confidence, 2),
            "row_index": index,
            "message": "Multiclass prediction completed successfully"
        })

    except (ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "Index must be an integer"
        }), 400

    except Exception as e:
        app.logger.exception("Multiclass prediction failed")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ==================================================
# START FLASK SERVER
# ==================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
