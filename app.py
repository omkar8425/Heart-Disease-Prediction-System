import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
HISTORY_PATH = BASE_DIR / "patient_history.json"

# Keep the feature order exactly the same as the training script.
FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Basic validation ranges based on the UCI-style heart disease features.
VALIDATION_RULES = {
    "age": (18, 100),
    "sex": (0, 1),
    "cp": (0, 3),
    "trestbps": (80, 220),
    "chol": (100, 700),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (60, 230),
    "exang": (0, 1),
    "oldpeak": (0, 7),
    "slope": (0, 2),
    "ca": (0, 4),
    "thal": (0, 3),
}


def load_model():
    """Load the trained Scikit-learn pipeline from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.pkl was not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)


model = load_model()


def validate_patient_name(data):
    """Return a cleaned patient name or an error message."""
    patient_name = str(data.get("patient_name", "")).strip()

    if not patient_name:
        return None, "Patient name is required."
    if len(patient_name) < 2 or len(patient_name) > 80:
        return None, "Patient name must be between 2 and 80 characters."

    allowed_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .'-")
    if any(char not in allowed_chars for char in patient_name):
        return None, "Patient name can only contain letters, spaces, dots, apostrophes, and hyphens."

    return patient_name, None


def parse_and_validate(data):
    """Convert incoming form data into a validated feature array."""
    values = []
    errors = {}

    for feature in FEATURE_NAMES:
        raw_value = data.get(feature)

        if raw_value is None or str(raw_value).strip() == "":
            errors[feature] = "This field is required."
            continue

        try:
            value = float(raw_value)
        except ValueError:
            errors[feature] = "Please enter a valid number."
            continue

        min_value, max_value = VALIDATION_RULES[feature]
        if not min_value <= value <= max_value:
            errors[feature] = f"Value must be between {min_value} and {max_value}."
            continue

        # These features are categorical, so decimal values should not be accepted.
        if feature in {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}:
            if not value.is_integer():
                errors[feature] = "Please choose a valid option."
                continue
            value = int(value)

        values.append(value)

    if errors:
        return None, errors

    return np.array(values, dtype=float).reshape(1, -1), None


def load_history():
    """Load previous patient predictions from a small JSON file."""
    if not HISTORY_PATH.exists():
        return []

    try:
        with HISTORY_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return []


def save_history(record):
    """Save a new prediction record at the top of the history list."""
    history = load_history()
    history.insert(0, record)

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/history")
def history():
    return render_template("history.html", records=load_history())


@app.route("/predict", methods=["POST"])
def predict():
    wants_json = request.is_json
    data = (request.get_json(silent=True) if wants_json else request.form) or {}
    patient_name, name_error = validate_patient_name(data)
    features, errors = parse_and_validate(data)

    if name_error:
        errors["patient_name"] = name_error

    if errors:
        if not wants_json:
            return render_template(
                "index.html",
                error_message="Please complete the patient name and every medical field correctly.",
            ), 400
        return jsonify({"ok": False, "errors": errors}), 400

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    if prediction == 1:
        risk_percent = probabilities[1] * 100
        message = f"Yes - {risk_percent:.2f}% risk"
        detail = "Heart disease risk detected"
        result_type = "danger"
        percent = round(float(risk_percent), 2)
    else:
        safe_percent = probabilities[0] * 100
        message = f"No - {safe_percent:.2f}% safe"
        detail = "Healthy result predicted"
        result_type = "success"
        percent = round(float(safe_percent), 2)

    history_record = {
        "patient_name": patient_name,
        "date": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
        "message": message,
        "detail": detail,
        "percent": percent,
        "result_type": result_type,
        "inputs": {feature: data.get(feature) for feature in FEATURE_NAMES},
    }
    save_history(history_record)

    if not wants_json:
        return render_template(
            "result.html",
            patient_name=patient_name,
            message=message,
            detail=detail,
            percent=percent,
            result_type=result_type,
        )

    return jsonify(
        {
            "ok": True,
            "prediction": prediction,
            "probability": round(float(probabilities[prediction]) * 100, 2),
            "message": message,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
