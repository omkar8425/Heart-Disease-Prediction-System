from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"


def build_sample_dataset(rows=320, seed=42):
    """
    Build a small UCI-style sample dataset.

    The real UCI Heart Disease dataset uses the same 13 input fields. This local
    sample keeps those ranges and makes the target depend on common risk signals
    such as chest pain, exercise angina, oldpeak, vessel count, cholesterol, and
    maximum heart rate.
    """
    rng = np.random.default_rng(seed)

    age = rng.integers(29, 78, rows)
    sex = rng.integers(0, 2, rows)
    cp = rng.integers(0, 4, rows)
    trestbps = rng.integers(94, 181, rows)
    chol = rng.integers(126, 565, rows)
    fbs = rng.integers(0, 2, rows)
    restecg = rng.integers(0, 3, rows)
    thalach = rng.integers(71, 203, rows)
    exang = rng.integers(0, 2, rows)
    oldpeak = np.round(rng.uniform(0, 6.2, rows), 1)
    slope = rng.integers(0, 3, rows)
    ca = rng.integers(0, 5, rows)
    thal = rng.integers(0, 4, rows)

    X = np.column_stack(
        [
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal,
        ]
    )

    risk_score = (
        (age > 54).astype(int)
        + sex
        + (cp <= 1).astype(int)
        + (trestbps > 140).astype(int)
        + (chol > 240).astype(int)
        + fbs
        + (restecg > 0).astype(int)
        + (thalach < 145).astype(int)
        + exang * 2
        + (oldpeak > 1.5).astype(int)
        + (slope == 2).astype(int)
        + (ca > 0).astype(int)
        + (thal >= 2).astype(int)
    )

    noise = rng.normal(0, 1.15, rows)
    y = ((risk_score + noise) >= 6.5).astype(int)

    return X, y


def train_and_save_model():
    X, y = build_sample_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # StandardScaler preprocesses the numeric features before classification.
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    joblib.dump(model, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Validation accuracy on sample data: {accuracy:.2%}")


if __name__ == "__main__":
    train_and_save_model()
