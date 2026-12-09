"""Training, thresholding, scoring and explanations (logistic regression)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET, to_features

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def sequential_split(df: pd.DataFrame, train: float = 0.6, val: float = 0.2):
    """Split by row order (time), never shuffled."""
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def select_threshold(y_true, scores) -> float:
    """Threshold that maximises F1 on the given (validation) scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def train_model(df: pd.DataFrame) -> dict:
    train, val, test = sequential_split(df)
    x_train = to_features(train)
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(scaler.transform(x_train), train[TARGET])

    def score(frame: pd.DataFrame) -> np.ndarray:
        return clf.predict_proba(scaler.transform(to_features(frame)))[:, 1]

    threshold = select_threshold(val[TARGET], score(val))  # validation only
    test_scores = score(test)
    flagged = test_scores >= threshold
    metrics = {
        "average_precision": float(average_precision_score(test[TARGET], test_scores)),
        "precision": float(precision_score(test[TARGET], flagged, zero_division=0)),
        "recall": float(recall_score(test[TARGET], flagged, zero_division=0)),
        "threshold": threshold,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
    }
    return {"scaler": scaler, "clf": clf, "threshold": threshold, "features": FEATURES, "metrics": metrics}


def score_frame(bundle: dict, raw: pd.DataFrame) -> np.ndarray:
    z = bundle["scaler"].transform(to_features(raw))
    return bundle["clf"].predict_proba(z)[:, 1]


def explain(bundle: dict, raw: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
    """Standardised feature contributions to the log odds (not SHAP values)."""
    z = bundle["scaler"].transform(to_features(raw))
    contrib = z * bundle["clf"].coef_[0]
    out = []
    for row in contrib:
        order = np.argsort(-np.abs(row))[:top_k]
        out.append([{"feature": FEATURES[i], "contribution": round(float(row[i]), 4)} for i in order])
    return out


def save(bundle: dict, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(bundle["metrics"], indent=2))


def load(model_path: Path = MODEL_PATH) -> dict:
    return joblib.load(model_path)
