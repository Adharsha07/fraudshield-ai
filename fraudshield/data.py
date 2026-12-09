"""Seeded synthetic transaction generator and feature transform."""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "amount",
    "hour",
    "is_foreign",
    "merchant_risk",
    "velocity_1h",
    "account_age_days",
    "distance_km",
]
FEATURES = [
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_foreign",
    "merchant_risk",
    "velocity_1h",
    "log_account_age",
    "log_distance",
]
TARGET = "is_fraud"


def to_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction columns into model features."""
    angle = 2 * np.pi * raw["hour"].astype(float) / 24.0
    return pd.DataFrame(
        {
            "log_amount": np.log1p(raw["amount"].astype(float)),
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "is_foreign": raw["is_foreign"].astype(float),
            "merchant_risk": raw["merchant_risk"].astype(float),
            "velocity_1h": raw["velocity_1h"].astype(float),
            "log_account_age": np.log1p(raw["account_age_days"].astype(float)),
            "log_distance": np.log1p(raw["distance_km"].astype(float)),
        },
        index=raw.index,
    )[FEATURES]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 20000, seed: int = 7, fraud_rate: float = 0.03) -> pd.DataFrame:
    """Generate n synthetic transactions in time order (row index = time)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "amount": rng.lognormal(3.5, 1.0, n).round(2),
            "hour": rng.integers(0, 24, n),
            "is_foreign": (rng.random(n) < 0.08).astype(int),
            "merchant_risk": rng.beta(2, 8, n).round(4),
            "velocity_1h": rng.poisson(1.2, n),
            "account_age_days": (rng.exponential(700, n) + 1).round(1),
            "distance_km": rng.lognormal(2.0, 1.2, n).round(1),
        }
    )
    night = ((df["hour"] <= 4) | (df["hour"] >= 23)).astype(float)
    signal = (
        0.6 * np.log1p(df["amount"])
        + 1.3 * df["is_foreign"]
        + 4.0 * df["merchant_risk"]
        + 0.5 * df["velocity_1h"]
        - 0.45 * np.log1p(df["account_age_days"])
        + 0.35 * np.log1p(df["distance_km"])
        + 0.9 * night
    ).to_numpy()
    # Pick the intercept so the average fraud probability matches fraud_rate.
    lo, hi = -40.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(signal + mid).mean() > fraud_rate:
            hi = mid
        else:
            lo = mid
    prob = _sigmoid(signal + (lo + hi) / 2)
    df[TARGET] = (rng.random(n) < prob).astype(int)
    return df
