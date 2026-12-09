import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import create_app
from fraudshield import data, model


@pytest.fixture(scope="module")
def df():
    return data.generate(n=6000, seed=1)


@pytest.fixture(scope="module")
def bundle(df):
    return model.train_model(df)


def test_generation_is_seeded():
    a, b = data.generate(500, seed=3), data.generate(500, seed=3)
    assert a.equals(b)
    assert not a.equals(data.generate(500, seed=4))


def test_fraud_rate_is_near_target(df):
    assert 0.01 < df[data.TARGET].mean() < 0.08


def test_split_is_sequential_and_disjoint(df):
    train, val, test = model.sequential_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert train.index.max() < val.index.min() <= val.index.max() < test.index.min()


def test_threshold_uses_only_given_scores():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    assert 0.3 < model.select_threshold(y, s) <= 0.7


def test_model_beats_base_rate(bundle, df):
    assert bundle["metrics"]["average_precision"] > df[data.TARGET].mean() * 2


def test_explanations_name_features(bundle, df):
    out = model.explain(bundle, df.iloc[:2], top_k=3)
    assert len(out) == 2 and all(len(r) == 3 for r in out)
    assert {r["feature"] for r in out[0]} <= set(data.FEATURES)


@pytest.fixture()
def client(tmp_path, bundle):
    path = tmp_path / "m.joblib"
    model.save(bundle, path, tmp_path / "metrics.json")
    return TestClient(create_app(model_path=path, db_path=tmp_path / "e.db"))


GOOD = dict(amount=950.0, hour=3, is_foreign=1, merchant_risk=0.8,
            velocity_1h=6, account_age_days=5, distance_km=900)


def test_score_stores_event(client):
    r = client.post("/score", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["score"] <= 1 and len(body["reasons"]) == 3
    assert client.get("/stats").json()["total"] == 1
    assert len(client.get("/events").json()) == 1


def test_invalid_input_rejected(client):
    assert client.post("/score", json={**GOOD, "hour": 99}).status_code == 422


def test_missing_model_gives_503(tmp_path):
    c = TestClient(create_app(model_path=tmp_path / "none.joblib", db_path=tmp_path / "e.db"))
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/score", json=GOOD).status_code == 503
