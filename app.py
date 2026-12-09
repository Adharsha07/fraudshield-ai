"""FastAPI service. Run: python -m uvicorn app:create_app --factory --host 127.0.0.1 --port 8000"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraudshield import db, model


class Transaction(BaseModel):
    amount: float = Field(gt=0, le=1_000_000)
    hour: int = Field(ge=0, le=23)
    is_foreign: int = Field(ge=0, le=1)
    merchant_risk: float = Field(ge=0, le=1)
    velocity_1h: int = Field(ge=0, le=1000)
    account_age_days: float = Field(ge=0, le=100_000)
    distance_km: float = Field(ge=0, le=25_000)


class Reason(BaseModel):
    feature: str
    contribution: float


class ScoreResponse(BaseModel):
    id: int
    score: float
    flagged: bool
    threshold: float
    reasons: list[Reason]


def create_app(model_path: Path | str = model.MODEL_PATH, db_path: Path | str = db.DEFAULT_DB) -> FastAPI:
    app = FastAPI(title="FraudShield AI", description="Synthetic-data prototype. Not for financial decisions.")
    state: dict = {}

    def bundle() -> dict:
        if "bundle" not in state:
            if not Path(model_path).exists():
                raise HTTPException(503, "Model not trained yet. Run `python train.py`.")
            state["bundle"] = model.load(Path(model_path))
        return state["bundle"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": Path(model_path).exists()}

    @app.post("/score", response_model=ScoreResponse)
    def score(tx: Transaction) -> ScoreResponse:
        b = bundle()
        raw = pd.DataFrame([tx.model_dump()])
        s = float(model.score_frame(b, raw)[0])
        reasons = model.explain(b, raw)[0]
        flagged = s >= b["threshold"]
        event_id = db.insert_event(Path(db_path), tx.model_dump(), s, flagged, reasons)
        return ScoreResponse(id=event_id, score=s, flagged=flagged, threshold=b["threshold"], reasons=reasons)

    @app.get("/events")
    def events(limit: int = 50) -> list[dict]:
        return db.recent_events(Path(db_path), max(1, min(limit, 500)))

    @app.get("/stats")
    def stats() -> dict:
        return db.stats(Path(db_path))

    return app
