"""SQLite storage for simulated events."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB = Path(os.environ.get("FRAUDSHIELD_DB", "data/events.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    amount REAL, hour INTEGER, is_foreign INTEGER, merchant_risk REAL,
    velocity_1h INTEGER, account_age_days REAL, distance_km REAL,
    score REAL NOT NULL, flagged INTEGER NOT NULL, reasons TEXT NOT NULL
)
"""


def connect(path: Path = DEFAULT_DB) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def insert_event(path: Path, tx: dict, score: float, flagged: bool, reasons: list) -> int:
    with closing(connect(path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO events (amount, hour, is_foreign, merchant_risk, velocity_1h, account_age_days,"
            " distance_km, score, flagged, reasons) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (tx["amount"], tx["hour"], tx["is_foreign"], tx["merchant_risk"], tx["velocity_1h"],
             tx["account_age_days"], tx["distance_km"], score, int(flagged), json.dumps(reasons)),
        )
        return int(cur.lastrowid)


def recent_events(path: Path = DEFAULT_DB, limit: int = 50) -> list[dict]:
    with closing(connect(path)) as conn:
        rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def stats(path: Path = DEFAULT_DB) -> dict:
    with closing(connect(path)) as conn:
        total, flagged = conn.execute("SELECT COUNT(*), COALESCE(SUM(flagged),0) FROM events").fetchone()
    return {"total": int(total), "flagged": int(flagged)}
