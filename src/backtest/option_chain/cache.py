"""Persistent cache for fitted option price curves."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


class CurveCache:
    def __init__(self, path: str | Path = "~/.research/backtest/option_curves.sqlite"):
        self.path = Path(path).expanduser()

    @staticmethod
    def key(inputs: dict) -> str:
        payload = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS curves (key TEXT PRIMARY KEY, curve TEXT NOT NULL)"
        )
        return conn

    def get(self, key: str):
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT curve FROM curves WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key: str, strikes, calls):
        curve = json.dumps(
            {"strikes": list(map(float, strikes)), "calls": list(map(float, calls))},
            separators=(",", ":"),
            allow_nan=False,
        )
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO curves (key, curve) VALUES (?, ?)", (key, curve)
                )
