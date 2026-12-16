"""SQLite is authoritative for live scoring. One transaction per event."""
from contextlib import contextmanager, closing
import hashlib
import json
import sqlite3

import pandas as pd


class Checkpoints:
    def __init__(self, path, namespace):
        self.path = path
        self.namespace = namespace
        with closing(sqlite3.connect(path, timeout=30)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS contexts (bundle TEXT, entity TEXT, "
                       "payload TEXT, PRIMARY KEY(bundle, entity))")

    def alert_id(self, entity, sequence):
        # Exact integer in JavaScript clients.
        key = json.dumps([self.namespace, entity, sequence]).encode()
        return int(hashlib.sha256(key).hexdigest()[:13], 16)

    @contextmanager
    def transaction(self, entity, state, update):
        key = (self.namespace, entity)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE" if update else "BEGIN")
            row = db.execute("SELECT payload FROM contexts WHERE bundle=? AND entity=?", key).fetchone()
            data = json.loads(row[0]) if row else {}
            state.events_seen = data.get("events_seen", 0)
            state.buffer = data.get("buffer", [])
            for event in state.buffer:
                event["timestamp"] = pd.Timestamp(event["timestamp"])
            times = ("first_seen", "last_seen", "last_alert_time")
            for field in times:
                setattr(state, field, pd.Timestamp(data[field]) if data.get(field) else None)
            yield
            if update:
                saved = {field: getattr(state, field) for field in times}
                saved.update(events_seen=state.events_seen, buffer=state.buffer)
                db.execute("INSERT OR REPLACE INTO contexts VALUES (?, ?, ?)",
                           (*key, json.dumps(saved, default=str, allow_nan=False)))
