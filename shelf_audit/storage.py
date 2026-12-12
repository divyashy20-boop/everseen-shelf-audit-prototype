import json
import sqlite3
import hashlib
from pathlib import Path


class EventStore:
    """Local durable outbox. Consumers acknowledge IDs after successful delivery."""
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL, delivered INTEGER DEFAULT 0)")

    def put(self, event):
        payload = json.dumps(event, sort_keys=True)
        ident = hashlib.sha256(payload.encode()).hexdigest()
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO events(id,payload) VALUES (?,?)", (ident, payload))
        return ident

    def pending(self):
        return [{"id": i, **json.loads(p)} for i, p in self.db.execute("SELECT id,payload FROM events WHERE delivered=0 ORDER BY rowid")]

    def acknowledge(self, ident):
        with self.db:
            self.db.execute("UPDATE events SET delivered=1 WHERE id=?", (ident,))

    def close(self):
        self.db.close()
