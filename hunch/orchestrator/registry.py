"""SQLite lineage for adapters, probe sets, and cycle phases."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class Registry:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS adapters (
                id TEXT PRIMARY KEY,
                parent_id TEXT,
                cycle INTEGER,
                status TEXT,
                failure_prob REAL,
                payload TEXT
            );
            CREATE TABLE IF NOT EXISTS probes (
                id TEXT PRIMARY KEY,
                adapter_id TEXT,
                cycle INTEGER,
                path TEXT
            );
            CREATE TABLE IF NOT EXISTS phases (
                cycle INTEGER,
                phase TEXT,
                status TEXT,
                PRIMARY KEY (cycle, phase)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.commit()
        self._conn.close()

    def add_adapter(self, record: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO adapters (id, parent_id, cycle, status, failure_prob, payload)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                failure_prob = excluded.failure_prob,
                payload = excluded.payload
            """,
            (
                record["id"],
                record.get("parent_id"),
                record.get("cycle"),
                record.get("status"),
                record.get("failure_prob"),
                json.dumps(record, sort_keys=True),
            ),
        )
        self._conn.commit()

    def set_status(self, adapter_id: str, status: str) -> None:
        self._conn.execute("UPDATE adapters SET status = ? WHERE id = ?", (status, adapter_id))
        self._conn.commit()

    def add_probes(self, probe_id: str, adapter_id: str, cycle: int, path: str) -> None:
        self._conn.execute(
            """
            INSERT INTO probes (id, adapter_id, cycle, path) VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET path = excluded.path
            """,
            (probe_id, adapter_id, cycle, path),
        )
        self._conn.commit()

    def mark_phase(self, cycle: int, phase: str, status: str) -> None:
        self._conn.execute(
            """
            INSERT INTO phases (cycle, phase, status) VALUES (?, ?, ?)
            ON CONFLICT(cycle, phase) DO UPDATE SET status = excluded.status
            """,
            (cycle, phase, status),
        )
        self._conn.commit()
