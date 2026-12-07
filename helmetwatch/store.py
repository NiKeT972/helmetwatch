"""SQLite violation log (one file, no server).

Two tables:

* ``violations``: one row per confirmed violation (one per tracked worker per run), with a snapshot path.
* ``runs``: one row per analysed video or live session (duration, workers counted, violations).

Rows created by ``seed_demo`` have ``demo = 1``; the dashboard labels them and can delete them, so made-up
numbers are never mistaken for real monitoring results. A new connection is opened per call, which keeps
the class safe to use from Gradio's worker threads.
"""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,          -- local time the violation was confirmed (ISO 8601)
    camera      TEXT NOT NULL,
    source      TEXT,                   -- file name or stream (credentials removed)
    kind        TEXT,                   -- video | webcam | stream | demo
    track_id    INTEGER,
    seconds     REAL,                   -- how long NO HELMET had lasted when it was confirmed
    stream_time REAL,                   -- seconds from the start of the video / session
    head_conf   REAL,
    snapshot    TEXT,                   -- path of the annotated JPEG, if saved
    demo        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    camera     TEXT NOT NULL,
    source     TEXT,
    kind       TEXT,
    seconds    REAL,
    frames     INTEGER,
    workers    INTEGER,
    helmet     INTEGER,
    no_helmet  INTEGER,
    unknown    INTEGER,
    violations INTEGER,
    demo       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS violations_ts ON violations(ts);
"""

V_COLS = ("ts", "camera", "source", "kind", "track_id", "seconds", "stream_time", "head_conf", "snapshot", "demo")
R_COLS = ("ts", "camera", "source", "kind", "seconds", "frames", "workers", "helmet", "no_helmet", "unknown",
          "violations", "demo")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as c, c:
            c.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def _insert(self, table: str, cols: tuple, values: dict) -> int:
        row = {k: values.get(k) for k in cols}
        row["demo"] = int(bool(row.get("demo")))
        with closing(self._connect()) as c, c:
            cur = c.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                            [row[k] for k in cols])
            return int(cur.lastrowid)

    def log_violation(self, **values) -> int:
        values.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        return self._insert("violations", V_COLS, values)

    def log_run(self, **values) -> int:
        values.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        return self._insert("runs", R_COLS, values)

    def _frame(self, table: str, include_demo: bool, days: int | None) -> pd.DataFrame:
        where, args = [], []
        if not include_demo:
            where.append("demo = 0")
        if days is not None:
            where.append("ts >= ?")
            args.append((datetime.now() - timedelta(days=days)).isoformat(timespec="seconds"))
        sql = f"SELECT * FROM {table}" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC"
        with closing(self._connect()) as c:
            df = pd.read_sql_query(sql, c, params=args)
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        return df

    def violations(self, include_demo: bool = True, days: int | None = None) -> pd.DataFrame:
        return self._frame("violations", include_demo, days)

    def runs(self, include_demo: bool = True, days: int | None = None) -> pd.DataFrame:
        return self._frame("runs", include_demo, days)

    def count(self, table: str = "violations", demo: bool | None = None) -> int:
        sql = f"SELECT COUNT(*) FROM {table}" + ("" if demo is None else f" WHERE demo = {int(demo)}")
        with closing(self._connect()) as c:
            return int(c.execute(sql).fetchone()[0])

    def delete_demo(self) -> int:
        with closing(self._connect()) as c, c:
            n = c.execute("DELETE FROM violations WHERE demo = 1").rowcount
            n += c.execute("DELETE FROM runs WHERE demo = 1").rowcount
            return n

    def seed_demo(self, days: int = 14, seed: int = 7) -> int:
        """Fill an EMPTY log with made-up, clearly-marked rows so the dashboard can be explored before any
        real video was analysed. Does nothing if the log already has rows. Returns the number of runs added."""
        if self.count("violations") or self.count("runs"):
            return 0
        rng = random.Random(seed)
        cameras = ["demo-gate", "demo-loading-bay", "demo-press-line"]
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        added = 0
        for d in range(days, -1, -1):
            for cam in cameras:
                for _ in range(rng.randint(1, 3)):
                    start = now - timedelta(days=d, hours=rng.randint(0, 10)) + timedelta(minutes=rng.randint(0, 59))
                    if start > datetime.now():
                        continue
                    workers = rng.randint(2, 12)
                    bad = min(workers, rng.choices([0, 0, 1, 1, 2, 3], k=1)[0])
                    unknown = min(workers - bad, rng.randint(0, 1))
                    self.log_run(ts=start.isoformat(timespec="seconds"), camera=cam, source="demo data", kind="demo",
                                 seconds=rng.randint(60, 600), frames=0, workers=workers,
                                 helmet=max(0, workers - bad - unknown), no_helmet=bad, unknown=unknown,
                                 violations=bad, demo=1)
                    for k in range(bad):
                        t = min(start + timedelta(seconds=rng.randint(5, 300)), datetime.now())
                        self.log_violation(ts=t.isoformat(timespec="seconds"), camera=cam, source="demo data",
                                           kind="demo", track_id=k + 1, seconds=round(rng.uniform(2, 9), 1),
                                           stream_time=round((t - start).total_seconds(), 1),
                                           head_conf=round(rng.uniform(0.5, 0.95), 3), snapshot=None, demo=1)
                    added += 1
        return added
