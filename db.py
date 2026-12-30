"""
Storage layer.

Uses SQLite locally (runs/routes.db). If DATABASE_URL is set (e.g. a free Neon
Postgres when deployed), uses Postgres instead — free hosts wipe local disk on
restart, so SQLite there would lose your run history.

Queries are written once with %s placeholders; _q() converts them for SQLite.
"""
import sqlite3
import json
import uuid
import os
import threading
import datetime as dt
from contextlib import contextmanager

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DB_PATH = os.getenv("DB_PATH", "runs/routes.db")
IS_PG = bool(DATABASE_URL)

_init_lock = threading.Lock()
_initialized = False


@contextmanager
def _cursor():
    if IS_PG:
        import psycopg2
        import psycopg2.extras
        con = psycopg2.connect(DATABASE_URL)
        cur = con.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    else:
        os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        cur = con.cursor()
    try:
        yield cur
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _q(sql: str) -> str:
    return sql if IS_PG else sql.replace("%s", "?")


def init_db():
    """Create tables once per process."""
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        with _cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS routes (
                    id          TEXT PRIMARY KEY,
                    coordinates TEXT NOT NULL,
                    created_at  TEXT NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id              TEXT PRIMARY KEY,
                    title           TEXT NOT NULL,
                    start_location  TEXT NOT NULL,
                    requested_km    REAL NOT NULL,
                    actual_km       REAL NOT NULL,
                    elevation_m     REAL NOT NULL,
                    route_id        TEXT,
                    map_path        TEXT,
                    created_at      TEXT NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id          TEXT PRIMARY KEY,
                    event_type  TEXT NOT NULL,
                    run_id      TEXT,
                    payload     TEXT,
                    created_at  TEXT NOT NULL
                )
            """)
        _initialized = True


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def save_route(coordinates: list) -> str:
    init_db()
    route_id = str(uuid.uuid4())
    with _cursor() as cur:
        cur.execute(
            _q("INSERT INTO routes (id, coordinates, created_at) VALUES (%s, %s, %s)"),
            (route_id, json.dumps(coordinates), dt.datetime.now().isoformat()),
        )
    return route_id


def get_recent_route_coords(limit: int = 20) -> list[list]:
    """Return coordinates for the most recent `limit` saved runs (for novelty scoring)."""
    init_db()
    with _cursor() as cur:
        cur.execute(
            _q("""SELECT r.coordinates FROM routes r
                  JOIN runs u ON u.route_id = r.id
                  ORDER BY u.created_at DESC LIMIT %s"""),
            (limit,),
        )
        rows = cur.fetchall()
    return [json.loads(row["coordinates"]) for row in rows]


def get_route(route_id: str) -> list | None:
    init_db()
    with _cursor() as cur:
        cur.execute(_q("SELECT coordinates FROM routes WHERE id = %s"), (route_id,))
        row = cur.fetchone()
    return json.loads(row["coordinates"]) if row else None


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def save_run(
    title: str,
    start_location: str,
    requested_km: float,
    actual_km: float,
    elevation_m: float,
    route_id: str | None = None,
    map_path: str | None = None,
) -> str:
    init_db()
    run_id = str(uuid.uuid4())
    with _cursor() as cur:
        cur.execute(
            _q("""INSERT INTO runs
                  (id, title, start_location, requested_km, actual_km, elevation_m,
                   route_id, map_path, created_at)
                  VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"""),
            (run_id, title, start_location, requested_km, actual_km, elevation_m,
             route_id, map_path, dt.datetime.now().isoformat()),
        )
    log_event("run_saved", run_id=run_id, payload={"title": title, "actual_km": actual_km})
    return run_id


def get_run_history(limit: int = 20, location: str | None = None) -> list[dict]:
    init_db()
    with _cursor() as cur:
        if location:
            cur.execute(
                _q("SELECT * FROM runs WHERE start_location LIKE %s ORDER BY created_at DESC LIMIT %s"),
                (f"%{location}%", limit),
            )
        else:
            cur.execute(_q("SELECT * FROM runs ORDER BY created_at DESC LIMIT %s"), (limit,))
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def log_event(event_type: str, run_id: str | None = None, payload: dict | None = None):
    init_db()
    with _cursor() as cur:
        cur.execute(
            _q("INSERT INTO events (id, event_type, run_id, payload, created_at) VALUES (%s, %s, %s, %s, %s)"),
            (str(uuid.uuid4()), event_type, run_id,
             json.dumps(payload) if payload else None,
             dt.datetime.now().isoformat()),
        )


def get_events(event_type: str | None = None, limit: int = 50) -> list[dict]:
    init_db()
    with _cursor() as cur:
        if event_type:
            cur.execute(
                _q("SELECT * FROM events WHERE event_type = %s ORDER BY created_at DESC LIMIT %s"),
                (event_type, limit),
            )
        else:
            cur.execute(_q("SELECT * FROM events ORDER BY created_at DESC LIMIT %s"), (limit,))
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def get_analytics() -> dict:
    """Aggregate stats for the UI dashboard."""
    init_db()
    week_expr = (
        "to_char(created_at::timestamp, 'IYYY-\"W\"IW')" if IS_PG
        else "strftime('%Y-W%W', created_at)"
    )
    with _cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*)                       AS total_runs,
                COALESCE(SUM(actual_km), 0)    AS total_km,
                COALESCE(AVG(actual_km), 0)    AS avg_km,
                COALESCE(SUM(elevation_m), 0)  AS total_elevation_m,
                COALESCE(AVG(elevation_m), 0)  AS avg_elevation_m
            FROM runs
        """)
        totals = cur.fetchone()

        cur.execute("""
            SELECT start_location, COUNT(*) AS count, COALESCE(SUM(actual_km), 0) AS total_km
            FROM runs
            GROUP BY start_location
            ORDER BY count DESC
            LIMIT 5
        """)
        top_locations = cur.fetchall()

        cur.execute(f"""
            SELECT
                {week_expr}                    AS week,
                COUNT(*)                       AS runs,
                COALESCE(SUM(actual_km), 0)    AS total_km
            FROM runs
            GROUP BY week
            ORDER BY week DESC
            LIMIT 8
        """)
        by_week = cur.fetchall()

        cur.execute("""
            SELECT
                CASE
                    WHEN actual_km < 5  THEN 'under 5km'
                    WHEN actual_km < 10 THEN '5–10km'
                    WHEN actual_km < 15 THEN '10–15km'
                    WHEN actual_km < 21 THEN '15–21km'
                    ELSE '21km+'
                END AS bucket,
                COUNT(*) AS count
            FROM runs
            GROUP BY bucket
            ORDER BY MIN(actual_km)
        """)
        distance_buckets = cur.fetchall()

        cur.execute("""
            SELECT requested_km, COUNT(*) AS count
            FROM runs
            GROUP BY requested_km
            ORDER BY requested_km
        """)
        by_requested_km = cur.fetchall()

    return {
        "totals": dict(totals),
        "top_locations": [dict(r) for r in top_locations],
        "by_week": [dict(r) for r in by_week],
        "distance_distribution": [dict(r) for r in distance_buckets],
        "by_requested_km": [dict(r) for r in by_requested_km],
    }
