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

ADMIN_OWNER = "admin"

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
            # Who planned the run ("admin", "family", ...). Runs saved before
            # access keys existed belong to the admin (the app's owner).
            if not _column_exists(cur, "runs", "owner"):
                cur.execute("ALTER TABLE runs ADD COLUMN owner TEXT")
            cur.execute(_q("UPDATE runs SET owner = %s WHERE owner IS NULL"), (ADMIN_OWNER,))
        _initialized = True


def _column_exists(cur, table: str, column: str) -> bool:
    if IS_PG:
        cur.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_name = %s AND column_name = %s",
            (table, column),
        )
        return cur.fetchone() is not None
    cur.execute(f"PRAGMA table_info({table})")
    return any(row["name"] == column for row in cur.fetchall())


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


def get_recent_route_coords(limit: int = 20, owner: str = ADMIN_OWNER) -> list[list]:
    """Coordinates of `owner`'s most recent `limit` runs (for novelty scoring)."""
    init_db()
    with _cursor() as cur:
        cur.execute(
            _q("""SELECT r.coordinates FROM routes r
                  JOIN runs u ON u.route_id = r.id
                  WHERE u.owner = %s
                  ORDER BY u.created_at DESC LIMIT %s"""),
            (owner, limit),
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
    owner: str = ADMIN_OWNER,
) -> str:
    init_db()
    run_id = str(uuid.uuid4())
    with _cursor() as cur:
        cur.execute(
            _q("""INSERT INTO runs
                  (id, title, start_location, requested_km, actual_km, elevation_m,
                   route_id, map_path, created_at, owner)
                  VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"""),
            (run_id, title, start_location, requested_km, actual_km, elevation_m,
             route_id, map_path, dt.datetime.now().isoformat(), owner),
        )
    log_event("run_saved", run_id=run_id, payload={"title": title, "actual_km": actual_km, "owner": owner})
    return run_id


def _owner_where(owner: str | None) -> tuple[str, tuple]:
    """WHERE clause for one owner's runs; owner=None means everyone's."""
    return ("WHERE owner = %s", (owner,)) if owner else ("", ())


def get_run_history(limit: int = 20, location: str | None = None, owner: str | None = ADMIN_OWNER) -> list[dict]:
    init_db()
    clauses, params = [], []
    if owner:
        clauses.append("owner = %s")
        params.append(owner)
    if location:
        clauses.append("start_location LIKE %s")
        params.append(f"%{location}%")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with _cursor() as cur:
        cur.execute(
            _q(f"SELECT * FROM runs {where} ORDER BY created_at DESC LIMIT %s"),
            (*params, limit),
        )
        rows = cur.fetchall()
    return [dict(r) for r in rows]


def count_runs_today(owner: str) -> int:
    """Runs `owner` has planned since local midnight (for the daily route cap)."""
    init_db()
    midnight = dt.datetime.combine(dt.date.today(), dt.time.min).isoformat()
    with _cursor() as cur:
        cur.execute(
            _q("SELECT COUNT(*) AS n FROM runs WHERE owner = %s AND created_at >= %s"),
            (owner, midnight),
        )
        return int(cur.fetchone()["n"])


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

def get_analytics(owner: str | None = ADMIN_OWNER) -> dict:
    """Aggregate stats for the UI dashboard; owner=None aggregates everyone."""
    init_db()
    where, params = _owner_where(owner)
    week_expr = (
        "to_char(created_at::timestamp, 'IYYY-\"W\"IW')" if IS_PG
        else "strftime('%Y-W%W', created_at)"
    )
    with _cursor() as cur:
        cur.execute(_q(f"""
            SELECT
                COUNT(*)                       AS total_runs,
                COALESCE(SUM(actual_km), 0)    AS total_km,
                COALESCE(AVG(actual_km), 0)    AS avg_km,
                COALESCE(SUM(elevation_m), 0)  AS total_elevation_m,
                COALESCE(AVG(elevation_m), 0)  AS avg_elevation_m
            FROM runs {where}
        """), params)
        totals = cur.fetchone()

        cur.execute(_q(f"""
            SELECT start_location, COUNT(*) AS count, COALESCE(SUM(actual_km), 0) AS total_km
            FROM runs {where}
            GROUP BY start_location
            ORDER BY count DESC
            LIMIT 5
        """), params)
        top_locations = cur.fetchall()

        cur.execute(_q(f"""
            SELECT
                {week_expr}                    AS week,
                COUNT(*)                       AS runs,
                COALESCE(SUM(actual_km), 0)    AS total_km
            FROM runs {where}
            GROUP BY week
            ORDER BY week DESC
            LIMIT 8
        """), params)
        by_week = cur.fetchall()

        cur.execute(_q(f"""
            SELECT
                CASE
                    WHEN actual_km < 5  THEN 'under 5km'
                    WHEN actual_km < 10 THEN '5–10km'
                    WHEN actual_km < 15 THEN '10–15km'
                    WHEN actual_km < 21 THEN '15–21km'
                    ELSE '21km+'
                END AS bucket,
                COUNT(*) AS count
            FROM runs {where}
            GROUP BY bucket
            ORDER BY MIN(actual_km)
        """), params)
        distance_buckets = cur.fetchall()

        cur.execute(_q(f"""
            SELECT requested_km, COUNT(*) AS count
            FROM runs {where}
            GROUP BY requested_km
            ORDER BY requested_km
        """), params)
        by_requested_km = cur.fetchall()

    return {
        "totals": dict(totals),
        "top_locations": [dict(r) for r in top_locations],
        "by_week": [dict(r) for r in by_week],
        "distance_distribution": [dict(r) for r in distance_buckets],
        "by_requested_km": [dict(r) for r in by_requested_km],
    }
