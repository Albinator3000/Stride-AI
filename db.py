import uuid
import os
import datetime as dt
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
import psycopg2.pool

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/stride")

_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def _get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = psycopg2.pool.ThreadedConnectionPool(1, 10, dsn=DATABASE_URL)
    return _pool


@contextmanager
def _conn():
    conn = _get_pool().getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        _get_pool().putconn(conn)


def _cur(conn):
    return conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)


def _column_exists(conn, table: str, column: str) -> bool:
    cur = _cur(conn)
    cur.execute(
        "SELECT 1 FROM information_schema.columns WHERE table_name=%s AND column_name=%s",
        (table, column),
    )
    return cur.fetchone() is not None


def init_db():
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS routes (
                id          TEXT PRIMARY KEY,
                coordinates JSONB NOT NULL,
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
                payload     JSONB,
                created_at  TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            TEXT PRIMARY KEY,
                email         TEXT UNIQUE,
                name          TEXT,
                provider      TEXT NOT NULL,
                provider_sub  TEXT,
                password_hash TEXT,
                created_at    TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS refresh_tokens (
                token       TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL,
                expires_at  TEXT NOT NULL,
                revoked     INTEGER DEFAULT 0
            )
        """)
        for table, column in [("runs", "user_id"), ("events", "user_id")]:
            if not _column_exists(conn, table, column):
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def save_route(coordinates: list) -> str:
    init_db()
    route_id = str(uuid.uuid4())
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            "INSERT INTO routes (id, coordinates, created_at) VALUES (%s, %s, %s)",
            (route_id, psycopg2.extras.Json(coordinates), dt.datetime.now().isoformat()),
        )
    return route_id


def get_recent_route_coords(limit: int = 20) -> list[list]:
    """Return coordinates for the most recent `limit` saved runs (for novelty scoring)."""
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            """SELECT r.coordinates FROM routes r
               JOIN runs u ON u.route_id = r.id
               ORDER BY u.created_at DESC LIMIT %s""",
            (limit,),
        )
        rows = cur.fetchall()
    return [row["coordinates"] for row in rows]


def get_route(route_id: str) -> list | None:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("SELECT coordinates FROM routes WHERE id = %s", (route_id,))
        row = cur.fetchone()
    return row["coordinates"] if row else None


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
    user_id: str | None = None,
) -> str:
    init_db()
    run_id = str(uuid.uuid4())
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            """INSERT INTO runs
               (id, title, start_location, requested_km, actual_km, elevation_m,
                route_id, map_path, created_at, user_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (run_id, title, start_location, requested_km, actual_km, elevation_m,
             route_id, map_path, dt.datetime.now().isoformat(), user_id),
        )
    log_event("run_saved", run_id=run_id, user_id=user_id, payload={"title": title, "actual_km": actual_km})
    return run_id


def get_run_history(limit: int = 20, location: str | None = None, user_id: str | None = None) -> list[dict]:
    init_db()
    clauses, params = [], []
    if user_id:
        clauses.append("user_id = %s")
        params.append(user_id)
    if location:
        clauses.append("start_location LIKE %s")
        params.append(f"%{location}%")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(f"SELECT * FROM runs {where} ORDER BY created_at DESC LIMIT %s", params)
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def log_event(event_type: str, run_id: str | None = None, user_id: str | None = None, payload: dict | None = None):
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            "INSERT INTO events (id, event_type, run_id, user_id, payload, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
            (str(uuid.uuid4()), event_type, run_id, user_id,
             psycopg2.extras.Json(payload) if payload else None,
             dt.datetime.now().isoformat()),
        )


def get_events(event_type: str | None = None, limit: int = 50) -> list[dict]:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        if event_type:
            cur.execute(
                "SELECT * FROM events WHERE event_type = %s ORDER BY created_at DESC LIMIT %s",
                (event_type, limit),
            )
        else:
            cur.execute("SELECT * FROM events ORDER BY created_at DESC LIMIT %s", (limit,))
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def get_analytics(user_id: str | None = None) -> dict:
    """Aggregate stats for the UI dashboard."""
    init_db()
    where = "WHERE user_id = %s" if user_id else ""
    params = (user_id,) if user_id else ()
    with _conn() as conn:
        cur = _cur(conn)

        cur.execute(f"""
            SELECT
                COUNT(*)                       AS total_runs,
                COALESCE(SUM(actual_km), 0)    AS total_km,
                COALESCE(AVG(actual_km), 0)    AS avg_km,
                COALESCE(SUM(elevation_m), 0)  AS total_elevation_m,
                COALESCE(AVG(elevation_m), 0)  AS avg_elevation_m
            FROM runs {where}
        """, params)
        totals = cur.fetchone()

        cur.execute(f"""
            SELECT start_location, COUNT(*) AS count, COALESCE(SUM(actual_km), 0) AS total_km
            FROM runs {where}
            GROUP BY start_location
            ORDER BY count DESC
            LIMIT 5
        """, params)
        top_locations = cur.fetchall()

        cur.execute(f"""
            SELECT
                to_char(created_at::timestamp, 'IYYY-IW') AS week,
                COUNT(*)                                   AS runs,
                COALESCE(SUM(actual_km), 0)               AS total_km
            FROM runs {where}
            GROUP BY week
            ORDER BY week DESC
            LIMIT 8
        """, params)
        by_week = cur.fetchall()

        cur.execute(f"""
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
        """, params)
        distance_buckets = cur.fetchall()

        cur.execute(f"""
            SELECT requested_km, COUNT(*) AS count
            FROM runs {where}
            GROUP BY requested_km
            ORDER BY requested_km
        """, params)
        by_requested_km = cur.fetchall()

    return {
        "totals": dict(totals),
        "top_locations": [dict(r) for r in top_locations],
        "by_week": [dict(r) for r in by_week],
        "distance_distribution": [dict(r) for r in distance_buckets],
        "by_requested_km": [dict(r) for r in by_requested_km],
    }


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def create_user(
    id: str,
    email: str | None,
    name: str | None,
    provider: str,
    provider_sub: str | None = None,
    password_hash: str | None = None,
) -> dict:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            """INSERT INTO users (id, email, name, provider, provider_sub, password_hash, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (id, email, name, provider, provider_sub, password_hash, dt.datetime.now().isoformat()),
        )
    return get_user_by_id(id)


def get_user_by_id(id: str) -> dict | None:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("SELECT * FROM users WHERE id = %s", (id,))
        row = cur.fetchone()
    return dict(row) if row else None


def get_user_by_email(email: str) -> dict | None:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        row = cur.fetchone()
    return dict(row) if row else None


def get_user_by_provider(provider: str, sub: str) -> dict | None:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            "SELECT * FROM users WHERE provider = %s AND provider_sub = %s",
            (provider, sub),
        )
        row = cur.fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Refresh tokens
# ---------------------------------------------------------------------------

def save_refresh_token(token: str, user_id: str, expires_at: str):
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute(
            "INSERT INTO refresh_tokens (token, user_id, expires_at) VALUES (%s, %s, %s)",
            (token, user_id, expires_at),
        )


def get_refresh_token(token: str) -> dict | None:
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("SELECT * FROM refresh_tokens WHERE token = %s", (token,))
        row = cur.fetchone()
    return dict(row) if row else None


def revoke_refresh_token(token: str):
    init_db()
    with _conn() as conn:
        cur = _cur(conn)
        cur.execute("UPDATE refresh_tokens SET revoked = 1 WHERE token = %s", (token,))
