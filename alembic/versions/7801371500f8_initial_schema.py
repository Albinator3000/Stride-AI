"""initial_schema

Revision ID: 7801371500f8
Revises: 
Create Date: 2026-04-27 01:01:45.585997

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7801371500f8'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS routes (
            id          TEXT PRIMARY KEY,
            coordinates JSONB NOT NULL,
            created_at  TEXT NOT NULL
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id              TEXT PRIMARY KEY,
            title           TEXT NOT NULL,
            start_location  TEXT NOT NULL,
            requested_km    REAL NOT NULL,
            actual_km       REAL NOT NULL,
            elevation_m     REAL NOT NULL,
            route_id        TEXT,
            map_path        TEXT,
            created_at      TEXT NOT NULL,
            user_id         TEXT
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id          TEXT PRIMARY KEY,
            event_type  TEXT NOT NULL,
            run_id      TEXT,
            user_id     TEXT,
            payload     JSONB,
            created_at  TEXT NOT NULL
        )
    """)
    op.execute("""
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
    op.execute("""
        CREATE TABLE IF NOT EXISTS refresh_tokens (
            token       TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            expires_at  TEXT NOT NULL,
            revoked     INTEGER DEFAULT 0
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS refresh_tokens")
    op.execute("DROP TABLE IF EXISTS users")
    op.execute("DROP TABLE IF EXISTS events")
    op.execute("DROP TABLE IF EXISTS runs")
    op.execute("DROP TABLE IF EXISTS routes")
