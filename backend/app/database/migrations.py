"""
Tiny, idempotent schema upgrades.

``Base.metadata.create_all`` creates missing tables but never adds columns
to tables that already exist. This adds the few columns introduced after the
first release, so an existing database upgrades itself on startup.

It is deliberately minimal. If the schema keeps growing, move to Alembic.
"""

import logging

from sqlalchemy import inspect, text

logger = logging.getLogger(__name__)

# (table, column, SQL type) - types are portable across PostgreSQL and SQLite
NEW_COLUMNS = [
    ("messages", "citations", "JSON"),
    ("messages", "is_answerable", "BOOLEAN"),
    ("documents", "error_message", "TEXT"),
]


def apply_light_migrations(engine) -> list[str]:
    """Add any missing columns. Returns the columns that were added."""

    added = []
    inspector = inspect(engine)

    with engine.begin() as connection:
        for table, column, sql_type in NEW_COLUMNS:
            if not inspector.has_table(table):
                continue

            existing = {c["name"] for c in inspector.get_columns(table)}

            if column in existing:
                continue

            connection.execute(
                text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
            )
            added.append(f"{table}.{column}")
            logger.info("Added column %s.%s", table, column)

    return added
