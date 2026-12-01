"""Existing databases pick up the new columns on startup."""

from sqlalchemy import create_engine, inspect, text

from app.database.migrations import apply_light_migrations


def old_schema(engine):
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER,"
            " role VARCHAR(20), content TEXT, created_at DATETIME)"
        ))
        connection.execute(text(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, filename VARCHAR(255),"
            " status VARCHAR(30))"
        ))
        connection.execute(text(
            "INSERT INTO messages (conversation_id, role, content) VALUES (1, 'user', 'kept')"
        ))


def columns(engine, table):
    return {c["name"] for c in inspect(engine).get_columns(table)}


def test_adds_missing_columns_and_keeps_existing_rows(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    old_schema(engine)

    added = apply_light_migrations(engine)

    assert set(added) == {
        "messages.citations", "messages.is_answerable", "documents.error_message",
    }
    assert {"citations", "is_answerable"} <= columns(engine, "messages")
    assert "error_message" in columns(engine, "documents")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT content FROM messages")).scalar() == "kept"


def test_is_idempotent(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    old_schema(engine)

    apply_light_migrations(engine)

    assert apply_light_migrations(engine) == []


def test_ignores_tables_that_do_not_exist_yet(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    assert apply_light_migrations(engine) == []
