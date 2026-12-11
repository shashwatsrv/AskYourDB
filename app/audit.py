"""Audit log for data changes (MakeYourDB).

The log lives in its own database, never in the database being edited:
  - AUDIT_DB_URL (secret or environment variable): any SQLAlchemy URL, for example a
    small Postgres database. Entries then survive restarts and redeploys.
  - otherwise a SQLite file: ASKYOURDB_AUDIT_DB, or askyourdb_audit.db in the OS temp
    directory (ephemeral on Streamlit Community Cloud).

Entries are written BEFORE a change runs (status "started") and completed afterwards,
so a change that cannot be logged is never executed.
"""
import json
import os
import tempfile
from datetime import datetime, timezone

from sqlalchemy import (Column, Integer, MetaData, String, Table, Text, create_engine,
                        inspect, select, text, update)
from sqlalchemy.engine import make_url

AUDIT_TABLE = "askyourdb_audit"

_metadata = MetaData()
audit_table = Table(
    AUDIT_TABLE, _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ts", String(40)),
    Column("session_id", String(64)),
    Column("user_id", String(320)),          # signed-in account (email), NULL without login
    Column("database", Text),                # backend://host/database, never credentials
    Column("kind", String(16)),              # insert | update | delete | undo
    Column("table_name", Text),
    Column("sql", Text),
    Column("expected_rows", Integer),
    Column("rows_affected", Integer),
    Column("old_values", Text),              # JSON before-image (UPDATE / DELETE)
    Column("old_values_truncated", Integer),
    Column("undo_data", Text),               # JSON: what an undo needs (keys, after-image, ...)
    Column("undo_of", Integer),              # for an undo entry: the entry it reverses
    Column("undone_by", Integer),            # for a reversed entry: the undo entry
    Column("status", String(16)),            # started | committed | aborted | rolled_back
    Column("error", Text),
)

_engine = None
_engine_url = None


def default_url() -> str:
    url = os.getenv("AUDIT_DB_URL", "").strip()
    if url:
        return url
    path = os.getenv("ASKYOURDB_AUDIT_DB",
                     os.path.join(tempfile.gettempdir(), "askyourdb_audit.db"))
    return f"sqlite:///{path}"


def configure(url: str | None = None) -> None:
    """Point the log at a database. Called by the UI with the AUDIT_DB_URL secret."""
    global _engine, _engine_url
    url = (url or "").strip() or default_url()
    if url == _engine_url and _engine is not None:
        return
    engine = create_engine(url, pool_pre_ping=True)
    _metadata.create_all(engine, checkfirst=True)
    # older logs: add columns introduced later
    have = {c["name"] for c in inspect(engine).get_columns(AUDIT_TABLE)}
    with engine.begin() as conn:
        for col in audit_table.columns:
            if col.name not in have:
                ctype = col.type.compile(dialect=engine.dialect)
                conn.execute(text(f"ALTER TABLE {AUDIT_TABLE} ADD COLUMN {col.name} {ctype}"))
    _engine, _engine_url = engine, url


def _eng():
    if _engine is None:
        configure()
    return _engine


def is_persistent() -> bool:
    """True when the log is stored somewhere other than the OS temp directory."""
    _eng()
    u = make_url(_engine_url)
    if u.get_backend_name() != "sqlite":
        return True
    return not os.path.abspath(u.database or "").startswith(
        os.path.abspath(tempfile.gettempdir()))


def store_label() -> str:
    _eng()
    u = make_url(_engine_url)
    if u.get_backend_name() == "sqlite":
        return "a local SQLite file" + ("" if is_persistent() else " (temporary)")
    return f"{u.get_backend_name()} database {u.host or ''}/{u.database or ''}"


def db_label(db_url: str) -> str:
    """Host/database only. Never user names or passwords."""
    u = make_url(db_url)
    return f"{u.get_backend_name()}://{u.host or ''}/{u.database or ''}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value):
    return json.dumps(value, default=str) if value is not None else None


def start(session_id, user_id, db_url, kind, table, sql, expected, undo_of=None) -> int:
    with _eng().begin() as conn:
        res = conn.execute(audit_table.insert().values(
            ts=_now(), session_id=session_id, user_id=user_id, database=db_label(db_url),
            kind=kind, table_name=table, sql=sql, expected_rows=expected,
            status="started", undo_of=undo_of))
        return res.inserted_primary_key[0]


def finish(audit_id, status, rows_affected=None, old_rows=None, truncated=False,
           undo_data=None, error=None) -> None:
    with _eng().begin() as conn:
        conn.execute(update(audit_table).where(audit_table.c.id == audit_id).values(
            status=status, rows_affected=rows_affected, old_values=_json(old_rows),
            old_values_truncated=int(truncated), undo_data=_json(undo_data), error=error))


def claim_undo(audit_id, undo_id) -> bool:
    """Mark an entry as being undone. Atomic: False if it was already undone."""
    with _eng().begin() as conn:
        res = conn.execute(update(audit_table)
                           .where(audit_table.c.id == audit_id,
                                  audit_table.c.undone_by.is_(None))
                           .values(undone_by=undo_id))
        return res.rowcount == 1


def release_undo(audit_id, undo_id) -> None:
    """The undo failed: the original entry can be undone again."""
    with _eng().begin() as conn:
        conn.execute(update(audit_table)
                     .where(audit_table.c.id == audit_id, audit_table.c.undone_by == undo_id)
                     .values(undone_by=None))


def get_entry(audit_id) -> dict | None:
    with _eng().connect() as conn:
        row = conn.execute(select(audit_table).where(audit_table.c.id == audit_id)).mappings().first()
        return dict(row) if row else None


def get_log(session_id: str | None = None, user_id: str | None = None,
            limit: int = 20) -> list[dict]:
    """Most recent entries, newest first. With user_id: that account's entries from every
    session. Otherwise with session_id: that session's entries made without a login."""
    q = select(audit_table).order_by(audit_table.c.id.desc()).limit(limit)
    if user_id:
        q = q.where(audit_table.c.user_id == user_id)
    elif session_id:
        q = q.where(audit_table.c.session_id == session_id, audit_table.c.user_id.is_(None))
    with _eng().connect() as conn:
        return [dict(r) for r in conn.execute(q).mappings().all()]
