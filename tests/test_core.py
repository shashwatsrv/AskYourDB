"""Tests for the guard, foreign-key retrieval, writes, undo and the audit log.

No LLM and no ML models are needed. Postgres tests run only when TEST_PG_URL points at
a scratch database, for example:
    docker compose up -d postgres
    $env:TEST_PG_URL = "postgresql://admin:admin@localhost:5432/northwind"
"""
import json
import os
import sqlite3
import uuid

import pytest
import sqlglot
from sqlalchemy import create_engine, text

from app import audit
from app import core
from app.core import (check_columns, execute_write, fk_expand, get_audit_log, get_schema,
                      known_columns, undo_write, validate_sql)

COLS = {
    "orders": {"order_id", "customer_id", "order_date", "ship_country"},
    "customers": {"customer_id", "company_name"},
    "order_details": {"order_id", "product_id", "unit_price", "quantity"},
}


@pytest.fixture(autouse=True)
def audit_db(tmp_path):
    audit.configure(f"sqlite:///{tmp_path / 'audit.db'}")
    yield
    audit._engine.dispose()
    audit._engine = audit._engine_url = None


@pytest.fixture
def sqlite_db(tmp_path):
    path = tmp_path / "data.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE products (name TEXT, price REAL, stock INTEGER)")
    conn.executemany("INSERT INTO products VALUES (?,?,?)",
                     [("Chai", 18.0, 39), ("Chang", 19.0, 17), ("Tofu", 23.25, 35)])
    conn.commit()
    conn.close()
    return f"sqlite:///{path}"


def rows(db_url, sql="SELECT name, price, stock FROM products ORDER BY name"):
    with create_engine(db_url).connect() as conn:
        return [tuple(r) for r in conn.execute(text(sql))]


def cols_of(sql, dialect="postgres"):
    return check_columns(sqlglot.parse_one(sql, dialect=dialect), COLS, dialect)


# --- column-existence check ---
@pytest.mark.parametrize("sql", [
    "SELECT c.company_name, COUNT(*) AS n FROM orders o JOIN customers c "
    "ON o.customer_id = c.customer_id GROUP BY c.company_name ORDER BY n DESC",
    "WITH t AS (SELECT customer_id, COUNT(*) AS cnt FROM orders GROUP BY customer_id) "
    "SELECT customer_id, cnt FROM t",
    "SELECT EXTRACT(YEAR FROM order_date) AS y FROM orders WHERE order_date > CURRENT_DATE",
    "SELECT column_name FROM information_schema.columns WHERE table_name = 'orders'",
    "SELECT * FROM orders o WHERE EXISTS (SELECT 1 FROM order_details d "
    "WHERE d.order_id = o.order_id AND quantity > 5)",
    "SELECT x FROM generate_series(1, 3) AS g(x)",
    "SELECT s.total FROM (SELECT SUM(quantity) AS total FROM order_details) s",
    "UPDATE orders SET ship_country = 'UK' WHERE order_id = 1",
    "INSERT INTO customers (customer_id, company_name) VALUES ('X', 'Y')",
    "SELECT ctid, * FROM orders",
])
def test_columns_valid(sql):
    assert cols_of(sql) == []


@pytest.mark.parametrize("sql,bad", [
    ("SELECT o.ordr_date FROM orders o", ["o.ordr_date"]),
    ("SELECT revenue FROM orders", ["revenue"]),
    ("UPDATE orders SET shipcountry = 'UK' WHERE order_id = 1", ["shipcountry"]),
    ("INSERT INTO customers (customer_id, company) VALUES (1, 'x')", ["customers.company"]),
    ("SELECT c.order_date FROM customers c JOIN orders o ON o.customer_id = c.customer_id",
     ["c.order_date"]),
])
def test_columns_invalid(sql, bad):
    assert cols_of(sql) == bad


def test_columns_case_insensitive_and_sqlite_quoted_strings():
    assert cols_of('SELECT "Order_ID" FROM orders') == []
    # SQLite treats an unknown "double-quoted" name as a string literal
    assert cols_of('SELECT * FROM orders WHERE ship_country = "UK"', "sqlite") == []


def test_validate_sql_reports_unknown_columns():
    v = validate_sql("SELECT price FROM orders", set(COLS), columns=COLS)
    assert not v["valid"] and v["error"] == "Unknown columns: price"
    assert validate_sql("SELECT price FROM orders", set(COLS))["valid"]  # no map, no check


def test_table_function_is_not_an_unknown_table():
    assert validate_sql("SELECT * FROM generate_series(1, 3)", set(COLS))["valid"]


# --- foreign-key-aware retrieval ---
def chunk(table, *refs):
    return {"table": table, "text": table, "columns": [],
            "fks": [{"columns": ["x"], "ref_table": r, "ref_columns": ["x"], "ondelete": ""}
                    for r in refs]}


NORTHWIND = [
    chunk("orders", "customers", "employees", "shippers"),
    chunk("order_details", "orders", "products"),
    chunk("products", "categories", "suppliers"),
    chunk("customers"), chunk("employees"), chunk("shippers"), chunk("categories"),
    chunk("suppliers"), chunk("region"), chunk("territories", "region"),
    chunk("employee_territories", "employees", "territories"),
]


def test_fk_expand_adds_junction_table():
    out = fk_expand(["orders", "products", "region"], NORTHWIND, top_k=2)
    assert out[:2] == ["orders", "products"]
    assert out[2] == "order_details"            # the join path comes first


def test_fk_expand_connects_distant_tables_and_caps():
    out = fk_expand(["orders", "region"], NORTHWIND, top_k=2, max_extra=10)
    for t in ("employees", "employee_territories", "territories"):
        assert t in out
    assert len(fk_expand(["orders", "region"], NORTHWIND, top_k=2, max_extra=2)) == 4


def test_fk_expand_without_fks_is_identity():
    plain = [chunk("a"), chunk("b"), chunk("c")]
    assert fk_expand(["c", "a", "b"], plain, top_k=2) == ["c", "a"]


# --- writes and undo on SQLite (uploaded files have no primary key: rowid is the key) ---
def test_update_and_undo(sqlite_db):
    sid = "s1"
    r = execute_write(sqlite_db, "UPDATE products SET price = price * 2 WHERE stock > 20",
                      2, session_id=sid)
    assert r["ok"] and r["undoable"] and r["rows_affected"] == 2
    assert rows(sqlite_db)[0] == ("Chai", 36.0, 39)
    u = undo_write(sqlite_db, r["audit_id"], session_id=sid)
    assert u["ok"], u
    assert rows(sqlite_db) == [("Chai", 18.0, 39), ("Chang", 19.0, 17), ("Tofu", 23.25, 35)]
    log = get_audit_log(session_id=sid)
    assert log[0]["kind"] == "undo" and log[0]["undo_of"] == r["audit_id"]
    assert log[1]["undone_by"] == u["audit_id"]
    # no second undo
    assert undo_write(sqlite_db, r["audit_id"], session_id=sid)["status"] == "refused"


def test_delete_and_undo(sqlite_db):
    before = rows(sqlite_db)
    r = execute_write(sqlite_db, "DELETE FROM products WHERE name <> 'Chai'", 2, session_id="s")
    assert r["ok"] and rows(sqlite_db) == [("Chai", 18.0, 39)]
    assert undo_write(sqlite_db, r["audit_id"], session_id="s")["ok"]
    assert rows(sqlite_db) == before


def test_insert_and_undo(sqlite_db):
    r = execute_write(sqlite_db, "INSERT INTO products (name, price, stock) VALUES "
                                 "('Ikura', 31.0, 31), ('Konbu', 6.0, 24)", 2, session_id="s")
    assert r["ok"] and r["undoable"] and len(rows(sqlite_db)) == 5
    assert undo_write(sqlite_db, r["audit_id"], session_id="s")["ok"]
    assert [n for n, *_ in rows(sqlite_db)] == ["Chai", "Chang", "Tofu"]


def test_undo_refuses_when_row_changed_since(sqlite_db):
    r = execute_write(sqlite_db, "UPDATE products SET price = 1 WHERE name = 'Chai'", 1, session_id="s")
    later = execute_write(sqlite_db, "UPDATE products SET price = 2 WHERE name = 'Chai'", 1, session_id="s")
    u = undo_write(sqlite_db, r["audit_id"], session_id="s")
    assert u["status"] == "aborted" and "changed again" in u["error"]
    assert rows(sqlite_db)[0] == ("Chai", 2.0, 39)
    # the failed undo released the entry: undo the later change, then the first one
    assert undo_write(sqlite_db, later["audit_id"], session_id="s")["ok"]
    assert undo_write(sqlite_db, r["audit_id"], session_id="s")["ok"]
    assert rows(sqlite_db)[0] == ("Chai", 18.0, 39)


def test_undo_refuses_when_inserted_row_edited(sqlite_db):
    r = execute_write(sqlite_db, "INSERT INTO products (name, price, stock) VALUES ('Ikura', 31, 31)",
                      1, session_id="s")
    execute_write(sqlite_db, "UPDATE products SET stock = 0 WHERE name = 'Ikura'", 1, session_id="s")
    assert undo_write(sqlite_db, r["audit_id"], session_id="s")["status"] == "aborted"
    assert len(rows(sqlite_db)) == 4


def test_undo_only_by_owner_and_on_same_database(sqlite_db, tmp_path):
    r = execute_write(sqlite_db, "DELETE FROM products WHERE name = 'Chai'", 1,
                      session_id="s", user_id="ana@example.com")
    assert undo_write(sqlite_db, r["audit_id"], session_id="s")["status"] == "refused"
    assert undo_write(sqlite_db, r["audit_id"], user_id="bo@example.com")["status"] == "refused"
    other = f"sqlite:///{tmp_path / 'other.db'}"
    assert undo_write(other, r["audit_id"], user_id="ana@example.com")["status"] == "refused"
    # the owner, from a new session
    assert undo_write(sqlite_db, r["audit_id"], session_id="new", user_id="ana@example.com")["ok"]


def test_log_by_account_spans_sessions(sqlite_db):
    execute_write(sqlite_db, "DELETE FROM products WHERE name = 'Chai'", 1, session_id="a", user_id="u")
    execute_write(sqlite_db, "DELETE FROM products WHERE name = 'Tofu'", 1, session_id="b", user_id="u")
    execute_write(sqlite_db, "DELETE FROM products WHERE name = 'Chang'", 1, session_id="b")
    assert len(get_audit_log(user_id="u")) == 2
    assert len(get_audit_log(session_id="b")) == 1     # only the anonymous one


def test_write_refused_for_unknown_column(sqlite_db):
    r = execute_write(sqlite_db, "UPDATE products SET cost = 1 WHERE name = 'Chai'", 1)
    assert r["status"] == "refused" and "cost" in r["error"]


def test_large_write_runs_but_is_not_undoable(sqlite_db, monkeypatch):
    monkeypatch.setattr(core, "AUDIT_OLD_ROWS_MAX", 2)
    r = execute_write(sqlite_db, "UPDATE products SET stock = 0 WHERE 1 = 1", 3)
    assert r["ok"] and not r["undoable"]
    entry = audit.get_entry(r["audit_id"])
    assert entry["old_values_truncated"] == 1
    assert "More than 2 rows" in json.loads(entry["undo_data"])["blocked"]


def test_audit_table_is_hidden_from_the_schema(tmp_path):
    url = f"sqlite:///{tmp_path / 'same.db'}"
    audit.configure(url)     # log stored in the edited database itself
    sqlite3.connect(tmp_path / "same.db").execute("CREATE TABLE t (a INTEGER)").connection.commit()
    assert [c["table"] for c in get_schema(create_engine(url))] == ["t"]
    assert execute_write(url, f"DELETE FROM {audit.AUDIT_TABLE}", 0)["status"] == "refused"


def test_old_audit_table_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE {audit.AUDIT_TABLE} (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                 " ts TEXT, session_id TEXT, status TEXT)")
    conn.commit()
    conn.close()
    audit.configure(f"sqlite:///{path}")
    aid = audit.start("s", "u", "sqlite:///x.db", "delete", "t", "DELETE FROM t", 0)
    assert audit.get_entry(aid)["user_id"] == "u"


# --- Postgres (optional) ---
PG = os.getenv("TEST_PG_URL")
pg = pytest.mark.skipif(not PG, reason="set TEST_PG_URL to run Postgres tests")


@pytest.fixture
def pg_tables():
    s = "t" + uuid.uuid4().hex[:8]
    eng = create_engine(PG)
    with eng.begin() as c:
        c.execute(text(f"CREATE TABLE {s}_cat (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        c.execute(text(f"CREATE TABLE {s}_item (id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
                       f" cat_id INTEGER REFERENCES {s}_cat(id) ON DELETE CASCADE,"
                       f" price NUMERIC(10,2), added DATE DEFAULT CURRENT_DATE)"))
        c.execute(text(f"INSERT INTO {s}_cat VALUES (1, 'a'), (2, 'b')"))
        c.execute(text(f"INSERT INTO {s}_item (cat_id, price) VALUES (1, 9.50), (1, 3.25), (2, 1.00)"))
    yield s
    with eng.begin() as c:
        c.execute(text(f"DROP TABLE {s}_item, {s}_cat"))


@pg
def test_pg_update_insert_delete_undo(pg_tables):
    s = pg_tables
    q = f"SELECT id, cat_id, price FROM {s}_item ORDER BY id"
    before = rows(PG, q)
    r = execute_write(PG, f"UPDATE {s}_item SET price = price + 1 WHERE cat_id = 1", 2, session_id="p")
    assert r["ok"] and r["undoable"]
    assert undo_write(PG, r["audit_id"], session_id="p")["ok"]
    assert rows(PG, q) == before

    r = execute_write(PG, f"INSERT INTO {s}_item (cat_id, price) VALUES (2, 4.00)", 1, session_id="p")
    assert r["ok"] and r["undoable"]
    assert undo_write(PG, r["audit_id"], session_id="p")["ok"]
    assert rows(PG, q) == before

    # identity column (GENERATED ALWAYS): rows come back with their old ids
    r = execute_write(PG, f"DELETE FROM {s}_item WHERE price < 5", 2, session_id="p")
    assert r["ok"] and r["undoable"]
    assert undo_write(PG, r["audit_id"], session_id="p")["ok"]
    assert rows(PG, q) == before


@pg
def test_pg_cascading_delete_is_not_undoable(pg_tables):
    s = pg_tables
    r = execute_write(PG, f"DELETE FROM {s}_cat WHERE id = 2", 1, session_id="p")
    assert r["ok"] and not r["undoable"]
    assert "ON DELETE CASCADE" in json.loads(audit.get_entry(r["audit_id"])["undo_data"])["blocked"]


@pg
def test_pg_fk_retrieval_on_real_schema(pg_tables):
    chunks = get_schema(create_engine(PG))
    s = pg_tables
    item = next(c for c in chunks if c["table"] == f"{s}_item")
    assert item["fks"][0]["ref_table"] == f"{s}_cat" and item["fks"][0]["ondelete"] == "CASCADE"
    assert "foreign keys: cat_id ->" in item["fk_text"]
    assert f"{s}_cat" in known_columns(chunks)


# --- run_query: one repair attempt for an unknown column (stub LLM, no models) ---
class _StubLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = self
        self.completions = self

    def create(self, model, messages):
        self.calls.append(messages)
        msg = type("M", (), {"content": self.replies.pop(0)})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


def test_run_query_repairs_unknown_column(sqlite_db, monkeypatch):
    stub = _StubLLM(["SELECT name, cost FROM products", "SELECT name, price FROM products"])
    monkeypatch.setattr(core, "OpenAI", lambda **kw: stub)
    monkeypatch.setattr(core, "classify_intent",
                        lambda q: {"intent": "filter", "score": 0.5, "hint": ""})
    monkeypatch.setattr(core, "retrieve_schema",
                        lambda q, chunks, top_k=6, field="text":
                        "Relevant tables:\n- " + chunks[0]["text"])
    out = core.run_query("prices", sqlite_db, api_key="x")
    assert out["error"] is None and out["repaired"] and len(out["rows"]) == 3
    assert "Unknown columns: cost" in stub.calls[1][-1]["content"]


def test_run_query_reports_column_error_if_repair_fails(sqlite_db, monkeypatch):
    stub = _StubLLM(["SELECT cost FROM products", "SELECT cost FROM products"])
    monkeypatch.setattr(core, "OpenAI", lambda **kw: stub)
    monkeypatch.setattr(core, "classify_intent",
                        lambda q: {"intent": "filter", "score": 0.5, "hint": ""})
    monkeypatch.setattr(core, "retrieve_schema", lambda q, chunks, top_k=6, field="text": "")
    out = core.run_query("prices", sqlite_db, api_key="x")
    assert out["error"] == "Unknown columns: cost" and not out["rows"]
