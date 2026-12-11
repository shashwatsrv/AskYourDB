from openai import OpenAI
from sqlalchemy import create_engine, text, inspect
import sqlglot
import os
import re
import numpy as np
import sqlite3
import pandas as pd
import tempfile
import json
from functools import lru_cache
from app import audit

# --- Models (loaded on first use, once per process) ---
@lru_cache(maxsize=1)
def _embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')


@lru_cache(maxsize=1)
def _intent_classifier():
    from transformers import pipeline as hf_pipeline
    return hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

INTENT_LABELS = ["aggregation", "filter", "join", "ambiguous"]
INTENT_HINTS = {
    "aggregation": "Use GROUP BY, COUNT, SUM, AVG, or other aggregate functions.",
    "filter": "Use WHERE clause to filter rows based on conditions.",
    "join": "Use JOIN to combine data from multiple tables.",
    "ambiguous": "The question may be vague. Make the most reasonable assumption and still return a SQL query. Never ask for clarification.",
}

# Statement kinds the guard understands. Anything else (DROP, ALTER, CREATE,
# TRUNCATE, GRANT, COPY, EXPLAIN, ...) is rejected: the guard is an allowlist.
WRITE_KINDS = {"insert", "update", "delete"}

# --- Schema ---
def _write_col_def(c, pk_cols) -> str:
    """Column description for write mode: flags what an INSERT must supply."""
    notes = []
    if c["name"] in pk_cols:
        notes.append("primary key")
    if c.get("computed"):
        notes.append("generated, never set it")
    elif c.get("identity") or c.get("autoincrement") is True or c.get("default") is not None:
        notes.append("auto-filled if omitted")
    elif not c.get("nullable", True):
        notes.append("REQUIRED on INSERT, no default")
    extra = f", {', '.join(notes)}" if notes else ""
    return f"{c['name']} ({c['type']}{extra})"


def get_schema(engine) -> list[dict]:
    """One chunk per table: prompt text, column names, primary key and foreign keys.
    The audit table is never listed, so it can be neither queried nor edited."""
    inspector = inspect(engine)
    chunks = []
    for table in inspector.get_table_names():
        if table.lower() == audit.AUDIT_TABLE:
            continue
        columns = inspector.get_columns(table)
        try:
            pk = list(inspector.get_pk_constraint(table).get("constrained_columns") or [])
        except Exception:
            pk = []
        try:
            fks = [{"columns": fk["constrained_columns"], "ref_table": fk["referred_table"],
                    "ref_columns": fk["referred_columns"],
                    "ondelete": ((fk.get("options") or {}).get("ondelete") or "").upper()}
                   for fk in inspector.get_foreign_keys(table) if fk.get("referred_table")]
        except Exception:
            fks = []
        col_defs = ", ".join(f"{c['name']} ({c['type']})" for c in columns)
        write_defs = ", ".join(_write_col_def(c, set(pk)) for c in columns)
        fk_text = ""
        if fks:
            fk_text = "; foreign keys: " + ", ".join(
                f"{', '.join(fk['columns'])} -> {fk['ref_table']}.{', '.join(fk['ref_columns'])}"
                for fk in fks)
        chunks.append({
            "table": table,
            "text": f"Table {table} has columns: {col_defs}",
            "write_text": f"Table {table} has columns: {write_defs}",
            "fk_text": fk_text,
            "columns": [c["name"] for c in columns],
            "computed": [c["name"] for c in columns if c.get("computed")],
            "identity_always": [c["name"] for c in columns
                                if (c.get("identity") or {}).get("always")],
            "pk": pk,
            "fks": fks,
        })
    return chunks


def known_columns(chunks: list[dict]) -> dict[str, set[str]]:
    """{table: {column, ...}}, all lower case, for the column-existence check."""
    return {c["table"].lower(): {n.lower() for n in c.get("columns", [])} for c in chunks}


# --- RAG ---
FK_EXPAND_MAX = 4      # tables added on top of top_k by foreign-key expansion
FK_CONNECT_TOP = 3     # the best-ranked tables that expansion tries to connect
FK_MAX_HOPS = 4        # longest join path considered between two of them


def fk_expand(ranked: list[str], chunks: list[dict], top_k: int,
              max_extra: int = FK_EXPAND_MAX) -> list[str]:
    """Foreign-key-aware retrieval. Takes the top_k tables by similarity, then adds
    1. the tables on the shortest join path between the best-ranked ones (junction
       tables such as order_details between orders and products),
    2. the tables the best-ranked ones reference (lookups such as customers or products),
    at most max_extra of them. Tables without foreign keys are returned unchanged."""
    selected = list(ranked[:top_k])
    names = {c["table"].lower(): c["table"] for c in chunks}
    graph: dict[str, set[str]] = {t: set() for t in names}
    parents: dict[str, list[str]] = {t: [] for t in names}
    for c in chunks:
        a = c["table"].lower()
        for fk in c.get("fks", []):
            b = fk["ref_table"].lower()
            if b in graph and b != a:
                graph[a].add(b)
                graph[b].add(a)
                if b not in parents[a]:
                    parents[a].append(b)

    def shortest_path(src, dst):
        prev, frontier = {src: None}, [src]
        for _ in range(FK_MAX_HOPS):
            nxt = []
            for node in frontier:
                for nb in sorted(graph[node]):
                    if nb not in prev:
                        prev[nb] = node
                        nxt.append(nb)
            if dst in prev:
                path, node = [], dst
                while node is not None:
                    path.append(node)
                    node = prev[node]
                return path[::-1]
            frontier = nxt
        return None

    chosen = {t.lower() for t in selected}
    extra: list[str] = []

    def add(t):
        if t not in chosen and len(extra) < max_extra:
            chosen.add(t)
            extra.append(t)

    # join paths between any two retrieved tables, shortest first, then by rank
    ranked_sel = [t.lower() for t in selected if t.lower() in graph]
    paths = []
    for i, a in enumerate(ranked_sel):
        for j in range(i + 1, len(ranked_sel)):
            b = ranked_sel[j]
            if b in graph[a]:
                continue
            path = shortest_path(a, b)
            if path:
                paths.append((len(path), i + j, path[1:-1]))
    for _, _, inner in sorted(paths, key=lambda p: (p[0], p[1])):
        if all(n in chosen for n in inner) or len(extra) + sum(n not in chosen for n in inner) <= max_extra:
            for node in inner:
                add(node)
    # lookups referenced by the best-ranked tables
    for a in ranked_sel[:FK_CONNECT_TOP]:
        for p in parents[a]:
            add(p)
    return selected + [names[t] for t in extra]


def retrieve_schema(query: str, chunks: list[dict], top_k: int = 6, field: str = "text") -> str:
    query_emb = _embedding_model().encode(query)
    chunk_embs = _embedding_model().encode([c["text"] for c in chunks])
    scores = np.dot(chunk_embs, query_emb) / (
        np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(query_emb) + 1e-9
    )
    ranked = [chunks[i]["table"] for i in np.argsort(scores)[::-1]]
    by_name = {c["table"]: c for c in chunks}
    tables = fk_expand(ranked, chunks, top_k) if top_k < len(chunks) else ranked
    retrieved = [(by_name[t].get(field) or by_name[t]["text"]) + by_name[t].get("fk_text", "")
                 for t in tables]
    return "Relevant tables:\n" + "\n".join(f"- {t}" for t in retrieved)

# --- Intent ---
def classify_intent(query: str) -> dict:
    result = _intent_classifier()(query, candidate_labels=INTENT_LABELS)
    intent = result["labels"][0]
    return {
        "intent": intent,
        "score": round(result["scores"][0], 3),
        "hint": INTENT_HINTS[intent]
    }

# --- Validation ---
def classify_statement(parsed) -> str:
    """Return 'read', 'insert', 'update', 'delete', or 'other'.
    'other' means any statement type that is not explicitly allowed."""
    exp = sqlglot.exp
    if isinstance(parsed, exp.Insert):
        return "insert"
    if isinstance(parsed, exp.Update):
        return "update"
    if isinstance(parsed, exp.Delete):
        return "delete"
    if isinstance(parsed, (exp.Select, exp.SetOperation)):
        return "read"
    return "other"


PSEUDO_COLUMNS = {"rowid", "oid", "_rowid_", "ctid", "xmin", "xmax", "cmin", "cmax", "tableoid"}


def check_columns(parsed, columns: dict[str, set[str]], dialect: str = "postgres") -> list[str]:
    """Return the column references that exist in none of the tables they can refer to.

    Qualified references (o.order_date) are checked against that one table. Unqualified
    ones must exist in at least one real table of the statement, or be an output name
    (a SELECT alias, a CTE or derived-table column list). The check fails open: whatever
    it cannot resolve (information_schema, table functions, unknown qualifiers) passes,
    so it only rejects names that are certainly wrong."""
    exp = sqlglot.exp
    cte_names = {c.alias.lower() for c in parsed.find_all(exp.CTE)}
    real: dict[str, set[str]] = {}     # alias or name -> real table(s) it can mean
    opaque_source = False              # a source whose columns we do not know
    for t in parsed.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            opaque_source = True       # table function, e.g. generate_series(...)
            continue
        name = t.name.lower()
        if name in cte_names and not t.db:
            continue
        if name in columns:
            real.setdefault((t.alias or t.name).lower(), set()).add(name)
            if t.alias:
                real.setdefault(name, set()).add(name)
        else:
            opaque_source = True

    output_names = {a.alias.lower() for a in parsed.find_all(exp.Alias) if a.alias}
    for ta in parsed.find_all(exp.TableAlias):
        output_names.update(c.name.lower() for c in ta.columns)
    any_real = set().union(*(columns[t] for ts in real.values() for t in ts))

    bad: list[str] = []
    for col in parsed.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            continue
        name = col.name.lower()
        if not name or name in PSEUDO_COLUMNS:
            continue
        if col.table:
            tables = real.get(col.table.lower())
            if tables and not any(name in columns[t] for t in tables):
                bad.append(f"{col.table}.{col.name}")
            continue
        if opaque_source or not real or name in any_real or name in output_names:
            continue
        # SQLite reads an unknown "double-quoted" name as a string literal
        if dialect == "sqlite" and col.this.args.get("quoted"):
            continue
        bad.append(col.name)

    # INSERT INTO t (a, b): the column list must belong to t
    if isinstance(parsed, exp.Insert) and isinstance(parsed.this, exp.Schema):
        table = parsed.this.this.name.lower()
        if table in columns:
            bad.extend(f"{parsed.this.this.name}.{i.name}" for i in parsed.this.expressions
                       if i.name.lower() not in columns[table])
    return list(dict.fromkeys(bad))


def validate_sql(sql: str, known_tables: set, dialect: str = "postgres",
                 allow_writes: bool = False, columns: dict | None = None) -> dict:
    exp = sqlglot.exp

    # 1. parse; exactly one statement (blocks "SELECT 1; DROP TABLE x")
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s]
    except sqlglot.errors.ParseError as e:
        import re
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
        return {"valid": False, "error": f"Syntax error: {msg}", "kind": None}
    if len(statements) != 1:
        return {"valid": False, "kind": None,
                "error": "Only a single SQL statement is allowed."}
    parsed = statements[0]

    # 2. statement type must be on the allowlist
    kind = classify_statement(parsed)
    if kind == "other":
        return {"valid": False, "kind": kind,
                "error": f"Operation not allowed: {parsed.key.upper()}"}
    if kind in WRITE_KINDS and not allow_writes:
        return {"valid": False, "kind": kind,
                "error": f"Write operations are disabled: {kind.upper()}"}

    # 3. no hidden writes: data-modifying CTEs, SELECT ... INTO (creates a table)
    nested = [n for n in parsed.find_all(exp.Insert, exp.Update, exp.Delete)
              if n is not parsed]
    if nested or parsed.find(exp.Into):
        return {"valid": False, "kind": kind,
                "error": "Nested writes and SELECT INTO are not allowed."}

    # 4. every referenced table must exist (CTE names are not real tables)
    cte_names = {c.alias.lower() for c in parsed.find_all(exp.CTE)}
    referenced = {t.name.lower() for t in parsed.find_all(exp.Table)
                  if isinstance(t.this, exp.Identifier)} - cte_names
    unknown = referenced - known_tables
    if unknown:
        return {"valid": False, "kind": kind,
                "error": f"Unknown tables: {', '.join(sorted(unknown))}"}

    # 5. every referenced column must exist (skipped when no column map is given)
    if columns:
        bad = check_columns(parsed, columns, dialect)
        if bad:
            return {"valid": False, "kind": kind,
                    "error": f"Unknown columns: {', '.join(bad)}"}

    return {"valid": True, "error": None, "kind": kind}

def _as_text(sql: str):
    """Wrap generated SQL for SQLAlchemy. Colons are escaped so a literal like
    'see :ref' is never mistaken for a bind parameter."""
    return text(sql.replace(":", r"\:"))


# --- Write preview ---
WRITE_ROW_WARN = 100   # warn when a write touches more rows than this
PREVIEW_SAMPLE = 50    # max rows shown in a preview


class PreviewError(Exception):
    """Raised when a write cannot be previewed safely. The write is then refused."""


def build_preview(sql: str, dialect: str = "postgres") -> dict:
    """Turn a validated INSERT/UPDATE/DELETE into a description of what it would touch.
    UPDATE/DELETE -> a SELECT of the rows that match the WHERE clause (the 'before' image).
    INSERT ... VALUES -> the literal rows to be added.
    INSERT ... SELECT -> that SELECT.
    Forms we cannot preview faithfully are refused (fail closed)."""
    exp = sqlglot.exp
    parsed = sqlglot.parse_one(sql, dialect=dialect)
    kind = classify_statement(parsed)

    if kind in ("update", "delete"):
        if parsed.args.get("from_") or parsed.args.get("from") or parsed.args.get("using"):
            raise PreviewError(f"{kind.upper()} with FROM/USING is not supported yet.")
        table = parsed.this
        select = exp.select("*").from_(table.copy())
        where = parsed.args.get("where")
        if where is not None:
            select = select.where(where.this.copy())
        info = {"kind": kind, "table": table.name, "has_where": where is not None,
                "preview_sql": select.sql(dialect=dialect)}
        if kind == "update":
            # same rows plus the value each SET would write (display only)
            sets = []
            for eq in parsed.args.get("expressions") or []:
                if isinstance(eq, exp.EQ) and isinstance(eq.this, exp.Column):
                    sets.append(exp.alias_(eq.expression.copy(), f"new_{eq.this.name}"))
            if sets:
                after = exp.select("*", *sets).from_(table.copy())
                if where is not None:
                    after = after.where(where.this.copy())
                info["after_sql"] = after.sql(dialect=dialect)
        return info
    if kind == "insert":
        if parsed.args.get("conflict"):
            raise PreviewError("INSERT ... ON CONFLICT is not supported yet.")
        target = parsed.this
        is_schema = isinstance(target, exp.Schema)
        table = (target.this if is_schema else target).name
        columns = [c.name for c in target.expressions] if is_schema else []
        source = parsed.args.get("expression")
        if isinstance(source, exp.Values):
            rows = [[e.sql(dialect=dialect) for e in tup.expressions]
                    for tup in source.expressions]
            return {"kind": kind, "table": table, "has_where": True,
                    "columns": columns, "literal_rows": rows}
        if isinstance(source, (exp.Select, exp.SetOperation)):
            return {"kind": kind, "table": table, "has_where": True,
                    "preview_sql": source.sql(dialect=dialect)}
        raise PreviewError("This INSERT form is not supported yet.")

    raise PreviewError(f"Cannot preview a {kind} statement.")


def run_preview(engine, info: dict, dialect: str = "postgres") -> dict:
    """Run the (read-only) preview and collect warnings. Never modifies data."""
    kind, table = info["kind"], info["table"]
    columns, rows, total = [], [], 0

    if info.get("preview_sql"):
        psql = info["preview_sql"]
        # defence in depth: the preview itself must be one plain read
        checked = sqlglot.parse(psql, dialect=dialect)
        if len(checked) != 1 or classify_statement(checked[0]) != "read":
            raise PreviewError("Could not build a safe preview.")
        with engine.connect() as conn:
            total = conn.execute(_as_text(f"SELECT COUNT(*) FROM ({psql}) AS _preview")).scalar()
            res = conn.execute(_as_text(f"SELECT * FROM ({psql}) AS _preview LIMIT {PREVIEW_SAMPLE}"))
            columns = list(res.keys())
            rows = [list(r) for r in res.fetchall()]
            after_sql = info.get("after_sql")
            if after_sql:
                try:
                    chk = sqlglot.parse(after_sql, dialect=dialect)
                    if len(chk) == 1 and classify_statement(chk[0]) == "read":
                        res2 = conn.execute(_as_text(
                            f"SELECT * FROM ({after_sql}) AS _preview LIMIT {PREVIEW_SAMPLE}"))
                        columns = list(res2.keys())
                        rows = [list(r) for r in res2.fetchall()]
                except Exception:
                    pass  # fall back to the plain before-image
    else:
        rows = info["literal_rows"]
        total = len(rows)
        columns = info.get("columns") or []
        if not columns:
            try:
                real = [c["name"] for c in inspect(engine).get_columns(table)]
            except Exception:
                real = []
            width = len(rows[0]) if rows else 0
            columns = real if len(real) == width else [f"col{i + 1}" for i in range(width)]

    warnings = []
    if kind in ("update", "delete"):
        if not info["has_where"]:
            warnings.append(f"No WHERE clause: this will change ALL rows in {table}.")
        if total == 0:
            warnings.append("No rows match, so nothing would change.")
    elif total == 0:
        warnings.append("No rows would be inserted.")
    if total > WRITE_ROW_WARN:
        warnings.append(f"This affects {total} rows (more than {WRITE_ROW_WARN}).")

    return {"table": table, "preview_sql": info.get("preview_sql"), "columns": columns,
            "rows": rows, "total": total, "has_where": info["has_where"],
            "warnings": warnings}

# --- Confidence ---
def score_confidence(sql: str, schema: str, valid: bool) -> float:
    try:
        parsed = sqlglot.parse_one(sql, dialect="postgres")
        referenced = {t.name.lower() for t in parsed.find_all(sqlglot.exp.Table)}
    except:
        referenced = set()

    retrieved = set()
    for line in schema.split("\n"):
        if line.startswith("- Table"):
            retrieved.add(line.split(" ")[2].lower())

    coverage = len(referenced & retrieved) / max(len(referenced), 1)
    joins = sql.upper().count("JOIN")
    subs = sql.upper().count("SELECT") - 1
    complexity = 1.0 if joins == 0 and subs == 0 else 0.6 if joins <= 2 else 0.3
    valid_bonus = 1.0 if valid else 0.0
    return round(coverage * 0.5 + complexity * 0.3 + valid_bonus * 0.2, 2)

# --- Clean SQL ---
def clean_sql(raw: str) -> str:
    raw = re.sub(r"```sql|```", "", raw)
    raw = raw.replace("`", '"')
    return raw.strip()

# --- Extract SQL ---
# Finds where the SQL starts. Write statements are matched only in their full
# opening form (INSERT INTO / UPDATE x SET / DELETE FROM) so ordinary words in
# a chatty reply ("to update the price...") are not mistaken for SQL. Whether a
# write is *allowed* is decided later, in validate_sql, not here.
_SQL_START = re.compile(
    r"\b(SELECT\b"
    r"|WITH\s+(?:RECURSIVE\s+)?[\w.\"]+\s*(?:\([^)]*\)\s*)?AS\s*(?:NOT\s+MATERIALIZED\s+|MATERIALIZED\s+)?\("
    r"|INSERT\s+INTO\b"
    r"|UPDATE\s+[\w.\"]+(?:\s+(?:AS\s+)?\w+)?\s+SET\b|DELETE\s+FROM\b)",
    re.IGNORECASE,
)

def extract_sql(raw: str) -> str:
    raw = clean_sql(raw or "")
    m = _SQL_START.search(raw)
    return raw[m.start():].strip() if m else ""


# --- Main query function ---
def run_query(
    user_input: str,
    db_url: str,
    api_key: str,
    model: str = os.getenv("LLM_MODEL_GROQ", "openai/gpt-oss-120b"),
    base_url: str = "https://api.groq.com/openai/v1",
    history: list = [],
    allow_writes: bool = False
) -> dict:
    engine = create_engine(db_url)
    dialect = "sqlite" if "sqlite" in db_url else "postgres"
    client = OpenAI(api_key=api_key, base_url=base_url)

    # intent
    intent = classify_intent(user_input)

    # schema + RAG
    chunks = get_schema(engine)
    known_tables = {c["table"].lower() for c in chunks}
    known_tables.update({"columns", "tables", "information_schema.columns"})
    top_k = len(chunks) if intent["intent"] == "ambiguous" else 6
    schema = retrieve_schema(user_input, chunks, top_k=top_k)
    prompt_schema = (retrieve_schema(user_input, chunks, top_k=top_k, field="write_text")
                     if allow_writes else schema)

    # extra instructions only when the visitor has enabled edits
    write_note = ""
    if allow_writes:
        write_note = """

Data changes are enabled. If the user asks to add, change or remove data, return exactly ONE INSERT, UPDATE or DELETE statement (the query hint above does not apply to it). Rules: use only tables and columns from the schema; list column names explicitly in INSERT and put all new rows in one multi-row VALUES list; give every UPDATE and DELETE a WHERE clause unless the user clearly asks for all rows; never use DDL (CREATE, ALTER, DROP, TRUNCATE); never set columns marked generated. Columns marked REQUIRED have no default, so every INSERT must give them a value. Never invent values the user did not give, except that for a single-row INSERT a missing required integer ID column may be filled with (SELECT COALESCE(MAX(id_column), 0) + 1 FROM table_name). For any other missing required value, reply in plain text asking for it. If the user only asks to see data, return a SELECT as usual."""

    # build messages
    messages = [
        {"role": "system", "content": f"""You are a {dialect.upper()} expert. Given this schema:
{prompt_schema}

Query hint: {intent['hint']}

Use {dialect} syntax only. Return only the SQL query, nothing else.{write_note}"""}
    ]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": user_input})

    # LLM call
    response = client.chat.completions.create(model=model, messages=messages)
    raw = response.choices[0].message.content or ""
    sql = extract_sql(raw)
    col_map = known_columns(chunks)
    repaired = False

    # one repair attempt when the model used a table or column that does not exist
    if sql:
        first = validate_sql(sql, known_tables, dialect=dialect,
                             allow_writes=allow_writes, columns=col_map)
        err = first.get("error") or ""
        if err.startswith(("Unknown columns", "Unknown tables")):
            tables_in_sql = set()
            try:
                tables_in_sql = {t.name.lower() for t in
                                 sqlglot.parse_one(sql, dialect=dialect).find_all(sqlglot.exp.Table)}
            except Exception:
                pass
            extra = [c["text"] for c in chunks
                     if c["table"].lower() in tables_in_sql and c["text"] not in prompt_schema]
            hint = ("\nThe real columns of the tables you used:\n" + "\n".join(extra)) if extra else ""
            retry = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That query is invalid: {err}. Use only tables "
                                            f"and columns that exist in the schema.{hint}\n"
                                            "Return only the corrected SQL query."},
            ]
            response = client.chat.completions.create(model=model, messages=retry)
            raw2 = response.choices[0].message.content or ""
            sql2 = extract_sql(raw2)
            if sql2:
                raw, sql, repaired = raw2, sql2, True

    # guard
    if not sql and re.match(r"\s*(DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE)\b", raw, re.IGNORECASE):
        return {"sql": "", "rows": [], "intent": intent["intent"], "confidence": 0.0,
                "error": None,
                "notice": "Blocked: schema changes (DROP, ALTER, CREATE, TRUNCATE) are never allowed. "
                          "Only INSERT, UPDATE and DELETE are supported."}
    if not sql:
        return {"sql": "", "rows": [], "intent": intent["intent"],
                "confidence": 0.0,
                "error": None, "notice": raw.strip()[:300] or "Could not generate SQL — try rephrasing."}
    # validate
    validation = validate_sql(sql, known_tables, dialect=dialect, allow_writes=allow_writes,
                              columns=col_map)
    if (not validation["valid"] and validation["kind"] is None
            and validation["error"].startswith("Syntax error")):
        # the model most likely answered in prose: show its text, not a parser error
        return {"sql": "", "rows": [], "intent": intent["intent"], "confidence": 0.0,
                "error": None, "notice": raw.strip()[:300]}
    if not validation["valid"]:
        return {"sql": sql, "rows": [], "intent": intent["intent"],
                "confidence": 0.0, "error": validation["error"]}

    confidence = score_confidence(sql, schema, True)

    # writes are never executed here: they are previewed (read-only) and handed
    # back for the confirm -> transaction flow (next step of v2)
    if validation["kind"] != "read":
        try:
            preview = run_preview(engine, build_preview(sql, dialect), dialect)
        except PreviewError as e:
            return {"sql": sql, "rows": [], "intent": intent["intent"],
                    "confidence": confidence, "error": f"Cannot preview this write: {e}"}
        except Exception as e:
            return {"sql": sql, "rows": [], "intent": intent["intent"],
                    "confidence": confidence, "error": str(e)}
        return {"sql": sql, "rows": [], "kind": validation["kind"],
                "pending_write": True, "preview": preview, "repaired": repaired,
                "intent": intent["intent"], "confidence": confidence, "error": None}

    # execute
    try:
        with engine.connect() as conn:
            result = conn.execute(_as_text(sql))
            rows = [list(r) for r in result.fetchall()]
            columns = list(result.keys())
    except Exception as e:
        return {"sql": sql, "rows": [], "intent": intent["intent"],
                "confidence": confidence, "error": str(e)}

    return {
        "sql": sql,
        "rows": rows,
        "columns": columns,
        "kind": "read",
        "intent": intent["intent"],
        "confidence": confidence,
        "warning": "Low confidence — verify results" if confidence < 0.5 else None,
        "repaired": repaired,
        "error": None
    }

# --- Write execution (v2) ---
AUDIT_OLD_ROWS_MAX = 1000   # max rows of old values stored per audit entry (and undoable)
ROWID = "__rowid__"         # SQLite row id, the row key of uploaded tables (they have no primary key)
_SQLITE_RETURNING = sqlite3.sqlite_version_info >= (3, 35)


class WriteAborted(Exception):
    """Raised inside the transaction to abort a write that no longer matches the preview."""


def configure_audit(url: str | None = None) -> None:
    """Store the audit log in AUDIT_DB_URL (any SQLAlchemy URL) instead of a temp file."""
    audit.configure(url)


def get_audit_log(session_id: str | None = None, user_id: str | None = None,
                  limit: int = 20) -> list[dict]:
    """Most recent audit entries, newest first: one account's (every session) or,
    without a login, one session's."""
    return audit.get_log(session_id=session_id, user_id=user_id, limit=limit)


def _dialect(db_url: str) -> str:
    return "sqlite" if "sqlite" in db_url else "postgres"


def _q(name: str, dialect: str) -> str:
    return sqlglot.exp.to_identifier(name, quoted=True).sql(dialect=dialect)


def _key_sql(key: str, dialect: str) -> str:
    return "rowid" if key == ROWID else _q(key, dialect)


def _norm(value):
    """JSON round trip, so live values compare equal to stored ones."""
    return json.loads(json.dumps(value, default=str))


def _row_keys(chunk: dict, dialect: str) -> list[str] | None:
    """Columns that identify one row: the primary key, or SQLite's rowid. None: no key."""
    if chunk.get("pk"):
        return list(chunk["pk"])
    return [ROWID] if dialect == "sqlite" else None


def _key_where(keys, row, dialect, params, prefix="k") -> str:
    parts = []
    for i, k in enumerate(keys):
        params[f"{prefix}{i}"] = row[k]
        parts.append(f"{_key_sql(k, dialect)} = :{prefix}{i}")
    return " AND ".join(parts)


def _select_keyed(keys, dialect) -> str:
    return f"rowid AS {ROWID}, *" if keys == [ROWID] else "*"


def _undo_blocker(info, chunk, chunks, keys, set_cols) -> str | None:
    """Why this write could not be undone later (checked before it runs), or None."""
    kind, table = info["kind"], info["table"].lower()
    if kind == "delete":
        for c in chunks:
            for fk in c.get("fks", []):
                if fk["ref_table"].lower() == table and fk["ondelete"] in (
                        "CASCADE", "SET NULL", "SET DEFAULT"):
                    return (f"Deleting here also changes {c['table']} (ON DELETE {fk['ondelete']}),"
                            " which an undo could not restore.")
        return None
    if keys is None:
        return "The table has no primary key, so the changed rows cannot be found again."
    if kind == "update":
        if {s.lower() for s in set_cols} & {k.lower() for k in keys}:
            return "The change modifies the key column, so the rows cannot be found again."
        if not set_cols:
            return "The changed columns could not be determined."
    if kind == "insert" and keys == [ROWID] and not _SQLITE_RETURNING:
        return "This SQLite version cannot report the inserted rows."
    return None


def _set_columns(parsed, chunk) -> list[str]:
    real = {c.lower(): c for c in chunk["columns"]}
    out = []
    for eq in parsed.args.get("expressions") or []:
        if isinstance(eq, sqlglot.exp.EQ) and isinstance(eq.this, sqlglot.exp.Column):
            name = real.get(eq.this.name.lower())
            if name and name not in out:
                out.append(name)
    return out


def execute_write(db_url: str, sql: str, expected_total: int, session_id: str = "",
                  allow_all_rows: bool = False, user_id: str | None = None) -> dict:
    """Run ONE confirmed write inside a transaction.

    Safety rules, all enforced here (not only in the UI):
      1. the SQL is re-validated from scratch (allowlist, one statement, real tables and columns)
      2. UPDATE/DELETE without WHERE needs allow_all_rows=True
      3. the intent is written to the audit log BEFORE anything changes; no audit, no write
      4. inside the transaction the matching row count must equal what the user
         confirmed (expected_total), otherwise nothing is written
      5. after the write, rows affected must equal that count, otherwise it is rolled back
      6. any error rolls the whole transaction back
    Along the way it records what an undo needs: the before-image by row key, the
    after-image of the changed columns, or the keys of inserted rows.
    Returns {"ok", "status", "rows_affected", "audit_id", "undoable", "error"}.
    status is one of: committed, aborted, rolled_back, refused."""
    def result(ok, status, affected=None, audit_id=None, error=None, undoable=False):
        return {"ok": ok, "status": status, "rows_affected": affected,
                "audit_id": audit_id, "undoable": undoable, "error": error}

    engine = create_engine(db_url)
    dialect = _dialect(db_url)

    # 1. validate again from scratch
    chunks = get_schema(engine)
    known_tables = {c["table"].lower() for c in chunks}
    validation = validate_sql(sql, known_tables, dialect=dialect, allow_writes=True,
                              columns=known_columns(chunks))
    if not validation["valid"]:
        return result(False, "refused", error=validation["error"])
    if validation["kind"] == "read":
        return result(False, "refused", error="Not a write statement.")
    try:
        info = build_preview(sql, dialect)
    except PreviewError as e:
        return result(False, "refused", error=f"Cannot preview this write: {e}")

    # 2. all-rows guard
    if info["kind"] in ("update", "delete") and not info["has_where"] and not allow_all_rows:
        return result(False, "refused",
                      error="No WHERE clause: this needs the explicit all-rows confirmation.")

    parsed = sqlglot.parse_one(sql, dialect=dialect)
    chunk = next(c for c in chunks if c["table"].lower() == info["table"].lower())
    keys = _row_keys(chunk, dialect)
    set_cols = _set_columns(parsed, chunk) if info["kind"] == "update" else []
    blocker = _undo_blocker(info, chunk, chunks, keys, set_cols)

    # 3. write-ahead audit entry
    try:
        audit_id = audit.start(session_id, user_id, db_url, info["kind"], chunk["table"],
                               sql, expected_total)
    except Exception as e:
        return result(False, "refused", error=f"Audit log unavailable, write not executed: {e}")

    old_rows, truncated, undo_data = None, False, None
    try:
        with engine.begin() as conn:   # commits on success, rolls back on any exception
            # 4. count inside the transaction and compare with what was confirmed
            if info.get("preview_sql"):
                psql = info["preview_sql"]
                total = conn.execute(_as_text(f"SELECT COUNT(*) FROM ({psql}) AS _p")).scalar()
                if info["kind"] in ("update", "delete"):
                    # before-image, with the row key so an undo can find each row again
                    before = f"SELECT {_select_keyed(keys, dialect)} FROM {parsed.this.sql(dialect=dialect)}"
                    if parsed.args.get("where") is not None:
                        before += f" WHERE {parsed.args['where'].this.sql(dialect=dialect)}"
                    res = conn.execute(_as_text(f"{before} LIMIT {AUDIT_OLD_ROWS_MAX}"))
                    cols = list(res.keys())
                    old_rows = [dict(zip(cols, r)) for r in res.fetchall()]
                    truncated = total > AUDIT_OLD_ROWS_MAX
            else:
                total = len(info["literal_rows"])
            if total != expected_total:
                raise WriteAborted(f"The data changed since the preview ({total} rows now "
                                   f"match, {expected_total} were confirmed). Run it again.")
            if total > AUDIT_OLD_ROWS_MAX and not blocker:
                blocker = f"More than {AUDIT_OLD_ROWS_MAX} rows changed; undo keeps at most that many."

            # the write itself
            if info["kind"] == "insert" and not blocker:
                res = conn.execute(_as_text(
                    f"{sql.strip().rstrip(';')} RETURNING {_select_keyed(keys, dialect)}"))
                cols = list(res.keys())
                inserted = [dict(zip(cols, r)) for r in res.fetchall()]
                affected = len(inserted)
                undo_data = {"keys": keys, "rows": inserted}
            else:
                affected = conn.execute(_as_text(sql)).rowcount

            # 5. what happened must equal what was confirmed
            if affected != total:
                raise WriteAborted(f"The write affected {affected} rows but {total} were "
                                   f"previewed. Rolled back.")

            if blocker:
                undo_data = {"blocked": blocker}
            elif info["kind"] == "update":
                # after-image of the changed columns, to detect later edits before an undo
                cols_sql = ", ".join(_q(c, dialect) for c in set_cols)
                after = []
                for row in old_rows:
                    params = {}
                    w = _key_where(keys, row, dialect, params)
                    cur = conn.execute(text(f"SELECT {cols_sql} FROM {_q(chunk['table'], dialect)}"
                                            f" WHERE {w}"), params).mappings().first()
                    after.append({**{k: row[k] for k in keys}, **(dict(cur) if cur else {})})
                undo_data = {"keys": keys, "set_cols": set_cols, "after": after}
            elif info["kind"] == "delete":
                undo_data = {"insert_cols": [c for c in chunk["columns"]
                                             if c not in chunk.get("computed", [])],
                             "identity_always": bool(chunk.get("identity_always"))}
    except WriteAborted as e:
        audit.finish(audit_id, "aborted", error=str(e))
        return result(False, "aborted", audit_id=audit_id, error=str(e))
    except Exception as e:   # 6. anything else: the transaction has been rolled back
        audit.finish(audit_id, "rolled_back", error=str(e))
        return result(False, "rolled_back", audit_id=audit_id, error=str(e))

    audit.finish(audit_id, "committed", rows_affected=affected, old_rows=old_rows,
                 truncated=truncated, undo_data=undo_data)
    return result(True, "committed", affected, audit_id,
                  undoable=bool(undo_data) and "blocked" not in undo_data)


# --- Undo (v2) ---
def can_undo(entry: dict, session_id: str = "", user_id: str | None = None,
             db_url: str | None = None) -> tuple[bool, str]:
    """Whether this caller may undo this audit entry now, and if not, why."""
    if entry.get("kind") not in WRITE_KINDS:
        return False, "Undo entries cannot be undone."
    if entry.get("status") != "committed":
        return False, "Only committed changes can be undone."
    if entry.get("undone_by"):
        return False, f"Already undone by #{entry['undone_by']}."
    if user_id:
        if entry.get("user_id") != user_id:
            return False, "Only the account that made this change can undo it."
    elif entry.get("user_id") is not None or entry.get("session_id") != session_id:
        return False, "Only the session that made this change can undo it."
    if not db_url or audit.db_label(db_url) != entry.get("database"):
        return False, "Connect to the database this change was made on to undo it."
    data = json.loads(entry.get("undo_data") or "null")
    if not data:
        return False, "No undo information was stored for this change."
    if data.get("blocked"):
        return False, data["blocked"]
    return True, ""


def undo_preview(entry: dict) -> dict:
    """What an undo would do, for the confirmation screen."""
    data = json.loads(entry.get("undo_data") or "{}")
    old = json.loads(entry.get("old_values") or "[]")
    kind = entry["kind"]
    if kind == "insert":
        rows = data.get("rows", [])
        return {"action": f"Delete the {len(rows)} row(s) this INSERT added", "rows": rows}
    if kind == "update":
        cols = data.get("set_cols", [])
        keys = data.get("keys", [])
        rows = [{**{k: r.get(k) for k in keys}, **{c: r.get(c) for c in cols}} for r in old]
        return {"action": f"Put back the previous values of {', '.join(cols)} in {len(old)} row(s)",
                "rows": rows}
    return {"action": f"Insert the {len(old)} deleted row(s) back",
            "rows": [{k: v for k, v in r.items() if k != ROWID} for r in old]}


def undo_write(db_url: str, audit_id: int, session_id: str = "",
               user_id: str | None = None) -> dict:
    """Reverse one committed write from its stored before-image, in one transaction.

    Every row is checked first: an undo never overwrites a change made after the
    original write (any mismatch aborts the whole undo). The undo is itself a logged
    write: entry kind "undo", linked both ways to the original entry.
    Returns the same shape as execute_write."""
    def result(ok, status, affected=None, undo_id=None, error=None):
        return {"ok": ok, "status": status, "rows_affected": affected,
                "audit_id": undo_id, "undoable": False, "error": error}

    entry = audit.get_entry(audit_id)
    if not entry:
        return result(False, "refused", error=f"No audit entry #{audit_id}.")
    ok, why = can_undo(entry, session_id, user_id, db_url)
    if not ok:
        return result(False, "refused", error=why)

    dialect = _dialect(db_url)
    data = json.loads(entry["undo_data"])
    old = json.loads(entry.get("old_values") or "[]")
    kind, table, n = entry["kind"], entry["table_name"], entry["rows_affected"]
    tq = _q(table, dialect)
    summary = {"insert": f"-- undo #{audit_id}: delete the {n} inserted row(s) from {table}",
               "update": f"-- undo #{audit_id}: restore {', '.join(data.get('set_cols', []))}"
                         f" in {n} row(s) of {table}",
               "delete": f"-- undo #{audit_id}: re-insert the {n} deleted row(s) into {table}"}[kind]

    try:
        undo_id = audit.start(session_id, user_id, db_url, "undo", table, summary, n,
                              undo_of=audit_id)
    except Exception as e:
        return result(False, "refused", error=f"Audit log unavailable, nothing was undone: {e}")
    if not audit.claim_undo(audit_id, undo_id):
        audit.finish(undo_id, "aborted", error="Already undone.")
        return result(False, "aborted", undo_id=undo_id, error="This change was already undone.")

    def describe(row, keys):
        return ", ".join(f"{'rowid' if k == ROWID else k}={row.get(k)}" for k in keys)

    affected = 0
    engine = create_engine(db_url)
    try:
        with engine.begin() as conn:
            if kind == "insert":
                keys = data["keys"]
                for row in data["rows"]:
                    params = {}
                    w = _key_where(keys, row, dialect, params)
                    cur = conn.execute(text(f"SELECT {_select_keyed(keys, dialect)} FROM {tq}"
                                            f" WHERE {w}"), params).mappings().first()
                    if cur is None or _norm(dict(cur)) != _norm(row):
                        raise WriteAborted(f"The row with {describe(row, keys)} was changed or "
                                           "removed after the insert. Nothing was undone.")
                    affected += conn.execute(text(f"DELETE FROM {tq} WHERE {w}"), params).rowcount
            elif kind == "update":
                keys, cols = data["keys"], data["set_cols"]
                after = {json.dumps(_norm([r[k] for k in keys])): r for r in data["after"]}
                cols_sql = ", ".join(_q(c, dialect) for c in cols)
                for row in old:
                    params = {}
                    w = _key_where(keys, row, dialect, params)
                    cur = conn.execute(text(f"SELECT {cols_sql} FROM {tq} WHERE {w}"),
                                       params).mappings().first()
                    expected = after.get(json.dumps(_norm([row[k] for k in keys])))
                    if (cur is None or expected is None
                            or _norm(dict(cur)) != _norm({c: expected.get(c) for c in cols})):
                        raise WriteAborted(f"The row with {describe(row, keys)} was changed again "
                                           "after this update. Nothing was undone.")
                    sets = []
                    for j, c in enumerate(cols):
                        params[f"v{j}"] = row[c]
                        sets.append(f"{_q(c, dialect)} = :v{j}")
                    affected += conn.execute(text(f"UPDATE {tq} SET {', '.join(sets)} WHERE {w}"),
                                             params).rowcount
            else:  # delete: insert the before-image back
                cols = [c for c in data["insert_cols"] if old and c in old[0]]
                override = " OVERRIDING SYSTEM VALUE" if (
                    data.get("identity_always") and dialect == "postgres") else ""
                stmt = text(f"INSERT INTO {tq} ({', '.join(_q(c, dialect) for c in cols)}){override}"
                            f" VALUES ({', '.join(f':v{j}' for j in range(len(cols)))})")
                for row in old:
                    affected += conn.execute(stmt, {f"v{j}": row[c] for j, c in enumerate(cols)}).rowcount
            if affected != n:
                raise WriteAborted(f"The undo would affect {affected} rows but the change "
                                   f"affected {n}. Rolled back.")
    except WriteAborted as e:
        audit.release_undo(audit_id, undo_id)
        audit.finish(undo_id, "aborted", error=str(e))
        return result(False, "aborted", undo_id=undo_id, error=str(e))
    except Exception as e:
        audit.release_undo(audit_id, undo_id)
        audit.finish(undo_id, "rolled_back", error=str(e))
        return result(False, "rolled_back", undo_id=undo_id, error=str(e))

    audit.finish(undo_id, "committed", rows_affected=affected)
    return result(True, "committed", affected, undo_id)


# --- Explain ---
def explain_sql(sql: str, api_key: str, model: str, base_url: str) -> str:
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Explain this SQL query in plain English. 2-3 sentences max."},
            {"role": "user", "content": sql}
        ]
    )
    return response.choices[0].message.content



# --- CSV file ---
def load_file_to_sqlite(file) -> tuple[str, str]:
    """Load CSV/XLSX into a temp SQLite DB, return (engine_url, table_name)"""
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    # sanitise table name from filename
    table_name = re.sub(r'[^a-zA-Z0-9_]', '_', file.name.rsplit('.', 1)[0].lower())

    # write to temp SQLite file
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    conn = sqlite3.connect(tmp.name)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()

    return f"sqlite:///{tmp.name}", table_name


# --- Multi-file loader (v2) ---
def _clean_name(raw: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]", "_", str(raw).strip().lower())
    name = re.sub(r"_+", "_", name).strip("_")
    if not name or name[0].isdigit():
        name = "t_" + name
    return name


def _unique(name: str, used: set) -> str:
    base, i = name, 2
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def load_files_to_sqlite(files) -> tuple[str, list[dict]]:
    """Load several CSV/XLSX files (every sheet) into ONE temp SQLite DB.
    Returns (engine_url, tables), where tables is a list of
    {"table": ..., "source": ..., "rows": ..., "columns": [...]}."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    used_tables: set = set()
    tables: list[dict] = []

    for f in files:
        stem = f.name.rsplit(".", 1)[0]
        if f.name.lower().endswith(".csv"):
            sheets = {None: pd.read_csv(f)}
        else:
            sheets = pd.read_excel(f, sheet_name=None)  # all sheets

        for sheet, df in sheets.items():
            if df.shape[1] == 0:
                continue  # skip empty sheets
            label = stem if (sheet is None or len(sheets) == 1) else f"{stem}_{sheet}"
            table = _unique(_clean_name(label), used_tables)

            cols_used: set = set()
            df.columns = [_unique(_clean_name(c), cols_used) for c in df.columns]

            df.to_sql(table, conn, if_exists="replace", index=False)
            source = f.name if sheet is None else f"{f.name} [{sheet}]"
            tables.append({"table": table, "source": source,
                           "rows": len(df), "columns": list(df.columns)})

    conn.close()
    return f"sqlite:///{tmp.name}", tables