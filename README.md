# AskYourDB

Ask your database questions in plain English. AskYourDB turns a question into SQL, validates it, runs it, shows the results, and explains the query back to you.

**Live demos** (same code, two deployments):
- **AskYourDB**, read-only: https://askurdb.streamlit.app/ (Northwind demo database, or bring your own Postgres / CSV / XLSX)
- **MakeYourDB**, edits on your own data: https://makeurdb.streamlit.app/ (sign in with Google to edit uploaded files or a connection string you paste; changes are logged and can be undone; the shared demo database stays read-only)

---

## Features

- **Natural language to SQL** for Postgres databases, or any CSV / XLSX file (loaded into a temporary SQLite database)
- **Schema-aware generation**: only the relevant tables are sent to the LLM (semantic schema retrieval), plus the tables that join them, found through foreign keys
- **Safety first**: read-only by default, validated on the AST before anything touches the database, including a check that every table and column exists. Optional edits on your own data are previewed, confirmed, run in a transaction, logged and can be undone (see MakeYourDB below)
- **Self-correction**: if the model uses a column or table that does not exist, it gets one retry with the real columns
- **Plain-English explanation** of every generated query
- **Confidence score** and intent label shown with each answer
- **Follow-up questions**: the last 10 messages are kept as context
- **Cloud or local inference**: Groq (cloud) or Ollama (local)
- **Download your data**: export uploaded tables, including any edits, as CSV (one Excel workbook when several files are loaded)

---

## How it works

```
                        "top 5 products by revenue"
                                    |
                                    v
                    +-------------------------------+
                    |        Intent classifier      |   facebook/bart-large-mnli (zero-shot)
                    |  aggregation | filter | join  |   -> used as a prompt hint, not a gate
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |      Schema retrieval (RAG)   |   all-MiniLM-L6-v2, cosine similarity
                    |  top 6 tables (all if vague)  |   + up to 4 tables on foreign-key
                    |  + foreign-key join paths     |     join paths between them
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |         Prompt builder        |   schema + intent hint + last 10 messages
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |              LLM              |   Groq (cloud) or Ollama (local)
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |      SQL extraction + guard   |   must contain a SELECT / WITH query
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |    AST validation (sqlglot)   |   syntax, blocked operations,
                    |                               |   unknown-table and unknown-column
                    |                               |   checks (one LLM retry on unknown names)
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |    Execute  +  Confidence     |   coverage 0.5 / complexity 0.3 / validity 0.2
                    +---------------+---------------+
                                    |
                                    v
                       Results  +  SQL  +  Explanation
```

---

## MakeYourDB (v2): controlled edits

Edits are an opt-in mode (the **Enable edits** switch). Supported statements: `INSERT`, `UPDATE`, `DELETE`. Schema changes (`ALTER`, `DROP`, `CREATE`, `TRUNCATE`, ...) are never allowed.

**Where edits are allowed:** uploaded CSV / XLSX files (each visitor edits their own temporary copy) and a Postgres connection string you paste yourself (your database, your permissions). The shared demo database is never writable: the app does not offer the switch for it, and its role is `SELECT`-only.

**How edits are switched on.** A deployment offers edits only when its secret `ENABLE_EDITS` is `"true"`; without it (the default) the app is read-only. The two live apps run the same code from the same branch and differ only in that secret. The page title reads **MakeYourDB** while the edit switch is on and **AskYourDB** otherwise.

**Using it**

1. Open https://makeurdb.streamlit.app/ and click **Sign in** at the top of the sidebar (Google account). Without signing in, the app still answers questions but edits stay off.
2. Upload one or more CSV / XLSX files, or paste your own Postgres connection string.
3. Turn on **Enable edits** in the sidebar. The app shows which database the edits will modify.
4. Describe the change in plain English, for example *"set the price of Chai to 20"* or *"delete orders shipped before 1997"*.
5. Check the preview, then press Confirm (type `CONFIRM` when asked) or Cancel.
6. Every attempt appears in the sidebar's **Change log**, tied to your account and kept across sessions; committed changes have an **Undo** button. For uploaded files, download the edited data as CSV, or as one Excel workbook when several files are loaded.

**Safety layers**

1. **Allowlist guard.** Exactly one statement; only `SELECT` (and `INSERT` / `UPDATE` / `DELETE` when edits are on). Multi-statement input, data-modifying CTEs and `SELECT ... INTO` are rejected, and every table and column must exist.
2. **Preview, nothing changes yet.** `UPDATE` / `DELETE` show the rows that currently match (the "before" image), and `UPDATE` adds `new_<column>` values; `INSERT` shows the rows to be added. Warnings for no `WHERE`, no matching rows, and more than 100 rows. Forms that cannot be previewed faithfully (`UPDATE ... FROM`, `DELETE ... USING`, `ON CONFLICT`) are refused.
3. **Explicit confirmation.** Confirm / Cancel, and a typed `CONFIRM` for every `DELETE` and for any `UPDATE` / `DELETE` without a `WHERE`.
4. **Transaction with checks.** The statement is re-validated at execution. The number of matching rows must still equal the previewed count, and the rows affected must equal it afterwards; any mismatch or database error rolls everything back.
5. **Audit log, written before the change.** If the log is unavailable, the write does not run. Entries hold time, session, signed-in account, database (credentials are never stored), SQL, row counts, the before-image, what an undo needs, and the outcome (committed, aborted or rolled back). Writes larger than 1000 rows still run and are checked in full; only the first 1000 old rows are stored, the entry is flagged as truncated, and the change cannot be undone. The log lives in its own database (see below), so nothing is added to yours. The sidebar's **Change log** shows your account's entries from every session when you are signed in, and this session's entries otherwise.

**Undo**

Every committed change in the Change log has an **Undo** button (with edits switched on, on the same database). Undo shows what it will restore, asks for confirmation (a typed `CONFIRM` when it deletes rows), and runs in one transaction:

| Change | Undo |
|---|---|
| `UPDATE` | puts back the previous values of the columns that were set, row by row, found by primary key (or SQLite `rowid` for uploaded files) |
| `DELETE` | inserts the deleted rows back, with their original keys |
| `INSERT` | deletes exactly the rows that were inserted (their keys are recorded with `RETURNING`) |

Before anything changes, every row is compared with the state the original change left: if any was edited or removed since, nothing is undone. The undo is itself a logged change, linked both ways to the original, and a change can be undone only once, only by the session or account that made it. Undo is not offered (and the Change log says why) when the table has no primary key (Postgres), the `UPDATE` changed the key itself, the `DELETE` cascaded to other tables (`ON DELETE CASCADE` / `SET NULL` / `SET DEFAULT`), or more than 1000 rows changed.

**Where the log is stored.** Set the secret `AUDIT_DB_URL` to any SQLAlchemy URL, for example a small Postgres database, and the log survives restarts and redeploys. Without it, the log is a SQLite file (`ASKYOURDB_AUDIT_DB`, or the OS temp directory by default, which is ephemeral on Streamlit Community Cloud). Use a database separate from the data you edit; the log table (`askyourdb_audit`) is in any case hidden from the model and cannot be queried or edited through the app.

**Sign-in.** When the secrets contain an `[auth]` section, the app uses Streamlit's built-in OpenID Connect login (Google, Microsoft, Auth0, Okta, ...): edits are available only after signing in, every entry records the account's email, and the Change log and Undo follow the account across sessions. Without `[auth]`, edits work as before and are identified by the browser session only. The live MakeYourDB deployment uses Google sign-in and keeps its log in a separate Postgres database (`AUDIT_DB_URL`).

```toml
# .streamlit/secrets.toml
AUDIT_DB_URL = "postgresql://user:password@host:5432/askyourdb_audit"

[auth]
redirect_uri = "https://your-app.streamlit.app/oauth2callback"
cookie_secret = "a long random string"
client_id = "..."
client_secret = "..."
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

With several named providers (`[auth.google]`, `[auth.microsoft]`), set `AUTH_PROVIDER` to the one the Sign in button uses.

**Helping the model write valid changes.** Changes are generated by the same pipeline as queries (Groq `openai/gpt-oss-120b` by default, or Ollama `qwen2.5-coder:7b` locally, with the top 6 relevant tables in the prompt). In edit mode the schema sent to the model flags columns as required, auto-filled or generated. For a single-row `INSERT` with no ID given, the model may fill a required integer ID with the next value (`MAX(id) + 1`); for any other missing required value it asks you.

**Testing.** `tests/test_core.py` covers the column check, foreign-key expansion, writes, undo (including refusals when data changed since, ownership and double undo), the audit store and the self-correction retry; it needs no LLM or ML models. Postgres cases (identity columns, cascades, real foreign keys) run when `TEST_PG_URL` is set. Live checks were run on SQLite (uploaded files, including on the deployed Streamlit app) and on Postgres 16 (local Docker and a Neon branch): committed `INSERT` / `UPDATE` / `DELETE`, plus rollbacks on foreign-key and duplicate-key violations, verified directly in the database.

---

## Two code paths

The repository contains two versions of the pipeline.

| | **Deployed app** | **v1 backend (FastAPI)** |
|---|---|---|
| Entry point | `ui.py` (Streamlit) | `app/main.py` (FastAPI) |
| Pipeline | `app/core.py` | `app/pipeline.py`, `rag.py`, `intent.py`, `validator.py` |
| Schema retrieval | In-memory cosine similarity | pgvector |
| Caching | None | Redis exact cache + pgvector semantic cache (0.92 cosine) |
| Validation | sqlglot AST checks (tables and columns) | sqlglot AST checks + `EXPLAIN` plan check |
| Multi-turn | `st.session_state` | Redis sessions |
| Extras | CSV / XLSX upload, SQL explanation in the UI | `/query`, `/history`, `/explain` endpoints, API-key auth, query history table |
| Runs on | Streamlit Community Cloud | Docker (Postgres + pgvector, Redis) + uvicorn |

The deployed app is deliberately lightweight so it runs on a free tier. The FastAPI backend is the fuller service architecture and runs locally.

---

## Design decisions

- **The intent classifier is a hint, not a gate.** Zero-shot confidence is low and noisy (typically 0.3 to 0.5), so a wrong label must never block a query. It only nudges the prompt.
- **Retrieve tables, don't dump the schema.** Sending only relevant tables keeps prompts small and reduces hallucinated columns. For vague questions the full schema is sent instead.
- **Similarity finds the topic, foreign keys find the joins.** Junction tables such as `order_details` rarely resemble the question, so after the top 6 tables are picked, the shortest foreign-key paths between them (up to 4 hops) and the tables the best matches reference are added, at most 4 extra. Foreign keys are also listed in the prompt.
- **Validate on the AST, with an allowlist.** sqlglot parses the query, and only `SELECT` (plus `INSERT`, `UPDATE`, `DELETE` when edits are on) is accepted. Everything else, including multi-statement input, is rejected, and unknown tables and columns are caught before execution.
- **The column check fails open.** Qualified columns (`o.order_date`) are checked against their table; unqualified ones must exist in some table of the query or be an alias. Anything it cannot resolve (`information_schema`, table functions) passes, so it never blocks a valid query; the database remains the final check.
- **Undo never overwrites newer work.** It compares each row with the after-image recorded at write time and aborts the whole undo on any difference.
- **Defence in depth.** The public demo connects with a Postgres role that only has `SELECT`. Even if a bad query got through validation, the database would reject it.
- **Secrets stay on the server.** Default credentials are never rendered in the UI. A visitor can paste their own connection string or API key, and those stay viewable to them for debugging.
- **Confidence is grounded, not opaque.** It combines schema coverage (0.5), query complexity (0.3) and validity (0.2).

---

## Known limitations

- **Intent classification is weak.** It is used only as a hint for exactly this reason.
- **Join tables need foreign keys.** Foreign-key expansion finds join paths only where the database declares them; uploaded CSV / XLSX files have none, so retrieval there is similarity only.
- **Validation is structural, not semantic.** sqlglot checks syntax, blocked operations, tables and columns, not logical correctness. Column checks are deliberately lenient where names cannot be resolved (see Design decisions).
- **Ambiguous wording gets an interpretation.** "Most expensive product" can mean highest unit price or highest total spend. The model picks one. Be specific for exact results.
- **Confidence is a heuristic**, not a calibrated probability. Validity is always 1.0 at scoring time because invalid queries return earlier.
- **Ollama mode works only when run locally.**
- **Sign-in and a persistent log are opt-in per deployment.** The live MakeYourDB app has both. A deployment without `[auth]` and `AUDIT_DB_URL` identifies edits by browser session, and its log is ephemeral on Streamlit Community Cloud.
- **Undo has limits.** It is unavailable for Postgres tables without a primary key, key-changing updates, cascading deletes and changes over 1000 rows, and it does not know about side effects of database triggers.
- **The model can misread a request.** The preview and confirmation are the control. The app checks that columns exist but not `NOT NULL`; the database rejects bad writes and the transaction rolls back.
- **Not tested:** several users editing the same data at once.

---

## Run locally

### Streamlit app

```powershell
git clone https://github.com/shashwatsrv/AskYourDB.git
cd AskYourDB
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (already git-ignored) so the app has defaults:

```toml
DEMO_DB_URL = "postgresql://user:password@host:5432/dbname"
LLM_API_KEY_GROQ = "your-groq-key"
LLM_MODEL_GROQ = "openai/gpt-oss-120b"
ENABLE_EDITS = "true"   # only to test edits locally; leave it out for a read-only app
# optional: AUDIT_DB_URL and an [auth] section, see "Undo" and "Sign-in" above
```

```powershell
streamlit run ui.py
```

Or leave the secrets out and paste your connection string and API key into the sidebar. For local models, install [Ollama](https://ollama.com), run `ollama pull qwen2.5-coder:7b`, and choose **Local (Ollama)** in the sidebar.

### FastAPI backend (v1)

Needs Docker for Postgres with pgvector and Redis.

```powershell
docker compose up -d
pip install -r requirements-prod.txt
```

Create a `.env` file:

```
DATABASE_URL=postgresql://user:password@localhost:5432/dbname
APP_API_KEY=choose-a-key
LLM_API_KEY_GROQ=your-groq-key
LLM_BASE_URL_GROQ=https://api.groq.com/openai/v1
LLM_MODEL_GROQ=openai/gpt-oss-120b
```

```powershell
python -m app.rag
uvicorn app.main:app --reload
```

`python -m app.rag` embeds your schema into pgvector. Send requests with the `x-api-key` header.

### Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest tests
```

To include the Postgres cases, start the Docker database and set `TEST_PG_URL` first (the tests create and drop their own tables):

```powershell
$env:TEST_PG_URL = "postgresql://admin:admin@localhost:5432/northwind"
```

---

## Tech stack

| Area | Tools |
|---|---|
| UI | Streamlit (built-in OpenID Connect sign-in via Authlib) |
| Backend (v1) | FastAPI, uvicorn |
| LLM | Groq (`openai/gpt-oss-120b`), Ollama (`qwen2.5-coder:7b`), OpenAI-compatible client |
| ML | Hugging Face Transformers (`bart-large-mnli`), Sentence-Transformers (`all-MiniLM-L6-v2`), PyTorch (CPU) |
| SQL | sqlglot, SQLAlchemy, psycopg2 |
| Data and infra | Postgres, pgvector, Redis, SQLite, pandas, openpyxl, Docker |
| Testing | pytest |
| Demo hosting | Streamlit Community Cloud, Neon (Postgres) |

---

## Roadmap

**Done in v2:** `INSERT` / `UPDATE` / `DELETE` with preview, confirmation, transaction rollback and an audit log; undo from the stored before-images; a persistent audit log with sign-in; foreign-key-aware schema retrieval; a column-existence check with one self-correction retry; a committed test suite.

**Ideas:** bring the column check and foreign-key retrieval to the FastAPI backend, and an `EXPLAIN` cost check in the deployed app.

---

## Author

Shashwat Saurav ([@shashwatsrv](https://github.com/shashwatsrv))
