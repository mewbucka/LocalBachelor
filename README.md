# LocalBachelor

Local-first, multi-user RAG research assistant. You ask questions about your
own materials (and optionally the web) and get answers that are **grounded
only in retrieved sources**, cite every claim with validated markers, and are
refused explicitly when the sources do not contain the answer. Runs as a
single Python process (app + in-process job worker) on your machine or a
small server, with fully local, keyless providers when you want it.

Source of truth: `architecture.md`. Process: `roadmap.md`.

## Requirements

- Python 3.12–3.14 (`>=3.12,<3.15`; works out of the box on Debian 13's system Python 3.13 as well as 3.12)
- Pinned core dependencies installed by `pip install -e ".[dev]"` include
  `sqlite-vec` (vector KNN), `pypdf` (PDF text extraction), `python-docx`
  (DOCX extraction), and `trafilatura` (HTML/article extraction).
- Optional sidecars for local providers: `llama-server` (chat and/or
  embeddings) and/or SearXNG — see [Sidecar recipes](#sidecar-recipes).
  DuckDuckGo search needs no server at all.

## Quick install & update (Linux — 1 command)

On a Linux server (Debian/Ubuntu/etc.), install or update without manually editing `config.yaml`:

```sh
# Fresh install (detects Python >=3.12 or installs uv + 3.12, generates keys & config.yaml,
# runs migrations, optionally sets up systemd service, and checks /healthz)
./scripts/install.sh

# Later updates (stops systemd service if active, fast-forward pulls origin/main,
# updates .venv dependencies, runs migrations, restarts service, checks /healthz)
./scripts/install.sh --update
```

Then open the printed URL in your browser to complete the 3-step Setup Wizard (admin account, optional chat provider, optional embedding provider & context budget).

## First run (manual)

1. Create a virtualenv and install:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

   Add the `gguf` extra (`pip install -e ".[dev,gguf]"`) only if you want the
   post-MVP in-process GGUF embedding loader (task 2.10).

   Both `pip` and `uv` work. With [uv](https://docs.astral.sh/uv/):

   ```sh
   uv venv .venv
   source .venv/bin/activate
   uv pip install -e ".[dev]"
   ```

2. Generate the two bootstrap keys:

   ```sh
   # secret_key — signs the session cookie + CSRF token
   python -c "import secrets; print(secrets.token_urlsafe(32))"

    # settings_key — source of the Fernet key encrypting stored provider
    # API keys (derived: base64url(SHA-256(settings_key)))
    python -c "import secrets; print(secrets.token_urlsafe(32))"
    ```

   Semantics, loss consequences, and the rotation procedure:
   [Bootstrap keys](#bootstrap-keys).

3. Create the bootstrap config (gitignored) and paste the keys:

   ```sh
   cp config.example.yaml config.yaml
   ```

   Open `config.yaml` and replace both empty `secret_key` / `settings_key`
   values with the keys you generated in step 2.

4. **Apply the database schema (mandatory):**

   ```sh
   alembic upgrade head
   ```

   This creates the SQLite database and applies all migrations. The app
   will not serve normal traffic until this is done: on an unmigrated or
   outdated schema the server starts in **degraded mode** (503 on all
   routes, `/healthz` reports `{"status":"degraded"}`). Re-run
   `alembic upgrade head` after any code update that adds a migration.

5. Start the app from the repo root:

   ```sh
   python -m app.main --config config.yaml
   ```

    `host`/`port` are read from `config.yaml` (default `127.0.0.1:8000`).
    On a Linux server, run it as a service instead:
    `.venv/bin/python scripts/install_systemd.py` (see Deployment below).

6. Smoke check:

   ```sh
   curl http://127.0.0.1:8000/healthz
   # → {"status":"ok"}
   ```

   Stop the server with Ctrl+C (or `systemctl stop local-bachelor`).

7. Open `http://127.0.0.1:8000/` in a browser — the first-run wizard
   creates the admin account and picks the UI language (en/uk).

## Development

Run the quality gate before every commit; it must exit 0:

```sh
./scripts/check.sh
```

The gate runs three checks, in order, and fails fast — the first failure
exits non-zero immediately:

| Check | Command | What it catches |
|---|---|---|
| lint | `ruff check app tests` | Style, unused imports, bug-prone patterns |
| tests | `pytest -q` | The whole test suite must pass |
| types | `mypy app` | Static type errors in `app/` |

The script works from any directory and uses the repo `.venv` when present
(`.venv/bin` on Linux, `.venv/Scripts` on Windows), so no venv activation is
needed. The dev tools (`pytest`, `ruff`, `mypy`, `types-PyYAML`) come from
the `dev` extra: `pip install -e ".[dev]"`.

## Bootstrap keys

`config.yaml` holds exactly two secrets plus `db_path`, `data_dir`, `host`,
`port`. Everything else is in the DB settings store, edited via the UI.

| Key | Purpose | Generate | Losing it |
|---|---|---|---|
| `secret_key` | Signs the auth session cookie and the CSRF token | `python -c "import secrets; print(secrets.token_urlsafe(32))"` | All active sessions are invalidated → users re-login. No data is lost. |
| `settings_key` | Source of the Fernet key encrypting stored provider API keys at rest in the DB (derived: base64url of its SHA-256) | `python -c "import secrets; print(secrets.token_urlsafe(32))"` | Stored provider keys are **unrecoverable** → the app degrades to "key not set" (a re-enter prompt, never a crash) and the keys must be re-entered via the Settings UI. Local/keyless deployments are unaffected. |

Storage: the keys live only in `config.yaml` on the host (gitignored).
Stored provider keys are Fernet-encrypted in the database: each secret
settings row holds the Fernet token JSON-encoded (the table's uniform
typed-JSON format), and every read surface masks the value — no read path
returns the plaintext and no write path stores it. Key storage is optional
— local providers are keyless. Backup/restore **including `settings_key`**
is a Phase 8 gate for public deploys.

### Rotation and re-encryption procedure (settings_key)

Implemented (task 2.2). The re-encryption routine is
`scripts/reencrypt_settings_secrets.py`; run it from the repo root with the
app venv's python while the app is STOPPED:

1. Back up `config.yaml` (both keys) and the data directory.
2. Generate a new `settings_key` (any high-entropy string, e.g.
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`), update
   `config.yaml` with it; keep the old config (the step-1 backup).
3. Re-encrypt the stored provider keys: decrypt with the old key,
   re-encrypt with the new one (it also encrypts any pre-2.2 legacy
   plaintext rows):

   ```sh
   .venv/bin/python scripts/reencrypt_settings_secrets.py \
       --config config.yaml --old-config /backup/config.yaml
   ```

   Keys it cannot decrypt with either key are reported as ORPHANED — they
   are unrecoverable and must be re-entered via the Settings UI (the
   script exits 1 in that case).
4. Start the app and verify each provider with its Test button; keep the
   backup until confirmed.

The same script without `--old-config` is the one-off migration after
upgrading to task 2.2: it encrypts any pre-2.2 plaintext rows with the
current key. It is idempotent — safe to run again.

Rotating `secret_key` needs no re-encryption — it only invalidates active
sessions.

## Sidecar recipes

Local providers run outside LocalBachelor; you manage them. Open
`/settings` after signing in to configure endpoints, model IDs, optional
API keys (Fernet-encrypted at rest, masked in the UI), and verify each
provider with its **Test connection** button. Administrators also have an
**Admin defaults** tab on `/settings` to publish shared defaults that
every user inherits unless they override a setting personally.

### Chat — serve any GGUF model with llama-server (one command)

```sh
llama-server -m /path/to/Qwen3.8-27B-Q4_0.gguf --host 127.0.0.1 --port 8080
```

Then in Settings → Chat: pick **OpenAI-compatible**, set base URL to
`http://127.0.0.1:8080/v1` (schemeless host/IP values like `127.0.0.1:8080/v1`
auto-prepend `http://`), leave API key empty for local servers, and click
**Fetch models** or **Test connection** to auto-discover the served model ID
from `/models`.

### Embeddings — serve any GGUF embedding model with llama-server (one command)

```sh
llama-server -m /path/to/embedding-model.gguf --embedding --host 127.0.0.1 --port 8081
```

(Add `--pooling mean` or `--pooling cls` if your model card specifies a
pooling mode.) Then in Settings → Embeddings: set base URL to
`http://127.0.0.1:8081/v1`, model ID to the server-reported model name (usually
the GGUF filename), leave API key empty for local servers, and optionally set
query/passage prefixes (for example `query: ` / `passage: ` for E5 models) and
the expected dimension (`0` auto-detects the dimension on Test; a positive
number enforces a strict dimension check). All vectors are L2-normalized before
storage and cosine search. Changing the embedding model, dimension, or prefixes
makes the existing index incompatible and requires a full re-index
(architecture.md §5).

### Web search

- **DuckDuckGo** — keyless, no server needed; the default.
- **SearXNG** — self-host (e.g. the official `searxng/searxng` Docker image)
  or point at any public instance; enter the instance URL in Settings →
  search.

Search results are candidate cards only: snippets never enter the chat
context, and "Add to sources" is an explicit per-card action.

## Configuration

`config.yaml` (gitignored) = bootstrap only: `secret_key`, `settings_key`,
`db_path`, `data_dir`, `host` (default `127.0.0.1`; `0.0.0.0` for LAN opt-in
with UI warning), `port`. All other settings live in the DB and are edited
via the UI.

## Network access modes

| `host` in `config.yaml` | Reachable from | Warning |
|---|---|---|
| `127.0.0.1` (default) | This device only (loopback) | None |
| `0.0.0.0` | The local network (LAN opt-in) | Startup log warning + UI banner |

The default is loopback-only. Setting `host` to anything other than
`127.0.0.1` / `localhost` / `::1` is an explicit opt-in: the app logs a
startup warning and renders a dismissible warning banner in the UI
(dismissed state persists client-side in `localStorage` while the server
startup warning log always remains intact) so the operator is aware the
instance is reachable from other devices on the network.

Cookies always carry `SameSite=Lax`; the `Secure` flag is added when the
request arrives over HTTPS (direct scheme or a terminating proxy's
`X-Forwarded-Proto`), so plain-HTTP loopback and HTTPS-behind-proxy both
work.

## Cookies

All cookies use `SameSite=Lax` and get the `Secure` flag when the request
arrives over HTTPS (direct scheme or a proxy's `X-Forwarded-Proto`), so
they work over plain HTTP on the default loopback bind.

| Cookie | Purpose | httpOnly | Max age |
|---|---|---|---|
| `lb_session` | Auth session (compact signed token); a fresh token is issued on every login | yes | 7 days |
| `lb_csrf` | CSRF double-submit token; **JS-readable by design** — the page copies it into the `X-CSRF-Token` header (or a hidden form field) on mutating calls | no | 30 days |
| `lb_lang` | UI language preference (en/uk) | yes | 365 days |
| `lb_theme` | Theme preference (light/dark) | yes | 365 days |

`lb_csrf` is an unsigned random value held only in the client's cookie
(double-submit; it is not a secret) and is rotated whenever a session is
established. See architecture.md §13 for the security model.

## Deployment

Before deploying to a target Linux server, run the environment probe ON
THE SERVER. It verifies the interpreter and SQLite the app will run under
and exits 0 only if every critical check passes:

```sh
# on the server, from the repo root
.venv/bin/python scripts/probe_env.py
```

Always run it with the app venv's Python (`.venv/bin/python`), not the
system one — the SQLite version and installed extensions differ per
interpreter. Exit code 0: the host is deployable. Exit code 1: at least
one critical check failed; the output names it and suggests the fix.
After a passing run, paste the found versions into `architecture.md`
section 17 (Open decisions, item 7).

| Check | What it means | If it fails |
|---|---|---|
| `python` | The interpreter is Python 3.12+ (locked stack). | Install Python 3.12 (distro package, pyenv, or deadsnakes PPA) and re-run the probe with it. |
| `sqlite_wal` | The SQLite linked by that interpreter supports WAL journal mode — the single-file DB runs in WAL (architecture.md §15). | Make the interpreter link a modern SQLite (WAL is standard since 3.7.0). |
| `fts5` | FTS5 virtual tables work — the BM25 half of hybrid retrieval. | Use a SQLite build with FTS5 (most distro builds include it) so the interpreter links it. |
| `sqlite_vec` | The sqlite-vec extension loads and `vec0` vector tables roundtrip — the vector half of retrieval. | `pip install sqlite-vec` in the app venv. If the package is installed but loading fails with `not authorized`, the interpreter's SQLite was built without loadable extensions — use a Python build that allows them. Alternatively set `SQLITE_VEC_PATH` to a system `vec0` shared library. |
| `fts5_icu` | Optional: the ICU tokenizer for FTS5 (better uk/en tokenization). | Not required — FTS5 falls back to `unicode61` (architecture.md §17 item 3). To enable, use a SQLite build compiled with ICU. |

### Installing the systemd service

Generate a valid system unit for this host and install it to
`/etc/systemd/system/<name>.service`. The script fills in the venv's
Python, the repo root (`WorkingDirectory`), and the absolute `config.yaml`
path (`ExecStart` mirrors the CLI above); it sets `User=`/`Group=` to the
invoking user (or `--user <name>` for a dedicated account) and
`WantedBy=multi-user.target`. The unit contains no secrets — the bootstrap
keys stay in the gitignored `config.yaml`.

```sh
# 1. Print the unit without writing anything
.venv/bin/python scripts/install_systemd.py --dry-run

# 2. Install it (needs root; an existing unit is refused without --force)
sudo .venv/bin/python scripts/install_systemd.py

# 3. What the script prints next (or pass --apply to step 2 to run it):
sudo systemctl daemon-reload
sudo systemctl enable --now local-bachelor.service
```

The unit starts the app only once `config.yaml` exists and
`alembic upgrade head` has been run (first-run steps above); without it the
service fails its preflight and reports degraded.

Fallback — manual: `deploy/local-bachelor.service` is a reference template
(placeholder paths + the `%h` user-unit spec); copy it to
`~/.config/systemd/user/` or `/etc/systemd/system/` and edit the two paths
and `WantedBy=` yourself, per the comments in the template.

## Deployment smoke test

A cross-platform end-to-end check that a fresh checkout deploys correctly.
Runs in a throwaway temp directory — **never** touches the repo's
`config.yaml` or `data_dir`.

```sh
# Full end-to-end (temp dir: config → migrate → start → endpoint checks)
python scripts/deploy_smoke.py --clean

# Check a running server (skips install/migrate/start)
python scripts/deploy_smoke.py --live --base-url http://192.168.1.50:8000
```

Exit code 0: all checks passed. Non-zero: a check failed (the failing
check is named in the output). Run it on a target server after deployment
to confirm the instance is serving.

## Evaluations

- `evals/docs/` — two sample documents, ~500 words each, with numbered
  sections: `en_bear_monitoring.md` (EN) and `uk_bear_population.md` (UK).
- `evals/fixtures/sample_qa.json` — 8 QA fixtures in the
  architecture.md §16 format, four per document, covering all four fixture
  types (`exact_name`, `paraphrase`, `multi_source`, `unanswerable`).
  `unanswerable` fixtures have empty `expected` and feed the abstention
  tier; they are excluded from recall.

Convention: `expected.chunk_ids` / `expected.source_ids` use stable document
anchors (`<doc-stem>#<section>`, e.g. `en_bear_monitoring#2`). The eval
runner resolves anchors to active chunk/source IDs after ingesting
`evals/docs/` into an isolated temporary database and writes versioned JSON
runs matching `architecture.md` §16 (gitignored under `evals/runs/`):

```sh
# Run retrieval evaluation with offline deterministic hash embeddings
.venv/bin/python scripts/run_evals.py --output-dir evals/runs --run-id baseline

# Run all 3 tiers (retrieval + grounding + abstention in sources_only mode)
.venv/bin/python scripts/run_evals.py --output-dir evals/runs --run-id full-mvp \
    --chat-base-url http://127.0.0.1:8080/v1 --chat-model Qwen3.8-27B-Q4_0.gguf

# Benchmark alternate chunking / RRF parameters and compare runs
.venv/bin/python scripts/run_evals.py --chunk-target 250 --chunk-overlap 40 --rrf-k 30 --run-id exp1
.venv/bin/python scripts/run_evals.py --compare evals/runs/baseline.json evals/runs/exp1.json
```

## Status

**MVP Checkpoint reached — Phases 0–5 are complete:**
- **Phase 4 (Retrieval & retrieval eval):** hybrid retrieval combining FTS5
  BM25 (`unicode61`) + `SQLiteVecStore` cosine KNN via RRF (`k = 60`),
  strict owner/project and `sources.active_index_version = chunks.index_version`
  filtering, parent chunk expansion with deduplication, settings-driven
  `top_k`, `POST /api/retrieval` debug trace, UA+EN eval fixtures with
  `recall@5`/`recall@10`, versioned JSON eval runner (`scripts/run_evals.py`),
  and the pluggable `Reranker` protocol (`IdentityReranker` v1 stub).
- **Phase 5 (Grounded chat, citations, provenance):** English system prompt
  templates with protected placeholders (`{{sources}}`, `{{notes}}`) for
  both `sources_only` (strict grounding) and `assisted` (flexible chat +
  sources, works with 0 sources or no embeddings), migration `0004`
  (`conversations`, `messages`, `notes`) with tenant-scoped repositories and
  all 9 A≠B negative isolation suites, chat-tokenizer context budget
  truncation (`prompt_context_budget`, default 6000 tokens), SSE chat
  streaming (`token` → `citations` → `done` | `error`) with stream-then-validate
  citation validation and versioned `provenance_schema_version: 1` persisted
  only after validation, Ink/Чорнило streaming Chat UI with clickable
  `[S<n>]` pills jumping to highlighted chunk spans in the document viewer,
  Notes CRUD + Save Answer (preserving citations) + live `/notes` tab +
  request-scoped "Notes as context" toggle, admin-only System Prompt Editor
  (`/admin` & `/api/admin/prompts`), and Tier 2/3 grounding + abstention evals
  wired into the eval runner.

See `roadmap.md` for the full task list and `architecture.md` for all
normative contracts. Phase 6 (web discovery) is next; post-MVP provider
adapters (tasks 2.8–2.11) remain deferred until after MVP validation.
