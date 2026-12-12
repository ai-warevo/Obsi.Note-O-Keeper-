# Obsi.Note-O-Keeper

> **Personal AI Knowledge Manager** — an autonomous Python-based manager for a local Obsidian Markdown vault, split into a core MCP server (`notekeeper_mcp`) and a thin Telegram Bot API wrapper (`notekeeper_bot`).

## Project Concept (STAR)

### **S — Situation**
A local Obsidian Markdown vault (`.md` files) is ideal for personal knowledge management because it stays under full user ownership and syncs cleanly via Git or Syncthing. However, managing it on the go from a phone is clunky: the mobile app is heavy for quick captures, and searching a growing knowledge base turns into manual file browsing. Furthermore, an existing AI assistant (`smlq_sfw`) lacks safe, structured access to these notes to ground its conversations in personal context.

### **T — Task**
Design and build an autonomous, Python-based AI knowledge manager split into two decoupled components:
1. **A core MCP server (`notekeeper_mcp`)** that indexes the Markdown vault in real time, keeps it synced with a remote Git repository, and exposes safe, typed tools for semantic retrieval and granular note mutations.
2. **A thin Telegram client (`notekeeper_bot`)** built on Bot API and `LangGraph` for fast mobile management with Human-in-the-Loop diff reviews, while allowing the exact same MCP server to plug into external agents (including the `smlq_sfw` userbot and local coding IDEs).

### **A — Action**
* **Hybrid Search Index (Single Source of Truth + `pgvector`):** Plain `.md` files remain the canonical storage on disk (preserving YAML frontmatter, hierarchical `/`-tags and relative Markdown links; `[[wikilinks]]` only when `VAULT_WIKILINKS=true`). A background file watcher (`watchdog`) tracks changes by content hash, splits notes by headings (`H1`–`H3`), cutting over-long sections so every chunk fits one embedding input, embeds chunks via a local embedding server (`Qwen3-Embedding-0.6B`, 1024 dimensions, multilingual), and syncs them into PostgreSQL (`pgvector` + full-text `tsvector`).
* **Safe Mutations & Git Synchronization:** Typed MCP tools (`search_vault`, `read_note`, `create_note`, `append_to_note`, `update_section`, `delete_note`) enforce strict vault-root path confinement, per-file write locks, soft deletion into `.trash/`, immediate local Git commits tagged with the calling client's identity, and a serialized background Git remote sync worker.
* **Two-Component Architecture (FastMCP + LangGraph Telegram Bot):**
  * The server runs over MCP (Streamable HTTP / SSE) using flat, grammar-safe JSON Schemas compatible with `llama.cpp`.
  * The `aiogram 3` + `LangGraph` Telegram bot acts as a thin MCP client locked to `ALLOWED_USER_ID`, using native graph `interrupt()` checkpoints to pause before destructive mutations and run an `[✅ Approve] / [✏️ Request Changes] / [❌ Cancel]` review loop.

### **R — Result**
* **Frictionless Mobile Capture & Review:** Any thought can be sent to Telegram on the go—the bot locates the right note, renders a unified diff for edits, lets the user iteratively refine changes, and commits them cleanly to Git.
* **Shared Knowledge Backbone:** A single live index simultaneously serves the personal Telegram bot, the C++23 `smlq_sfw` userbot, and desktop AI agents without duplicate watchers or write conflicts.
* **Full Privacy & Recoverability:** By default the whole stack (LLM, embeddings, vector DB, and Markdown vault) runs locally, with every AI mutation reversible via Git or `.trash/`. The LLM and embedding endpoints are OpenAI-compatible URLs with optional bearer keys, so the same images also run against an external API.

## Documentation
* [AGENTS.md](AGENTS.md) — Non-negotiable engineering rules, layer boundaries, and verification gate.
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Requirements (BR/FR/NFR), component diagrams, and LangGraph state machine.
* [docs/DATABASE.md](docs/DATABASE.md) — PostgreSQL + `pgvector` schema, incremental SHA-256 sync, and RRF hybrid query.
* [docs/MCP_CONTRACT.md](docs/MCP_CONTRACT.md) — Flat JSON Schemas and edge-case rules for all MCP tools.
* [todo/](todo/) — Task plans in progress: one directory per plan, an `OVERVIEW.md` and `task_XX.md` files.
* [docs/TEST_SCENARIOS.md](docs/TEST_SCENARIOS.md) — End-to-end user journeys (UC-01…UC-05) mapped to concrete acceptance and live eval tests.
* [examples/vault/](examples/vault/) — Sanitized fictional PARA vault (relative Markdown links, wikilinks off): the format contract for the indexer, the core tests and the Evals.

## CI / Verification
The `AGENTS.md §4` gate is defined once in the [Makefile](Makefile) and enforced by GitHub Actions on every PR and push to `main` (`check-python` and `smoke-compose`; logic in `ai-warevo/.github`, this repo only passes inputs).

* `make ci-fast` — ruff, mypy, import-linter, the 300-line cap and the test suite; DB-backed tests skip offline.
* `make ci-deep` — the same against a live database; this is what CI runs. Needs `docker compose up -d postgres` and `export NK_TEST_DB_DSN=postgresql://notekeeper_user:notekeeper_secret_change_me@127.0.0.1:5432/notekeeper_db`. `make test-live` exits non-zero when the variable is unset, so a missing database can never look like a green suite.
  * A local volume created before the `notekeeper_user` / `notekeeper_db` rename keeps its old names (`initdb` runs only on an empty volume): `docker compose down -v` and `up` again, or set `DB_USER` / `DB_NAME` in `.env` to the old values.
* `make smoke && make smoke-down` — what `smoke-compose` runs: build both images, start `postgres` + `notekeeper-mcp` on an empty vault, wait for `GET /health` = 200 on `:4242`, then list the six registered MCP tools.
* Evals (`uv run pytest -m eval`) stay local: they need live llama.cpp for the LLM and for embeddings (`:6971`, the `notekeeper-embed` service). The LLM defaults to `:6969` / `gemma-3-12b-it`; for Qwen4 prefix the command with `NK_EVAL_LLM_URL=http://127.0.0.1:8081/v1 NK_EVAL_LLM_MODEL=qwen4-35b-a3b NK_EVAL_LLM_API_KEY=<the server's key>`.

## Run locally

```bash
cp .env.example .env   # once: bot token, allowed user ids, and where the vault is
make run               # docker compose up -d --build: postgres, notekeeper-embed, notekeeper-rerank, notekeeper-mcp, notekeeper-bot
make down              # docker compose down; the database volume is kept (make smoke-down deletes it)
```

* **Vault:** `VAULT_ROOT` in `.env`. `uv run python -m notekeeper_mcp` reads that path as is; `make run` bind-mounts the same host path into the MCP container as `/vault` (`VAULT_HOST_PATH` overrides the host path for compose alone). The directory must exist before `make run` and be writable by uid 10001: Docker creates a missing one empty and root-owned, and the MCP then indexes nothing and fails on `git init`. The path is resolved by the Docker daemon, not by your shell: when `docker compose` runs inside a container or against a remote context, set `VAULT_HOST_PATH` to the vault's path in the daemon's own filesystem.
* **The LLM** comes from an OpenAI-compatible server on the host, started before `make run`: Qwen4-35B-A3B on `:8081`. Compose fixes its URL at `host.docker.internal:8081` (`docker-compose.yml`); for `uv run` it is `AI_LLM_URL` in `.env`. `AI_LLM_MODEL` and `AI_API_KEY` in `.env` apply to both; the Qwen4 server answers 401 without its key.
* **Embeddings are part of the stack:** the `notekeeper-embed` service runs llama.cpp with the GGUF that `EMBED_GGUF_HOST_PATH` + `EMBED_GGUF_FILE` name (a path the Docker daemon sees, like `VAULT_HOST_PATH`), and publishes it on `127.0.0.1:6971`. The MCP container reads it over the compose network at `notekeeper-embed:8080`; `uv run` uses `AI_EMBED_URL` from `.env` (`http://localhost:6971/v1/embeddings`). The model must produce the 1024-dimensional vectors `note_chunks.embedding` holds, and its prefixes go in `AI_EMBED_PREFIX_DOCUMENT` / `AI_EMBED_PREFIX_QUERY` (`docs/DATABASE.md` §3). Changing `AI_EMBED_MODEL` re-embeds the whole vault once on the next start; a restart with the same model indexes nothing.
* **The reranker is in the stack and optional:** `notekeeper-rerank` runs llama.cpp with `bge-reranker-v2-m3` (`RERANK_GGUF_HOST_PATH` + `RERANK_GGUF_FILE`, published on `127.0.0.1:6972`) and re-orders the twenty candidates `search_vault` found. It buys recall: on the 65-question benchmark recall@5 goes from 0.554 (fusion) to 0.631, and it costs about 80 ms p50 per search (P95 158 ms with it, 48 ms without - reported, not hidden: `todo/retrieval-quality/OVERVIEW.md`). Empty `AI_RERANK_URL` turns it off; a reranker that is down, slow, or the wrong model never fails a search — the fusion order is returned, and a model that fails its startup sanity pair is disabled (`docs/DATABASE.md` §4).
* **A wrong dimension or a changed model** is loud, not silent: startup fails with a message naming both numbers when the model's vectors do not fit the column, and the indexer logs `embedding model changed (<old> -> <new>)` before it purges and re-embeds. Without any embeddings the MCP stays healthy but indexes nothing.
* **Proof that the vault being served is yours** (a wrong or empty mount path is still `healthy`):

```bash
docker compose logs notekeeper-mcp | grep reconciled
docker compose exec -T notekeeper-mcp sh -c 'find /vault -name "*.md" | wc -l'   # must equal your vault's note count
```

## Deployment & release

**This repository's `docker-compose.yml` (with its `prometheus` / `grafana` profile) is the local development environment.** Production is the `vpsqa` stack, which pulls the released images and owns its own Postgres, Prometheus and network:

| Concern | Local (this repo) | Production (`vpsqa`) |
|---|---|---|
| Images | built here (`docker compose build`) | `ghcr.io/ai-warevo/notekeeper-{mcp,bot}:${NOTEKEEPER_VERSION}` |
| Database | compose `postgres` service | the stack's single Postgres: database `notekeeper_db`, role `notekeeper_user`, `CREATE EXTENSION vector` |
| Bot HTTP | `127.0.0.1:8080` (`/health` + `/metrics`) | `notekeeper-bot:8080`, nothing published |
| MCP HTTP | `4242` | `notekeeper-mcp:4242`, nothing published |
| Vault | the `VAULT_ROOT` path from `.env` (default `./vault`) | `/opt/vpsqa/vault`, RW bind owned by uid 10001 |
| Git remote | optional | private repository over SSH: read/write deploy key mounted read-only, `GIT_SSH_COMMAND='ssh -i <key> -o StrictHostKeyChecking=accept-new'` |
| LLM / embeddings | local llama.cpp, no keys | external OpenAI-compatible API (`AI_LLM_URL`, `AI_EMBED_URL`) with `AI_API_KEY` / `AI_EMBED_API_KEY` |

Both services expose exactly one HTTP port each: `/health` and `/metrics` on `4242` (MCP) and `8080` (bot). The bot's port is a deployment constant, not a setting.

Settings come from the environment (`.env` for compose). The ones production must set:

| Variable | Service | Meaning |
|---|---|---|
| `TG_BOT_TOKEN`, `TG_ALLOWED_USER_IDS` | bot | required; other users are dropped silently |
| `AI_LLM_URL`, `AI_LLM_MODEL`, `AI_API_KEY` | bot | chat completions endpoint; it must support `response_format: json_schema` (every model call is one grammar-constrained step). The key is sent as `Authorization: Bearer <key>`; empty keeps the `Bearer local` placeholder a local llama.cpp ignores |
| `AI_EMBED_URL`, `AI_EMBED_MODEL`, `AI_EMBED_API_KEY` | mcp | embeddings endpoint; empty key sends no header. The model must produce 1024-dimensional vectors. Changing the model name re-embeds the whole vault once |
| `AI_RERANK_URL`, `AI_RERANK_MODEL`, `AI_RERANK_API_KEY` | mcp | optional `/v1/rerank` endpoint that re-orders the twenty candidates; empty URL = off, and a failed call falls back to the fusion order |
| `AI_EMBED_PREFIX_DOCUMENT`, `AI_EMBED_PREFIX_QUERY` | mcp | that model's prefix convention on each side (empty document prefix for Qwen3-Embedding) |
| `DB_DSN` | both | the stack's Postgres over its internal hostname |
| `VAULT_GIT_SYNC_INTERVAL_SEC` | mcp | `pull --rebase` + `push` cadence (default `300`) |
| `VAULT_ROOT`, `GIT_SSH_COMMAND` | mcp | `/vault` (the container path of the bind mount) and the SSH command that names the deploy key |

**Releasing**

1. Set `VERSION` to the release number (bare `X.Y.Z`, no `v`).
2. Push `main` and wait for a green `on_push__main`.
3. Actions → `on_wfd__release` → *Run workflow* on `main`. It reads `VERSION`, builds both images, runs `tools/release/smoke_image.py` inside each, and only then pushes `ghcr.io/ai-warevo/notekeeper-mcp` and `…/notekeeper-bot` as `:<VERSION>` and `:latest`.
4. The first push ever creates each package as **private**. Make both public once, by hand: organisation → Packages → package → *Package settings* → *Change visibility*. This is irreversible, and it is what lets the VPS pull without a `docker login`.
5. In the `vpsqa` stack set `NOTEKEEPER_VERSION=<VERSION>` and deploy `notekeeper-mcp` and `notekeeper-bot` together (one version, one MCP contract).

Base images in both Dockerfiles are pinned by digest; the update recipe is in each Dockerfile.
