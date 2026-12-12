# Task 25: Multilingual embedding model, switched by measurement

## Description
Replace the English-only `nomic-embed-text-v1.5` with a multilingual model the owner
downloads, serve it from notekeeper's own stack, re-index the vault and prove the gain
with the benchmark from Task 24.

## Context
`nomic-embed-text-v1.5` was trained on English. For a Russian query it places unrelated
Russian notes at 0.24–0.29 and the English PC-build note at 0.54, place 1696 of 1761. No
number of dimensions fixes that: the same 768-dimension model ranks the note first for
`RTX 4080` and seventh for `PC build`. Baseline: `OVERVIEW.md`.

## Locked decisions
1. notekeeper serves its own embedder. `docker-compose.yml` gains a `notekeeper-embed`
   service (the llama.cpp server image already used, pinned by digest like the others);
   the model file is bind-mounted from `${EMBED_GGUF_HOST_PATH:?}`, a path the Docker
   daemon sees, like `VAULT_HOST_PATH`. `notekeeper-mcp` then reads
   `http://notekeeper-embed:8080/v1/embeddings` instead of `host.docker.internal:6970`.
   The `smlq_sfw` embedder is not touched.
2. Prefixes are configuration with the nomic strings as defaults: `AI_EMBED_PREFIX_DOCUMENT`
   and `AI_EMBED_PREFIX_QUERY` (for example `passage: ` and `query: ` for e5 models).
   `AGENTS.md` §2 then says "the prefixes of the configured model" instead of "nomic".
3. Stored vectors name their model. A migration adds an index metadata row with the
   embedding model; when it differs from `AI_EMBED_MODEL` at startup, the indexer purges
   and re-embeds every chunk and logs it. Silently mixing two models' vectors is the
   failure this prevents.
4. A model that is not 768-dimensional needs a migration of `note_chunks.embedding` and
   of `docs/DATABASE.md`. 1024 only with the owner's go-ahead: the model is their choice.
5. The server fails fast with a readable error when the model's dimension does not match
   the column, instead of indexing nothing.
6. About 1.5 GB of VRAM remain next to Qwen4. A model that fits runs on GPU; a larger one
   runs on CPU with its per-query latency measured. NFR-01 (`search_vault` P95 < 150 ms)
   either holds or the new P95 is reported to the owner.

## Requirements for the model file
* GGUF, because the server image is llama.cpp.
* Russian and English.
* Candidates: `intfloat/multilingual-e5-base` (768, no migration) or
  `Qwen3-Embedding-0.6B` (1024, migration). Neither is measured on this vault yet.

## Acceptance Criteria
- [ ] `make run` starts the embedder with the stack; a search works with the `smlq_sfw` embedder stopped.
- [ ] Benchmark (Task 24): recall@5 at least 0.90 on the generated set, at least 4 of 5 cross-lingual probes in the top 5, and the PC-build note in the top 5 for "какой у меня пк".
- [ ] Changing `AI_EMBED_MODEL` re-embeds the whole vault exactly once, automatically; a restart with the same model re-embeds nothing.
- [ ] A wrong dimension stops the MCP server at startup with a message naming both numbers.
- [ ] `make lint` is green, `pytest -m "not eval"` passes against a live database, one DB-backed test covers the model-mismatch re-embed, and the evals pass on Qwen4.
- [ ] `.env.example`, `README.md` (Run locally), `docs/DATABASE.md`, `docs/ARCHITECTURE.md` and `AGENTS.md` (prefix rule) describe the new setup.

## Execution Checklist
- [ ] Wait for the owner's model file and its path (external input). Record dimension, prefix convention and licence under Deliverable.
- [ ] Migration for the index metadata; startup check and full re-embed in the indexer.
- [ ] Dimension check at startup.
- [ ] Prefixes from settings in `src/notekeeper_mcp/storage/embedder.py` and `src/notekeeper_mcp/config.py`.
- [ ] `notekeeper-embed` compose service, `.env.example` variables, `docker-compose.yml` wiring of `AI_EMBED_URL`.
- [ ] Re-index; run the benchmark; record before and after.
- [ ] Docs and `AGENTS.md`.

## Dependencies
- Depends on: task_024 (the number that decides).
- External input: the model file, downloaded by the owner.
- Task directory: `todo/retrieval-quality/`

## Deliverable
Filled in after completion.
