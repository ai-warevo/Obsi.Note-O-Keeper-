# Task 24: Retrieval benchmark, recall@5 and recall@20 on the real vault

## Description
Add one command that measures how often `search_vault` returns the note a question was
written about. Every later change to the embedder, the reranker or the search parameters
is then judged by a number instead of by one example.

## Context
The owner asked "какой у меня пк"; the model searched, got five unrelated notes and
answered that there is no note. The note exists and is indexed. One example cannot say
how often this happens, and the evals cannot either: their fixture vault has 4 notes.
Numbers are in `OVERVIEW.md`.

## Locked decisions
1. The benchmark measures the product path: it calls `search_vault` with `limit = 20` on
   a running MCP server over Streamable HTTP, the way the bot's bridge does.
2. Questions come from the vault. A separate `--generate` mode has the LLM write, for
   the first chunk of each sampled note, the question the owner would ask that this note
   answers: two in Russian, one in English requested. One question per note covers more
   notes than three per chunk would; the same-note Russian/English pair is carried by
   the probes. The set is written once and replayed for every model under test, so
   results stay comparable. The language of a question is detected from its text, not
   trusted from the request: Qwen4 answered 8 of the 60 "Russian" prompts in English.
3. A fixed list of hand-written cross-lingual probes completes the set. The PC-build note
   is the first probe.
4. The vector-only rank is printed next to the hybrid result. It tells "the embedder never
   found it" from "the fusion buried it".
5. The tool imports no `notekeeper_*` package: it talks to the MCP server, the embedder
   endpoint and PostgreSQL directly. The layer contracts in `AGENTS.md` §1 stay untouched.
6. No new dependency: `mcp`, `asyncpg` and `openai` are already in the workspace.

## Acceptance Criteria
- [x] `uv run python tools/retrieval_benchmark.py --generate` writes the question set under `tmp/` (git-ignored): at least 60 generated questions and 5 cross-lingual probes, each with its target note path.
- [x] `uv run python tools/retrieval_benchmark.py` replays a saved set and prints recall@5, recall@10, recall@20 and MRR@10 for the hybrid path and recall@20 for the vector-only path, split by the language the question is actually written in.
- [x] Replaying the same file makes no LLM call and gives the same numbers for the same index.
- [x] `search_vault` accepts `limit = 20` (`clamp_limit` is 1..20); the bot's default stays 5 and the 16 KB client cap is unchanged.
- [x] The baseline for `nomic-embed-text-v1.5` is recorded under Deliverable.
- [x] `make lint` stays green.

## Execution Checklist
- [x] Read `src/notekeeper_mcp/storage/repository.py` (`_SEARCH_SQL`) and `tools/release/smoke_image.py` for the conventions already used in this repository.
- [x] `--generate`: sample chunks deterministically, one LLM request per chunk against `NK_EVAL_LLM_URL` / `NK_EVAL_LLM_MODEL` / `NK_EVAL_LLM_API_KEY`.
- [x] Run mode: open one MCP session, call `search_vault(query=<question>, limit=20)`, read the frame order, rank = position of the first hit whose path is the target.
- [x] Detect the question language from its text (Cyrillic) instead of the requested one.
- [x] Vector-only rank: embed the question through the embedder endpoint with the configured query prefix, then `rank() OVER (ORDER BY embedding <=> q)`.
- [x] Print the table; write the baseline into Deliverable.

## Dependencies
- Depends on: nothing.
- Needs a running stack (MCP, PostgreSQL, embedder, LLM) and a real vault: the set is only meaningful on the owner's notes.
- Task directory: `todo/retrieval-quality/`

## Deliverable

Baseline for `nomic-embed-text-v1.5` on the owner's vault, 2026-12-12, measured from the
task-024 working tree against the index built by the running stack (137 notes, 1761
chunks). The temporary MCP server ran the same code on a copy of the vault; hashes
matched (`reindexed=0`), so nothing was re-embedded. Replay made no LLM call.

    uv run python tools/retrieval_benchmark.py \
      --mcp-url http://127.0.0.1:4250/mcp \
      --db-dsn "$DB_DSN" \
      --json tmp/retrieval_nomic.json

| set | n | recall@5 | recall@10 | recall@20 | MRR@10 | vector@20 |
|---|---|---|---|---|---|---|
| all | 65 | 0.231 | 0.292 | 0.354 | 0.219 | 0.323 |
| ru, generated | 32 | 0.156 | 0.188 | 0.250 | 0.160 | 0.219 |
| en, generated | 28 | 0.286 | 0.357 | 0.429 | 0.251 | 0.393 |
| probes | 5 | 0.400 | 0.600 | 0.600 | 0.420 | 0.600 |

* The PC-build note `Areas/PC/build_current_my.md` ranks 1696 and 1700 (vector) for the
  two Russian probes and 10 (hybrid and vector) for the English one; for "какой у меня
  пк" it is outside the twenty the fusion returns.
* The set is 60 generated questions (2 Russian : 1 English requested) plus 5 probes,
  under `tmp/`, never committed. 8 of the 60 came back in English despite the Russian
  request; the tool labels questions by their text, so the rows above are actual language.
* `limit` was raised from 10 to 20 so the hybrid path exposes the twenty candidates the
  fusion already ranks; the bot still asks for 5 and its 16 KB output cap is unchanged.
