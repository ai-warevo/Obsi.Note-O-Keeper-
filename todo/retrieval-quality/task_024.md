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
2. Questions come from the vault. A separate `--generate` mode has the LLM write, for a
   sample of chunks, the question the owner would ask that this chunk answers: two in
   Russian, one in English. The set is written once and replayed for every model under
   test, so results stay comparable.
3. A fixed list of hand-written cross-lingual probes completes the set. The PC-build note
   is the first probe.
4. The vector-only rank is printed next to the hybrid result. It tells "the embedder never
   found it" from "the fusion buried it".
5. The tool imports no `notekeeper_*` package: it talks to the MCP server, the embedder
   endpoint and PostgreSQL directly. The layer contracts in `AGENTS.md` §1 stay untouched.
6. No new dependency: `mcp`, `asyncpg` and `openai` are already in the workspace.

## Acceptance Criteria
- [ ] `uv run python tools/retrieval_benchmark.py --generate` writes the question set under `tmp/` (git-ignored): at least 60 generated questions and 5 cross-lingual probes, each with its target note path.
- [ ] `uv run python tools/retrieval_benchmark.py` replays a saved set and prints recall@5, recall@20 and MRR for the hybrid path and recall@20 for the vector-only path, split by question language.
- [ ] Replaying the same file makes no LLM call and gives the same numbers for the same index.
- [ ] The baseline for `nomic-embed-text-v1.5` is recorded under Deliverable.
- [ ] `make lint` stays green.

## Execution Checklist
- [ ] Read `src/notekeeper_mcp/storage/repository.py` (`_SEARCH_SQL`) and `tools/release/smoke_image.py` for the conventions already used in this repository.
- [ ] `--generate`: sample chunks deterministically, one LLM request per chunk against `NK_EVAL_LLM_URL` / `NK_EVAL_LLM_MODEL` / `NK_EVAL_LLM_API_KEY`.
- [ ] Run mode: open one MCP session, call `search_vault(query=<question>, limit=20)`, read the frame order, rank = position of the first hit whose path is the target.
- [ ] Vector-only rank: embed the question through the embedder endpoint with the configured query prefix, then `rank() OVER (ORDER BY embedding <=> q)`.
- [ ] Print the table; write the baseline into Deliverable.

## Dependencies
- Depends on: nothing.
- Needs a running stack (MCP, PostgreSQL, embedder, LLM) and a real vault: the set is only meaningful on the owner's notes.
- Task directory: `todo/retrieval-quality/`

## Deliverable
Filled in after completion.
