# Task 28: Browse by tag or folder without a text query

## Description
Let `search_vault` answer "which notes carry this tag" and "what lies in this folder"
without a text query, in one call.

## Context
"Есть ли у меня заметки с тегом project?" made the model send `search_vault(tag="project")`.
The tool requires `query`, so the server rejected the call, the model invented a text
query and tried again: two to four model steps and 3 to 8 seconds lost, and one such turn
ended in the apology. A second brain is browsed, not only searched.

## Locked decisions
1. `search_vault(query: str = "", tag: str = "", folder: str = "", limit: int = 5)`. With
   a query nothing changes. With an empty query and a tag or a folder, the tool lists the
   matching notes: path and first heading line, ordered by path, at most `limit`. With
   all three empty it keeps today's `EMPTY_CONTENT` error.
2. Listing order is the path: deterministic, and good enough to browse. No ranking.
3. One note appears once, however many chunks it has.
4. The schema stays flat (`str`, `int`), and `query` becomes optional in the tool's
   signature. The step protocol sends only non-empty fields, so this is what lets the
   model's first attempt succeed.
5. The system prompt's line for `search_vault` in `src/notekeeper_bot/graph/steps.py`
   says that a tag or a folder alone lists notes. It changes there and nowhere else: the
   `system` prompt stays byte-identical between turns.

## Acceptance Criteria
- [ ] DB-backed tests: tag only, folder only, tag and folder, and all empty (error). A note with several chunks is listed once.
- [ ] An eval: the tag question is answered after exactly one `search_vault` call, and the MCP log shows no "rejected arguments" line for it.
- [ ] A search with a query returns what it returned before this task.
- [ ] `make lint` is green and `pytest -m "not eval"` passes against a live database.
- [ ] `docs/MCP_CONTRACT.md` describes the browse mode.

## Execution Checklist
- [ ] Listing query in `src/notekeeper_mcp/storage/repository.py`.
- [ ] `search_vault` in `src/notekeeper_mcp/server.py`: optional `query`, the three cases.
- [ ] Tests and the eval.
- [ ] System prompt line and `docs/MCP_CONTRACT.md`.

## Dependencies
- Depends on: nothing. It does not need the new embedder.
- Task directory: `todo/retrieval-quality/`

## Deliverable
Filled in after completion.
