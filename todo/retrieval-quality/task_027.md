# Task 27: Search parameters set by the benchmark

## Description
Decide each tunable of `search_vault` by the benchmark, and change only what it proves.
The candidates: how many notes the bot receives (5 today), the candidate pool (20), the
fusion constant k (60), the full-text part, and a similarity floor once distances mean
something for the new model.

## Context
These values were never measured on a real vault. They interact with the embedder, so
they are judged after Task 25, and after Task 26 when that task opens. More notes per
search also cost prompt tokens on every search step, so a gain in recall can be bought
with latency.

## Locked decisions
1. One parameter per run of the benchmark: change it, measure, keep or revert. No two
   changes in one comparison.
2. A change is kept only if recall@5 rises by at least 3 percentage points. The cost is
   recorded with it: prompt tokens per search step (`llm_traces.prompt_tokens`) and
   `search_vault` latency.
3. The tool output cap of 16 KB (NFR-01) stays. More notes means shorter snippets, never
   a larger response.
4. `docs/DATABASE.md` §4 and `AGENTS.md` §2 name k = 60 as the documented constant. A
   changed k is changed there in the same commit.

## Acceptance Criteria
- [ ] Every candidate parameter has a line under Deliverable: value before, value after, recall@5 before and after, cost, decision.
- [ ] Each kept change shows a gain of at least 3 percentage points; each rejected one shows why.
- [ ] No kept change lowers recall@5 on the cross-lingual probes.
- [ ] `make lint` is green, `pytest -m "not eval"` passes against a live database, and the evals pass on Qwen4.
- [ ] The SQL in `docs/DATABASE.md` matches `src/notekeeper_mcp/storage/repository.py`.

## Execution Checklist
- [ ] Read the benchmark results of Tasks 25 and 26.
- [ ] Notes per search: 5, then 8.
- [ ] Candidate pool: 20, then 50.
- [ ] k: 60, then 10.
- [ ] Full-text part: the Russian and English configs as today, then a stricter match.
- [ ] Similarity floor: only if the new model's distances separate relevant from irrelevant.
- [ ] Record; update the docs.

## Dependencies
- Depends on: task_025.
- Runs after task_26 when that task opens.
- Task directory: `todo/retrieval-quality/`

## Deliverable
Filled in after completion.
