# Retrieval quality — OVERVIEW

## Goal
Make `search_vault` find the note the owner means when they ask in Russian, including
notes written in English, and keep that measurable. Today a Russian question ranks an
English note about the owner's PC at place 1696 of 1761, so the bot answers that there
is no such note.

## Status
- [x] Requirements gathering
- [x] Planning
- [ ] Development
- [ ] Testing
- [ ] Release

## Verified baseline (2026-12-12, `main` @ `7f06ffe`)
* Vault: 137 notes, 1761 chunks. Embedder `nomic-embed-text-v1.5` Q8_0 on GPU (`:6970`),
  768 dimensions, served by the `smlq_sfw` stack. LLM Qwen4-35B-A3B (`:8081`).
* `search_vault` = reciprocal rank fusion (k = 60) of the top 20 cosine neighbours and the
  top 20 full-text matches; the bot receives 5 notes.
* Vector rank of the English PC-build note `Areas/PC/build_current_my.md`:

  | Query | Rank of 1761 | Distance |
  |---|---|---|
  | `какой у меня пк` | 1696 | 0.543 |
  | `характеристики компьютера ПК конфигурация` (what the model searched for) | 1697 | 0.547 |
  | `компьютер` | 1741 | 0.545 |
  | `PC build` | 7 | 0.365 |
  | `RTX 4080` | 1 | 0.295 |

* For a Russian query the 20th neighbour sits at 0.28–0.29: unrelated Russian notes look
  closer to each other than related English ones do (0.33–0.37). The model is English-only.
* The 23 evals pass on Qwen4 and did not catch this: their fixture vault has 4 notes.
* Retrieval benchmark (Task 24, same index, 2026-12-12): 65 questions. Hybrid recall@5
  0.231, recall@10 0.292, recall@20 0.354, MRR@10 0.219; vector@20 0.323. Actual-language
  split: Russian 0.156@5 (n = 32), English 0.286@5 (n = 28); probes 2 of 5 in the top 5.
  The tool is `tools/retrieval_benchmark.py`
  (`uv run python tools/retrieval_benchmark.py --mcp-url … --json tmp/retrieval_nomic.json`;
  `--generate` rewrites the question set). `search_vault` accepts `limit = 20`, which is
  what makes hybrid@20 observable.

## Task Plan
- [x] **Task 24**: Retrieval benchmark, recall@5 and recall@20 on the real vault
- [ ] **Task 25**: Multilingual embedding model, switched by measurement (`task_025.md`)
- [ ] **Task 26**: Reranker, only if the numbers after Task 25 ask for it (`task_026.md`)
- [ ] **Task 27**: Search parameters set by the benchmark (`task_027.md`)
- [ ] **Task 28**: Browse by tag or folder without a text query (`task_028.md`)

## Progress
Total tasks: 5
Completed: 1
Percentage: 20%

## Dependencies
- Task 25 depends on Task 24 and on the model file the owner downloads (external input).
- Task 26 and Task 27 depend on Task 25.
- Task 28 depends on nothing and can run at any time.
- Task numbering continues the executed backlog 001–023 (removed in `db66a76`): code
  comments and test docstrings cite those numbers.
- Task directory: `todo/retrieval-quality/` (this file and the open tasks
  `task_025.md` … `task_028.md`; a finished task's file is deleted, its result lives here).

## Risks
- The chosen model may not close the Russian-to-English gap. Fallback: a 1024-dimension
  model and a column migration (Task 25, decision 4).
- Qwen4 holds 14.9 of 16.4 GB of VRAM; about 1.5 GB remain. A larger embedder or a
  reranker then runs on CPU, and its latency is measured, not assumed.
- LLM-written benchmark questions share words with their note and flatter full-text
  search. The benchmark therefore reports the product path and the vector-only rank side
  by side.
- The question set names real notes: it stays under `tmp/` and is never committed.
- Community GGUFs of rerankers can lack tensors and return meaningless scores
  (llama.cpp #16407). A reranker is sanity-checked before its scores are trusted.
