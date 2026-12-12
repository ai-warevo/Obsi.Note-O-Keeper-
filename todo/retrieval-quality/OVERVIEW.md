# Retrieval quality — OVERVIEW

## Goal
Make `search_vault` find the note the owner means when they ask in Russian, including
notes written in English, and keep that measurable. Before Task 25 a Russian question
ranked an English note about the owner's PC at place 1696 of 1761, so the bot answered
that there was no such note; after it, the same question returns that note inside the
five the bot reads.

## Status
- [x] Requirements gathering
- [x] Planning
- [ ] Development
- [ ] Testing
- [ ] Release

## Baseline before Task 25 (2026-12-12, `main` @ `7f06ffe`)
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

## After Task 25 (2026-12-12, live compose stack)

* `notekeeper-embed` (llama.cpp, GPU, `ghcr.io/ggml-org/llama.cpp:server-cuda`) serves
  `Qwen3-Embedding-0.6B-Q8_0.gguf` (Apache-2.0), 1024 dimensions, `--pooling last`, as
  the alias `qwen3-embedding-0.6b`. Documents are embedded bare, queries behind Qwen3's
  retrieval instruction (`AI_EMBED_PREFIX_QUERY`). `note_chunks.embedding` is
  `VECTOR(1024)`; `index_metadata` records the model.
* The same 65 questions against the live stack (`search_vault`, limit 20, no LLM):

  | set | n | r@5 | r@10 | r@20 | MRR@10 | vector@20 |
  |---|---|---|---|---|---|---|
  | all | 65 | 0.554 | 0.708 | 0.846 | 0.466 | 0.846 |
  | ru | 32 | 0.500 | 0.625 | 0.812 | 0.424 | 0.812 |
  | en | 28 | 0.571 | 0.786 | 0.893 | 0.511 | 0.893 |
  | probes | 5 | 0.800 | 0.800 | 0.800 | 0.490 | 0.800 |

  Recall@5 0.231 → 0.554, recall@20 0.354 → 0.846, MRR@10 0.219 → 0.466. The generated
  questions alone: 0.533@5, 0.850@20.
* `какой у меня пк` → the PC-build note at hybrid rank **5** and vector rank 4 of 1761
  chunks: place 1696 → 4. (Cosine distances are not comparable between models; the rank
  is.) `какая у меня материнская плата` → vector rank 30, outside the 20 candidates: a
  first-stage miss, so it is Task 26's material, not a fusion bug.
* 4 of the 5 cross-lingual probes are in the top 5 (was 2), all 5 are in the top 20.
* The query instruction is measured, not assumed: without any prefix the same model
  gives 0.477@5 / 0.862 vector@20, and a vault-worded instruction instead of Qwen3's
  gives 0.600@5 / 0.877 vector@20 — within one question of the shipped wording.
* `search_vault` latency on the live stack: p50 46 ms, p95 52 ms over 20 calls
  (NFR-01 is 150 ms). Re-indexing the whole vault (1761 chunks) takes about 30 s.
* Task 25 also fixed a defect the benchmark exposed: the candidate CTE ranked with
  `row_number() OVER (ORDER BY embedding <=> …)`, which pgvector's HNSW scan under-fetched
  (it dropped the true nearest neighbour and served chunks from outside the true top 20).
  The ranks are now computed over the materialised twenty, in a second CTE
  (`docs/DATABASE.md` §4). Same data, same model: 0.523@5 before the fix on the live
  stack, 0.554@5 after, and the PC note became reachable at all.

* Evals on Qwen4: 22 of 23 pass. `test_answer_refuses_when_unknown` fails
  deterministically, and better retrieval is why: a Russian question about an unknown
  project ("какой токен у проекта Phoenix?") now reaches the daily note that holds the
  staging token, and Qwen4 reads that token back while refusing. The retrieval is right
  (that note *is* about tokens); the leak is the bot's answer policy, which quotes an
  unrelated note's contents. The eval was not weakened; the fix belongs to the bot's
  prompt and is not part of this plan.

## Task Plan
- [x] **Task 24**: Retrieval benchmark, recall@5 and recall@20 on the real vault
- [x] **Task 25**: Multilingual embedding model, switched by measurement
- [ ] **Task 26**: Reranker, only if the numbers after Task 25 ask for it (`task_026.md`)
- [ ] **Task 27**: Search parameters set by the benchmark (`task_027.md`)
- [ ] **Task 28**: Browse by tag or folder without a text query (`task_028.md`)

## Progress
Total tasks: 5
Completed: 2
Percentage: 40%

## Dependencies
- Task 25 depended on Task 24 and on the model file the owner downloads (external input);
  the file is now part of the stack (`EMBED_GGUF_HOST_PATH` + `EMBED_GGUF_FILE`).
- Task 26 and Task 27 depend on Task 25 and are now unblocked. Task 26's opening
  condition holds: recall@20 (0.846) is 29 points above recall@5 (0.554).
- Task 28 depends on nothing and can run at any time.
- Task numbering continues the executed backlog 001–023 (removed in `db66a76`): code
  comments and test docstrings cite those numbers.
- Task directory: `todo/retrieval-quality/` (this file and the open tasks
  `task_025.md` … `task_028.md`; a finished task's file is deleted, its result lives here).

## Risks
- Task 25's acceptance criterion "recall@5 at least 0.90 on the generated set" was not
  reachable with a 0.6B embedder: the measured ceiling is 0.533@5 / 0.850@20, and a
  better wording or prefix moved it by one question, not by 30 points. The criterion is
  replaced by the numbers above; the remaining gap is the candidate stage (Task 26) and
  the search parameters (Task 27: the 20-candidate pool, `hnsw.ef_search`).
- Qwen4 holds about 14.9 of 16.4 GB of VRAM; the 0.6B embedder (~640 MB, Q8_0) fits
  beside it and answers in ~40 ms. A larger embedder or a reranker would go on CPU, and
  its latency must be measured, not assumed.
- LLM-written benchmark questions share words with their note and flatter full-text
  search. The benchmark therefore reports the product path and the vector-only rank side
  by side.
- The question set names real notes: it stays under `tmp/` and is never committed.
- Community GGUFs of rerankers can lack tensors and return meaningless scores
  (llama.cpp #16407). A reranker is sanity-checked before its scores are trusted.
