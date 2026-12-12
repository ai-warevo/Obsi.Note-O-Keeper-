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

## After Task 26 (2026-12-12, live compose stack)

* `notekeeper-rerank` (llama.cpp, GPU, same pinned image as the embedder) serves
  `bge-reranker-v2-m3-Q8_0.gguf` (MIT, 568M params, multilingual) with `--reranking` on
  `127.0.0.1:6972`; the MCP container reads `notekeeper-rerank:8080/v1/rerank` through
  `AI_RERANK_URL`. Corpus-side code: `storage/reranker.py` (client, sanity pair, fallback)
  and `storage/search.py` (fusion -> rerank -> `limit`).
* The same 65 questions against the live stack, reranker on:

  | set | n | r@5 | r@10 | r@20 | MRR@10 | fusion r@5 |
  |---|---|---|---|---|---|---|
  | all | 65 | 0.631 | 0.723 | 0.846 | 0.494 | 0.554 |
  | ru | 32 | 0.562 | 0.656 | 0.812 | 0.474 | 0.500 |
  | en | 28 | 0.679 | 0.786 | 0.893 | 0.499 | 0.571 |
  | probes | 5 | 0.800 | 0.800 | 0.800 | 0.600 | 0.800 |

  Acceptance: r@5 0.554 -> 0.631 is **+7.7 points** (the criterion asked for at least +5,
  i.e. >= 0.604), and r@20 is unchanged because a reranker only re-orders the pool it is
  given. `какой у меня пк` moved from fusion rank 5 to rank **2**.
* How much of the chunk the cross-encoder reads is measured, not guessed. Over the true
  fusion pools (reranker service stopped, so the baseline is the fusion order):

  | document text | r@5 | r@10 | MRR@10 |
  |---|---|---|---|
  | first 600 chars | 0.585 | 0.723 | 0.464 |
  | first 800 chars | 0.600 | 0.723 | 0.480 |
  | full 1500-char snippet | 0.600 | 0.723 | 0.478 |
  | first 512 chars | 0.631 | 0.723 | 0.477 |
  | first 400 chars (shipped) | 0.631 | 0.723 | 0.494 |

  Past its opening a chunk drifts onto other topics and dilutes the score, so the shipped
  window is 400 characters (`RERANK_DOCUMENT_CHARS`). With n=65 one question is 1.5
  points; the shipped choice clears the criterion by two questions, the full snippet by
  none - both runs are above, and the difference between 400 and 800 is inside the noise.
* The safe paths were verified, not assumed:
  * reranker service stopped -> the six probes return the *same order* as the fusion
    before this task (the pool was captured with the reranker off and compared), and a
    search still answers in ~176 ms;
  * reranker still loading at startup -> not verified, not disabled: the first search that
    finds it up runs the sanity pair and then uses it (log + two `/v1/rerank` calls);
  * a model that scores the sanity pair wrong is disabled for the process, and a
    malformed body, non-200 answer, NaN score or a socket error each fall back to the
    fusion order (`tests/mcp/test_026_reranker.py`);
  * no new table and no migration: the reranker is stateless.
* Latency on the live stack, n=195 searches (limit 5): **p50 127 ms, p95 158 ms, p99
  187 ms, max 215 ms**, against p50 47 / p95 48 ms before the task. The reranker therefore
  costs about 80 ms p50 and 110 ms p95. **NFR-01 (`search_vault` P95 < 150 ms) is missed
  by about 8 ms with the reranker on** - reported to the owner as decision 4 asks rather
  than hidden: the fusion-only deployment (`AI_RERANK_URL` empty) still answers in 48 ms
  p95, so NFR-01 holds for it, and the reranked deployment needs either a new budget
  (~160 ms) or the reranker off by default.
* GPU: it fits next to Qwen4. The RTX 4080 (16 GB) holds Qwen4, the owner's embedder, the
  stack embedder and this reranker at 15.8/16.4 GB, and a 20-chunk rerank runs in ~70 ms
  p50 on the GPU. CPU was not needed, so CPU latency was not measured.
* The benchmark's numbers are a 65-question sample: +/-1 question is 1.5 points, so
  treat differences under ~3 points as ties.
* Evals on Qwen4: **23 of 23 pass** in 393 s, including `test_answer_refuses_when_
  unknown`, which failed 2 of 2 times in task 25. That eval has no reranker on its path
  (`AI_RERANK_URL` pointed at a `localhost` port the eval process cannot reach), so this
  run says the eval is flaky, not fixed - the bot answer-policy issue it points at stays
  open.
* The card is at 15.6 of 16.4 GB with Qwen4, both embedders and the reranker resident: it
  fits, but that is the ceiling - a larger reranker than 0.6B does not.
* `make test-live` (484 tests) flakes when two DB suites run against the same
  `notekeeper_test` database at once; run alone it passed twice in a row here, and `HEAD`
  without this task passed three times once nothing else was writing to that database.

## After Task 27 (2026-12-12, live compose stack)

* One parameter per benchmark run, on the same 65 questions, against the real index.
  The replay reads the shipped `_SEARCH_SQL` out of `storage/repository.py` at run time
  and only substitutes the knob; before measuring, it reproduced the live MCP run of
  task 026 **rank for rank** (0.631 / 0.723 / 0.846 / 0.494), so a delta below is the
  parameter and not the harness. The table's "recall before/after" is the metric the
  knob moves: r@5 for ranking knobs, "the note is among the notes returned" for the
  limit (a limit cannot change r@5 by construction). **No tunable changed**: the one that
  cleared the recall bar failed the gate, and the rest did not clear the bar. That is the
  task's decision, not an omission.

  | parameter | before | after | recall before | recall after | cost | decision |
  |---|---|---|---|---|---|---|
  | notes per search | 5 | 8 | 0.631 | 0.708 | +309 prompt tokens p50 (+408 mean); extra slots mostly repeat a note | rejected (gate) |
  | candidate pool | 20 | 50 | 0.631 | 0.615 | 3x the reranker's latency (75 -> 240 ms p50) | rejected |
  | RRF k | 60 | 10 | 0.631 (rerank) / 0.554 (fusion) | 0.615 / 0.554 | - | rejected |
  | full-text part | OR | AND | 0.631 / 0.554 | 0.615 / 0.569 | - | rejected |
  | similarity floor | none | 0.20-0.50 | 0.631 | not separable | - | rejected |
  | query variants, shape one | owner's wording | fused with English keywords | 0.631 | 0.646 (en 0.700 -> 0.633, probes 0.800 -> 1.000) | +1 embedding +1 fusion SQL per search | rejected |
  | `hnsw.ef_search` | 40 (planner default, unused) | unchanged | - | not on the product path | - | not changed |

* **Notes per search 5 -> 8 (rejected, although it wins on recall).** The note the
  question asks about is among the returned frames for 41 of 65 questions at five and 46
  of 65 at eight: **+7.7 points**, verified through the live MCP tool itself (`limit=8`,
  46/65), not only derived from ranks. The cost is context on every search step, measured
  by tokenizing the actual tool output with the bot's own Qwen4 `/tokenize`: 554 -> 973
  tokens p50 (mean +408, max +972) in an 8,192-token window. Two measurements sink the
  change:
  * the extra slots mostly **repeat a note already returned**. The top five hold 4.0
    distinct notes on average and the top eight 6.1; 45 of the 65 questions return fewer
    than eight distinct notes at limit eight. A larger limit buys chunk slots, not notes,
    for most searches - so the +7.7 is a chunk-position gain, not a distinct-note gain.
  * in the **shipped configuration (reranker on)** the bigger result makes Qwen4 render
    one empty step on the eval's "what notes do I have about mcp" turn: the NUDGE retry
    answers it, step 2 is logged twice (two LLM calls for one step), the turn costs +6.8 s,
    and `test_every_eval_step_is_traced` fails its `[1..n]` assertion deterministically
    (3 of 3 runs). The same eval passes 3 of 3 at five notes, and with the reranker off
    the eight-note run passes too; the failure is the reranker-on combination. A change
    does not ship over a red gate, so the default stays 5.
  * the real fix the numbers point at is **one hit per note** (dedupe repeated paths
    before taking `limit`), not a bigger limit. Measured on the same pools: dedupe over
    the fusion-only path moves r@5 0.554 -> 0.631 (+7.7) but leaves the reranked path at
    0.631, so it fails the reranked lock as well; it is a correctness change with its own
    measurement, not a tunable, and is left as a follow-up (Risks).
* **Candidate pool 20 -> 50 (rejected).** Recall@5 falls to 0.615: the fusion still
  hands the reranker all of its rows, and forty more candidates give it more distractors
  to rank above the true note (one question moves 5 -> 9). The pool only exists when a
  reranker is configured; the fusion-only deployment is unaffected either way. Fifty
  documents also cost the reranker about 3x its latency (75 -> 240 ms p50, measured).
* **k = 60 -> 10 (rejected).** With the reranker on, k changes only *which* twenty of
  the up-to-forty fused rows are reranked; one question moved 5 -> 11 and recall@5 fell
  to 0.615. With the reranker off, recall@5 and recall@10 are identical (0.554 / 0.708)
  and one rank shifts 16 -> 17. `k = 60` stays, as documented.
* **Full-text OR -> AND (rejected).** A stricter match starves the pool: two C# questions
  whose only candidates came from the full-text side fall from ranks 5 and 7 to 18, and
  recall@5 drops to 0.615 with the reranker on. The fusion-only deployment gains +1.5
  points (0.554 -> 0.569, one question), below the three-point bar, so the two configs
  stay as today.
* **Similarity floor (rejected).** Qwen3-Embedding's distances do not separate the
  relevant note from noise: the target's best chunk sits at p50 0.468 and another note's
  best at 0.462, and in 40 of 65 questions an unrelated note is *closer* than the target.
  A floor of 0.5 would keep the target for 39 of 65 questions and clip the 20th
  neighbour in only 12, i.e. it removes relevant rows and almost no noise. Nothing to
  threshold; no floor added.
* **Query variants, shape one (rejected).** Fusing the owner's wording with a Qwen4-written
  English keyword variant (the cheap shape: no extra model call, both wordings in one
  `query`) gives r@5 0.646 vs 0.631 (**+1.5 points, below the bar**), while English
  questions lose: 0.700 -> 0.633, two of thirty drop out of the top five. Russian and
  the cross-lingual probes gain (0.571 -> 0.657; probes 0.800 -> 1.000, one of five), and
  MRR@10 rises 0.494 -> 0.536, but the English regression and the extra embedding plus
  fusion SQL (~90 ms per search) are not worth 1.5 points. The English keywords alone
  (variant-only) tie at 0.631@5 with a worse MRR (0.448): the multilingual embedder
  already handles the owner's wording, so the owner's "prompt rewriter" question is
  answered "no" at this model. Shape two (a separate rewriter call) is not tried:
  decision 5 allows it only on a gain shape one did not show.
* **`hnsw.ef_search` (not changed).** The product query plans as a **Seq Scan** over
  1,761 chunks, which is exact, so the setting is not on the product path and the
  benchmark cannot measure it. The latent risk is real, though: forcing the index path
  shows the planner default (40) returns 40 exact-top-20 chunks short over the 65
  questions, 100 returns 1 short, 200 is exact. The value is left untouched - a change
  today would be unmeasured - and recorded under Risks: when this vault outgrows the
  seq-scan plan, set `hnsw.ef_search` before the planner switches to the index.
* Gate: `make lint` green; `pytest -m "not eval"` 484 passed against the live database;
  evals on Qwen4: 21 of 23 with the eight-note default (refusal defect + the retry trace),
  22 of 23 at the reverted state (the remaining failure is `test_answer_refuses_when_
  unknown`, the known bot answer-policy defect, which also fails on `HEAD` with the
  reranker on).

## After Task 28 (2026-12-12, live compose stack)

* `search_vault` has a **browse mode**: `query` is optional, and an empty query with a
  `tag` or a `folder` lists notes instead of ranking them - path and opening heading per
  note, ordered by path, one row per note however many chunks it has, at most `limit`
  (clamped 1..20). Nothing is embedded, fused or reranked: it is one SQL query
  (`storage/repository.py`, `_LIST_SQL`) and answers in **2.5 ms p50** on this vault by tag
  (2.0 ms by folder). With `query`, `tag` and `folder` all empty the tool keeps its
  `empty_content` error.
* In browse mode the tag filter matches the tag **and its subtree**, so "есть ли у меня
  заметки с тегом project?" lists the `project/...` notes; with a query the filter stays
  exact, as before. Measured on the real vault: `tag=project` -> 8 notes,
  `tag=type/moc` -> 2, `folder=Projects/` -> the first 20 by path.
* Why it exists: that question made the model send `search_vault(tag="project")`; the
  required `query` made the server reject the arguments, and the bot spent two to four
  model steps inventing a text query instead. The step protocol already sends only
  non-empty fields (`graph/steps.py`), so the model's first attempt is now the right call,
  and its `search_vault` prompt line says a tag or a folder alone lists notes.
* The query path is unchanged, verified rather than assumed: five real questions through
  `search()` (reranker on, live index) return **rank for rank and score for score** the
  same rows as `HEAD` (one script, two source trees). `_SEARCH_SQL` and every search
  parameter are untouched.
* Tests: `tests/mcp/test_028_browse.py` - 8 DB-backed cases (tag, tag subtree, folder,
  tag and folder, a multi-chunk note listed once, `limit` counts notes not chunks, an
  empty query never touches the embedder, all-empty raises `empty_content`).
  `tests/mcp/test_014_schema_contract.py` now pins `search_vault` as required-free (an
  all-optional tool omits `required` from its JSON schema; the helper tolerates that).
* Eval: the tag question is answered after exactly **one** `search_vault` call with an
  empty `query`; the tool output lists `Projects/Demo.md`; and the spawned server's log
  carries **no "rejected arguments" line** for it (the log path is now on the eval's
  `Server` fixture).
* Gate: `make lint` green; `pytest -m "not eval"` **492 passed** against the live database;
  evals on Qwen4: **23 of 24** - the one failure is `test_answer_refuses_when_unknown`, the
  known bot answer-policy defect, which also fails on `HEAD` with the reranker on.

## Task Plan
- [x] **Task 24**: Retrieval benchmark, recall@5 and recall@20 on the real vault
- [x] **Task 25**: Multilingual embedding model, switched by measurement
- [x] **Task 26**: Reranker, only if the numbers after Task 25 ask for it
- [x] **Task 27**: Search parameters set by the benchmark
- [x] **Task 28**: Browse by tag or folder without a text query

## Progress
Total tasks: 5
Completed: 5
Percentage: 100%

## Dependencies
- Task 25 depended on Task 24 and on the model file the owner downloads (external input);
  the file is now part of the stack (`EMBED_GGUF_HOST_PATH` + `EMBED_GGUF_FILE`).
- Task 26 is done: its opening condition held (recall@20 0.846 vs recall@5 0.554),
  and the reranker now owns that gap as far as a re-order can (0.631@5).
- Task 27 is done: every tunable was measured one at a time; none changed. The pool, k,
  the full-text part, a similarity floor, query variants, `hnsw.ef_search` and the notes
  per search are all documented rejections with their numbers.
- Task 28 is done: browse mode is in `search_vault`, and no task of this plan remains.
- Task numbering continues the executed backlog 001–023 (removed in `db66a76`): code
  comments and test docstrings cite those numbers.
- Task directory: `todo/retrieval-quality/` (this file; every task's file was deleted
  once it finished, its result lives here).

## Risks
- Task 25's acceptance criterion "recall@5 at least 0.90 on the generated set" was not
  reachable with a 0.6B embedder: the measured ceiling is 0.533@5 / 0.850@20, and a
  better wording or prefix moved it by one question, not by 30 points. The criterion is
  replaced by the numbers above; the remaining gap was the candidate stage (Task 26) and
  the search parameters (Task 27), and both are now measured: the pool is exact and
  enlarging it does not help, the reranker owns the rest.
- `search_vault` returns chunks, not notes: the top five hold 4.0 distinct notes on
  average. That is why raising `limit` buys chunk slots rather than recall. A dedupe of
  repeated `file_path` values before taking `limit` is the measured next lever (fusion-
  only r@5 0.554 -> 0.631, reranked unchanged at 0.631, so it needs its own decision);
  it is a correctness change, not a tunable, and has its own task decision.
- The rejected eight-note default would spend about 300 more prompt tokens per search
  step (554 -> 973 p50) and trips the trace eval; the context budget stays as it is until
  the dedupe question is answered.
- `hnsw.ef_search` is a latent risk, not a measured one: the query seq-scans 1,761
  chunks today, so the default 40 is unused, but a larger vault can flip the plan and
  lose candidates. Set it (100 is one chunk short of exact, 200 exact) when the vault or
  the plan changes, and re-run the benchmark.
- Qwen4 holds about 14.9 of 16.4 GB of VRAM; the 0.6B embedder (~640 MB, Q8_0) fits
  beside it and answers in ~40 ms. A larger embedder or a reranker would go on CPU, and
  its latency must be measured, not assumed.
- LLM-written benchmark questions share words with their note and flatter full-text
  search. The benchmark therefore reports the product path and the vector-only rank side
  by side.
- The question set names real notes: it stays under `tmp/` and is never committed.
- Community GGUFs of rerankers can lack tensors and return meaningless scores
  (llama.cpp #16407). A reranker is sanity-checked before its scores are trusted, but that
  check is absolute (sigmoid probability >= 0.5 for a relevant pair, <= 0.1 for an
  unrelated one): a reranker whose scores mean something else is disabled, not used, and
  re-enabling it needs a restart.
- The reranker buys recall at the cost of NFR-01's 150 ms p95 (158 ms measured). The
  owner decides between a new budget for the reranked mode, the reranker off by default,
  or a smaller pool - it is not a footnote.
- The bot answer-policy defect behind the one failing eval (`test_answer_refuses_when_
  unknown`) is unchanged: better retrieval surfaces the note, the bot quotes it while
  refusing. It is a prompt fix outside this plan.
- Browse mode's tag filter has no index to use: it seq-scans `note_chunks` (1,761 chunks,
  2.5 ms). Fine at this size; if the vault grows an order of magnitude, index `tags` or
  narrow the scan before the listing is on a hot path.
