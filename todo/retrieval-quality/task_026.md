# Task 26: Reranker, only if the numbers after Task 25 ask for it

## Description
Re-order the twenty candidates `search_vault` already retrieves with a cross-encoder, so
the five notes the bot reads are the best five. A reranker improves the order of what
the first stage found; it cannot find what the first stage missed.

## Context
For the English query `PC build` the PC-build note ranks seventh: inside the candidate
pool, outside the five the bot receives. That is the case a reranker solves. For the
Russian queries the note ranks 1696 of 1761: no reranker over the first twenty can reach
it. The first stage is fixed by Task 25; this task starts from its numbers.

## Opening condition
Open this task only if the benchmark after Task 25 shows recall@20 at least 10 percentage
points above recall@5. Otherwise record both numbers under Deliverable as "not needed"
and close it: a reranker would add latency and memory for nothing.

## Locked decisions
1. `search_vault` keeps retrieving twenty candidates. When `AI_RERANK_URL` is set they
   are re-ordered by llama.cpp's `/v1/rerank` and the first `limit` are returned. When it
   is unset or does not answer, the fusion order is returned, as today: a dead reranker
   never fails a search.
2. The model is `bge-reranker-v2-m3` or `Qwen3-Reranker-0.6B` as GGUF. It passes a
   sanity check before its scores are used: a relevant pair scores high, an unrelated one
   near zero. Community conversions of Qwen3-Reranker are known to lack tensors
   (llama.cpp #16407).
3. It runs on GPU only if it fits next to Qwen4 (about 1.5 GB free), otherwise on CPU.
   The latency it adds is measured on this machine, budget at most 0.5 s per search.
4. NFR-01 names `search_vault` P95 < 150 ms. If the reranker breaks it, the new P95 goes
   to the owner as a decision, not into a footnote.

## Acceptance Criteria
- [ ] Benchmark (Task 24): recall@5 with the reranker is within 5 percentage points of recall@20 without it, or at least 5 points above recall@5 without it. Both numbers recorded.
- [ ] With the reranker stopped, `search_vault` returns the same order as before this task.
- [ ] One unit test covers the unreachable reranker; one DB-backed test covers that a stub reranker's order is honoured.
- [ ] The latency added per search is measured and recorded; NFR-01 either holds or the deviation is reported.
- [ ] `make lint` is green and the evals pass on Qwen4.
- [ ] `.env.example`, `README.md`, `docs/DATABASE.md` §4 and `docs/MCP_CONTRACT.md` describe the reranker and its switch.

## Execution Checklist
- [ ] Read the benchmark result of Task 25; apply the opening condition.
- [ ] Start the reranker next to the stack; run the sanity check.
- [ ] Rerank client in `src/notekeeper_mcp/storage/`, order applied in `search_vault`.
- [ ] Fallback path and its tests.
- [ ] Measure latency; run the benchmark; record.
- [ ] Docs.

## Dependencies
- Depends on: task_025.
- Uses the benchmark from task_024.
- Task directory: `todo/retrieval-quality/`

## Deliverable
Filled in after completion.
