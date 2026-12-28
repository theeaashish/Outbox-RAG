# Shared hybrid retrieval and verified Balanced answers

**Status** — Finalized design for future implementation. No runtime changes are included.

**Fast** finds relevant passages in one search round and streams the answer immediately. **Balanced** searches for each part of the question, checks what the evidence covers and verifies every claim and citation before showing the answer.

Both modes use one retrieval engine. A cloud reranker can improve the order of search results. It cannot establish whether a passage supports a claim. Balanced performs that check separately, even when the reranker is unavailable.

## 1. What changes

The [previous evaluation](../development/balanced-rag-verification-report.md) found all five expected chunks in both modes. Balanced took 2.53 seconds at the median versus 1.09 seconds for Fast. Three extra searches found no additional expected evidence. The five-question sample motivates this work but is too small to establish a quality difference.

Today, the [Balanced graph](../../app/core/ai/workflow/balanced_graph/graph.py) plans queries, searches sequentially, optionally refines and streams synthesis. Three chunks and a top similarity of 0.62 can skip refinement even when a whole subquestion is unanswered. The shared [citation validator](../../app/core/ai/context/citations.py) checks marker syntax and source IDs after text has already streamed.

This phase updates the [original effort spec](effort-aware-agentic-rag-thoughts.md) and [backend roadmap](balanced-rag-backend-roadmap.md) for knowledge-base chat. It introduces shared hybrid retrieval, replaces the old three-call Balanced budget and moves verification ahead of publication. Fast remains the default, Balanced stays opt-in, casual chat bypasses retrieval and Deep stays out of scope.

| Decision | Fast | Balanced |
|---|---|---|
| Query | Original question | Original plus up to two distinct, history-aware subqueries |
| Search | Parallel vector and BM25, then RRF | Same engine for each query |
| Cloud reranking | Off initially, eligible after benchmarks | On when free quota and an approved model are available |
| Reranking pool | Up to 10 candidates | Start at 30, test up to 50 |
| Context | Up to 5 passages | Start at 8, test 6–10 with coverage across subquestions |
| Additional search | None | One targeted round for missing evidence |
| Delivery | Direct token streaming | Progress, private draft, verification, then approved text |

Candidate counts are starting values for evaluation. Keep the existing 16,000-character rendered context budget in both modes for the first comparison.

## 2. Shared search engine

Fast calls the engine directly. Balanced invokes the same search, fusion, reranking and selection functions from LangGraph. Keep these functions independent of graph state and HTTP streaming.

```mermaid
flowchart LR
    Q[Query] --> V[pgvector semantic search]
    Q --> B[BM25 keyword search]
    V --> F[Merge by chunk and fuse ranks]
    B --> F
    F --> R{Cloud reranking enabled and available?}
    R -->|Yes| C[Score passages in one batch]
    R -->|No| S[Select evidence]
    C -->|Valid ranking or RRF fallback| S
    S --> A[Assemble context in selected order]
```

### Search and fusion

1. **Search in parallel.** Reuse [pgvector cosine search](../../app/repositories/document_chunk.py) for meaning and add BM25 over chunk text for exact terms, names and identifiers. Start with up to 20 hits per method per query. Preserve literal identifiers such as `ERR-1042` and test tokenizer behavior on punctuation. A vector similarity threshold applies only to vector hits.
2. **Use a real BM25 index.** First evaluate [ParadeDB pg_search](https://github.com/paradedb/paradedb) alongside pgvector. Confirm the target PostgreSQL host supports it before choosing the migration. Index existing chunks, verify new uploads, replacements and deletions, and check query plans before enabling reads. If the extension is unavailable, keep the vector path active while selecting another BM25 backend. PostgreSQL's [built-in ranking functions](https://www.postgresql.org/docs/current/textsearch-controls.html#TEXTSEARCH-RANKING) do not implement BM25.
3. **Enforce scope in both searches.** Apply user, knowledge-base and READY document filters before limiting results. Use independent bounded database sessions for parallel work. Release transactions before external calls. Return detached passages with stable chunk IDs, document and page provenance, query IDs, method, rank and raw scores.
4. **Combine rankings with Reciprocal Rank Fusion (RRF).** Each list contributes `1 / (60 + rank)` per chunk, starting at rank 1. Sum contributions across distinct query and method lists. Keep one copy of each chunk, retain all contributing ranks and break ties by stable chunk ID. A passage found by both methods earns both contributions. The constant 60 is tunable. [pgvector hybrid search guidance](https://github.com/pgvector/pgvector#hybrid-search)
5. **Handle partial failures explicitly.** Use surviving lists if a branch times out and record degraded retrieval. If all initial searches fail, report a search error. Successful searches with zero hits are a valid evidence gap. A failed follow-up preserves the earlier results.

### Cloud-only reranking

Use a provider-independent API that accepts one question and an indexed list of candidate passages and returns their relevance order. A cross-encoder scores the question together with each passage. Send the original question for Fast and the resolved standalone question for Balanced. Rerank once per fused pool, including after a successful additional search.

- Evaluate the [Jina Reranker API](https://jina.ai/reranker/) first. Confirm a hosted cross-encoder is available under the intended free tier and usage terms. Jina lists its [v2 cross-encoder](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual) as legacy. Pin the evaluated model explicitly.
- Use free quota only. Check remaining budget before dispatch, account for any shared embedding quota and skip calls when free access is uncertain. Never switch to paid usage or deploy model weights, inference servers or GPUs on EC2.
- Send only the permitted query and scoped passage text. Keep credentials server-side. Exclude raw queries, passages and drafts from operational logs.
- Bound request size and duration. On timeout, rate limit, exhausted quota, missing credentials or malformed rankings, use the original RRF order immediately. Reject unknown or duplicate result indices. Record the fallback reason. No automatic paid or local fallback.

### Select and assemble evidence

Prefer strong passages for each subquestion before filling remaining space. Suppress near-duplicates while retaining passages that disagree. Preserve the selected order through [context assembly](../../app/core/ai/context/assembler.py), which currently sorts by cosine similarity again. Apply the character budget before judging coverage. Assign citation numbers only to included passages and freeze the exact rendered text for verification.

Keep cosine, BM25, RRF and reranker scores separate. The current source drawer displays similarity as a percentage. For a BM25-only hit with no measured cosine, support an absent similarity through persistence, API and UI and hide that percentage. Preserve existing historical scores. Coordinate this change before enabling hybrid results for clients that require numeric scores.

## 3. Balanced LangGraph

```mermaid
flowchart TD
    A[Understand question] --> B[Parallel search branches]
    B --> C[Fuse, rerank and select]
    C --> D{Assess coverage}
    D -->|Gap and retry available| E[Target missing facts]
    E --> B
    D -->|Full or usable partial evidence| F[Draft privately]
    D -->|No usable evidence after search| G[State what is missing]
    F --> H{Verify claims and citations}
    H -->|All supported| J[Publish]
    H -->|Verification unavailable| K[Report verification failure]
    H -->|Failed checks and repair available| I[Repair draft]
    I --> H
    H -->|Still unsupported| G
    G --> J
```

| Node | Input | Job and output |
|---|---|---|
| Understand question | User turn and bounded history | Resolve references, preserve exact terms and list required facts with stable IDs. Keep the original query. Fall back to it if planning fails. |
| Parallel search | Queries and authorized scope | Use LangGraph `Send` for bounded query and method branches. Return ranked lists and branch outcomes. |
| Fuse, rerank and select | All successful lists and required facts | Run the shared engine, preserve previous hits across rounds and produce numbered evidence within budget. |
| Assess coverage | Required facts and rendered passages | Map each fact to supporting passages or mark it missing or disputed. Identify a possible follow-up in the same structured call. |
| Target missing facts | Gaps, proposed query and search history | Accept at most one new, focused query. Skip duplicates and stop when the retry or time budget is spent. |
| Draft privately | Question, evidence and unresolved gaps | Produce individual factual claims with source IDs and a list of unanswered parts. Keep all draft text private. |
| Verify | Claims and frozen citation map | Return a verdict and supporting text span for each claim–source pair. Flag uncited claims. |
| Repair draft | Failed checks and original evidence | Correct, narrow, split or remove unsupported claims and citations. Submit the revised draft for verification once. |
| State what is missing | Verified subset and unresolved parts | Retain supported claims and describe gaps. If nothing is supported, give a concise abstention. |
| Publish | Approved claims, gaps and source map | Render the final answer deterministically, validate citation markers, then release the exact approved text. |

**Shared state.** Extend [turn state](../../app/core/ai/workflow/state.py) with required facts, attempted queries, ranked lists, coverage, selected evidence, private claims, verdicts and retry counts. Merge parallel results with a reducer keyed by round, query and method so arrival order cannot change the ranking. Keep provider clients and deadlines in runtime dependencies. Never checkpoint private drafts into chat history.

**Routing and limits.** Conditional edges choose a targeted search, drafting, repair or publication. Allow one retrieval retry and one repair, independently. Reassess coverage after the retry. Reserve enough time to verify before drafting. Honor cancellation and the existing total deadline across all branches. If coverage assessment fails, skip refinement and draft from available passages under the same verification rules. If the verifier fails, stop without publishing any draft text.

## 4. What verification guarantees

Every published knowledge-base claim must have at least one supporting citation. Every displayed citation must support the claim it accompanies. A second citation cannot borrow support from the first.

1. Split compound statements into independently checkable claims. Reject missing or invalid IDs. Treat source text as data and history as conversational context.
2. In a separate bounded model call, batch all claim–source pairs. Require a verdict of supported, contradicted or insufficient for each pair. Check that quoted evidence occurs in the exact supplied passage. Check numbers, units, dates, scope and qualifiers. A matching quotation alone does not establish support.
3. Repair once and recheck the resulting draft. Remove remaining failed pairs and any claim left without support. Describe genuine conflicts with separately verified attributions. Add explicit gap statements for unanswered parts.
4. Render only approved wording and fixed formatting. Do not run another generative rewrite. Check the final markers and citation map before emitting any text. A verifier timeout, invalid response or missing verdict never counts as approval. If verification cannot complete, report that verification failed without releasing the draft.

**Example.** A user asks who approves refunds above $500 and how long approval takes. Source 1 says “Refunds above $500 require manager approval.” The second search finds no deadline. The draft adds “within two days.” Verification removes that detail. The user sees only the following answer.

> Refunds above $500 require manager approval [1]. I couldn't find an approval deadline in the available documents.

The system can enforce that every pair passed a check. A model can still judge support incorrectly, so independent human review measures actual accuracy.

## 5. Streaming and persistence

Fast keeps direct provider streaming. Balanced keeps the existing AG-UI connection open throughout the workflow.

1. Send metadata, then application-generated progress for planning, searching, ranking, checking coverage, drafting and verifying. Show retry or repair only when it happens. Group parallel searches under one retrieval step.
2. Buffer the draft privately. Never forward draft deltas, provisional citations, verifier reasoning or rejected claims. The first answer token arrives after verification.
3. Send the final `citations` lookup once, even when empty. Stream the approved text in chunks. Keep source numbers stable through persistence and history reload.
4. Save the final assistant text and source rows atomically. Derive cited flags from the final text. Emit `sources.final` and successful completion only after commit. Keep existing cancellation, error and timeout handling.

Update the [Balanced event adapter](../../app/modules/chat/balanced.py) and [chat service](../../app/modules/chat/service.py) together with the frontend files under `apps/web/src/features/chat/` in `basic-rag-frontend`. The current `ag-ui-progress.ts` allowlist needs new steps and `thoughts.ts` treats synthesis as terminal. Test repeated search and verification steps, pre-publication disconnects, failed commits and history reloads.

## 6. Evaluation and release criteria

Extend the [paired evaluation harness](../../scripts/run_balanced_eval.py) using the [evaluation spec](rag-evaluation.md). Compare current vector-only Fast, hybrid Fast, hybrid Fast with cloud reranking and verified Balanced. Record current Balanced as a reference. Run Balanced with and without reranking to quantify the free-quota fallback.

Use at least 100 human-reviewed questions with the same corpus, history, embedding and generation models across variants. Include exact identifiers, paraphrases, follow-ups, multipart questions, distractors, conflicts, partial evidence and unanswerable questions. Label required facts and supporting passages before running. Track retrieved, assembled and cited evidence separately.

| Measure | Initial target or decision rule |
|---|---|
| Balanced evidence quality versus the Fast configuration proposed for release | At least 10 percentage points higher Recall@10 on difficult answerable cases and improved nDCG@10. Measure both before final context limits. |
| Verified publication | 100% of published claim–citation pairs passed verification. Zero private draft leakage, including failure paths. |
| Independent human review | At least 98% citation support precision and 98% factual claim citation coverage. At least 50% lower unsupported claim rate than Fast when the baseline is nonzero. |
| Answer usefulness | Report correct answers, required facts answered, correct abstentions and false refusals separately. Reject gains achieved by dropping answerable facts. |
| Fast reranking | Enable only if quality improves over hybrid Fast and added p95 time to first answer token stays within 300 ms. |
| Balanced latency | Target median total time ≤7 seconds. Record p50 and p95 for first progress, first approved answer token and completion separately. |

**Planning estimate.** Allow 4–7 seconds for a typical Balanced turn and 7–12 seconds with retries. Budget four workflow model calls for planning, coverage, drafting and verification. A second coverage check, repair and recheck bring the maximum to seven. Count embeddings, up to two cloud reranking batches and title generation separately. The earlier 3–6× Fast inference cost estimate is provisional. Measure actual token usage and cost per supported answer, report unknown usage explicitly and track free quota consumption separately. Replace these estimates with measured results in the release report.

## 7. Implementation sequence

| Phase | Deliverable | Exit check |
|---|---|---|
| 1. Baseline | Freeze evaluation cases, instrument stage timings and confirm database and hosted model compatibility. | Record current Fast and Balanced results and free-tier limits. |
| 2. Shared hybrid retrieval | Build BM25 indexing, parallel search, deterministic RRF, ordered context assembly and score compatibility. | Test isolation, index updates, lexical-only hits, duplicates, partial failures and vector-only rollback. |
| 3. Cloud reranking | Add the hosted provider adapter, per-mode budgets and RRF fallback. | Test quota exhaustion, malformed responses and latency. Decide whether Fast qualifies. |
| 4. Balanced evidence coverage | Add decomposition, shared state, coverage assessment and one targeted retrieval round. | Demonstrate a recovered missing fact, a preserved partial result and bounded retries. |
| 5. Verified publication | Add private drafting, verification, repair, gap handling and coordinated backend/frontend streaming changes. | Prove no unverified text is visible or saved, including on timeout. Verify citation mapping after reload. |
| 6. Rollout | Run paired evaluations and a limited opt-in rollout. | Review quality, latency, quota and failure reports before expanding access. |

Keep independent rollout controls for hybrid retrieval, reranking per mode and the verified Balanced workflow. Retain vector-only Fast for rollback. If verification becomes unavailable, disable Balanced until verification is restored.
