# Implementation roadmap for shared hybrid retrieval and verified Balanced answers

**Status** — Planned. All tasks and acceptance checks are open.

The [finalized design](shared-hybrid-retrieval-and-verified-balanced.md) defines the behavior and release targets. This roadmap groups its six milestones into four implementation phases. The [evaluation spec](rag-evaluation.md) covers the test data, scoring and reporting.

| Phase | Work from the design | What should be demonstrable at the end |
|---|---|---|
| [1. Baseline and shared hybrid search](#phase-1-baseline-and-shared-hybrid-search) | Milestones 1 and 2 | An identifier found only by BM25 and a paraphrase found by vector search both reach the assembled context. |
| [2. Cloud reranking and Fast](#phase-2-cloud-reranking-and-fast) | Milestone 3 and Fast integration | Fast streams after one search round. A measured comparison determines whether to enable cloud reranking. |
| [3. Balanced evidence and verification](#phase-3-balanced-evidence-and-verification) | Milestone 4 and the private part of milestone 5 | A graph test recovers a missing fact, rejects an unsupported claim and produces an approved answer. |
| [4. Streaming, evaluation and rollout](#phase-4-streaming-evaluation-and-rollout) | Public delivery from milestone 5 and milestone 6 | Users see progress, then verified text. History agrees with the stream. Release decisions have measured evidence. |

## How to use this roadmap

Work through each phase in order. Task IDs identify independently reviewable changes. Mark an acceptance check complete only when the corresponding test, trace or report exists. Separate simulated failures from live database and provider results. If a dependency is unavailable, document which checks remain open and keep the affected feature disabled.

- Preserve Fast as the default and retain its vector-only path for rollback. Casual turns bypass document retrieval. Deep remains out of scope.
- Keep separate controls for hybrid retrieval, each mode's reranker and verified Balanced. Test each change before making it visible to users.
- Keep database and provider work bounded by the request deadline. Preserve cancellation and release database transactions before network inference.
- Use synthetic or approved evaluation material, disposable databases and fake providers in automated tests. Make live provider evaluation explicit and budgeted. Keep private document text, credentials, drafts and model reasoning out of logs.
- Record the code revision, effective settings, test results, measured regressions and remaining risks at each phase boundary. No deployment is implied by completing a phase.

## Phase 1. Baseline and shared hybrid search

**Goal** — Establish today's results, then produce one ordered set of evidence from pgvector and BM25. Both modes will call the same retrieval components.

**Starting points** — [Evaluation runner](../../scripts/run_balanced_eval.py), [retrieval metrics](../../app/core/ai/retrieval/metrics.py), [chunk repository](../../app/repositories/document_chunk.py), [retrieval models](../../app/core/ai/retrieval/models.py), [context assembler](../../app/core/ai/context/assembler.py) and [message sources](../../app/db/models/message_source.py).

### Tasks

- [ ] **1.1 Freeze the comparison before changing retrieval.** Expand the existing five-case smoke set into at least 100 human-reviewed questions. Include identifiers with punctuation, paraphrases, follow-ups, multipart questions, distractors, conflicting documents, partial answers and unanswerable questions. Label difficult cases, required facts, acceptable source passages, relevance grades and expected abstentions in advance. Keep tuning cases separate from the release comparison.
- [ ] **1.2 Capture the baseline.** Run current Fast and current Balanced on the same corpus, chunk boundaries, seeded history, models and generation settings. Measure from before turn preparation. Capture ranked candidates, assembled passages, cited sources and final answers separately. Record p50 and p95 latency, stage durations, calls, token usage, failures and cost where known. Preserve the original top-five Fast configuration in its report.
- [ ] **1.3 Check deployment dependencies.** Verify that the target PostgreSQL host can run a true BM25 index alongside pgvector. Evaluate ParadeDB `pg_search` first. Document supported versions, provisioning permissions, index size, build time and rollback. If unavailable, keep vector search active and evaluate another BM25 backend. Check hosted cross-encoder availability and free-tier eligibility for Phase 2.
- [ ] **1.4 Define shared retrieval inputs and results.** Carry the authorized user and knowledge base, query ID, search round, method, limits and deadline. Return detached passages with stable chunk IDs, document and page provenance, per-list ranks, raw scores and branch outcomes. Keep the engine independent of LangGraph and HTTP.
- [ ] **1.5 Add BM25 indexing and search.** Plan a migration and backfill for existing chunks. Cover new uploads, document replacement, reprocessing and deletion. Check index use on representative data. Apply user, knowledge-base and READY filters inside each search before limiting results. Preserve literal terms such as `ERR-1042`. Apply the cosine cutoff only to vector results.
- [ ] **1.6 Run both methods concurrently.** Start with up to 20 hits per method per query. Use bounded concurrency and separate database sessions. Distinguish a successful empty list, a recoverable branch failure and a failed initial search. Propagate cancellation and fatal scope errors.
- [ ] **1.7 Implement Reciprocal Rank Fusion (RRF).** Add `1 / (60 + rank)` for each distinct ranked list containing a chunk, with ranks starting at one. Count a duplicate within a list once. Retain all contributing ranks, return one result per chunk and break ties by stable chunk ID. Preserve earlier lists when merging a follow-up.
- [ ] **1.8 Preserve selection order and score meaning.** Add an ordered assembly path so cosine sorting cannot undo fusion or reranking. Keep the 16,000-character rendered budget and number only included passages. Preserve cosine, BM25, RRF and reranker scores separately. A lexical-only result can have no measured cosine.
- [ ] **1.9 Make missing similarity safe end to end.** Allow a nullable retrieval score in source storage, chat and conversation schemas, stream mappers and history readers. Update the frontend protocol, source types and drawer to hide an absent percentage. Roll out tolerant readers before emitting nulls. Retain historical numeric scores and existing vector-only behavior.

### Acceptance criteria

- [ ] **Baseline.** A versioned case manifest and paired baseline report identify each question, its labels, active configuration and missing measurements. The original five cases remain reproducible as a smoke test.
- [ ] **Database.** On a disposable database, existing and newly ingested chunks are searchable. Replacements and deletions remove stale results. Higher-ranked foreign, wrong-knowledge-base and non-READY chunks never enter either list or consume its limit.
- [ ] **Ranking.** A fixture with a shared hit, a lexical-only hit, a semantic-only hit and tied scores produces the expected hand-calculated order. Reversing branch completion order gives identical IDs, ranks and citation numbering.
- [ ] **Failure handling.** One timed-out branch leaves the surviving results usable and marks the search degraded. All initial branches failing produces a search error. Successful empty searches produce an evidence gap. Cancellation releases sessions and stops further calls.
- [ ] **Compatibility.** A BM25-only hit survives assembly, persistence, live display and reload without a fabricated percentage. Older messages display their original scores. Disabling hybrid reads restores the prior vector path without making saved hybrid messages unreadable.

**Handoff** — Provide the baseline report, index and migration checks, ordered retrieval fixtures and compatible source contract. Phase 2 consumes this engine. Keep hybrid reads gated until the corresponding clients accept missing scores.

## Phase 2. Cloud reranking and Fast

**Goal** — Add an optional hosted cross-encoder and choose the Fast configuration using quality and time to first answer token.

**Starting points** — [Retrieval service](../../app/modules/retrieval/service.py), [detached retrieval](../../app/modules/retrieval/detached.py), [chat dependencies](../../app/dependencies/chat.py), [chat service](../../app/modules/chat/service.py) and [settings](../../app/core/config.py).

### Tasks

- [ ] **2.1 Select the cloud model.** Evaluate Jina first. Confirm the exact hosted cross-encoder, account eligibility, permitted data use, request limits, free quota and whether embeddings share it. Record the model ID and how to prevent paid usage. If eligibility or remaining free capacity is unknown, skip dispatch and use RRF. No local inference server, model weights or GPU dependency on EC2.
- [ ] **2.2 Define a provider-independent batch call.** Send the permitted question and an ordered list of scoped passage texts. Map returned indices back to original chunk IDs. Keep keys server-side. Set token, candidate, concurrency and timeout limits. Validate that the requested ordering is complete, unique, in range and has usable scores before accepting it.
- [ ] **2.3 Enforce the fallback.** Reserve free quota before sending concurrent requests. Count failed attempts against the budget. Skip calls with no candidates, insufficient time or unavailable credentials. On timeout, rate limiting or invalid output, discard the entire reranker response and preserve the original RRF order. Record a sanitized reason, latency and usage. Never retry through a paid or local provider.
- [ ] **2.4 Integrate Fast directly.** Keep existing routing, authorization, prompt, token streaming and finalization. Run one hybrid round on the original question. When enabled, rerank up to 10 fused candidates in one batch. Select up to five passages within the shared budget. Keep Fast reranking off by default during measurement.
- [ ] **2.5 Prepare Balanced configuration.** Expose the same batch operation for the resolved standalone question. Start with 30 candidates and test up to 50. Allow at most one batch per fused pool and two per turn, including a successful retrieval retry. A reranker outage leaves verification mandatory.
- [ ] **2.6 Compare Fast variants.** Measure vector-only Fast, hybrid Fast with RRF, and hybrid Fast with cloud reranking. Hold inputs and generation settings fixed. Report ranking quality before context selection, supported answer quality, p50 and p95 first-token latency, total duration, fallback frequency and quota use. Separate actual cloud runs from fallback runs.

### Acceptance criteria

- [ ] **Provider behavior.** Controlled tests cover a valid reordering, duplicate or unknown indices, partial output, timeout, rate limit and concurrent quota exhaustion. Failures preserve the exact input order. No network request occurs when disabled, out of quota or unable to confirm free access.
- [ ] **Fast behavior.** A knowledge question triggers a single search round, at most one reranking batch and direct answer streaming. No planning, coverage, repair or verification calls occur. Omitted effort still selects Fast. Casual chat invokes neither retriever nor reranker.
- [ ] **Mode isolation.** A captured test request shows Fast using the original question and at most 10 passages. Balanced uses the standalone question and its separate 30-passage starting limit. Switching off one mode's reranker leaves the other mode's settings intact.
- [ ] **Enablement decision.** Enable Fast reranking only if live paired results show quality improvement over hybrid Fast and the increase in p95 time to first answer token is **at most 300 ms**. Record the quality metrics used and any regressions. Inconclusive results leave it off.
- [ ] **Deployment.** The deployment has no local reranking runtime. A free-tier smoke test identifies the actual model and usage before enabling it. If no eligible provider is available, record the unverified live check and proceed with RRF while keeping cloud dispatch disabled.

**Handoff** — Freeze the proposed Fast release configuration as the comparison for Balanced. Provide the provider contract, live or blocked status, fallback test results and the Fast benchmark decision.

## Phase 3. Balanced evidence and verification

**Goal** — Produce a complete, verified answer inside the graph before exposing it to the public stream. Test this boundary independently of the frontend.

**Starting points** — [Graph builder](../../app/core/ai/workflow/balanced_graph/graph.py), [state](../../app/core/ai/workflow/state.py), [workflow dependencies](../../app/core/ai/workflow/models.py), [structured calls](../../app/core/ai/workflow/balanced_graph/structured.py), [synthesis](../../app/core/ai/workflow/balanced_graph/synthesis.py) and [citation validator](../../app/core/ai/context/citations.py).

### Tasks

- [ ] **3.1 Define state and budgets.** Track required facts, attempted query keys, ranked lists, selected passages, coverage, private claims, verdicts and separate retry counters. Use a reducer keyed by round, query and method. Keep runtime dependencies outside state. Prevent graph updates, traces and checkpoints from exposing draft content.
- [ ] **3.2 Plan and retrieve.** Resolve references from bounded history while preserving identifiers. Always retain the original query and add up to two distinct subqueries. Fall back to the original on planner failure. Use LangGraph `Send` for bounded search branches and join their outputs before fusion. Avoid a second layer of parallel fan-out inside each branch.
- [ ] **3.3 Select evidence.** Fuse and optionally rerank the combined pool. Prefer coverage across required facts, suppress redundant passages and retain conflicting evidence. Start at eight passages, test six to ten, and enforce the same 16,000-character rendered limit. Freeze the exact supplied passage text, including truncation, alongside citation IDs.
- [ ] **3.4 Assess and route.** In one structured call, map each required fact to supporting IDs or mark it missing or disputed. Propose one focused follow-up in that same call. Use a conditional edge to run it only when novel, useful and affordable. Merge new hits, reselect and reassess. A failed retry preserves earlier evidence. A failed coverage call skips refinement and still requires verification.
- [ ] **3.5 Draft privately.** Produce atomic factual claims, source IDs and unanswered parts. Treat history as context and documents as untrusted data. With no usable passages after the search budget, return a fixed missing-evidence response without inventing facts. Reserve time for verification before starting a draft.
- [ ] **3.6 Verify every pair.** Validate IDs and flag uncited factual claims. Batch all claim–source pairs in a separate structured call. Require a verdict per pair and exact supporting spans for positive verdicts. Check quoted spans against the frozen passage and assess meaning, entities, quantities, units, dates and qualifiers. A source supporting one claim cannot validate a second claim automatically.
- [ ] **3.7 Repair once.** For unsupported, contradicted or uncited claims, narrow, split, correct or remove them using existing evidence. Verify the complete revised draft once. Remove remaining failed pairs and claims left without support. Describe conflicts with individually supported attributions and name unresolved parts. A verifier failure or incomplete response blocks publication of the draft.
- [ ] **3.8 Produce the approved result.** Render only verified wording, canonical citation markers and fixed gap statements. Validate the final source map and markers before release. Return an approved result, an evidence-gap response or a verification failure. Do not perform another generative rewrite.

### Execution limits

| Resource | Ordinary path | Maximum per Balanced turn |
|---|---|---|
| Distinct queries | Original plus up to two planned queries | Four including one targeted follow-up |
| Hybrid search branches | Two per query | Eight across both rounds |
| Cloud reranker | One eligible batch after fusion | Two batches |
| Workflow model attempts | Plan, assess, draft, verify | Seven with reassessment, repair and re-verification |
| Repair | None when all checks pass | One, independent of the search retry |

Count failed attempts and prevent automatic retries from exceeding these limits. Track embeddings and title generation separately. Keep the existing total deadline fixed even when progress events reset the idle watchdog.

### Acceptance criteria

- [ ] **Coverage.** A multipart fixture with three high-similarity hits covering only one part triggers one focused search for the other part. A complete single passage can finish without refinement. A duplicate proposal, failed follow-up or exhausted budget cannot loop.
- [ ] **Verification.** Tests reject valid IDs attached to the wrong claim, unsupported qualifiers, wrong units, fabricated quotes, support beyond a truncation boundary and an unsupported second citation beside a valid one. Every retained factual claim has a supporting pair. Every displayed pair has a passing verdict.
- [ ] **Repair.** In the [refund example](shared-hybrid-retrieval-and-verified-balanced.md#4-what-verification-guarantees), manager approval remains cited and the invented two-day deadline disappears. If the retry finds a real deadline, the answer includes it only after verification. Unresolved parts are explicit.
- [ ] **Failure boundaries.** No evidence yields an honest abstention. A search outage, unavailable verifier and missing evidence have distinct outcomes. An invalid verifier response, missing verdict, timeout or cancellation releases no draft. RRF fallback never skips verification.
- [ ] **Budgets.** Tests count real method attempts at the provider boundary for the ordinary and maximum paths. No branch launches after cancellation or deadline expiry. The graph exposes only approved text and safe progress to the delivery layer.

**Handoff** — Supply deterministic graph tests and approved-result fixtures for complete, partial, conflicting, abstaining, repaired and failed turns. Keep the new Balanced path gated until Phase 4 validates delivery.

## Phase 4. Streaming, evaluation and rollout

**Goal** — Deliver exactly the approved answer, demonstrate the quality difference from Fast and release each capability independently.

**Starting points** — [Balanced event adapter](../../app/modules/chat/balanced.py), [stream lifecycle](../../app/modules/chat/streaming.py), [AG-UI adapter](../../app/modules/chat/protocol/adapter.py), [chat service](../../app/modules/chat/service.py) and the sibling `basic-rag-frontend/apps/web` project.

### Tasks

- [ ] **4.1 Coordinate progress events.** Extend backend step types and frontend `src/features/chat/ag-ui-progress.ts` and `thoughts.ts`. Support planning, retrieval, ranking, coverage, drafting, verification and optional retry or repair. Group parallel tool results under one retrieval step. Allow repeated passes and remove the assumption that synthesis is the last step. Expose only application-generated status text.
- [ ] **4.2 Connect publication.** Send metadata and progress while private work runs. After approval, emit one `citations` lookup, even if empty, then stream the approved text in chunks. A failed verifier produces a clear error before assistant text. Keep Fast's direct stream and the existing title and cancellation rules.
- [ ] **4.3 Finalize atomically.** Persist the approved assistant content and source rows together. Derive cited flags from final text. Emit `sources.final` and successful completion only after commit. Compare the visible text, citation numbers, page metadata and cited flags with a fresh history read. Ensure the next turn receives only canonical conversation content.
- [ ] **4.4 Exercise failure paths.** Decode real AG-UI frames using controlled providers. Test disconnects during search, drafting, verification and approved streaming. Cover stalled providers, exhausted quota, idle and total deadlines, failed commits and ambiguous commit outcomes. Test history reconciliation without automatic resubmission.
- [ ] **4.5 Run the paired evaluation.** Replay the frozen cases against both baselines, hybrid Fast with and without reranking, and verified Balanced with and without reranking. Report enabled features, actual fallbacks, failed runs and unavailable variants. Compare Balanced against the Fast configuration selected in Phase 2. Use independent human judgments for citation support and the completeness of answers.
- [ ] **4.6 Prepare the release report.** Include per-category results, representative wins and regressions, p50 and p95 time to first progress, first approved answer token and completion. Report stage timings, request counts, token usage, free quota consumption and cost per supported answer. Mark unknown usage explicitly. Replace planning estimates with observed results.
- [ ] **4.7 Roll out gradually.** Deploy compatible schema and readers before hybrid writes. Enable hybrid Fast first for a limited cohort, then eligible Fast reranking separately. Enable verified Balanced only for opt-in users after the publication checks pass. Monitor errors, latency, abstentions, quota and verification failures before expanding.

### Acceptance criteria

- [ ] **Stream safety.** Put a unique rejected phrase in a private draft. Verify it is absent from raw frames, progress, UI, logs, storage and subsequent prompts. Before approval there are no provisional citations or assistant text. A successful run sends its citation lookup exactly once before text.
- [ ] **Durability.** Successful browser runs display the exact approved answer after reload. A failed commit emits no success event. Disconnects and timeouts do not create duplicate messages or partial source sets. Progress and drafts never become conversation history.
- [ ] **Regression coverage.** Run backend `make verify` and `make test-cov`. In the frontend web app, run `bun run typecheck`, `bun run test`, `bun run test:balanced-chat-browser` and `bun run test:history-browser`. Include Fast, casual, disabled Balanced, existing API contracts and historical numeric scores.
- [ ] **Measured release decision.** Fill out the scorecard below with sample counts, measured values and pass, fail or unavailable status. Keep missed targets visible. Investigate regressions before expanding access.
- [ ] **Rollback drill.** Disable cloud reranking and verify unchanged RRF ordering. Disable hybrid reads and verify vector-only Fast plus historical source display. Withdraw Balanced if verification is unavailable. Never silently route its users to unchecked generation.

### Release scorecard

| Measure | Decision rule |
|---|---|
| Retrieval on difficult answerable questions | Balanced improves Recall@10 by at least 10 percentage points and improves nDCG@10 over release Fast. Score the ranked pool before context limits. |
| Publication enforcement | 100% of displayed claim–citation pairs passed the verifier. Zero leaked private drafts. A violation blocks release. |
| Human-reviewed citation precision | At least 98% of evaluated claim–citation pairs genuinely support the claim. |
| Human-reviewed citation coverage | At least 98% of factual claims have a supporting citation. Report empty denominators separately. |
| Unsupported claims | At least 50% relative reduction versus Fast when its baseline is nonzero. Report absolute counts and rates for both modes. |
| Usefulness | Compare correct answers, required facts answered, correct abstentions and false refusals. Reject apparent improvements caused by withholding answerable facts. |
| Fast reranking | Better quality than hybrid Fast without reranking and at most 300 ms added p95 time to first token. Otherwise keep it off. |
| Balanced latency | Target median total time of 7 seconds or less. Report retry and fallback cases separately. |

**Final deliverables** — The paired evaluation report, sanitized stream examples, browser and backend test results, rollout settings, rollback results and a decision for each independently controlled feature.
