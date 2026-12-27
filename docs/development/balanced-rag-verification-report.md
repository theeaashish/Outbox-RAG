# Balanced RAG Phase H Verification Report

- **Branch:** `feat/effort-aware-rag`
- **Scope:** Phase H backend reliability verification, live provider smoke checks, paired Fast vs Balanced evaluation, and frontend protocol handoff.
- **Production posture:** `BALANCED_ENABLED=false` remains the default; `fast` remains the default effort; `deep` remains disabled; frontend changes and production rollout remain separate.

---

## 1. H.1 / H.2 Reliability & Cancellation Summary

- **Existing coverage verified:** effort/request validation (including empty-string `threadId` HTTP 400 regression in `v2_routes.py`), omitted optional IDs, disabled Balanced rejection before persistence, Deep rejection, casual bypass, v1 compatibility, Fast metadata shape, one-hop refinement happy path and fallbacks, answer-only extraction, single-attempt transport timeouts, tenant/KB/`READY` SQL isolation, completion timeout races, and atomic persistence across `before_commit`, `lost_acknowledgement`, and `unknown` commit outcomes.
- **Added in Phase H:**
  - Cancellation during `embed_query`, `DocumentChunkRepository.search_similar`, and `RefinementOutput` (`tests/test_balanced_chat_service.py`), checking exact `TOOL_CALL_RESULT` counts (`1` during refinement, `0` otherwise), no `STEP_FINISHED("refining")` on mid-refiner cancel, and no synthesis or persistence.
  - Controller idle timeouts before and after `TOOL_CALL_END` (`tests/test_balanced_v2_endpoint.py`), verifying cleanup ordering, fresh sanitized error IDs, no duplicate `TOOL_CALL_END`, reverse step closure, and single `RUN_ERROR(code="IDLE_TIMEOUT")`.
  - Controller `TOTAL_TIMEOUT` under continuous progress, verifying provider stream closure, `TEXT_MESSAGE_END`, and single `RUN_ERROR(code="TOTAL_TIMEOUT")`.
  - Controller `FINALIZATION_TIMEOUT` closing text without `sources.final`/`RUN_FINISHED` when connected and suppressing frames when disconnected.
  - Both sync `engine.pool` and async `async_engine.pool` (`QueuePool`) verified at `checkedout() == 0` across planning, pass-0 embedding, refinement, pass-1 embedding, and synthesis calls.
  - Offline unit and disposable-PostgreSQL tests for the paired evaluation harness (`tests/test_balanced_eval_script.py`), including `--interval-seconds` pacing validation, logger `INFO` capture preserving `refined` across `skipped_exhausted`, strictly ordered follow-up history timestamps, safe non-sensitive error summaries, `cited_label_precision` (`null` when empty), non-local DB skip isolation, and per-run user teardown.

---

## 2. Live Provider Smoke Evidence

All smoke checks ran against a disposable local PostgreSQL/pgvector database with synthetic documents (2 chunks, below the default sufficiency threshold of 3) and sanitized JSONL traces (answer deltas replaced with character counts).

| Run | Hop Cap | Events | Step Sequence | Tool Results | Sources / Cited | Synthesis Usage (in / out / total) | Terminal |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| Gemini (initial) | `0` | 30 | `planning → retrieving → synthesizing` | 2 (`ok`) | 2 / 2 | 732 / 48 / 780 | `RUN_FINISHED` |
| Groq (initial) | `0` | 133 | `planning → retrieving → synthesizing` | 2 (`ok`) | 2 / 2 | 756 / 253 / 1009 | `RUN_FINISHED` |
| Gemini (initial) | `1` | 37 | `planning → retrieving → refining → synthesizing` | 2 (`ok`) | 2 / 2 | 732 / 50 / 782 | `RUN_FINISHED` |
| Groq (initial) | `1` | 136 | `planning → retrieving → refining → synthesizing` | 2 (`ok`) | 2 / 2 | 756 / 263 / 1019 | `RUN_FINISHED` |
| Gemini (post-prompt rerun) | `1` | 37 | `planning → retrieving → refining → synthesizing` | 2 (`ok`) | 2 / 2 | 732 / 50 / 782 | `RUN_FINISHED` |
| Groq (post-prompt rerun) | `1` | 138 | `planning → retrieving → refining → synthesizing` | 2 (`ok`) | 2 / 2 | 756 / 261 / 1017 | `RUN_FINISHED` |

- All 6/6 live smoke runs (4 initial + 2 `hops1` reruns after the refiner prompt correction) passed end-to-end.
- On the one-hop smoke runs, both providers entered `refining` and proceeded directly to `synthesizing` without a second `retrieving` step; raw refiner structured outputs were not retained in sanitized traces.
- Actual hop-1 second `retrieving` execution with merged sources is verified in both controlled tests and the live paced evaluation below.

---

## 3. Paired Fast vs Balanced Evaluation (Phase H.4)

### Configuration & Reproducible Command

- **Synthesis:** Groq `openai/gpt-oss-120b` (`temperature=0.2`, `max_output_tokens=4096`)
- **Embeddings:** Jina `jina-embeddings-v5-text-small` (`similarity_threshold=0.5`)
- **Fast retrieval/context:** `top_k=5`, `max_characters=16000`
- **Balanced workflow:** `max_hops=1`, `max_planned_queries=2`, `per_query_limit=4`, `max_context_chunks=8`, `max_context_characters=16000`, `min_sufficient_chunks=3`, `min_top_similarity=0.62`
- **Controls:** Fixed 8-chunk synthetic corpus across 5 documents, 5 fixed cases, identical seeded follow-up history on separate conversations (strictly increasing past `created_at`), `title_generation_enabled=false`, Fast run before Balanced per case, no retries inside turns.

```bash
DATABASE_URL='postgresql+psycopg://<user>@localhost:5432/<disposable_db>' \
APP_ENV=testing \
uv run python -m scripts.run_balanced_eval \
    --run-live \
    --interval-seconds 22 \
    --output <external-results-path>/balanced-eval-results-paced.json
```

`--interval-seconds 22` paces every consecutive measured turn (Fast → Balanced and Balanced → Fast) start-to-start, with waiting strictly outside each turn's measurement window.

### Primary Paced Run (10/10 Completed)

| Aggregate Metric | Fast | Balanced |
| :--- | :---: | :---: |
| Completed turns / successful answers* | 5/5 (5/5) | 5/5 (5/5) |
| Expected chunk labels retrieved / assembled / cited | 5/5 / 5/5 / 5/5 | 5/5 / 5/5 / 5/5 |
| Relevant raw unique per-turn hits | 5/6 | 5/6 |
| Median TTFT (from before `prepare_turn`) | 1007.69 ms | 2488.61 ms |
| Median total latency (from before `prepare_turn`) | 1091.21 ms | 2527.51 ms |
| Workflow LLM method calls (sum across 5 turns) | 5 | 14 |
| Query embedding method calls (sum across 5 turns) | 5 | 13 |
| Public synthesis tokens (in / out / total sum) | 3905 / 823 / 4728 | 3935 / 876 / 4811 |
| Planner fallbacks | n/a | 0/5 |
| Refinement activation / second search | n/a | 4/5 entered; 3/5 ran hop-1 |

_\*Qualitative answer acceptability was determined by qualitative review against the fixed passages (including abstentions), kept separate from ID overlap. Independent human annotation was not performed._

#### Case-Level Results (Paced, `interval_seconds=22.0`)

| Case (Expected) | Mode | TTFT / Total (ms) | Raw Unique (Rel.) | Assembled / Cited | Ctx Chars | LLM (p/r/s) | Emb | Synthesis Usage (in/out/tot) | Planner / Refiner (hop-1) | Qualitative Review |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `lookup` (`queues:0`) | Fast | 923.79 / 1004.81 | 1 (1/1) | 1 / 1 | 229 | 1 (0/0/1) | 1 | 757 / 191 / 948 | n/a | Acceptable |
| `lookup` (`queues:0`) | Balanced | 3271.48 / 3328.89 | 1 (1/1) | 1 / 1 | 229 | 3 (1/1/1) | 3 | 757 / 235 / 992 | `ok` / `refined` (yes) | Acceptable; extra hop added no coverage |
| `multipart` (`orders_api:0`, `payments:1`) | Fast | 1007.69 / 1091.21 | 3 (2/3) | 3 / 2 | 882 | 1 (0/0/1) | 1 | 861 / 242 / 1103 | n/a | Acceptable (`orders_api:1` extra) |
| `multipart` (`orders_api:0`, `payments:1`) | Balanced | 2146.99 / 2297.48 | 3 (2/3) | 3 / 2 | 885 | 2 (1/0/1) | 2 | 861 / 242 / 1103 | `ok` / `skipped_sufficient` (no) | Acceptable (`payments:0` extra) |
| `followup` (`payments:1`) | Fast | 873.41 / 955.74 | 1 (1/1) | 1 / 1 | 223 | 1 (0/0/1) | 1 | 812 / 181 / 993 | n/a | Acceptable; minor note: `"only when"` overstates exclusivity (passage requires approval above $500 without excluding other rules) |
| `followup` (`payments:1`) | Balanced | 2056.27 / 2092.92 | 1 (1/1) | 1 / 1 | 223 | 3 (1/1/1) | 2 | 812 / 178 / 990 | `ok` / `no_query` (no) | Acceptable; noncanonical `【1】` persisted as cited |
| `partial_evidence` (`queues:1`) | Fast | 1399.95 / 1496.44 | 1 (1/1) | 1 / 1 | 241 | 1 (0/0/1) | 1 | 761 / 136 / 897 | n/a | Acceptable (abstained on GPU limit); noncanonical `【1】` persisted as cited |
| `partial_evidence` (`queues:1`) | Balanced | 2831.45 / 2910.21 | 1 (1/1) | 1 / 1 | 241 | 3 (1/1/1) | 3 | 761 / 158 / 919 | `ok` / `refined` (yes) | Acceptable (abstained on GPU limit); extra hop added no coverage; noncanonical `【1】` persisted as cited |
| `no_evidence` (`[]`) | Fast | 1084.85 / 1132.58 | 0 (n/a) | 0 / 0 | 47 | 1 (0/0/1) | 1 | 714 / 73 / 787 | n/a | Acceptable abstention; `cited_label_precision=null` |
| `no_evidence` (`[]`) | Balanced | 2488.61 / 2527.51 | 0 (n/a) | 0 / 0 | 47 | 3 (1/1/1) | 3 | 744 / 63 / 807 | `ok` / `refined` (yes) | Acceptable abstention; extra hop added no coverage; `cited_label_precision=null` |

Key observations from the paced run:

- All three hop-1 second searches (`lookup`, `partial_evidence`, `no_evidence`) added zero new expected coverage while increasing latency, workflow LLM calls, and embedding calls.
- Noncanonical full-width citation markers (`【1】`) appeared on `followup` (Balanced), `partial_evidence` (Fast), and `partial_evidence` (Balanced) and were persisted as cited by the validator.
- `cited_label_precision` is `1.0` on all four evidence-bearing cases in both modes and `null` (undefined) on `no_evidence`.

### Initial Unpaced Run (Reported Separately, Not Pooled)

The first unpaced run (`interval_seconds` not yet implemented; no retries) completed **7/10** turns:

- **Fast:** 5/5 completed (`lookup` 1211.28/1301.73 ms, `multipart` 1096.78/1126.97 ms, `followup` 1058.01/1081.72 ms, `partial_evidence` 7268.88/7290.30 ms, `no_evidence` 6981.58/7034.61 ms).
- **Balanced:** 2/5 completed (`lookup` 2761.29/2852.82 ms, `multipart` 1645.67/1786.99 ms). The last three turns failed with `AIRateLimitException`:
  - `followup`: `ok` / `refined` (`hop1=True`, `llm=3`, `emb=3`, failed during synthesis).
  - `partial_evidence`: `transient_failure` / `transient_failure` (`hop1=False`, `llm=3`, `emb=1`).
  - `no_evidence`: `transient_failure` / `transient_failure` (`hop1=False`, `llm=3`, `emb=1`).

### Evaluation Limitations

- Small synthetic corpus (8 chunks / 5 documents, 5 questions); results are not pooled across runs and do not support broad comparative generalizations.
- Fixed Fast-first execution order per pair.
- Counts reflect provider-method invocations in the harness proxies rather than wire-level HTTP transport telemetry.
- Qualitative answer review was not performed by independent human annotators.
- Public `RUN_FINISHED.usage` covers synthesis only; planning and refinement tokens are not reported in public usage.
- Keep `fast` as the default effort and defer promoting Balanced until larger evaluations and production observations justify it.

---

## 4. Final Quality Gates

Executed independently against a disposable local PostgreSQL/pgvector database with `APP_ENV=testing` and offline `uv` cache:

| Command | Result |
| :--- | :--- |
| `make check` | Passed — `ruff format --check .` (245 files already formatted), `ruff check .` (clean), `basedpyright` (`0 errors, 0 warnings, 0 notes`) |
| `make verify` | Passed — **794 passed, 4 skipped, 11 warnings in 27.32s** (4 skipped are opt-in `tests/test_balanced_v2_live_smoke.py`) |
| `make test-cov` | Passed — **794 passed, 4 skipped, 12 warnings in 27.53s**, **80%** overall coverage across `app/` (includes an additional SQLite `ResourceWarning: unclosed database in <sqlite3.Connection object>`) |

Per-module coverage highlights: `balanced_graph.py` 99%, `balanced.py` 100%, `protocol/adapter.py` 99%, `streaming.py` 98%, `v2_routes.py` 98%, `detached.py` 97%, `bounded_finalization.py` 94%, `controller.py` 86%.

---

## 5. Gate Summary

| Gate | Status | Notes |
| :--- | :--- | :--- |
| Phase F backend (AG-UI v2 Balanced, zero-hop) | Complete | Verified by endpoint, protocol, persistence, and live smoke checks. |
| Phase G backend (conditional one-hop refinement) | Complete | Verified by controlled tests, post-prompt `hops1` live smoke reruns, and live paced eval hop-1 runs. |
| Phase H backend (reliability, evaluation, handoff) | Complete | Quality gates green; paced 10/10 and unpaced 7/10 runs recorded separately; handoff at [balanced-rag-frontend-handoff.md](balanced-rag-frontend-handoff.md). |
| Frontend implementation & browser testing | Separate | Out of scope for backend Phases F–H. |
| Production rollout (`BALANCED_ENABLED=true`) | Separate / Gated | Keep `BALANCED_ENABLED=false`, `fast` default, and `deep` disabled until frontend parser ships and rollout gates pass. |
