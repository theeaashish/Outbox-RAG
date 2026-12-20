# Feature Spec: Effort-Aware Agentic RAG & Live "Thoughts" Timeline

- **Status:** Ready for Phase 1 implementation. Balanced is opt-in during rollout.
- **Scope:** `basic-rag` (FastAPI + LangGraph + AG-UI) & `basic-rag-frontend` (Next.js + TanStack Query)
- **Protocol Baseline:** AG-UI 1.0+ (`STEP_*`, `TOOL_CALL_*`, `REASONING_*`, `TEXT_MESSAGE_*`, `CUSTOM`) via `ag_ui.core`
- **Orchestration Baseline:** LangGraph 1.2.9, verified on Python 3.14 with `StateGraph`, `Command`, `get_stream_writer`, and `stream_mode=["updates", "custom"]` at `version="v2"`.

---

## 1. Objective & Product Experience

Transform `Outbox-RAG` from a fixed single-shot RAG chatbot into an **Effort-Aware AI Knowledge Workspace** with a transparent, NotebookLM-style collapsible **"Thoughts"** timeline during generation.

Users choose an effort level in the chat composer:

| Effort | Execution path | Maximum workflow LLM calls | User experience | Phase |
| :--- | :--- | :---: | :--- | :---: |
| `fast` | Existing single-pass chat pipeline | 1 | Default during rollout. Direct answer with the existing citations UI. | Phase 1 |
| `balanced` | Stateless LangGraph workflow with one optional refinement | 3 | Multi-query search with a live, collapsible **Thoughts** timeline showing search activity and short progress summaries. | Phase 1 |
| `deep` | Stateful LangGraph orchestrator-worker via Outbox, Celery, and Redis Streams | 4–8 (tentative) | Async multi-document research that can survive a disconnect or reload. | Phase 2 |

### Explicit Non-Goals (Phase 1)

1. **Agent orchestration.** Phase 1 uses a fixed graph with conditional refinement and a per-turn call budget. Account-wide RPM/TPM limits and cross-turn throttling are outside its scope.
2. **Deep research.** Reserve `deep` in the enum, show it as disabled in the composer, and reject it at the API until Phase 2 implements execution.
3. **Trace persistence.** Thoughts stay in memory for the mounted conversation. The database and future model prompts continue to use the canonical user and assistant transcript.
4. **Legacy API.** Existing `/api/v1/conversations/{id}/messages` and `/api/v1/conversations/{id}/messages/stream` keep their current behavior.
5. **Adjacent-chunk expansion.** Defer it until ranking and citation score semantics are defined. Phase 1 citations retain the measured similarity of the retrieved chunk.

---

## 2. Non-Negotiable Engineering Invariants

Any implementation MUST preserve these invariants:

1. **Balanced transaction scope.** Finish the preparation read transaction before entering the graph. Each graph database operation uses its own short transaction.
   - Generate query embeddings **before** opening `with managed_session() as db:`.
   - Execute tenant-scoped SQL queries inside the short-lived `managed_session()`, copy results into detached `RetrievedChunkDTO` values, and close the session before returning.
   - Never store SQLAlchemy ORM entities or lazy-loaded relationships in `BalancedRagState`.
2. **Balanced call budget.**
   - A successful knowledge turn calls the planner once, the refiner at most once, and synthesis once. Failed calls consume their slots. Disable automatic model retries for these calls, including SDK retries, to cap workflow model request attempts at three. Title generation and embedding requests are counted separately.
   - Keep public `RUN_FINISHED.usage` sourced from synthesis, as on the direct path. Track planning and refinement call counts, timings, and outcomes separately.
   - Planner and refiner may degrade on `TransientAIServiceException`, a stage-local timeout, or invalid model output.
     - Never swallow authentication, configuration, or programming errors—let them propagate.
     - If planning fails transiently, times out within its own budget, returns invalid output, or yields zero valid candidates, search the original query.
     - If refinement hits a transient/rate-limit/parse failure → skip hop 1 and route immediately via `Command(goto="synthesize")` using hop-0 chunks.
3. **Strict Tenant Isolation & Untrusted Context:**
   - Every retrieval read enforces `user_id`, `knowledge_base_id`, and `DocumentStatus.READY` inside SQL `WHERE` clauses.
   - Planner, refiner, and synthesizer prompts MUST instruct the model to treat retrieved document text as untrusted data, not instructions.
4. **AG-UI 1.0 Event Lifecycle Discipline:**
   - Do **NOT** use deprecated `THINKING_*` events; use `REASONING_*` only for concise, deliberate, application-generated `thought_summary` text—**never** forward raw internal model thinking/reasoning blocks.
   - Use **distinct IDs** for `REASONING_START` (span ID, e.g. `reasoning-span-1`), `REASONING_MESSAGE_START` (message ID, e.g. `reasoning-msg-1`), and the assistant `TEXT_MESSAGE_START` (`assistant_message_id`).
   - Keep reasoning summaries, progress tool calls, and their results out of subsequent `RunAgentInput.messages` and the backend LLM prompt and database history.
   - Every `STEP_STARTED` MUST be paired with `STEP_FINISHED`.
   - Every `REASONING_START` MUST close with `REASONING_END`, and every `REASONING_MESSAGE_START` MUST close with `REASONING_MESSAGE_END` before `TEXT_MESSAGE_START`, `RUN_FINISHED`, or `RUN_ERROR`.
   - For each search, `TOOL_CALL_START` → `TOOL_CALL_ARGS` → `TOOL_CALL_END` closes argument streaming. The search then emits exactly one `TOOL_CALL_RESULT` while the connection is live. Results use `{"status":"ok","matches":0,"documents":[]}` or `{"status":"error","code":"search_unavailable"}` shapes.
   - On failure with a live connection, close open spans and emit `RUN_ERROR`. Emit `RUN_FINISHED` after successful persistence. The terminal event is the last event. On disconnect, release resources and stop emitting events.
5. **Existing Grounding & Title Guarantees Remain Intact:**
   - `QueryRouter` still runs first: `ConversationMode.CASUAL` bypasses the LangGraph workflow completely regardless of `effort`.
   - `ContextAssembler`, `RAGPromptBuilder`, `CitationValidator`, `MessageSource` persistence, `sources.final`, and parallel `conversation.title` generation continue working identically in `balanced` mode.
6. **Generation and finalization deadlines.**
   - Balanced generation has a 120-second deadline starting when the SSE loop begins. The first-progress and idle-progress watchdogs use the existing 20-second and 30-second defaults. `STEP_*`, `TOOL_CALL_*`, `REASONING_*`, and actual answer tokens count as progress. TTFT records the first answer token only. Heartbeats do not reset either watchdog.
   - Cancellation can win until the graph has finished and the service atomically claims successful provider completion. If the generation deadline expires first, emit the applicable timeout on a live connection and skip assistant persistence.
   - After completion wins, set an absolute monotonic finalization deadline with a 10-second default for validation, transactional assistant/source persistence, and remaining title work. Cap pool checkout, database commands, driver I/O, and title waits to the remaining budget. Expiry before commit means rollback.
   - On deadline expiry during an in-flight commit, use the controller's existing one-second cleanup allowance to observe settlement of that same commit. If the commit settles, deliver the terminal timeout after settlement so the history refresh can see any durable answer. If the transport fails or the allowance expires with the outcome unknown, emit the terminal timeout, release or invalidate the connection through the supported driver path, and reconcile via canonical history. The client never automatically resubmits the turn.
   - Check cancellation and remaining generation time before and after each external call. Give each in-flight operation an absolute monotonic deadline capped to the remaining generation budget. Enforce it at the transport or driver boundary, or through supported cancellation that releases the worker. Per-read inactivity timeouts remain useful for stalls, and the absolute deadline also applies while bytes or SSE keep-alives continue to arrive. On cancellation, close the registered synthesis stream and interrupt its pending read so the worker and response are released within the cleanup allowance.

---

## 3. Wire Contract (Request & AG-UI Events)

### 3.1 Request Contract (`POST /api/v2/conversations/{conversation_id}/messages/stream`)

Clients pass `effort` inside `RunAgentInput.forwardedProps` alongside the existing `model` property:

```json
{
  "protocolVersion": "1.0",
  "threadId": "<conversation-uuid>",
  "runId": "<client-run-id>",
  "messages": [
    {
      "id": "<client-message-id>",
      "role": "user",
      "content": "How does Instagram handle celebrity post likes and comments at scale?"
    }
  ],
  "forwardedProps": {
    "model": "gemini-3.5-flash-lite",
    "effort": "balanced"
  }
}
```

- Each peer declares its own [AG-UI protocol version](https://docs.ag-ui.com/spec/1.0/basic/versioning). The client sends `protocolVersion` at the request root. Accept older requests without it. The server sets `RUN_STARTED.protocolVersion` from the SDK’s `PROTOCOL_VERSION` independently of the request.
- The browser sends `threadId`, `runId`, and an `id` on each message in the AG-UI envelope. Keep the local `app.modules.chat.protocol.schemas.RunAgentInput` as the route input. All three IDs remain optional for existing v2 callers. Validate a supplied `threadId` against the route and derive the response thread ID from the route. Generate a server run ID when omitted. The latest message must be a user message with string content.
- For v2, omission of `effort` resolves to `fast` during rollout. As with `model`, read it from object-shaped `forwardedProps`. Explicit `fast` and `balanced` values are trimmed and case-insensitive.
- Explicit `deep` returns HTTP 400 with `ValidationException("Deep research mode is not enabled yet")`. Other unsupported values, including `null` and numbers, return HTTP 400.

### 3.2 AG-UI Event Timeline (`balanced` Mode)

Expected event sequence for a knowledge-grounded `balanced` turn:

```text
1.  RUN_STARTED                 { threadId, runId, protocolVersion: "1.0" }
2.  CUSTOM                      { name: "metadata", value: { conversationId, effort: "balanced" } }
3.  STEP_STARTED                { stepName: "planning" }
4.  REASONING_START             { messageId: "<reasoning_span_1>" }
5.  REASONING_MESSAGE_START     { messageId: "<reasoning_msg_1>", role: "reasoning" }
6.  REASONING_MESSAGE_CONTENT   { messageId: "<reasoning_msg_1>", delta: "Searching your knowledge base with two focused queries." }
7.  REASONING_MESSAGE_END       { messageId: "<reasoning_msg_1>" }
8.  REASONING_END               { messageId: "<reasoning_span_1>" }
9.  STEP_FINISHED               { stepName: "planning" }
10. STEP_STARTED                { stepName: "retrieving" }
11. TOOL_CALL_START             { toolCallId: "<tc1>", toolCallName: "search_sources", parentMessageId: "<assistant_msg_id>" }
12. TOOL_CALL_ARGS              { toolCallId: "<tc1>", delta: "{\"query\":\"Instagram celebrity post likes write fan-out\",\"limit\":4}" }
13. TOOL_CALL_END               { toolCallId: "<tc1>" }
14. TOOL_CALL_RESULT            { messageId: "<tr1>", toolCallId: "<tc1>", role: "tool", content: "{\"status\":\"ok\",\"matches\":3,\"documents\":[\"DDIA.pdf\"]}" }
    ... (remaining planned searches) ...
15. STEP_FINISHED               { stepName: "retrieving" }
    ... (optional separate refining step and second retrieving step) ...
16. CUSTOM                      { name: "citations", value: { sources: [...] } }
17. STEP_STARTED                { stepName: "synthesizing" }
18. TEXT_MESSAGE_START          { messageId: "<assistant_msg_id>", role: "assistant" }
19. TEXT_MESSAGE_CONTENT        { messageId: "<assistant_msg_id>", delta: "..." }
    ... (optional CUSTOM { name: "conversation.title", value: { conversationId, title } }) ...
20. STEP_FINISHED               { stepName: "synthesizing" }
21. CUSTOM                      { name: "sources.final", value: { sources: [...] } }
22. TEXT_MESSAGE_END            { messageId: "<assistant_msg_id>" }
23. RUN_FINISHED                { threadId, runId, usage: [...] }
```

Only Balanced knowledge turns use the metadata shape above. Fast and casual turns keep the existing `{ conversationId, sourceCount }` shape. Every successful run emits exactly one `citations` event before answer text, with `sources: []` for zero sources. If metadata supplies `sourceCount`, it must match the citation batch length. `sources.final` carries the persisted source list.

---

## 4. Backend Architecture (`basic-rag`)

### 4.1 Dependencies & Configuration

1. **`pyproject.toml`.** Declare LangGraph as a direct dependency using the version already in `uv.lock` (1.2.9). Keep the existing lock versions when adding the dependency.
2. **`app/core/config.py`:** Add settings:

   ```python
   # Hop semantics: 0 = initial retrieval, 1 = one optional refinement retry
   balanced_max_hops: int = Field(default=1, ge=0, le=1)
   balanced_max_planned_queries: int = Field(default=2, ge=1, le=2)
   balanced_per_query_limit: int = Field(default=4, ge=1, le=10)
   balanced_max_context_chunks: int = Field(default=8, ge=1, le=20)
   balanced_max_context_characters: int = Field(default=16_000, ge=500, le=64_000)
   balanced_min_sufficient_chunks: int = Field(default=3, ge=1, le=10)
   # Initial heuristic for cosine similarity; calibrate using retrieval evals per embedding model.
   balanced_min_top_similarity: float = Field(default=0.62, ge=0.0, le=1.0)
   balanced_planner_timeout_seconds: float = Field(default=6.0, ge=1.0, le=20.0)
   balanced_refiner_timeout_seconds: float = Field(default=6.0, ge=1.0, le=20.0)
   balanced_embedding_timeout_seconds: float = Field(default=8.0, ge=1.0, le=20.0)
   balanced_search_timeout_seconds: float = Field(default=5.0, ge=1.0, le=20.0)
   balanced_finalization_timeout_seconds: float = Field(default=10.0, ge=1.0, le=30.0)
   balanced_planner_max_output_tokens: int = Field(default=256, ge=64, le=1024)
   balanced_refiner_max_output_tokens: int = Field(default=200, ge=64, le=1024)
   ```

### 4.2 Effort Enum (`app/core/ai/workflow/models.py` or `app/modules/chat/schemas.py`)

```python
class ChatEffort(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"
```

### 4.3 Detached Retrieval Results (`app/repositories/document_chunk.py`)

Use the existing tenant-scoped `DocumentChunkRepository.search_similar` query with `settings.similarity_threshold`. Keep the repository's `RetrievedChunk(chunk=..., similarity=...)` result contract for existing callers. Add a frozen `RetrievedChunkDTO` in `app/core/ai/retrieval/models.py` with chunk ID, document ID and title, chunk index, content, typed provenance, and measured similarity. On the Balanced path, copy each result to the DTO while the managed session is open.

Accept `Sequence[RetrievedChunk | RetrievedChunkDTO]` in `ContextAssembler.assemble`. Convert legacy items to the same flat DTO at entry, while their loaded chunk and document data are available. Use DTO fields throughout deduplication and rendering. Both paths produce the existing `AssembledContext` and source fields for citation validation and `MessageSource` persistence.

### 4.4 LangGraph `Balanced` Workflow (`app/core/ai/workflow/`)

Create a dedicated, testable package `app/core/ai/workflow/`:

```text
app/core/ai/workflow/
├── __init__.py
├── models.py          # ChatEffort, QueryPlanOutput, RefinementOutput, WorkflowCustomEvent
├── state.py           # BalancedRagState TypedDict
└── balanced_graph.py  # 4-node StateGraph builder & runner
```

#### Graph State (`state.py`)

```python
class BalancedRagState(TypedDict):
    user_id: UUID
    knowledge_base_id: UUID
    conversation_id: UUID
    model_id: str | None
    user_query: str
    history: list[ChatMessage]
    planned_queries: list[str]
    searched_queries: list[str]
    hop_count: int
    retrieved_chunks: list[RetrievedChunkDTO]
    degraded_reason: str | None
```

#### Node Specifications (`balanced_graph.py`)

Build a stateless `StateGraph(BalancedRagState)` without a checkpointer. Run it with `graph.stream(inputs, stream_mode=["updates", "custom"], version="v2")`. Supply the lifecycle, generation deadline, and resolved provider as per-run dependencies. Nodes use `get_stream_writer()` for typed custom events. Only the service translates these events to application stream events.

**Provider contract.** Add `generate_structured(messages, schema, *, timeout_seconds, max_output_tokens)` to `LLMProvider`. Keep the SDK-specific structured-output strategy inside each provider. Start with Gemini native JSON Schema and Groq JSON mode with local Pydantic validation and explicit JSON instructions. Check both configured models with a real request before rollout. Map provider failures through `classify_ai_exception`. Only model output parsing and schema errors qualify for the specified parse fallback. Local parsing or validation uses the response from the same request.

Apply an absolute request deadline and zero LLM retries at the transport level for Balanced calls. Cap each stage timeout to the remaining generation budget. Synthesis uses a bounded, closeable `LLMProvider.stream()`, and the stream watchdog cancels the pending read when progress stalls. Use per-request settings or a separately configured client so Balanced settings do not mutate the Fast or title client. If the turn is already cancelled or out of time, stop the workflow instead of starting fallback work.

**Answer extraction.** In both providers, extract strings from answer-only content and from plain-text blocks whose type is absent or `text` and whose `thought` flag is unset or false. Discard thinking and reasoning blocks even when they carry a `text` key. Use each model's supported output settings to keep provider reasoning out of plain string content. Apply the same extraction rules to streamed deltas and complete responses.

**Embedding deadline.** Add an optional keyword-only `timeout_seconds` to `EmbeddingGenerator.embed_query` and its Gemini implementation. Balanced passes the smaller of `balanced_embedding_timeout_seconds` and remaining generation time. Apply the timeout and a single attempt in the underlying Google GenAI transport using request-level options or a dedicated bounded client. Verify the configured deadline at the transport boundary. Omission follows the existing embedding path, and document embedding retains its existing interface.

1. **`plan_query` Node:**
   - Emits `step_started("planning")`.
   - Calls `provider.generate_structured(..., schema=QueryPlanOutput, timeout_seconds=..., max_output_tokens=...)` with recent history truncated to the last four turns and 1,500 characters. Ask for standalone search queries, resolving references from history and covering distinct parts of the question within `balanced_max_planned_queries`.
   - Trim generated queries, discard blanks and queries longer than 300 characters, and deduplicate using case-folded, whitespace-normalized keys. Search the surviving candidates in planner order up to the configured cap. A single valid candidate produces one search.
   - Use the original `user_query` as the only search when the plan contains zero valid candidates or planning fails transiently, hits its local timeout, or returns invalid output. Record `planner_fallback`. The original retains the route's existing length limit. Auth, configuration, and programming errors propagate.
   - Emit a short progress summary using a fixed template based on the surviving query count. Summaries describe application actions and contain no free-form model reasoning.
   - Emits `step_finished("planning")`.

2. **`retrieve_sources` Node:**
   - Emits `step_started("retrieving")`.
   - For each query in `planned_queries`:
     - Generate `tool_call_id = str(uuid4())`.
     - Emit `tool_call_start("search_sources")`, `tool_call_args({"query": q, "limit": per_query_limit})`, and `tool_call_end`. Use the prepared assistant message ID as `parentMessageId`.
     - Embed the query outside any database transaction using the bounded embedding contract above. In a short managed session, run the tenant-scoped vector query with the existing similarity threshold and convert rows to detached retrieval data. Apply the search timeout within the remaining generation budget.
     - Emit a successful result with match count and up to five distinct document titles. A completed search with zero matches is a success.
     - On a transient embedding or database failure, including a stage-local timeout, emit a sanitized error result and continue while time remains. Authentication, configuration, and programming errors fail the run. If every initial search failed, raise a run error before refinement or synthesis. If the refinement search fails transiently, keep the earlier results and record degradation.
   - Append every attempted query's normalized key to `state["searched_queries"]`. Merge successful hits by `(document_id, chunk_index)`, keeping the highest measured similarity for each chunk. Sort by similarity descending, using document ID and chunk index as tie breakers, and cap to `balanced_max_context_chunks`.
   - Emits `step_finished("retrieving")`.

3. **`evaluate_and_refine` Node (uses `Command`):**
   - Route directly to synthesis if refinement is disabled, its one hop is exhausted, or the results meet both `balanced_min_sufficient_chunks` and `balanced_min_top_similarity`. Log the decision and the top similarity when present.
   - Otherwise, emit `step_started("refining")` and call `provider.generate_structured(..., schema=RefinementOutput, timeout_seconds=..., max_output_tokens=...)` once. The output contains an optional query. Pass the user query, attempted queries, and titles and 120-character previews of the existing chunks. Mark retrieved data as untrusted.
   - A valid, untried query uses the planner's generated-query rules. Emit a fixed progress summary and `step_finished("refining")`, then route back to retrieval with only that query and `hop_count=1`.
   - A missing, invalid, or duplicate query, transient failure, or stage-local timeout closes the refining step and routes to synthesis with existing hits. Auth, configuration, and programming errors propagate.

4. **`synthesize` Node:**
   - Calls `ContextAssembler.assemble(query=user_query, retrieved_chunks=retrieved_chunks, max_characters=settings.balanced_max_context_characters)` and `RAGPromptBuilder.build(...)`.
   - **Empty Retrieval Guard:** When `retrieved_chunks` is empty, explicitly instruct synthesis not to invent knowledge-base evidence or citations.
   - Emits `writer({"kind": "citations", "context": assembled_context})` so `ChatService` emits the `CITATIONS` event before answer tokens begin.
   - Emits `step_started("synthesizing")`.
   - Open and register the resolved provider's synthesis stream. Forward normalized answer deltas, withholding raw provider reasoning blocks. Preserve the service's output limit and unsuccessful finish handling.
   - On successful synthesis, emit `step_finished("synthesizing")` and the final normalized `LLMStreamCompletion` through the writer, then exit the graph. The service claims completion only after consuming these events and confirming the graph exited normally.

### 4.5 Domain Stream Events & AG-UI Adapter Updates

1. **`app/modules/chat/service.py`:**
   - Extend `PreparedChatTurn`:
     - `effort: ChatEffort = ChatEffort.FAST`
     - `history: list[ChatMessage] = field(default_factory=list)` (needed by `balanced` workflow when `prepare_turn` defers retrieval to the graph)
     - When `effort == ChatEffort.BALANCED` and `routing.mode == ConversationMode.KNOWLEDGE`, `prepare_turn` skips synchronous retrieval and passes the resolved provider, detached history, and assistant message ID to the streaming turn.
   - Add domain event types to `ChatStreamEventType` & `ChatStreamPayload`:
     - `STEP_STARTED` (`ChatStreamStep(step_name: str)`)
     - `STEP_FINISHED` (`ChatStreamStep(step_name: str)`)
     - `REASONING_START` (`ChatStreamReasoningLifecycle(message_id: str)`)
     - `REASONING_MESSAGE_START` (`ChatStreamReasoningLifecycle(message_id: str)`)
     - `REASONING_MESSAGE_CONTENT` (`ChatStreamReasoningDelta(message_id: str, delta: str)`)
     - `REASONING_MESSAGE_END` (`ChatStreamReasoningLifecycle(message_id: str)`)
     - `REASONING_END` (`ChatStreamReasoningLifecycle(message_id: str)`)
     - `TOOL_CALL_START` (`ChatStreamToolCallStart(tool_call_id: str, tool_call_name: str)`)
     - `TOOL_CALL_ARGS` (`ChatStreamToolCallArgs(tool_call_id: str, delta: str)`)
     - `TOOL_CALL_END` (`ChatStreamToolCallEnd(tool_call_id: str)`)
     - `TOOL_CALL_RESULT` (`ChatStreamToolCallResult(message_id: str, tool_call_id: str, content: str)`)
   - Update `stream_prepared_turn`:
     - For Balanced knowledge turns, translate graph `custom` events into the domain events above. Reuse answer buffering and output limit checks, then pass the captured context, answer, finish reason, and synthesis usage through the shared citation validation and assistant finalization path.
     - Start first-turn title generation in parallel with the graph and emit its event after `CITATIONS`. Any wait for the title during finalization is bounded by the remaining finalization window.
     - Check `lifecycle.accepts_provider_output()` between chunks while consuming the graph. Require one successful completion marker, a nonempty answer, and normal graph exhaustion before atomically claiming completion. This lets the synthesis closing step pass through while generation is still active. Once claimed, switch to the finalization deadline and reuse the shared `COMPLETE` flow.

2. **`app/modules/chat/protocol/mapper.py` & `adapter.py`:**
   - Construct standard events directly with SDK classes in the adapter. Use the mapper for payload transformations such as token usage and custom source data. Encode each SSE frame once with `EventEncoder` and pass UTF-8 bytes to `EventSourceResponse`.
   - Keep the early `citations` lookup for live inline citation pills. Only entries marked as cited in `sources.final` or saved history contribute to the drawer and count.
   - Model `ChatStreamMetadata.source_count` as optional. Use absence only for Balanced knowledge turns, where the mapper emits `effort: "balanced"` and omits `sourceCount`. Emit metadata once. Keep the existing shape for Fast and casual turns.
   - Import and map standard AG-UI 1.0 SDK events from `ag_ui.core`:
     - `StepStartedEvent`, `StepFinishedEvent`
     - `ReasoningStartEvent`, `ReasoningMessageStartEvent`, `ReasoningMessageContentEvent`, `ReasoningMessageEndEvent`, `ReasoningEndEvent`
     - `ToolCallStartEvent`, `ToolCallArgsEvent`, `ToolCallEndEvent`, `ToolCallResultEvent`
   - In `AGUIProtocolAdapter`:
     - Track open steps, reasoning spans/messages, and text. Track tool arguments still open separately from calls waiting for a result. A `TOOL_CALL_END` moves a call into the latter state. A `TOOL_CALL_RESULT` removes it.
     - Guarantee that before `TEXT_MESSAGE_START` or `RUN_FINISHED`, any open reasoning message/span is cleanly closed (`REASONING_MESSAGE_END` → `REASONING_END`).
     - On a live connection, `on_error` emits cleanup in this order:
       1. Emit `TOOL_CALL_END` for open argument streams. Emit one `TOOL_CALL_RESULT` per unresolved call with its original `toolCallId`, a fresh `messageId`, role `tool`, and content `{"status":"error","code":"search_unavailable"}`.
       2. Close open reasoning messages, then reasoning spans, in reverse opening order within each group.
       3. Close open steps in reverse opening order.
       4. Close the open assistant text message, if present.
       5. Emit exactly one `RUN_ERROR`. Settled calls and spans are skipped.

3. **`app/modules/chat/mapper.py` (v1 SSE exhaustiveness):**
   - Ensure `to_sse_event` handles all new `ChatStreamEventType` members (or filters/maps them cleanly so `assert_never(event.type)` stays type-safe under BasedPyright).
   - Keep `ChatStreamMetadataResponse.source_count` required and typed as `int`. Narrow the optional domain count with an invariant check in the v1 mapper. A missing count on v1 is a routing or mapping error.

4. **`app/modules/chat/controller.py` (`_stream_loop` Watchdogs):**
   - Apply the Balanced rules in §2. Atomically record the finalization deadline when provider completion wins. Check the generation and active progress deadlines as part of that claim before allowing persistence.
   - On both the expired-deadline pre-check and a generation wait timeout, read the lifecycle snapshot when `request_cancel()` returns false. If provider completion won, switch to its recorded finalization deadline. Continue the same `pending_task` through a shielded wait bounded by the remaining time, or start the next read if no task is pending and time remains. Honor already-cancelled or failed states. Each wait draws from the same absolute deadline.
   - In `_finalize_assistant_turn`, apply PostgreSQL `statement_timeout` and `lock_timeout` with `SET LOCAL` or transaction-local `set_config` before finalization SQL. Use a shorter lock timeout and cap both to the remaining budget. Recheck remaining time between database operations and before starting commit. Bound connection checkout, driver I/O, and post-commit reload separately. A post-commit read starts a fresh transaction and needs its own SQL limits. Apply the same remaining-budget rules to title persistence performed during finalization.
   - On finalization expiry with a live connection, send `RUN_ERROR` with code `FINALIZATION_TIMEOUT` after the bounded commit settlement in §2, if applicable. The frontend treats it as a timeout and reconciles history. Keep assistant and source rows in one transaction. Any cleanup wait shares the bounded settlement allowance. Direct paths retain their current watchdog behavior.

5. **`app/modules/chat/v2_routes.py`:**
   - Use the local request schema and validate `forwardedProps.effort` as in §3.1. Continue loading prompt history from the database using only user and assistant messages. Pass the selected effort through `ChatController.stream_ag_ui_message` to `ChatService.prepare_turn`.

---

## 5. Frontend Architecture (`basic-rag-frontend`)

_(Inspect actual symbol names in the repo before editing.)_

### 5.1 Effort Selector Wiring

- In `constants.ts` and `effort-slider.tsx`, define `fast` as “Fast” (the rollout default), `balanced` as “Balanced”, and `deep` as disabled with “Coming soon”. Keyboard, pointer, and drag interactions skip the disabled option.
- Remove the unconditional effort selector disable in `conversation-chat.tsx` when releasing the selector. Keep the existing disabled states for unavailable conversations and blocked composer actions.
- Send the selected effort from `use-chat-composer.ts` through the existing per-message `body` option, which TanStack serializes into AG-UI `forwardedProps`. Apply the same mapping to typed submits, starter prompts, and retries. Preserve existing conditional model forwarding.

### 5.2 AG-UI 1.0 Protocol Parsing (`apps/web/src/features/chat/ag-ui-protocol.ts`)

- A `RUN_ERROR` may open the stream or supersede a `RUN_FINISHED` before the stream closes. Preserve the error code in both cases and ignore duplicate errors and events for stopping runs.
- Accept both metadata shapes in §3.2. Update the citation observer in the same change. Keep metadata and citation events ordered and unique. Validate the citation batch length only when metadata supplied a count. An empty citation batch is valid when the count is absent or zero.
- Extend the AG-UI chunk/event observer to handle:
  - `STEP_STARTED` / `STEP_FINISHED`
  - `TOOL_CALL_START` / `TOOL_CALL_ARGS` / `TOOL_CALL_END` / `TOOL_CALL_RESULT`
  - `REASONING_START` / `REASONING_MESSAGE_START` / `REASONING_MESSAGE_CONTENT` / `REASONING_MESSAGE_END` / `REASONING_END`
- Keep active timeline state in the composer, scoped to the conversation and `runId` under the existing run/epoch fence. Derive labels from the active step. Capture the server assistant ID from `TEXT_MESSAGE_START` for the answer and its timeline.
- Mark tool items `"done"` or `"error"` according to `TOOL_CALL_RESULT`. Keep them running after `TOOL_CALL_END`. On a terminal error or cancellation, settle any unfinished items and clear the active step.
- On successful history reconciliation, retain the completed timeline in a map keyed by the durable assistant message ID. Keep previous successful timelines across subsequent turns while the conversation is mounted. A failed or cancelled timeline remains in the run-level slot until the next submission or conversation unmount. Clear in-memory timelines when the conversation is unmounted.
- Keep timeline state outside TanStack messages. Standard reasoning and tool events add parts to TanStack's transcript before reconciliation. Preserve the text-only canonical history replacement and block further submissions until reconciliation succeeds or the existing rollback restores the previous transcript. The next request contains only user and assistant text, without reasoning messages, tool calls, or tool results.
  ```ts
  export type ThoughtTimelineItem =
    | {
        id: string;
        kind: "reasoning";
        title: string;
        content: string;
        status: "streaming" | "done" | "stopped";
      }
    | {
        id: string;
        kind: "tool";
        toolName: string;
        label: string; // e.g. "Searched your sources"
        query?: string;
        summary?: string; // e.g. "5 passages across 2 documents"
        status: "running" | "done" | "error" | "stopped";
      };
  ```
- Treat unknown or malformed timeline-only events as nonfatal. Validate progress fields at the transport or observer boundary as needed to keep malformed frames from reaching TanStack's transcript processor. Keep the existing validation for answer and citation events.

### 5.3 Collapsible `<ThoughtsTimeline />` Component

- Render the active timeline in a run-level slot after the current user turn as soon as the first valid step arrives. Balanced knowledge metadata also lets that slot show a pre-token error or stopped state if the run ends before its first step. Once answer text arrives, display the active timeline above its assistant bubble. Render completed timelines above their matching saved assistant messages.
  - **Header bar:** Animated pulse dot while running + live status label (`"Analyzing question..."`, `"Searching sources..."`, `"Synthesizing answer..."`), switching to `"Thoughts"` + chevron toggle once complete (or showing an error state and stopping the spinner if `RUN_ERROR` arrives before the first text token).
  - **Body (vertical rail):**
    - Reasoning entries: Brain icon + bold title + muted summary paragraph.
    - Tool entries show the search label, optional query, and either a match count or a short failure message.
  - **Auto-collapse behavior:** Expanded (or compact preview) while thinking/searching; automatically collapses smoothly once the first `TEXT_MESSAGE_CONTENT` delta arrives unless the user manually toggled it open.
  - **Accessibility & Motion:** Respect `prefers-reduced-motion`, use keyboard-accessible disclosure button (`aria-expanded`), and truncate long queries cleanly.

---

## 6. Phased Implementation Checklist

### Phase 1A — First end-to-end Balanced turn

- [ ] Declare the locked LangGraph dependency and add effort validation, Balanced settings, bounded generation and embeddings, provider answer extraction, and detached retrieval results.
- [ ] Implement planning → retrieval → synthesis with refinement disabled (`balanced_max_hops=0` for this slice). Route explicit Balanced knowledge turns into the graph and preserve direct paths.
- [ ] Wire the AG-UI progress events and their error closures, citations, title, synthesis usage, and shared finalization. Verify generation and finalization deadlines.
- [ ] Make the frontend accept both metadata shapes and render the run-level and saved-message timeline. Test a Balanced turn followed by a second message using the real request serializer.
- [ ] Verify §7 for the first slice, including one smoke run per configured provider. Deploy the tolerant frontend parser first, then the backend, then enable the effort selector. Keep Fast as the composer and omitted-effort default throughout rollout.

### Phase 1B — One-hop refinement

- [ ] Add the deterministic sufficiency check and one optional refinement. Verify the call budget, the second retrieval step, duplicate-query skips, and transient failure recovery.
- [ ] Enable `balanced_max_hops=1` after the refinement tests pass. Compare Fast and Balanced using the retrieval evaluation in §7. The rollout defaults can change in a follow-up release once supported clients accept the new metadata and the evaluation supports a change.

### Phase 2 — Deep research

- [ ] Add `OutboxEventType.DEEP_RESEARCH`, `agent_runs` table (with Kleppmann `processing_token`), Celery LangGraph Orchestrator-Worker (`Send` fan-out + `PostgresSaver`), and Redis Streams SSE endpoint with `Last-Event-ID` reconnect replay.

---

## 7. Verification & Test Plan

### Backend (`pytest`, `make verify`)

1. **Effort and compatibility.** Validate the browser request example against the upstream SDK and the local route schema. Exercise a v2 request with all three IDs omitted and verify the response uses the route thread ID and a server-generated run ID. Verify that omitted effort takes Fast, normalized Fast and Balanced inputs work, and invalid values and Deep return HTTP 400 before persisting a user turn. Verify both v1 endpoints retain existing behavior, including an integer `source_count` in v1 SSE metadata, and v2 Fast retains its metadata shape. Supplied reasoning and tool messages cannot enter the prompt or stored history.
2. **Casual bypass.** A greeting (`"hi"`) with `effort="balanced"` uses the direct casual path, emits legacy metadata and empty citations, and runs no graph steps or progress tool calls.
3. **Balanced success on the first and second retrieval passes.**
   - Validate events with `ag_ui.core` and assert the order in §3.2, including distinct reasoning span, reasoning message, and assistant IDs. On the second pass, assert that the first retrieval step closes before refinement and the next retrieval step.
   - The configured model is used. Answer tokens contain answer text only. Exactly one citation batch precedes the text, the title event follows citations, and the final sources match the persisted `MessageSource` rows. Public usage matches synthesis usage.
   - For both providers, verify mixed answer and reasoning content in streaming and complete responses. Include the locked Gemini thinking shape, a thinking block with a `text` key, and a text block flagged with `thought: true`. Only answer text reaches the stream and stored assistant message.
4. **Budget and structured calls.**
   - A two-part question uses two distinct rewrites when the planner returns them. A follow-up with one valid standalone rewrite uses one search. An empty or fully invalid plan falls back to the original, including a valid original longer than 300 characters. A duplicate or invalid refinement never triggers another search.
   - At most three workflow model requests reach the provider, including a deliberately failed attempt. Verify the per-stage timeout, output limit, and retry settings at the provider boundary. Stage-local timeouts, transient failures, and invalid output take the documented fallback. Auth, configuration, and programming failures terminate the run.
5. **Retrieval.** Verify tenant, knowledge-base, and READY isolation, real similarity scores, detached results, and closed sessions between embedding calls. Feed the same retrieved chunks to the assembler in legacy and detached form and compare the assembled context and source metadata. Verify the Balanced embedding timeout reaches the transport, uses one attempt, and honors the remaining generation budget. Cover zero matches, partial search failure, failed refinement search, and all searches failing.
6. **Cancellation and settlement.**
   - Disconnect during planning, embedding, and synthesis. Verify worker release within the operation deadline or cleanup allowance, no new I/O after cancellation, and no assistant save before completion wins. Include a provider response that keeps sending bytes or SSE keep-alives without completing.
   - Time out during tool arguments and after `TOOL_CALL_END` but before the result. Verify the §4.5 cleanup order, step closure in reverse order, one error result with a fresh ID for each unresolved tool, and zero frames after `RUN_ERROR`.
   - Progress extends the idle-progress deadline without changing TTFT or the 120-second ceiling. Cover both controller timeout branches with provider completion winning. The controller must deliver the terminal event within the finalization budget and applicable settlement allowance. It must reuse any pending read.
   - Exercise finalization expiry before commit, during a pending commit that settles, and during a commit with an unknown outcome. Verify bounded waits and canonical history reconciliation. Assistant and source rows commit atomically, and successful synthesis closes its step before finalization.
7. **Quality gates.** Run `make check` and `make test-cov` for the backend. Smoke-test an explicit Balanced turn against both configured provider models before rollout.

### Frontend

1. Verify both legacy and Balanced metadata. Accept matching legacy counts and both empty and populated citations when the count is absent. Reject mismatched supplied counts, duplicate citation events, and successful termination without citations.
2. Test `STEP_*`, `TOOL_CALL_*`, and `REASONING_*` through the frontend stream path. A tool stays running until the result arrives. Verify malformed progress handling, late frames from a settled run, and that a new run preserves earlier successful timelines.
3. Verify progress before any answer text, pre-token failure and cancellation states, auto-collapse on first answer token, and association with the assistant message after history reconciliation. A finalization timeout must refresh canonical history.
4. Follow a Balanced turn with another message. Inspect the request emitted by TanStack and assert that it contains user and assistant text with no reasoning message, tool call, or tool result.
5. In the browser, submit a Fast question and a Balanced multipart question. Verify the chosen effort in the request, citations and first-turn title updates, and the disabled Deep option with keyboard and pointer.

### Retrieval evaluation before changing the default

Run the same representative questions with Fast and Balanced using the same model and knowledge base. Include straightforward lookups, multipart questions, follow-ups, and questions with no supporting documents. Record expected sources and compare whether retrieved and cited sources support the answer. Record successful-answer rate, time to first answer token, and total latency for both modes. Use the results to decide whether to promote Balanced and keep Fast as the default until that decision.
