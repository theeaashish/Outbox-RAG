# Balanced RAG Frontend Integration Handoff (AG-UI v2)

- **Endpoint:** `POST /api/v2/conversations/{conversation_id}/messages/stream`
- **Protocol Baseline:** AG-UI 1.0+ (`EventEncoder` SSE frames, `PROTOCOL_VERSION` set by server on `RUN_STARTED`)
- **Rollout Defaults:** `BALANCED_ENABLED=false` in production, `BALANCED_MAX_HOPS=1` when enabled in development/test, `fast` remains the default effort, `deep` remains unavailable.
- **Traces:** All six JSONL examples below were captured directly from the backend `ChatController` / `ChatService` / `balanced_graph` / `AGUIProtocolAdapter` stack and validated with `ag_ui.core.events.Event`. IDs and content are synthetic.

---

## 1. Request Envelope & Effort Validation

Clients send `effort` inside `forwardedProps` alongside the existing optional `model` property:

```json
{
  "protocolVersion": "1.0",
  "threadId": "<conversation-uuid>",
  "runId": "<client-run-id>",
  "messages": [
    {
      "id": "<client-message-id>",
      "role": "user",
      "content": "How do order retries and partial refunds work?"
    }
  ],
  "forwardedProps": {
    "model": "openai/gpt-oss-120b",
    "effort": "balanced"
  }
}
```

### Rules

- `protocolVersion`, `threadId`, `runId`, and per-message `id` remain optional for backward compatibility.
- If `threadId` is supplied, it must be a valid UUID matching `{conversation_id}` (otherwise HTTP 400).
- If `runId` is omitted, the server generates a UUID `runId` and echoes it on `RUN_STARTED`, `RUN_FINISHED`.
- The latest entry in `messages` must have `role: "user"` with non-blank string content within `chat_max_message_characters`.
- Only canonical `user` and `assistant` messages are persisted or loaded into prompt history; any supplied reasoning or tool messages are ignored.
- `forwardedProps.effort` parsing (trimmed, case-insensitive string):
  - Omitted (or `forwardedProps` absent) → `fast`
  - `"fast"` → `fast` (unaffected by `BALANCED_ENABLED`)
  - `"balanced"` → `balanced`; rejected with HTTP 400 (`ValidationException("Balanced mode is not enabled yet")`) before persisting the user message when `BALANCED_ENABLED=false`
  - `"deep"` → HTTP 400 (`ValidationException("Deep research mode is not enabled yet")`) before persisting the user message
  - Any other value (including `null`, numbers, booleans, unknown strings) → HTTP 400 before persisting the user message
- Never silently downgrade an explicit `balanced` request to `fast`.

### Casual Bypass

`QueryRouter` runs before graph execution for all enabled efforts. Greetings and casual turns with `effort: "balanced"` bypass LangGraph completely:

- Emit legacy metadata `{ "conversationId": "...", "sourceCount": 0 }` (no `"effort"` key)
- Emit empty `citations` (`{ "sources": [] }`) before answer text
- Emit zero `STEP_*`, `REASONING_*`, or `TOOL_CALL_*` events

---

## 2. Metadata Compatibility Rules

Emit metadata **exactly once** immediately after `RUN_STARTED`:

| Execution Path | `CUSTOM` `name: "metadata"` `value` |
| :--- | :--- |
| Fast knowledge, Fast casual, Balanced casual | `{ "conversationId": "<uuid>", "sourceCount": <int> }` |
| Balanced knowledge | `{ "conversationId": "<uuid>", "effort": "balanced" }` |

Frontend parser rules:

- Accept both shapes.
- Validate `citations.value.sources.length === metadata.value.sourceCount` **only** when `sourceCount` is present.
- When `effort: "balanced"` is present and `sourceCount` is absent, accept both empty (`[]`) and populated citation batches.
- Reject duplicate `citations` events and reject `RUN_FINISHED` if no `citations` event preceded it.
- Treat legacy `/api/v1/conversations/{id}/messages` and `/api/v1/conversations/{id}/messages/stream` as unchanged (v1 always emits integer `source_count` and rejects Balanced metadata and progress events).

---

## 3. Event Lifecycle, IDs & Ordering

### Identifiers

- `STEP_STARTED` / `STEP_FINISHED` `stepName` values: `"planning"`, `"retrieving"`, `"refining"`, `"synthesizing"`.
- **Distinct IDs:** Every `REASONING_START.messageId` (span ID), `REASONING_MESSAGE_START.messageId` (message ID), and `TEXT_MESSAGE_START.messageId` (prepared assistant message ID) is a distinct UUID.
- Every `TOOL_CALL_START.parentMessageId` equals the prepared assistant message ID (`TEXT_MESSAGE_START.messageId`).
- Deprecated `THINKING_*` events are never emitted.
- `REASONING_MESSAGE_CONTENT` contains only short, application-generated template summaries—never raw provider thinking/reasoning blocks.

### Ordering Guarantees

1. `RUN_STARTED` → `CUSTOM(metadata)`
2. Optional Balanced progress phases:
   - `planning`: `STEP_STARTED` → `REASONING_START` → `REASONING_MESSAGE_START` → `REASONING_MESSAGE_CONTENT` → `REASONING_MESSAGE_END` → `REASONING_END` → `STEP_FINISHED`
   - `retrieving` (pass 0): `STEP_STARTED` → 1..2 search tool calls → `STEP_FINISHED`
   - Optional `refining` (when `balanced_max_hops=1` and initial evidence is below sufficiency heuristic `< 3` unique chunks OR top similarity `< 0.62`): `STEP_STARTED` → reasoning summary → `STEP_FINISHED`
   - Optional `retrieving` (pass 1, only when refiner returned a valid untried query): `STEP_STARTED` → 1 search tool call → `STEP_FINISHED`
3. Exactly one `CUSTOM(citations)` before answer text (even when `sources: []`).
4. `STEP_STARTED("synthesizing")` → `TEXT_MESSAGE_START` → `TEXT_MESSAGE_CONTENT*` → `STEP_FINISHED("synthesizing")`.
5. Optional `CUSTOM(conversation.title)` (only after `citations`, typically after commit on Balanced turns).
6. `CUSTOM(sources.final)` carrying persisted `isCited` flags (drawer and count derive from `sources.final`, not early `citations`).
7. `TEXT_MESSAGE_END` → `RUN_FINISHED` with `usage` sourced from synthesis only (planning, refinement, and title calls are excluded from public `usage`).

### Tool Call Lifecycle Semantics

Each `search_sources` call emits:

1. `TOOL_CALL_START` (`toolCallId`, `toolCallName: "search_sources"`, `parentMessageId`)
2. `TOOL_CALL_ARGS` (`toolCallId`, JSON string `{"query":"...","limit":4}`)
3. `TOOL_CALL_END` (`toolCallId`) — closes **argument streaming only**; keep the UI item `"running"`.
4. `TOOL_CALL_RESULT` (`messageId` fresh UUID, `toolCallId`, `role: "tool"`, `content` JSON string):
   - Success (including zero matches): `{"status":"ok","matches":<int>,"documents":["..."]}` (up to 5 distinct titles)
   - Recoverable failure or error cleanup: `{"status":"error","code":"search_unavailable"}`

### Error Cleanup Order & Terminal Events

On a live connection when an error or timeout occurs, the server closes open structures in this order and stops emitting afterward:

1. `TOOL_CALL_END` for any tool with open argument streaming.
2. `TOOL_CALL_RESULT` (fresh `messageId`, original `toolCallId`, `role: "tool"`, `content: '{"status":"error","code":"search_unavailable"}'`) for every unresolved tool call.
3. `REASONING_MESSAGE_END` (reverse opening order), then `REASONING_END` (reverse opening order).
4. `STEP_FINISHED` for open steps (reverse opening order).
5. `TEXT_MESSAGE_END` if assistant text had started on a Balanced turn. (Direct Fast/casual error streams preserve their existing no-`TEXT_MESSAGE_END` contract.)
6. Exactly one terminal `RUN_ERROR` with `{ "code": "...", "message": "..." }`.

Already settled calls and spans are skipped. Zero frames are emitted after `RUN_FINISHED` or `RUN_ERROR`.

### Relevant `RUN_ERROR` Codes

| Code | Meaning |
| :--- | :--- |
| `PROVIDER_ERROR` | Model failure or all initial knowledge-base searches failed |
| `OUTPUT_LIMIT` | Buffered answer exceeded output limit |
| `VALIDATION_ERROR` | Strict citation validation failure |
| `PERSISTENCE_ERROR` | Database error during finalization |
| `TTFT_TIMEOUT` | No progress arrived within first-progress watchdog (default 20s) |
| `IDLE_TIMEOUT` | No progress arrived within idle watchdog (default 30s) |
| `TOTAL_TIMEOUT` | Absolute generation ceiling expired (default 120s); progress does not extend it |
| `FINALIZATION_TIMEOUT` | Post-completion validation/persistence/title exceeded budget (default 10s, plus up to 1s shared settlement allowance if commit was already in flight) |
| `INTERNAL_ERROR` | Unexpected stream termination or internal error |

---

## 4. Disconnect, Cancellation & History Reconciliation

- On client disconnect, the backend stops emitting frames, signals cooperative cancellation, closes any registered provider synthesis stream, and waits for cleanup within the shared 1s allowance. In-flight synchronous operations may still run up to their remaining stage/transport budget before releasing their worker thread.
- Progress events (`STEP_*`, `REASONING_*`, `TOOL_CALL_*`, non-empty `TEXT_MESSAGE_CONTENT`) reset the idle-progress watchdog; heartbeats and `metadata` do not. None of them extend the 120s total ceiling.
- TTFT measures the first non-empty answer token only, not planning/search progress.
- **Canonical history reconciliation:**
  - Keep Thoughts timeline state outside TanStack transcript messages, keyed in memory by `runId` while streaming and re-keyed to the durable assistant message ID after history reconciliation.
  - Block subsequent submissions until text-only canonical history reconciliation completes or the previous transcript is restored by rollback.
  - Keep reasoning summaries, tool calls, and tool results **out** of subsequent `RunAgentInput.messages` requests.
  - On `FINALIZATION_TIMEOUT` (whether commit rolled back, settled, or had an unknown outcome), refresh canonical history from the backend. **Never automatically resubmit the user turn.**
  - On `RUN_ERROR` before `TEXT_MESSAGE_START`, stop spinners and render the error in the run-level slot.
  - Clear in-memory timelines on conversation unmount.
- **UI controls & accessibility:**
  - Composer effort selector offers `fast` (default), `balanced` (gated by rollout), and `deep` (disabled, skipped by keyboard/pointer/drag).
  - Auto-collapse the Thoughts panel on the first `TEXT_MESSAGE_CONTENT` unless the user manually expanded it.
  - Use keyboard-accessible disclosure (`aria-expanded`) and respect `prefers-reduced-motion`.

---

## 5. Known Limitations & Integration Notes

- **Refinement activation is heuristic:** `evaluate_and_refine` triggers only when `chunk_count < 3` OR `top_similarity < 0.62`. Those defaults are initial heuristics pending calibration from live retrieval evaluation.
- **Model may decline refinement:** Even when the `refining` step opens (fewer than 3 chunks or low similarity), the refiner may skip an additional search (e.g. `{"query": null}`, invalid, or duplicate query) and proceed directly to synthesis without a second `retrieving` step. Both one-hop live smoke runs entered `refining` and proceeded directly to `synthesizing` without a second `retrieving` step; raw refiner structured outputs were not retained in the sanitized traces.
- **No persistent Thoughts:** Reloading the page shows canonical user and assistant messages and persisted `MessageSource` rows only; Thoughts timelines are session-memory only in Phase 1.
- **Single-hop cap:** At most 2 planned queries on pass 0 and 1 optional refinement query on pass 1; at most 3 workflow LLM request attempts (planner + optional refiner + synthesis) with automatic retries disabled.
- **Malformed progress resilience:** Treat unknown or malformed progress-only events as nonfatal in the frontend observer while keeping strict validation on `metadata`, `citations`, `sources.final`, `TEXT_MESSAGE_*`, and terminal events.
- **Production gating:** Keep `BALANCED_ENABLED=false` in production until the tolerant frontend parser is deployed and live paired evaluation results are reviewed.

---

## 6. Sanitized SDK-Validated SSE Traces (Compact JSONL)

### 6.1 Ordinary (Non-Refined) Success

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-ordinary-success","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"STEP_STARTED","stepName":"planning"}
{"type":"REASONING_START","messageId":"3d244df3-3d67-4033-9e10-baf05b18955b"}
{"type":"REASONING_MESSAGE_START","messageId":"a1902d09-5d8f-43b2-bc90-6088397462c4","role":"reasoning"}
{"type":"REASONING_MESSAGE_CONTENT","messageId":"a1902d09-5d8f-43b2-bc90-6088397462c4","delta":"Searching your knowledge base with two focused queries."}
{"type":"REASONING_MESSAGE_END","messageId":"a1902d09-5d8f-43b2-bc90-6088397462c4"}
{"type":"REASONING_END","messageId":"3d244df3-3d67-4033-9e10-baf05b18955b"}
{"type":"STEP_FINISHED","stepName":"planning"}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"d6edce16-a930-4399-94bb-337e11e93fd4","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"d6edce16-a930-4399-94bb-337e11e93fd4","delta":"{\"query\": \"idempotency key retries\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"d6edce16-a930-4399-94bb-337e11e93fd4"}
{"type":"TOOL_CALL_RESULT","messageId":"1dc67d4a-6c9f-4379-bd7e-93591553aee2","toolCallId":"d6edce16-a930-4399-94bb-337e11e93fd4","content":"{\"status\": \"ok\", \"matches\": 1, \"documents\": [\"orders_api.md\"]}","role":"tool"}
{"type":"TOOL_CALL_START","toolCallId":"fa7916ec-504c-48a0-8893-ccf41ea12879","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"fa7916ec-504c-48a0-8893-ccf41ea12879","delta":"{\"query\": \"partial refund rules\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"fa7916ec-504c-48a0-8893-ccf41ea12879"}
{"type":"TOOL_CALL_RESULT","messageId":"00eb8fe9-478d-476e-9ac1-69069e28322f","toolCallId":"fa7916ec-504c-48a0-8893-ccf41ea12879","content":"{\"status\": \"ok\", \"matches\": 1, \"documents\": [\"payments.md\"]}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"CUSTOM","name":"citations","value":{"sources":[{"citation":1,"document_id":"33333333-3333-4333-8333-333333333331","document_name":"orders_api.md","chunk_index":0,"score":0.84},{"citation":2,"document_id":"33333333-3333-4333-8333-333333333332","document_name":"payments.md","chunk_index":1,"score":0.71}]}}
{"type":"STEP_STARTED","stepName":"synthesizing"}
{"type":"TEXT_MESSAGE_START","messageId":"22222222-2222-4222-8222-222222222222","role":"assistant"}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Idempotency keys last 24 hours [1]. "}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Partial refunds over 500 USD need approval [2]."}
{"type":"STEP_FINISHED","stepName":"synthesizing"}
{"type":"CUSTOM","name":"sources.final","value":{"sources":[{"citation":1,"documentId":"33333333-3333-4333-8333-333333333331","documentName":"orders_api.md","chunkIndex":0,"score":0.84,"isCited":true},{"citation":2,"documentId":"33333333-3333-4333-8333-333333333332","documentName":"payments.md","chunkIndex":1,"score":0.71,"isCited":true}]}}
{"type":"TEXT_MESSAGE_END","messageId":"22222222-2222-4222-8222-222222222222"}
{"type":"RUN_FINISHED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-ordinary-success","usage":[{"inputTokens":120,"outputTokens":18,"totalTokens":138}]}
```

### 6.2 Refined Success (Second Retrieval Step)

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-refined-success","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"STEP_STARTED","stepName":"planning"}
{"type":"REASONING_START","messageId":"5f7b09eb-6602-4817-a598-7032fdeb33b5"}
{"type":"REASONING_MESSAGE_START","messageId":"442ec221-4c03-428f-9d3f-6315f669edd0","role":"reasoning"}
{"type":"REASONING_MESSAGE_CONTENT","messageId":"442ec221-4c03-428f-9d3f-6315f669edd0","delta":"Searching your knowledge base with one focused query."}
{"type":"REASONING_MESSAGE_END","messageId":"442ec221-4c03-428f-9d3f-6315f669edd0"}
{"type":"REASONING_END","messageId":"5f7b09eb-6602-4817-a598-7032fdeb33b5"}
{"type":"STEP_FINISHED","stepName":"planning"}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"0cad074d-74ca-4d4f-997f-30e613b5a205","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"0cad074d-74ca-4d4f-997f-30e613b5a205","delta":"{\"query\": \"idempotency key retries\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"0cad074d-74ca-4d4f-997f-30e613b5a205"}
{"type":"TOOL_CALL_RESULT","messageId":"7c54df21-e7c3-41fc-8d52-701f48816ca0","toolCallId":"0cad074d-74ca-4d4f-997f-30e613b5a205","content":"{\"status\": \"ok\", \"matches\": 1, \"documents\": [\"orders_api.md\"]}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"STEP_STARTED","stepName":"refining"}
{"type":"REASONING_START","messageId":"d1709dee-56e7-45aa-b3c8-209167718c0f"}
{"type":"REASONING_MESSAGE_START","messageId":"11d09377-5f82-4e63-80b2-1ae63212e4e8","role":"reasoning"}
{"type":"REASONING_MESSAGE_CONTENT","messageId":"11d09377-5f82-4e63-80b2-1ae63212e4e8","delta":"Running one follow-up search to gather more evidence."}
{"type":"REASONING_MESSAGE_END","messageId":"11d09377-5f82-4e63-80b2-1ae63212e4e8"}
{"type":"REASONING_END","messageId":"d1709dee-56e7-45aa-b3c8-209167718c0f"}
{"type":"STEP_FINISHED","stepName":"refining"}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"b25424f1-c103-46af-b395-946753465908","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"b25424f1-c103-46af-b395-946753465908","delta":"{\"query\": \"partial refund approval\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"b25424f1-c103-46af-b395-946753465908"}
{"type":"TOOL_CALL_RESULT","messageId":"154db8e3-d6ac-4fa7-98e5-ba0070b0698b","toolCallId":"b25424f1-c103-46af-b395-946753465908","content":"{\"status\": \"ok\", \"matches\": 1, \"documents\": [\"payments.md\"]}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"CUSTOM","name":"citations","value":{"sources":[{"citation":1,"document_id":"33333333-3333-4333-8333-333333333331","document_name":"orders_api.md","chunk_index":0,"score":0.84},{"citation":2,"document_id":"33333333-3333-4333-8333-333333333332","document_name":"payments.md","chunk_index":1,"score":0.71}]}}
{"type":"STEP_STARTED","stepName":"synthesizing"}
{"type":"TEXT_MESSAGE_START","messageId":"22222222-2222-4222-8222-222222222222","role":"assistant"}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Idempotency keys last 24 hours [1]. "}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Partial refunds over 500 USD need approval [2]."}
{"type":"STEP_FINISHED","stepName":"synthesizing"}
{"type":"CUSTOM","name":"sources.final","value":{"sources":[{"citation":1,"documentId":"33333333-3333-4333-8333-333333333331","documentName":"orders_api.md","chunkIndex":0,"score":0.84,"isCited":true},{"citation":2,"documentId":"33333333-3333-4333-8333-333333333332","documentName":"payments.md","chunkIndex":1,"score":0.71,"isCited":true}]}}
{"type":"TEXT_MESSAGE_END","messageId":"22222222-2222-4222-8222-222222222222"}
{"type":"RUN_FINISHED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-refined-success","usage":[{"inputTokens":165,"outputTokens":22,"totalTokens":187}]}
```

### 6.3 Degraded Retrieval (Partial Search Failure)

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-degraded-retrieval","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"STEP_STARTED","stepName":"planning"}
{"type":"REASONING_START","messageId":"32030df5-e90b-4c5c-957b-869a6c73b16f"}
{"type":"REASONING_MESSAGE_START","messageId":"2eeb4aa1-c975-435c-ae8a-faf809df27ef","role":"reasoning"}
{"type":"REASONING_MESSAGE_CONTENT","messageId":"2eeb4aa1-c975-435c-ae8a-faf809df27ef","delta":"Searching your knowledge base with two focused queries."}
{"type":"REASONING_MESSAGE_END","messageId":"2eeb4aa1-c975-435c-ae8a-faf809df27ef"}
{"type":"REASONING_END","messageId":"32030df5-e90b-4c5c-957b-869a6c73b16f"}
{"type":"STEP_FINISHED","stepName":"planning"}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"037a0e02-5200-4234-bcae-646e00a37b7b","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"037a0e02-5200-4234-bcae-646e00a37b7b","delta":"{\"query\": \"idempotency key retries\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"037a0e02-5200-4234-bcae-646e00a37b7b"}
{"type":"TOOL_CALL_RESULT","messageId":"d8c4e7c3-4bbf-4010-8393-6a2c14cc4a3e","toolCallId":"037a0e02-5200-4234-bcae-646e00a37b7b","content":"{\"status\": \"ok\", \"matches\": 1, \"documents\": [\"orders_api.md\"]}","role":"tool"}
{"type":"TOOL_CALL_START","toolCallId":"fa714086-af68-4e02-a1a0-50638f067798","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"fa714086-af68-4e02-a1a0-50638f067798","delta":"{\"query\": \"partial refund rules\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"fa714086-af68-4e02-a1a0-50638f067798"}
{"type":"TOOL_CALL_RESULT","messageId":"97901c39-9a28-44dc-b6c5-4621e597eac2","toolCallId":"fa714086-af68-4e02-a1a0-50638f067798","content":"{\"status\": \"error\", \"code\": \"search_unavailable\"}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"CUSTOM","name":"citations","value":{"sources":[{"citation":1,"document_id":"33333333-3333-4333-8333-333333333331","document_name":"orders_api.md","chunk_index":0,"score":0.84}]}}
{"type":"STEP_STARTED","stepName":"synthesizing"}
{"type":"TEXT_MESSAGE_START","messageId":"22222222-2222-4222-8222-222222222222","role":"assistant"}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Idempotency keys last 24 hours [1]. Refund rules could not be retrieved."}
{"type":"STEP_FINISHED","stepName":"synthesizing"}
{"type":"CUSTOM","name":"sources.final","value":{"sources":[{"citation":1,"documentId":"33333333-3333-4333-8333-333333333331","documentName":"orders_api.md","chunkIndex":0,"score":0.84,"isCited":true}]}}
{"type":"TEXT_MESSAGE_END","messageId":"22222222-2222-4222-8222-222222222222"}
{"type":"RUN_FINISHED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-degraded-retrieval","usage":[{"inputTokens":98,"outputTokens":16,"totalTokens":114}]}
```

### 6.4 Pre-Token Failure (All Initial Searches Failed)

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-pre-token-failure","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"STEP_STARTED","stepName":"planning"}
{"type":"REASONING_START","messageId":"1dc21a90-4b8c-4f2c-97bf-b5420b4aac70"}
{"type":"REASONING_MESSAGE_START","messageId":"f98f2b47-c163-47ef-afa4-1c7358c961b0","role":"reasoning"}
{"type":"REASONING_MESSAGE_CONTENT","messageId":"f98f2b47-c163-47ef-afa4-1c7358c961b0","delta":"Searching your knowledge base with one focused query."}
{"type":"REASONING_MESSAGE_END","messageId":"f98f2b47-c163-47ef-afa4-1c7358c961b0"}
{"type":"REASONING_END","messageId":"1dc21a90-4b8c-4f2c-97bf-b5420b4aac70"}
{"type":"STEP_FINISHED","stepName":"planning"}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"50859134-e990-4aee-91f3-19097d17bad3","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"50859134-e990-4aee-91f3-19097d17bad3","delta":"{\"query\": \"idempotency key retries\", \"limit\": 4}"}
{"type":"TOOL_CALL_END","toolCallId":"50859134-e990-4aee-91f3-19097d17bad3"}
{"type":"TOOL_CALL_RESULT","messageId":"46c3ae9e-537d-457b-87af-8fea8e18104b","toolCallId":"50859134-e990-4aee-91f3-19097d17bad3","content":"{\"status\": \"error\", \"code\": \"search_unavailable\"}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"RUN_ERROR","message":"Assistant generation failed","code":"PROVIDER_ERROR"}
```

### 6.5 Generation Timeout (After `TOOL_CALL_END`)

_Abbreviated controlled lifecycle example omitting prior `planning` events to illustrate timeout cleanup after `TOOL_CALL_END`._

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-generation-timeout","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"STEP_STARTED","stepName":"retrieving"}
{"type":"TOOL_CALL_START","toolCallId":"tc-timeout-1","toolCallName":"search_sources","parentMessageId":"22222222-2222-4222-8222-222222222222"}
{"type":"TOOL_CALL_ARGS","toolCallId":"tc-timeout-1","delta":"{\"query\":\"idempotency key retries\",\"limit\":4}"}
{"type":"TOOL_CALL_END","toolCallId":"tc-timeout-1"}
{"type":"TOOL_CALL_RESULT","messageId":"23b7fe11-73b3-4753-b9dd-f24093cfadb0","toolCallId":"tc-timeout-1","content":"{\"status\":\"error\",\"code\":\"search_unavailable\"}","role":"tool"}
{"type":"STEP_FINISHED","stepName":"retrieving"}
{"type":"RUN_ERROR","message":"Assistant response exceeded the generation time limit","code":"TOTAL_TIMEOUT"}
```

### 6.6 Finalization Timeout (Mid-Save After Text Started)

_Abbreviated controlled lifecycle example omitting prior `planning` and `retrieving` events to illustrate `FINALIZATION_TIMEOUT` cleanup after answer text started._

```jsonl
{"type":"RUN_STARTED","threadId":"11111111-1111-4111-8111-111111111111","runId":"run-finalization-timeout","protocolVersion":"1.0"}
{"type":"CUSTOM","name":"metadata","value":{"conversationId":"11111111-1111-4111-8111-111111111111","effort":"balanced"}}
{"type":"CUSTOM","name":"citations","value":{"sources":[{"citation":1,"document_id":"33333333-3333-4333-8333-333333333331","document_name":"orders_api.md","chunk_index":0,"score":0.84}]}}
{"type":"STEP_STARTED","stepName":"synthesizing"}
{"type":"TEXT_MESSAGE_START","messageId":"22222222-2222-4222-8222-222222222222","role":"assistant"}
{"type":"TEXT_MESSAGE_CONTENT","messageId":"22222222-2222-4222-8222-222222222222","delta":"Idempotency keys last 24 hours [1]."}
{"type":"STEP_FINISHED","stepName":"synthesizing"}
{"type":"TEXT_MESSAGE_END","messageId":"22222222-2222-4222-8222-222222222222"}
{"type":"RUN_ERROR","message":"Assistant response timed out while saving","code":"FINALIZATION_TIMEOUT"}
```
