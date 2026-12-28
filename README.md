# Outbox-RAG

**Ask questions about PDFs and check the answers against the original pages.**

Python · FastAPI · PostgreSQL / pgvector · Redis · Celery · LangGraph

[Live demo](https://outbox-rag-nine.vercel.app/) · [Frontend](https://github.com/theeaashish/Outbox-RAG-Frontend) · [System design](#system-design) · [Fast vs. Balanced](#fast-and-balanced-search) · [Evaluation](#why-fast-is-the-default) · [Trade-offs](#design-trade-offs) · [Run locally](#local-setup)

Outbox-RAG is a FastAPI backend for document search and chat. It finds relevant passages in a project's PDFs, sends them to a chat model with your question, and streams an answer with page citations. This is retrieval-augmented generation (RAG).

![A follow-up about late submissions with inline citations and two source pages in the open Sources panel](docs/images/cited-answer.png)

*Sample conversation in the companion web app. The answer draws on page 2 of the submission policy and page 6 of the course guide.*

<a name="1-system-architecture"></a>
<a name="how-it-works"></a>

## System design

FastAPI handles questions while Celery processes uploads in the background. PostgreSQL stores pending jobs in an **outbox** table and uses **pgvector** to search the indexed passages.

```mermaid
flowchart TB
    UI["Web app or API client"] <-->|"Requests and streams"| API["FastAPI"]
    Beat["Celery Beat"] -->|"Schedule jobs"| Q[("Redis")]
    Q <-->|"Publish and consume jobs"| W["Celery worker"]
    API <--> LLM["Chat models<br/>Groq or Gemini"]
    API <--> E["Embeddings<br/>Gemini or Jina"]
    W <--> E
    API <--> DB[("PostgreSQL + pgvector")]
    W <--> DB
    API -->|"Save"| S[("PDF storage<br/>Local files or S3")]
    W -->|"Read"| S
    classDef service fill:#16365a,stroke:#5286bd,color:#fff
    classDef data fill:#114b46,stroke:#43a695,color:#fff
    class API,W service
    class DB,S,Q data
```

**Upload.** The API stores the file and returns a document ID. The worker extracts paragraphs and lists, [splits long passages](app/core/ai/chunking/recursive.py), and keeps the page numbers. It converts each passage into a list of 768 numbers called an *embedding*. It saves the passages and marks the document `ready` in one transaction.

**Search.** Each project has one collection of PDFs, called a knowledge base. The [search query](app/repositories/document_chunk.py) filters by the signed-in user, knowledge base, and `ready` status. It ranks passages by cosine similarity, a measure of how closely their embeddings match the question.

<details>
<summary>Database diagram · How a message links back to a PDF</summary>

```mermaid
erDiagram
    USERS ||--o{ PROJECTS : owns
    PROJECTS ||--|| KNOWLEDGE_BASES : has
    KNOWLEDGE_BASES ||--o{ DOCUMENTS : contains
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : supplies
    KNOWLEDGE_BASES ||--o{ CONVERSATIONS : supports
    CONVERSATIONS ||--o{ MESSAGES : contains
    MESSAGES ||--o{ MESSAGE_SOURCES : records
    DOCUMENT_CHUNKS |o--o{ MESSAGE_SOURCES : supplies
```

Each [message source](app/db/models/message_source.py) records the document name, page range, and citation number. It also records whether the answer cited that passage. The saved details remain available if the link to the original chunk is removed.

</details>

## Fast and Balanced search

The [query router](app/core/ai/routing/router.py) uses rules and recent messages to recognize casual turns like “Thanks!” and skip document search. For document questions, the caller chooses the search mode. Both modes use the same vector index and citation checks.

| Search mode | Fast | Balanced |
| --- | --- | --- |
| Example | “When is the project due?” | “What if I submit it late, and can I request an extension?” |
| Search input | The latest message as written | Up to two standalone queries based on the message and recent conversation |
| Search limit | One search, up to five passages | Up to four passages per query, with one optional follow-up search |
| Answer context | Up to five passages | Up to eight distinct passages after merging results |
| API | v1 chat and the default v2 stream | v2 stream with `forwardedProps.effort` set to `balanced` |

These are the [default limits](app/core/config.py). Both modes use a minimum similarity of `0.5` and allow 16,000 characters for the passages, source labels, and separators.

```mermaid
flowchart TD
    Q["Document question"] --> F["Fast<br/>Use the original question"]
    Q --> B["Balanced<br/>Plan up to two queries"]
    F --> V["Search once"]
    B --> R["Search and rank results"]
    R -->|"Enough evidence"| C["Number the sources"]
    R -->|"Weak or sparse results"| H["Optional extra search"]
    H --> C
    V --> C
    C --> A["Answer and check citations"]
    classDef fast fill:#16365a,stroke:#5286bd,color:#fff
    classDef balanced fill:#114b46,stroke:#43a695,color:#fff
    class F,V fast
    class B,R,H balanced
```

### What happens when you ask “What if I submit it late?”

**[Fast](app/modules/chat/service.py)** uses only the latest question to search by meaning. The model sees the conversation when writing the answer, but the search may miss passages about the final project.

**[Balanced](app/core/ai/workflow/balanced_graph/graph.py)** uses recent messages to resolve “it” before searching. It might search for *final project late submission penalties*. If you also ask about extensions, it can add *final project extension requests*.

<details>
<summary>Inside the Balanced workflow · Planning, search, and fallback rules</summary>

1. **[Plan](app/core/ai/workflow/balanced_graph/planning.py).** Remove duplicate queries. If planning times out or produces no usable query, search with the original question.
2. **[Retrieve](app/core/ai/workflow/balanced_graph/retrieval.py).** Search each query in turn. When two searches find the same passage, keep its higher score. If one search has a temporary failure, keep the other results. If all initial searches fail, report an error.
3. **[Decide whether to search again](app/core/ai/workflow/balanced_graph/refinement.py).** Skip refinement when there are at least three distinct passages and the best score is at least `0.62`. Otherwise, the model can propose one new query. Repeated queries are ignored. This rule limits cost and can still miss a gap in the evidence.
4. **[Answer](app/core/ai/workflow/balanced_graph/synthesis.py).** Send the ranked passages and original question to the model. If the searches ran but found no evidence, the prompt asks the model to say the documents lack the answer and omit citations.

</details>

### Why Fast is the default

In a [five-question test](docs/development/balanced-rag-verification-report.md), **both modes cited every expected source**. Balanced ran an extra search on three questions. None of those searches found another expected passage.

| Recorded results | Fast | Balanced |
| --- | ---: | ---: |
| Median time to first answer token | 1.01 s | 2.49 s |
| Median time to complete an answer | 1.09 s | 2.53 s |
| Chat model calls across five questions | 5 | 14 |
| Query embedding calls across five questions | 5 | 13 |

Fast used fewer calls for the same source coverage. The [test](scripts/run_balanced_eval.py) used Groq for chat, Jina for embeddings, and eight passages from five synthetic documents. Fast ran first in each pair. Requests started 22 seconds apart because an earlier run hit provider rate limits on three Balanced turns.

## Engineering decisions

### Design trade-offs

| Decision | Benefit | Trade-off |
| --- | --- | --- |
| Store vectors in PostgreSQL | One query can rank passages and check access. | Search shares database resources with uploads and chat. |
| Save jobs in a transactional outbox | Jobs can wait for Redis to recover. | A job may wait for the next five-second poll. |
| Index PDFs in the background | Uploads don't wait for AI calls. | Search has to wait until the document is ready. |
| Let callers choose Balanced | A follow-up can search for details from earlier messages. | Planning and extra searches add time and model calls. |

### Keep uploads recoverable with a transactional outbox

Saving an upload and sending a Redis task are separate operations. If the API crashes between them, an accepted file could sit unprocessed. The [upload service](app/modules/document/service.py) writes the document row and a job record to an **outbox** in a single PostgreSQL transaction.

```mermaid
sequenceDiagram
    participant API as FastAPI
    participant DB as PostgreSQL
    participant Pub as Outbox publisher
    participant Q as Redis
    participant W as PDF worker
    API->>DB: Save document and job
    Note over API,DB: Return 201 after commit
    Pub->>DB: Claim jobs
    Pub->>Q: Send job
    Pub->>DB: Mark published
    Q->>W: Deliver job
    W->>DB: Claim document with a new token
    Note over W: Parse, split and embed
    W->>DB: Check token, save passages and mark ready
```

Celery Beat schedules the [publisher](app/worker/tasks/outbox_tasks.py) every five seconds. Concurrent publishers use [`FOR UPDATE SKIP LOCKED`](app/repositories/outbox_event.py) to claim different rows. They set aside malformed events and jobs that reach the retry limit for inspection.

**A job can still arrive twice.** The publisher could crash after sending a job but before marking it published. Each worker claim gets a unique `processing_token`, also called a fencing token. Before replacing passages, the [ingestion service](app/modules/document/ingestion.py) locks the row and checks the token. If another worker has taken over, the [old worker’s write is rejected](tests/test_document_ingestion.py).

### Keep searches inside the project

The [HNSW index](alembic/versions/b1c2d3e4f5a6_add_hnsw_index_on_document_chunks_embedding.py) helps PostgreSQL find similar vectors. [Composite foreign keys](alembic/versions/d5e6f7a8b9c0_enforce_composite_ownership_invariants.py) tie each conversation to the right project and knowledge base. [Integration tests](tests/test_vector_integration.py) check that search excludes other users’ documents, files in other projects, and unfinished uploads.

### Stream early and save complete answers

A model can take seconds to reply. Fast releases its read transaction before calling the embedding provider. Balanced [copies search results](app/modules/retrieval/detached.py) out of each short database session so the next model call doesn’t hold a connection open.

If the client [disconnects during generation](app/modules/chat/streaming.py), the question stays in history and the partial answer is discarded. On completion, the [chat service](app/modules/chat/service.py) checks citations, saves the answer and sources together, and reloads them before the v2 stream emits `sources.final` and `RUN_FINISHED`.

Balanced shares a [single deadline](app/core/ai/workflow/models.py) across planning, search, refinement, and answer generation. Progress resets the idle timer, but it can’t extend the total generation time. [Stream tests](tests/test_balanced_stream_lifecycle.py) cover stalled calls and cancellation during completion.

## Current limitations

- **PDFs need selectable text.** The parser has no optical character recognition (OCR) for image-only scans.
- **Citations need a human check.** The [validator](app/core/ai/context/citations.py) checks whether `[2]` refers to a passage the model received. Open that page to verify the claim.
- **Search quality needs broader testing.** Five questions are too few to tell how often Balanced helps on large document collections.

<a name="8-local-development-setup"></a>

## Local setup

This guide runs the API and background processes on your computer. Docker runs PostgreSQL with pgvector for search and Redis for background jobs. You can try the full workflow in your browser without installing the frontend.

You’ll need Python 3.14 or newer, [uv](https://docs.astral.sh/uv/), Make, Docker, and API keys for [Google Gemini](https://aistudio.google.com/app/apikey) and [Groq](https://console.groq.com/keys).

### 1. Install the backend

```bash
git clone https://github.com/theeaashish/Outbox-RAG.git
cd Outbox-RAG
make env
make sync
```

`make env` copies [.env.example](.env.example) to `.env` if it doesn’t already exist. Edit these lines in `.env` and replace both key placeholders.

```dotenv
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
STORAGE_BACKEND=local
```

Gemini creates embeddings. Groq writes answers by default. The chat API loads both clients, so fill in both keys even if you plan to use Gemini for chat.

**Use a non-sensitive PDF.** Git ignores `.env` and the local `uploads/` folder. Even with local storage, the AI providers receive text from your documents and questions.

### 2. Start PostgreSQL and Redis

Run these commands once if you don’t already have these services. They match the database and Redis addresses the backend uses locally.

```bash
docker run -d --name outbox-postgres \
  -p 127.0.0.1:5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=basic_rag \
  -v outbox-pgdata:/var/lib/postgresql/data pgvector/pgvector:pg16

docker run -d --name outbox-redis -p 127.0.0.1:6379:6379 redis:8
```

Check that PostgreSQL reports `accepting connections` and Redis replies `PONG`. If PostgreSQL is still starting, wait a few seconds and check again.

```bash
docker exec outbox-postgres pg_isready -h 127.0.0.1 -U postgres -d basic_rag
docker exec outbox-redis redis-cli ping
```

If you use existing services, set `DATABASE_URL` and `REDIS_URL` in `.env`. Use a development database with pgvector installed.

Once the services are ready, run the migrations to enable the `vector` extension and create the tables.

```bash
make migrate
```

> **Using Docker Compose?** `make docker-up` runs [compose.yaml](compose.yaml) in production mode. It starts the API, worker, scheduler, and an internal Redis service. It requires a separate PostgreSQL database reachable from the containers and a `CURSOR_SIGNING_KEY`. Skip this command for the local setup above.

### 3. Start the API, worker, and scheduler

Open three terminals in the repository folder. Run one command in each and keep all three running.

**Terminal 1 · API** — accepts uploads and answers questions.

```bash
make dev
```

**Terminal 2 · Celery worker** — processes PDFs and runs maintenance jobs.

```bash
uv run celery -A app.worker.celery_app:celery_app worker \
  --queues=documents,maintenance --concurrency=2 --loglevel=INFO
```

**Terminal 3 · Celery Beat** — schedules a check for new jobs every five seconds.

```bash
uv run celery -A app.worker.celery_app:celery_app beat --loglevel=INFO
```

Open [the health check](http://127.0.0.1:8000/health). A response of `{"status":"healthy"}` means the API is running. The walkthrough below also checks the database, worker, and AI providers.

To stop, press Ctrl+C in each terminal and run `docker stop outbox-postgres outbox-redis` if you created the containers above. Next time, use `docker start outbox-postgres outbox-redis` and repeat step 3.

## Ask your first question

Use a PDF with selectable text, up to 20 MB with the example settings. For a quick test, save a one-page PDF with the sentence **“The final project is due on May 15.”**

Open [the interactive API docs](http://127.0.0.1:8000/docs). For each request, expand the route, choose **Try it out**, fill in the fields, and choose **Execute**. Use the same browser tab throughout so it keeps your login cookie.

### 1. Register and log in

Send the same JSON to `POST /api/v1/auth/register` and then `POST /api/v1/auth/login`. Use a test password with at least 12 characters. Login sets the session cookie.

```json
{
  "email": "reader@example.com",
  "password": "local-demo-only"
}
```

### 2. Create a project and upload the PDF

Send `{"name":"Course notes"}` to `POST /api/v1/projects`. Save two values from the response.

| Response field | Where to use it |
| --- | --- |
| `id` | Enter this as `project_id` when you start a conversation. |
| `knowledge_base_id` | Use this to upload, list, or search the project's PDFs. |

1. Open `POST /api/v1/knowledge-bases/{knowledge_base_id}/documents`. Enter the knowledge base ID and choose your PDF in the `file` field.
2. Run `GET /api/v1/knowledge-bases/{knowledge_base_id}/documents` with the same ID. Find your file under `results`.
3. Repeat the GET request until the file is **`ready`**. While its status is `pending` or `processing`, the file won’t appear in search. If you see `failed`, check `last_error` and [troubleshooting](#troubleshooting).

### 3. Ask a question and check the source

Run `POST /api/v1/projects/{project_id}/conversations` with the project ID. Copy the returned `id` into `conversation_id` for `POST /api/v1/conversations/{conversation_id}/messages`. Send this JSON.

```json
{
  "content": "When is the final project due?"
}
```

Read `assistant_message.content`. With the sample PDF, look for **May 15**. If the answer includes `[1]`, find the entry in `sources` with `citation: 1`. Its `document_name` and `page_start` tell you where to check the answer. Entries with `is_cited: false` were available to the model but weren’t cited.

To see the matching passages without generating an answer, send `{"query":"When is the final project due?"}` to `POST /api/v1/knowledge-bases/{knowledge_base_id}/search`.

<a name="7-api-reference"></a>

## More API features

The [interactive docs](http://127.0.0.1:8000/docs) show all routes, request fields, and responses. The [OpenAPI schema](http://127.0.0.1:8000/openapi.json) is also available as JSON.

| Goal | Route |
| --- | --- |
| Check who is signed in | `GET /api/v1/auth/me` |
| See chat models and the default model | `GET /api/v1/chat/models` |
| Stream a reply using the same `content` field as the walkthrough | `POST /api/v1/conversations/{conversation_id}/messages/stream` |
| Stream a reply using the AG-UI protocol | `POST /api/v2/conversations/{conversation_id}/messages/stream` |
| Search conversation titles across projects | `GET /api/v2/conversations/search?q=course` |
| Read message history | `GET /api/v2/conversations/{conversation_id}/messages` |
| Rate an answer with `{"rating":"up"}` or `{"rating":"down"}` | `PUT /api/v2/messages/{message_id}/feedback` |

**Pagination.** For v2 conversation search and message history, read the results in `items`. If `page_info.has_next_page` is true, pass `page_info.next_cursor` as the `after` parameter on the next request.

### Try Balanced search

Both streaming routes use server-sent events (SSE). Balanced is off by default. Set `BALANCED_ENABLED=true` in `.env` and restart the API. The v2 stream still uses Fast unless you request Balanced.

Send this JSON to `POST /api/v2/conversations/{conversation_id}/messages/stream` in the same conversation as the walkthrough.

```json
{
  "messages": [
    { "role": "user", "content": "What if I submit it late?" }
  ],
  "forwardedProps": { "effort": "balanced" }
}
```

With the one-sentence PDF, the model has a due date but no late policy. Check whether it says the policy is missing. The [v2 event examples](docs/development/balanced-rag-frontend-handoff.md) show how to follow each search and read the final sources.

## Configuration

Restart the API, worker, and scheduler after changing `.env`. See [the example settings](.env.example) and [all configuration options](app/core/config.py).

- **Chat models.** Set `DEFAULT_CHAT_MODEL=gemini` to switch from Groq. You can also send `"model":"gemini"` or `"model":"groq"` in a single v1 chat request.
- **Embeddings.** To use Jina, set `EMBEDDING_PROVIDER=jina` and `JINA_API_KEY`. Use the same embedding model for indexing and search.
- **Frontend uploads.** The [companion frontend](https://github.com/theeaashish/Outbox-RAG-Frontend) uploads directly to storage using temporary URLs. For that flow, set `STORAGE_BACKEND=s3` and fill in the `S3_*` settings for a private bucket. With local storage, use the upload route in the walkthrough.

### How to re-index PDFs after changing embedding models

Changing the embedding model affects every project on the server. Existing passages keep their old vectors, so searches with the new model can give poor results. Changing only the chat model requires no re-indexing.

For a local project, use the original PDFs to build a fresh index. There is no in-place re-index command.

1. Let pending uploads finish. Update the embedding settings and restart the API, worker, and scheduler.
2. [Create a project with a new name and upload the PDFs](#2-create-a-project-and-upload-the-pdf). The original project rejects duplicate files.
3. Wait for `ready`, start a conversation in the new project, and test a question with a known answer. Check the cited page.

The original project and chat history stay in place. Repeat for each collection you want to search with the new model.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `make migrate` can’t connect | Check that PostgreSQL is ready and that `DATABASE_URL` points to your development database. |
| A request returns `401` | Log in again. Keep the same hostname throughout. Switching between `localhost` and `127.0.0.1` changes which cookies the browser sends. |
| A PDF stays `pending` | Check Redis, Celery Beat, and the worker. The worker needs both the `maintenance` and `documents` queues. |
| A PDF fails to process | Read `last_error`. Check that the PDF has selectable text, the worker can read the upload directory, and the embedding key is valid. |
| Chat fails or returns no sources | Check both API keys. If chat works but has no sources, try the search request above and confirm the PDF is `ready` in the same project. |

Check `logs/app.log` for requests, `logs/worker.log` for background jobs, and `logs/error.log` for errors. Search for the response’s `X-Flow-ID` to follow an upload across processes.

<details>
<summary>Inspect pending jobs and failed documents in PostgreSQL</summary>

To open a SQL prompt in the local container, run `docker exec -it outbox-postgres psql -U postgres -d basic_rag`.

The publisher sets aside malformed events and events that exceed the retry limit. These appear in the `dead_lettered` count.

```sql
SELECT event_type,
       COUNT(*) FILTER (WHERE dead_lettered_at IS NULL) AS waiting,
       COUNT(*) FILTER (WHERE dead_lettered_at IS NOT NULL) AS dead_lettered,
       MIN(created_at) FILTER (WHERE dead_lettered_at IS NULL) AS oldest_waiting
FROM outbox_events
WHERE published_at IS NULL
GROUP BY event_type;
```

Find recent failures and documents that have been processing longer than the default 15-minute timeout.

```sql
SELECT id, filename, status, retry_count, processing_started_at, last_error
FROM documents
WHERE status = 'failed'
   OR (status = 'processing'
       AND COALESCE(processing_started_at, updated_at) < NOW() - INTERVAL '15 minutes')
ORDER BY updated_at DESC
LIMIT 20;
```

</details>

## Development

Start with the [API routers](app/api/), [feature modules](app/modules/), [AI components](app/core/ai/), or [background tasks](app/worker/tasks/). The [tests](tests/) include examples of document processing, search, and chat.

Run these commands from the repository folder. The integration tests need a local database with migrations applied.

```bash
make check     # Check formatting, lint, and types
make test      # Run the test suite
make verify    # Run both checks and tests
```

[Contributing](CONTRIBUTING.md) · [Discussions](https://github.com/theeaashish/Outbox-RAG/discussions) · [Code of conduct](CODE_OF_CONDUCT.md) · [Report a security issue](SECURITY.md) · [MIT license](LICENSE)
