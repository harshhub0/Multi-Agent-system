# Multi-Agent Tool System

LangGraph assistant with SQL, web search, and restricted Python tools, bounded retries, and an approval interrupt before Python execution.

## Architecture

```mermaid
flowchart TD
    S([Start]) --> R[Router]
    R --> SQL[SQL specialist]
    R --> WEB[Web specialist]
    R --> CODE[Code specialist]
    R --> GEN[General specialist]
    SQL --> C{Tool call?}
    WEB --> C
    CODE --> C
    GEN --> C
    C -->|No| E([End])
    C -->|Safe tool| T[Tool node]
    C -->|run_python| A{Human approval interrupt}
    A -->|Approved| T
    A -->|Denied| D[Return denial]
    T -->|Tool result| SPEC[Return to calling specialist]
    SPEC --> C
    D --> E
```

All model and tool nodes have bounded retry policies. The SQL tool accepts read-only `SELECT` statements. Calls to `run_python` pause the graph with LangGraph `interrupt`; the CLI displays the tool arguments and resumes only after a yes/no answer.

## Multi-agent collaboration

General requests use a bounded collaboration pipeline:

```text
Planner -> Research -> Analyst -> Reviewer -> Final synthesizer
```

SQL, web, calculator, and code requests continue to use their specialist routes. The research agent may use `web_search` when that permission is present; research tool results return to the research agent before analysis. Planner, analyst, reviewer, and synthesizer messages are retained in the conversation and the synthesizer produces the final user-facing response.

The router sends arithmetic to the safe `calculator`, local product/inventory questions to SQL, and current or externally sourced facts (such as exchange rates or physical constants) to `web_search`. Web search uses the keyless `ddgs` package, returns up to three title/snippet/URL results, and uses a 10-second client timeout.

## Setup

Requires Python 3.11 or newer.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` locally, then start the assistant:

```powershell
python main.py
```

The CLI loops over questions until you type `exit`, prints each tool call and its arguments, then shows the final answer. Python tool calls pause for a yes/no approval before execution. `python -m agent_system` is also supported.

Persistent memory requires PostgreSQL. Set `POSTGRES_URI` (or `DATABASE_URL`) in `.env`, for example:

```dotenv
POSTGRES_URI=postgresql://user:password@localhost:5432/multi_agent
ASSISTANT_USER_ID=user-123
ASSISTANT_CONVERSATION_ID=conversation-abc
```

The checkpointer creates its tables automatically. The CLI resumes the same conversation after a restart when `--user-id` and `--conversation-id` (or the corresponding environment variables) remain unchanged. Conversations are isolated by a user-and-conversation thread key. The CLI values are process identity configuration, not authentication; protect externally exposed deployments with authenticated user IDs.

Example:

```powershell
python -m agent_system --user-id user-123 --conversation-id conversation-abc
```

## REST API

Start the SSE API server:

```powershell
python -m agent_system --api
# or
python -m agent_system.api
```

The API listens on `http://localhost:8000`. Create/list threads with `POST /threads` and `GET /threads`, send chat requests to `POST /chat`, and resume approval interrupts with `POST /approve`. `/chat` and `/approve` return `text/event-stream` responses.

Example:

```json
POST /chat
{
  "user_id": "user-123",
  "conversation_id": "conversation-abc",
  "message": "What is 19 * 23?"
}
```

For Python approval:

```json
POST /approve
{
  "user_id": "user-123",
  "conversation_id": "conversation-abc",
  "thread_id": "JSON thread id returned by /threads",
  "approved": true
}
```

Keep `.env` private; it is ignored by Git. The restricted Python child process does not inherit the API key.

## API authentication and authorization

The REST API uses JWT bearer authentication. Configure a secret and users in `.env`:

```dotenv
ASTAPI_AUTH_ENABLED=true
ASTAPI_JWT_SECRET=replace-with-a-long-random-secret
ASTAPI_JWT_EXPIRE_MINUTES=60
ASTAPI_USERS_JSON={"alice":{"password":"change-me","role":"user","permissions":["calculator","sql_query"]}}
```

Login to receive a token:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/auth/token -ContentType "application/json" -Body '{"username":"alice","password":"change-me"}'
```

Send `Authorization: Bearer <token>` on `/threads`, `/chat`, and `/approve`. Threads are scoped to the JWT subject, and permitted tools are included in the JWT and used to bind the graph's specialist tools. Supported tool permissions are `sql_query`, `web_search`, `calculator`, and `run_python`. Set `ASTAPI_AUTH_ENABLED=false` only for controlled local/test environments.

## Rate limiting and cost controls

Configure per-user traffic and token budgets with:

```dotenv
ASTAPI_RATE_LIMIT_REQUESTS=60
ASTAPI_RATE_LIMIT_WINDOW_SECONDS=60
ASTAPI_USER_TOKEN_BUDGET=100000
ASTAPI_REQUEST_TIMEOUT_SECONDS=60
LLM_REQUEST_TIMEOUT_SECONDS=60
OPENAI_FALLBACK_MODEL=gpt-4o-mini
```

`ASTAPI_USER_TOKEN_BUDGET=0` disables the API token budget. When enabled, cumulative reported model tokens are tracked per authenticated subject. Requests over the configured limit receive HTTP 429 (rate limit) or HTTP 402 (token budget). `OPENAI_FALLBACK_MODEL` enables LangChain fallback routing for provider/model failures, and request timeout settings bound API and model-provider waits.

## Redis response caching and background jobs

Set Redis and caching options:

```dotenv
ASTAPI_REDIS_ENABLED=true
ASTAPI_REDIS_URL=redis://localhost:6379/0
ASTAPI_CACHE_TTL_SECONDS=300
```

Repeated `/chat` requests for the same authenticated user, conversation, message, and tool permissions are cached. Redis is preferred; when Redis is unavailable or disabled, the API uses a process-local fallback cache.

Long-running work can be submitted to the Redis/RQ queue:

```powershell
POST /jobs/chat
{
  "conversation_id": "conversation-abc",
  "message": "Run my long analysis"
}
```

Poll `GET /jobs/{job_id}` for `queued`, `started`, `finished`, or `failed` status and the final result. Start an RQ worker separately (from the repository environment):

```powershell
rq worker astapi-jobs
```

The worker needs the same `.env`, Redis URL, model credentials, and application dependencies as the API process.

## Observability

LangSmith tracing is enabled through standard LangChain/LangSmith environment variables:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=replace-with-langsmith-key
LANGSMITH_PROJECT=multi-agent-tool-system
```

SSE chat responses include a `metrics` event with request latency and token usage. Application counters are available from `GET /observability/metrics` to admin users and include average latency, token totals, request count, and tool-failure counts. Tool failures are also emitted through the `agent_system.observability` logger.

## Docker Python sandbox

## CI/CD

GitHub Actions runs the Python test suite for pull requests and pushes to `main`. On a successful push to `main`, the API container is built and published to GitHub Container Registry (GHCR):

```text
ghcr.io/<owner>/<repository>:latest
ghcr.io/<owner>/<repository>:sha-<commit>
```

The repository owner must allow GitHub Actions to create packages and may need to grant package write access in the repository/package settings. Runtime secrets and infrastructure-specific deployment credentials are intentionally not embedded in the workflow.

## Docker Compose deployment

Create a local `.env` from `.env.example`, set a real `OPENAI_API_KEY`, PostgreSQL password, and JWT configuration, then start all services:

```powershell
docker compose up --build
```

The stack starts PostgreSQL, Redis, the REST API on port 8000, and the RQ background worker. Persisted database and Redis data are kept in Docker volumes.

Stop the stack without deleting data:

```powershell
docker compose down
```

For a clean local data reset:

```powershell
docker compose down -v
```

Python tool calls use an isolated Docker container by default. The sandbox has no network, a read-only root filesystem, a small writable `/tmp` tmpfs, dropped Linux capabilities, no-new-privileges, a PID limit, and CPU/RAM limits.

Build requirements:

- Docker Desktop or Docker Engine running.
- Docker CLI available on `PATH`.

The image is built automatically from `Dockerfile.python-sandbox` when `PYTHON_SANDBOX_IMAGE` is not available locally. Configure limits with environment variables:

```dotenv
PYTHON_SANDBOX_BACKEND=docker
PYTHON_SANDBOX_IMAGE=agent-system-python-sandbox:local
PYTHON_SANDBOX_CPUS=0.5
PYTHON_SANDBOX_MEMORY=128m
```

To build manually:

```powershell
docker build -f Dockerfile.python-sandbox -t agent-system-python-sandbox:local .
```

Docker is intentionally required in production; if Docker is unavailable, Python execution fails closed instead of falling back to host execution. `PYTHON_SANDBOX_BACKEND=local` exists only for controlled offline/test environments and should not be used for an exposed deployment.

## Evals

Default `pytest` runs offline checks only. The real API integration eval is marked `live` and is excluded by default; run it explicitly with `pytest -m live`. It skips when `OPENAI_API_KEY` is not configured.

Live tests cover routing, task completion, tool correctness, and uncertainty/hallucination behavior where the configured provider and PostgreSQL are available.

Run the 40-case deterministic routing/tool-outcome replay and regenerate `evals/results.md` with:

```powershell
python evals/run_evals.py
```

The replay has labeled `routed_tool` values and scripted tool outcomes. It does not call the model or network, so its metrics are a benchmark fixture rather than live model performance. Replace `routed_tool` values with observed model routes to score a live router.

### Latest replay results

| Metric | Result |
|---|---:|
| Cases | 40 |
| Routing accuracy | 80.0% |
| Task success rate | 60.0% |
| Average retries per case | 0.675 |

Scenario counts and per-case outcomes are in [evals/results.md](evals/results.md).

## Python tool limits

`run_python` validates a small Python syntax subset, blocks imports and attribute access, and runs accepted code in a child process with a 5-second timeout and 16 KiB output limit. This is a restricted runner, not a hardened operating-system isolation boundary; use an OS-level sandbox for hostile code.
