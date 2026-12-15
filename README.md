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
python -m agent_system
```

Keep `.env` private; it is ignored by Git. The restricted Python child process does not inherit the API key.

## Evals

Default `pytest` runs offline checks only. The real API integration eval is marked `live` and is excluded by default; run it explicitly with `pytest -m live`. It skips when `OPENAI_API_KEY` is not configured.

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
