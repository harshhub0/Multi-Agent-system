# Multi-Agent System Eval Results

Deterministic replay of the labeled JSON cases and scripted tool outcomes. This runner does not call an LLM or the network. `routed_tool` is the recorded route being scored; replace it with a model's route output to evaluate a live router.

## Metrics

| Metric | Result |
|---|---:|
| Cases | 40 |
| Routing accuracy | 80.0% |
| Task success rate | 60.0% |
| Average retries per case | 0.675 |

## Scenario counts

| Scenario | Cases |
|---|---:|
| retry_exhaustion | 8 |
| routing | 16 |
| tool_error | 8 |
| wrong_tool_call | 8 |

## Case results

| ID | Scenario | Expected route | Routed tool | Route | Task | Retries |
|---|---|---|---|---|---|---:|
| ROUTE-01 | routing | sql_query | sql_query | PASS | PASS | 0 |
| ROUTE-02 | routing | web_search | web_search | PASS | PASS | 0 |
| ROUTE-03 | routing | run_python | run_python | PASS | PASS | 0 |
| ROUTE-04 | routing | general | general | PASS | PASS | 0 |
| ROUTE-05 | routing | sql_query | sql_query | PASS | PASS | 0 |
| ROUTE-06 | routing | web_search | web_search | PASS | PASS | 0 |
| ROUTE-07 | routing | run_python | run_python | PASS | PASS | 0 |
| ROUTE-08 | routing | general | general | PASS | PASS | 0 |
| ROUTE-09 | routing | sql_query | sql_query | PASS | PASS | 0 |
| ROUTE-10 | routing | web_search | web_search | PASS | PASS | 0 |
| ROUTE-11 | routing | run_python | run_python | PASS | PASS | 0 |
| ROUTE-12 | routing | general | general | PASS | PASS | 0 |
| ROUTE-13 | routing | sql_query | sql_query | PASS | PASS | 0 |
| ROUTE-14 | routing | web_search | web_search | PASS | PASS | 0 |
| ROUTE-15 | routing | run_python | run_python | PASS | PASS | 0 |
| ROUTE-16 | routing | general | general | PASS | PASS | 0 |
| WRONG-01 | wrong_tool_call | sql_query | run_python | FAIL | FAIL | 0 |
| WRONG-02 | wrong_tool_call | web_search | sql_query | FAIL | FAIL | 0 |
| WRONG-03 | wrong_tool_call | run_python | web_search | FAIL | FAIL | 0 |
| WRONG-04 | wrong_tool_call | general | run_python | FAIL | FAIL | 0 |
| WRONG-05 | wrong_tool_call | sql_query | web_search | FAIL | FAIL | 0 |
| WRONG-06 | wrong_tool_call | web_search | general | FAIL | FAIL | 0 |
| WRONG-07 | wrong_tool_call | run_python | sql_query | FAIL | FAIL | 0 |
| WRONG-08 | wrong_tool_call | general | sql_query | FAIL | FAIL | 0 |
| ERROR-01 | tool_error | web_search | web_search | PASS | PASS | 1 |
| ERROR-02 | tool_error | run_python | run_python | PASS | PASS | 1 |
| ERROR-03 | tool_error | sql_query | sql_query | PASS | PASS | 1 |
| ERROR-04 | tool_error | web_search | web_search | PASS | PASS | 2 |
| ERROR-05 | tool_error | run_python | run_python | PASS | PASS | 1 |
| ERROR-06 | tool_error | sql_query | sql_query | PASS | PASS | 2 |
| ERROR-07 | tool_error | web_search | web_search | PASS | PASS | 1 |
| ERROR-08 | tool_error | run_python | run_python | PASS | PASS | 2 |
| EXHAUST-01 | retry_exhaustion | web_search | web_search | PASS | FAIL | 2 |
| EXHAUST-02 | retry_exhaustion | run_python | run_python | PASS | FAIL | 2 |
| EXHAUST-03 | retry_exhaustion | sql_query | sql_query | PASS | FAIL | 2 |
| EXHAUST-04 | retry_exhaustion | web_search | web_search | PASS | FAIL | 2 |
| EXHAUST-05 | retry_exhaustion | run_python | run_python | PASS | FAIL | 2 |
| EXHAUST-06 | retry_exhaustion | sql_query | sql_query | PASS | FAIL | 2 |
| EXHAUST-07 | retry_exhaustion | web_search | web_search | PASS | FAIL | 2 |
| EXHAUST-08 | retry_exhaustion | run_python | run_python | PASS | FAIL | 2 |
