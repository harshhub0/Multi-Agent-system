"""Score the labeled, deterministic routing/tool-outcome replay dataset."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
DATASET = HERE / "cases.json"
RESULTS = HERE / "results.md"


def run_case(case: dict) -> dict:
    """Replay one labeled route and scripted tool outcomes, with bounded retries."""
    route_ok = case["routed_tool"] == case["expected_route"]
    retries = 0
    success = False
    if route_ok:
        max_attempts = case["max_attempts"]
        for attempt, outcome in enumerate(case["tool_outcomes"][:max_attempts], start=1):
            if outcome == "success":
                success = True
                break
            if outcome != "error":
                raise ValueError(f"Unknown tool outcome {outcome!r} in {case['id']}")
            if attempt < max_attempts:
                retries += 1
    return {"route_ok": route_ok, "success": success, "retries": retries}


def evaluate(cases: list[dict]) -> tuple[dict, list[dict]]:
    if len(cases) != 40:
        raise ValueError(f"Expected 40 eval cases, found {len(cases)}")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Eval case IDs must be unique")
    required = {"routing", "wrong_tool_call", "tool_error", "retry_exhaustion"}
    present = {case["scenario"] for case in cases}
    if not required <= present:
        raise ValueError(f"Missing scenarios: {sorted(required - present)}")

    rows = [{**case, **run_case(case)} for case in cases]
    totals = {
        "cases": len(rows),
        "routing_accuracy": sum(row["route_ok"] for row in rows) / len(rows),
        "task_success_rate": sum(row["success"] for row in rows) / len(rows),
        "average_retries": sum(row["retries"] for row in rows) / len(rows),
        "scenarios": Counter(row["scenario"] for row in rows),
    }
    return totals, rows


def render(totals: dict, rows: list[dict]) -> str:
    lines = [
        "# Multi-Agent System Eval Results", "",
        "Deterministic replay of the labeled JSON cases and scripted tool outcomes. This runner does not call an LLM or the network. `routed_tool` is the recorded route being scored; replace it with a model's route output to evaluate a live router.", "",
        "## Metrics", "",
        "| Metric | Result |", "|---|---:|",
        f"| Cases | {totals['cases']} |",
        f"| Routing accuracy | {totals['routing_accuracy']:.1%} |",
        f"| Task success rate | {totals['task_success_rate']:.1%} |",
        f"| Average retries per case | {totals['average_retries']:.3f} |", "",
        "## Scenario counts", "", "| Scenario | Cases |", "|---|---:|",
    ]
    lines.extend(f"| {scenario} | {count} |" for scenario, count in sorted(totals["scenarios"].items()))
    lines += ["", "## Case results", "", "| ID | Scenario | Expected route | Routed tool | Route | Task | Retries |", "|---|---|---|---|---|---|---:|"]
    for row in rows:
        lines.append(f"| {row['id']} | {row['scenario']} | {row['expected_route']} | {row['routed_tool']} | {'PASS' if row['route_ok'] else 'FAIL'} | {'PASS' if row['success'] else 'FAIL'} | {row['retries']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    totals, rows = evaluate(cases)
    RESULTS.write_text(render(totals, rows), encoding="utf-8")
    print(f"Wrote {RESULTS}")
    print(f"Routing accuracy: {totals['routing_accuracy']:.1%}")
    print(f"Task success rate: {totals['task_success_rate']:.1%}")
    print(f"Average retries: {totals['average_retries']:.3f}")


if __name__ == "__main__":
    main()
