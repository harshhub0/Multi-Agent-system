"""Checks dataset completeness and the metrics rendered by the offline runner."""
import json
from pathlib import Path

from evals.run_evals import DATASET, evaluate, render

def test_40_case_dataset_and_metrics():
    cases = json.loads(Path(DATASET).read_text(encoding="utf-8"))
    totals, rows = evaluate(cases)
    assert len(rows) == 40
    assert totals["routing_accuracy"] == 0.8
    assert totals["task_success_rate"] == 0.6
    assert totals["average_retries"] == 27 / 40
    report = render(totals, rows)
    assert "Routing accuracy" in report
    assert "Average retries per case" in report
