"""Opt-in integration evals against the configured real model provider."""
import os

import pytest
from dotenv import load_dotenv

from agent_system.graph import ask

load_dotenv()
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not configured"),
]

def test_live_agent_uses_python_tool_after_approval():
    answer = ask(
        "Use the run_python tool to calculate exactly 19 * 23, then report the result.",
        approval_handler=lambda request: request.get("kind") == "tool_approval",
    )
    assert "437" in answer
