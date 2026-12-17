"""Register live evals and keep the default suite offline."""
import os

import pytest

os.environ.setdefault("PYTHON_SANDBOX_BACKEND", "local")

def pytest_configure(config):
    config.addinivalue_line("markers", "live: makes a real model API call; run explicitly with -m live")
