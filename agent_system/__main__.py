"""Support `python -m agent_system`."""
import sys

from .cli import main

if __name__ == "__main__":
    if "--api" in sys.argv:
        import uvicorn

        uvicorn.run("agent_system.api:app", host="0.0.0.0", port=8000)
    else:
        main()
