"""Environment for Python subprocesses launched from any working directory."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def child_environment() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    root = str(PROJECT_ROOT)
    paths = existing.split(os.pathsep) if existing else []
    env["PYTHONPATH"] = os.pathsep.join([root, *(path for path in paths if path != root)])
    return env
