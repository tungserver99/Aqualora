"""Create isolated teacher and student Python runtimes from pinned manifests."""

from __future__ import annotations

import json
import hashlib
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

from aqualora_sd21.audit import atomic_json

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("AQUALORA_WORK", ROOT / "work")).resolve()
ENV_ROOT = WORK / "envs"


def python_in(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n"); f.flush()
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)


def ensure_environment(name: str, override: str | None, torch_spec: str, torchvision_spec: str, torch_index: str) -> Path:
    if override:
        path = Path(override).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"configured {name} interpreter does not exist: {path}")
        return path
    if platform.system() != "Linux":
        raise RuntimeError("GPU experiment setup is supported on Linux; use the Python support environment only for CPU checks")
    env = ENV_ROOT / name
    python = python_in(env)
    log = WORK / "logs" / f"environment-{name}.log"
    if not python.exists():
        env.parent.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(with_pip=True).create(env)
    manifest = ROOT / f"requirements-{name}.txt"
    marker = env / ".aqualora_environment.json"
    requirements_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("torch") != torch_spec or saved.get("torchvision") != torchvision_spec or saved.get("requirements_sha256") != requirements_hash:
            raise RuntimeError(f"{name} runtime pins differ from existing environment; use a new AQUALORA_WORK")
        return python
    if not python.exists():
        raise RuntimeError(f"failed to create isolated Python environment at {python}")
    if not (env / ("Scripts/pip.exe" if os.name == "nt" else "bin/pip")).exists():
        raise RuntimeError(f"environment is incomplete at {env}; remove that new work environment and rerun")
    run([str(python), "-m", "pip", "install", "--upgrade", "pip"], log)
    run([str(python), "-m", "pip", "install", torch_spec, torchvision_spec, "--index-url", torch_index], log)
    run([str(python), "-m", "pip", "install", "-r", str(manifest)], log)
    atomic_json(marker, {"python": str(python), "torch": torch_spec, "torchvision": torchvision_spec,
                "torch_index": torch_index, "requirements_sha256": requirements_hash})
    return python


def ensure_runtimes() -> tuple[Path, Path]:
    teacher = ensure_environment("teacher", os.environ.get("AQUALORA_TEACHER_PYTHON"), "torch==2.0.1", "torchvision==0.15.2",
                                 "https://download.pytorch.org/whl/cu118")
    student = ensure_environment("student", os.environ.get("AQUALORA_STUDENT_PYTHON"), "torch==2.5.1",
                                 "torchvision==0.20.1", "https://download.pytorch.org/whl/cu121")
    return teacher, student
