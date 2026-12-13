"""Validate externally managed teacher and student Python runtimes."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def pinned_packages(manifest: Path) -> dict[str, str]:
    packages = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)", line)
        if not match:
            raise ValueError(f"unsupported requirement syntax in {manifest.name}: {line}")
        packages[match.group(1)] = match.group(2)
    return packages


def validate_runtime(name: str, interpreter: str | None, manifest: Path,
                     torch_version: str, torchvision_version: str) -> Path:
    if not interpreter:
        raise RuntimeError(
            f"Set AQUALORA_{name.upper()}_PYTHON to the Python executable of the preinstalled {name} environment. "
            "Runtime creation and package installation are intentionally left to the server administrator."
        )
    python = Path(interpreter).expanduser().resolve()
    if not python.is_file():
        raise FileNotFoundError(f"configured {name} Python executable does not exist: {python}")
    expected = pinned_packages(manifest)
    expected.update({"torch": torch_version, "torchvision": torchvision_version})
    probe = (
        "import importlib.metadata as m,json,sys; "
        "names=json.loads(sys.argv[1]); result={}; "
        "[(result.__setitem__(n,m.version(n))) for n in names]; "
        "print(json.dumps({'python':sys.version,'packages':result}))"
    )
    try:
        output = subprocess.run([str(python), "-c", probe, json.dumps(list(expected))],
                                check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stdout + exc.stderr).strip()
        raise RuntimeError(f"could not inspect the preinstalled {name} runtime {python}: {detail}") from exc
    actual = json.loads(output.stdout.strip().splitlines()[-1])
    mismatches = [f"{package}=={actual['packages'].get(package, '<missing>')} (required {version})"
                  for package, version in expected.items()
                  if actual["packages"].get(package, "").split("+", 1)[0] != version]
    if mismatches:
        raise RuntimeError(f"preinstalled {name} runtime {python} does not match pinned requirements: "
                           + ", ".join(mismatches))
    print(f"Validated external {name} runtime: {python} ({actual['python'].split()[0]})")
    return python


def ensure_runtimes() -> tuple[Path, Path]:
    teacher = validate_runtime("teacher", os.environ.get("AQUALORA_TEACHER_PYTHON"),
                               ROOT / "requirements-teacher.txt", "2.0.1", "0.15.2")
    student = validate_runtime("student", os.environ.get("AQUALORA_STUDENT_PYTHON") or sys.executable,
                               ROOT / "requirements-student.txt", "2.5.1", "0.20.1")
    return teacher, student
