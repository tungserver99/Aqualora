"""Validate the single active Python/CUDA runtime against the project's pins."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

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


def validate_active_runtime() -> Path:
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise RuntimeError(f"Use Python 3.10-3.12 in the active environment; found {sys.version.split()[0]}")
    python = Path(sys.executable).resolve()
    expected = pinned_packages(ROOT / "requirements.txt")
    actual = {}
    for package in expected:
        try:
            actual[package] = version(package)
        except PackageNotFoundError:
            actual[package] = "<missing>"
    mismatches = [f"{package}=={actual[package]} (required {required})"
                  for package, required in expected.items()
                  if actual[package].split("+", 1)[0] != required]
    if mismatches:
        raise RuntimeError("The active Python environment does not match aqualora_sd21/requirements.txt: "
                           + ", ".join(mismatches)
                           + ". Install the unified pins in this same environment, then rerun; no environment is created here.")
    print(f"Validated the active shared runtime: {python} (Python {sys.version.split()[0]})")
    return python


def ensure_runtimes() -> tuple[Path, Path]:
    python = validate_active_runtime()
    return python, python
