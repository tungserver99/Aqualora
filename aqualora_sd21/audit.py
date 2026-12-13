"""Input and artifact checks that run before any expensive model work."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import protocol


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_validate_prompts(path: Path) -> dict[str, Any]:
    actual_hash = sha256_file(path)
    if actual_hash != protocol.PROMPT_SHA256:
        raise ValueError(f"prompt hash mismatch: expected {protocol.PROMPT_SHA256}, got {actual_hash}")
    data = json.loads(path.read_text(encoding="utf-8"))
    # This pinned benchmark file names validation "validation" and also carries
    # a separate calibration split. Preserve the file byte-for-byte and exclude
    # calibration from training/evaluation because the requested protocol uses
    # only train/validation/test.
    if not {"train", "validation", "test"} <= data.keys():
        raise ValueError(f"required prompt splits missing: {sorted(data)}")
    ids: set[str] = set()
    captions: set[str] = set()
    for split, expected_count in (("train", 5000), ("validation", 1000), ("test", 1000)):
        rows = data[split]
        if len(rows) != expected_count:
            raise ValueError(f"{split} must contain {expected_count} rows, got {len(rows)}")
        local_ids: set[str] = set()
        local_captions: set[str] = set()
        for row in rows:
            if not {"image_id", "caption_id", "text"} <= row.keys() or not row["text"].strip():
                raise ValueError(f"invalid prompt row in {split}: {row!r}")
            local_ids.add(str(row["image_id"]))
            local_captions.add(" ".join(row["text"].casefold().split()))
        if len(local_ids) != len(rows) or ids.intersection(local_ids):
            raise ValueError(f"duplicate or cross-split image_id in {split}")
        if len(local_captions) != len(rows) or captions.intersection(local_captions):
            raise ValueError(f"duplicate or cross-split caption text in {split}")
        ids.update(local_ids)
        captions.update(local_captions)
    return {"sha256": actual_hash, "counts": {"train": 5000, "validation": 1000, "test": 1000},
            "excluded_split": "calibration", "total": len(ids)}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
