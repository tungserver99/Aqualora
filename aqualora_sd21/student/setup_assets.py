"""Download only the pinned student model snapshots and pinned Janus source."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import PurePosixPath
from pathlib import Path

from common import DEPS, MODELS, WORK, write

SPECS = {
    "sd14": ("CompVis/stable-diffusion-v1-4", "133a221b8aa7292a167afc5127cb63fb5005638b"),
    "bk_sdm_small": ("nota-ai/bk-sdm-small", "572238db7ed3a10858900803f3fc8cca53e893e0"),
    "sana_600m": ("Efficient-Large-Model/Sana_600M_512px_diffusers", "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"),
    "janus_pro_1b": ("deepseek-ai/Janus-Pro-1B", "960ab33191f61342a4c60ae74d8dc356a39fafcb"),
}
ALLOW = {
    "sd14": ["model_index.json", "scheduler/*", "unet/*", "vae/*", "text_encoder/*", "tokenizer/*"],
    "bk_sdm_small": ["model_index.json", "scheduler/*", "unet/*", "vae/*", "text_encoder/*", "tokenizer/*"],
    "sana_600m": None,
    "janus_pro_1b": None,
}
JANUS_COMMIT = "1daa72fa409002d40931bd7b36a9280362469ead"


def ensure_models() -> None:
    from huggingface_hub import snapshot_download

    MODELS.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    for name, (repo, revision) in SPECS.items():
        path = MODELS / name
        marker = path / ".aqualora_revision.json"
        if marker.exists():
            current = json.loads(marker.read_text()).get("revision")
            if current == revision:
                continue
            raise RuntimeError(f"{name} model cache is pinned to {current}; expected {revision}. Use a new AQUALORA_WORK.")
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(path),
                          allow_patterns=ALLOW[name], token=token, max_workers=8)
        write(marker, {"repo": repo, "revision": revision})


def ensure_janus_source() -> None:
    target = DEPS / "Janus"
    source_marker = DEPS / "janus_source.json"
    if source_marker.is_file():
        source = json.loads(source_marker.read_text(encoding="utf-8"))
        if source.get("commit") == JANUS_COMMIT and (target / "janus/models/__init__.py").is_file():
            return
        raise RuntimeError(f"Janus source marker does not match pinned commit {JANUS_COMMIT}; refusing overwrite")
    if target.exists():
        raise RuntimeError(f"Janus source exists without a verified pin marker at {target}; refusing overwrite")

    DEPS.mkdir(parents=True, exist_ok=True)
    archive_url = f"https://codeload.github.com/deepseek-ai/Janus/zip/{JANUS_COMMIT}"
    archive = DEPS / f"janus-{JANUS_COMMIT}.zip"
    partial = archive.with_suffix(".zip.partial")
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        partial.unlink(missing_ok=True)
        request = urllib.request.Request(archive_url, headers={"User-Agent": "AquaLoRA-SD21-benchmark/1.0"})
        print(f"Downloading Janus source at pinned commit {JANUS_COMMIT}", flush=True)
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 << 20)
            output.flush()
        partial.replace(archive)

    with tempfile.TemporaryDirectory(prefix="janus-extract-", dir=DEPS) as temporary:
        extract_root = Path(temporary).resolve()
        with zipfile.ZipFile(archive) as source_zip:
            for member in source_zip.infolist():
                name = PurePosixPath(member.filename)
                destination = (extract_root / Path(*name.parts)).resolve()
                if name.is_absolute() or ".." in name.parts or not destination.is_relative_to(extract_root):
                    raise RuntimeError(f"unsafe path in pinned Janus source archive: {member.filename}")
            source_zip.extractall(extract_root)
        candidates = [path for path in extract_root.iterdir()
                      if (path / "janus" / "models" / "__init__.py").is_file()]
        if len(candidates) != 1:
            raise RuntimeError(f"expected one Janus source root at pinned commit {JANUS_COMMIT}; found {len(candidates)}")
        candidates[0].replace(target)

    write(source_marker, {"url": "https://github.com/deepseek-ai/Janus.git", "archive_url": archive_url,
                          "commit": JANUS_COMMIT})
    archive.unlink(missing_ok=True)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_models()
    ensure_janus_source()


if __name__ == "__main__":
    main()
