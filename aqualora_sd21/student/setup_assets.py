"""Download only the pinned student model snapshots and pinned Janus source."""

from __future__ import annotations

import json
import os
import subprocess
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
    if (target / "janus/models/__init__.py").exists():
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        if head == JANUS_COMMIT:
            return
        raise RuntimeError(f"Janus source exists at {head}, expected pinned {JANUS_COMMIT}; refusing overwrite")
    DEPS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "https://github.com/deepseek-ai/Janus.git", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", JANUS_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != JANUS_COMMIT:
        raise RuntimeError(f"Janus checkout mismatch: {head}")
    write(DEPS / "janus_source.json", {"url": "https://github.com/deepseek-ai/Janus.git", "commit": head})


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_models()
    ensure_janus_source()


if __name__ == "__main__":
    main()
