"""Pinned prompt, COCO subset, and author PPFT dataset materialization."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from aqualora_sd21.audit import atomic_json, load_and_validate_prompts
from aqualora_sd21.protocol import AUTHOR_CHECKPOINT, AUTHOR_PPFT_DATASET, COCO_TRAIN_ARCHIVE, PROMPT_SHA256

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("AQUALORA_WORK", ROOT / "work")).resolve()
DATA = WORK / "data"
PROMPTS = ROOT / "data" / "prompts.json"
COCO_SUBSET = ROOT / "vendor" / "upstream" / "AquaLoRA" / "train" / "dataset_assets" / "metadata.jsonl"
PPFT_DATASET = "georgefen/Gustavosta-sample"
PPFT_REVISION = AUTHOR_PPFT_DATASET["revision"]
COCO_URL = COCO_TRAIN_ARCHIVE["official_url"]
COCO_ARCHIVE_SIZE = 18_000_000_000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare_prompts() -> None:
    audit = load_and_validate_prompts(PROMPTS)
    target = DATA / "distillation" / "assets" / "prompts.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or sha(target) != PROMPT_SHA256:
        shutil.copy2(PROMPTS, target)
    atomic_json(target.parent / "manifest.json", audit)


def verify_author_stage1_candidate() -> dict:
    """Fetch and hash the official candidate, but reject reuse without VAE provenance."""
    cache = WORK / "downloads" / "author_stage1"
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / Path(AUTHOR_CHECKPOINT["path"]).name
    if not checkpoint.is_file() or sha(checkpoint) != AUTHOR_CHECKPOINT["sha256"]:
        downloaded = Path(hf_hub_download(repo_id=AUTHOR_CHECKPOINT["repo"],
                                          filename=AUTHOR_CHECKPOINT["path"],
                                          revision=AUTHOR_CHECKPOINT["revision"],
                                          token=os.environ.get("HF_TOKEN")))
        if sha(downloaded) != AUTHOR_CHECKPOINT["sha256"]:
            raise RuntimeError("author Stage 1 checkpoint SHA256 differs from the pinned Hub LFS object")
        shutil.copy2(downloaded, checkpoint)
    decision = {
        "repo": AUTHOR_CHECKPOINT["repo"], "revision": AUTHOR_CHECKPOINT["revision"],
        "path": AUTHOR_CHECKPOINT["path"], "sha256": sha(checkpoint),
        "reuse": False,
        "reason": "The published checkpoint metadata does not identify the training VAE revision, config, or weight fingerprint; SD2.1 VAE compatibility and held-out extraction therefore cannot be established. Train Stage 1 using the pinned SD2.1 VAE.",
    }
    atomic_json(WORK / "author_stage1_reuse_decision.json", decision)
    return decision


def download_coco_archive(archive: Path) -> dict:
    archive.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(COCO_URL, headers={"User-Agent": "AquaLoRA-SD21-benchmark/1.0"})
    partial = archive.with_suffix(archive.suffix + ".partial")
    try:
        with urllib.request.urlopen(request) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 << 20)
        partial.replace(archive)
        source = {"source": "official", "url": COCO_URL, "archive_sha256": sha(archive)}
    except urllib.error.URLError as official_error:
        partial.unlink(missing_ok=True)
        print(f"Official COCO host unavailable ({official_error}); using pinned Hugging Face mirror.", flush=True)
        try:
            downloaded = Path(hf_hub_download(
                repo_id=COCO_TRAIN_ARCHIVE["mirror_repo"],
                filename=COCO_TRAIN_ARCHIVE["mirror_file"],
                repo_type="dataset",
                revision=COCO_TRAIN_ARCHIVE["mirror_revision"],
                local_dir=str(archive.parent),
                local_dir_use_symlinks=False,
                token=os.environ.get("HF_TOKEN"),
            ))
            if downloaded.resolve() != archive.resolve():
                shutil.copy2(downloaded, archive)
            digest = sha(archive)
            if digest != COCO_TRAIN_ARCHIVE["mirror_sha256"]:
                archive.unlink(missing_ok=True)
                raise RuntimeError(
                    f"pinned COCO mirror SHA256 mismatch: expected {COCO_TRAIN_ARCHIVE['mirror_sha256']}, got {digest}"
                )
            source = {
                "source": "huggingface_pinned_mirror",
                "repo": COCO_TRAIN_ARCHIVE["mirror_repo"],
                "revision": COCO_TRAIN_ARCHIVE["mirror_revision"],
                "file": COCO_TRAIN_ARCHIVE["mirror_file"],
                "archive_sha256": digest,
                "official_url_error": str(official_error),
            }
        except Exception as mirror_error:
            partial.unlink(missing_ok=True)
            raise RuntimeError(
                "Could not download COCO train2017.zip from the official host or its pinned Hugging Face mirror. "
                f"Official error: {official_error}; mirror error: {mirror_error}"
            ) from mirror_error
    atomic_json(archive.parent / ".coco_train_source.json", source)
    return source


def download_coco_if_missing(root: Path) -> None:
    expected = [json.loads(line)["file_name"] for line in COCO_SUBSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    absent = [name for name in expected if not (root / name).is_file()]
    if not absent:
        return
    archive = WORK / "downloads" / "train2017.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(archive.parent).free
    if free < COCO_ARCHIVE_SIZE * 1.1:
        raise RuntimeError(f"COCO train2017 archive needs about 18 GB; only {free / 2**30:.1f} GiB is free at {archive.parent}")
    if not archive.exists():
        download_coco_archive(archive)
    with zipfile.ZipFile(archive) as zf:
        wanted = {f"train2017/{name}" for name in absent}
        members = [x for x in zf.infolist() if x.filename in wanted]
        if len(members) != len(absent):
            raise RuntimeError("COCO archive lacks expected files listed by the official AquaLoRA metadata.jsonl")
        for member in members:
            target = root / Path(member.filename).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def prepare_stage1_images(coco_root: Path | None = None) -> dict:
    target = WORK / "data" / "stage1_coco" / "train"
    configured = os.environ.get("COCO2017_TRAIN")
    source_root = Path(configured) if coco_root is None and configured else (coco_root if coco_root is not None else None)
    if source_root is None:
        source_root = WORK / "downloads" / "coco_train2017"
    if (source_root / "train2017").is_dir():
        source_root = source_root / "train2017"
    source_root.mkdir(parents=True, exist_ok=True)
    download_coco_if_missing(source_root)
    rows = [json.loads(line) for line in COCO_SUBSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
    prompt_ids = {int(r["image_id"]) for split in ("train", "validation", "test") for r in prompts[split]}
    prompt_captions = {" ".join(r["text"].casefold().split()) for split in ("train", "validation", "test")
                       for r in prompts[split]}
    target.mkdir(parents=True, exist_ok=True)
    manifest = []
    excluded = []
    id_overlap_count = 0
    caption_overlap_count = 0
    for row in rows:
        image_id = int(Path(row["file_name"]).stem)
        caption = " ".join(row["text"].casefold().split())
        reasons = []
        if image_id in prompt_ids:
            reasons.append("benchmark_image_id_overlap")
            id_overlap_count += 1
        if caption in prompt_captions:
            reasons.append("benchmark_caption_overlap")
            caption_overlap_count += 1
        if reasons:
            excluded.append({"file_name": row["file_name"], "image_id": image_id,
                             "caption": row["text"], "reasons": reasons})
            continue
        src = source_root / row["file_name"]
        if not src.is_file():
            raise FileNotFoundError(f"missing official AquaLoRA COCO subset image: {src}")
        dst = target / row["file_name"]
        if not dst.exists() or sha(dst) != sha(src):
            shutil.copy2(src, dst)
        manifest.append({"file_name": row["file_name"], "image_id": image_id,
                         "caption": row["text"], "sha256": sha(dst)})
    active_names = {r["file_name"] for r in manifest}
    owned_path = target / ".stage1_owned.json"
    old_names = set(json.loads(owned_path.read_text()).get("file_names", [])) if owned_path.exists() else set()
    for stale in old_names - active_names:
        stale_path = target / stale
        if stale_path.is_file(): stale_path.unlink()
    atomic_json(owned_path, {"file_names": sorted(active_names)})
    result = {"source_count": len(rows), "count": len(manifest), "excluded_count": len(excluded),
              "excluded": excluded, "items": manifest, "metadata_sha256": sha(COCO_SUBSET),
              "benchmark_image_id_overlap_count": id_overlap_count,
              "benchmark_caption_overlap_count": caption_overlap_count}
    if not manifest:
        raise ValueError("all official AquaLoRA COCO subset rows overlap benchmark IDs/captions")
    atomic_json(target / "subset_manifest.json", result)
    return {"source_count": len(rows), "count": len(manifest), "excluded_count": len(excluded),
            "benchmark_image_id_overlap_count": id_overlap_count,
            "benchmark_caption_overlap_count": caption_overlap_count,
            "metadata_sha256": sha(COCO_SUBSET)}


def prepare_ppft_data() -> dict:
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    info = api.dataset_info(PPFT_DATASET, revision=PPFT_REVISION)
    revision = info.sha
    if revision != PPFT_REVISION:
        raise RuntimeError(f"author PPFT dataset resolved to {revision}, expected pinned {PPFT_REVISION}")
    target = WORK / "data" / "gustavosta-sample"
    done = target / ".aqualora_source.json"
    if done.exists():
        old = json.loads(done.read_text(encoding="utf-8"))
        if old.get("revision") == revision:
            return old
        raise RuntimeError(f"author PPFT dataset revision changed from {old.get('revision')} to {revision}; use a new AQUALORA_WORK to preserve run identity")
    snapshot_download(repo_id=PPFT_DATASET, repo_type="dataset", revision=revision, local_dir=str(target),
                      token=os.environ.get("HF_TOKEN"), max_workers=8)
    archives = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".zip", ".tar", ".gz"})
    extracted = target / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    for path in archives:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                for member in zf.infolist():
                    dest = (extracted / member.filename).resolve()
                    if not dest.is_relative_to(extracted.resolve()):
                        raise ValueError(f"unsafe path in PPFT archive: {member.filename}")
                zf.extractall(extracted)
        elif path.name.lower().endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
            with tarfile.open(path, "r:*") as tf:
                root = extracted.resolve()
                for member in tf.getmembers():
                    dest = (extracted / member.name).resolve()
                    if not dest.is_relative_to(root) or member.issym() or member.islnk():
                        raise ValueError(f"unsafe path/link in PPFT archive: {member.name}")
                tf.extractall(extracted)
    metadata = [p for p in extracted.rglob("metadata.jsonl") if p.is_file()]
    if not metadata:
        raise RuntimeError(f"author PPFT dataset {PPFT_DATASET}@{revision} contained no extracted metadata.jsonl")
    valid = []
    for meta in metadata:
        rows = [json.loads(line) for line in meta.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or any("file_name" not in row or "text" not in row for row in rows):
            continue
        if any(not (meta.parent / row["file_name"]).is_file() for row in rows):
            continue
        valid.append((meta, rows))
    if len(valid) != 1:
        raise RuntimeError(f"expected one valid image/text pairing manifest in author PPFT dataset; found {len(valid)}")
    meta, rows = valid[0]
    prompt = json.loads(PROMPTS.read_text(encoding="utf-8"))
    benchmark_ids = {int(r["image_id"]) for split in ("train", "validation", "test") for r in prompt[split]}
    id_overlaps = sorted({int(Path(r["file_name"]).stem) for r in rows
                          if Path(r["file_name"]).stem.isdigit()} & benchmark_ids)
    benchmark_captions = {" ".join(r["text"].casefold().split()) for split in ("train", "validation", "test")
                          for r in prompt[split]}
    caption_overlaps = sorted({" ".join(r["text"].casefold().split()) for r in rows} & benchmark_captions)
    excluded = []
    filtered = []
    filtered_dir = target / "train_filtered"
    filtered_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        norm_caption = " ".join(row["text"].casefold().split())
        stem = Path(row["file_name"]).stem
        image_id = int(stem) if stem.isdigit() else None
        if image_id in id_overlaps or norm_caption in benchmark_captions:
            excluded.append({"file_name": row["file_name"], "image_id": image_id,
                             "caption": row["text"], "reason": "benchmark_id_or_caption_overlap"})
            continue
        shutil.copy2(meta.parent / row["file_name"], filtered_dir / row["file_name"])
        filtered.append({"file_name": row["file_name"], "caption": row["text"],
                         "sha256": sha(filtered_dir / row["file_name"])})
    filtered_metadata = filtered_dir / "metadata.jsonl"
    filtered_metadata.write_text("".join(json.dumps({"file_name": r["file_name"], "text": r["caption"]}) + "\n"
                                                for r in filtered), encoding="utf-8")
    result = {"repo_id": PPFT_DATASET, "revision": revision, "metadata": str(meta.relative_to(target)),
              "samples": len(rows), "used_samples": len(filtered), "id_overlap_count": len(id_overlaps),
              "caption_overlap_count": len(caption_overlaps), "excluded_samples": excluded,
              "image_dir": str(filtered_dir), "filtered_metadata_sha256": sha(filtered_metadata)}
    if not filtered:
        raise RuntimeError("all rows in the author PPFT dataset overlap benchmark IDs/captions")
    atomic_json(done, result)
    return result


def prepare_all() -> dict:
    prepare_prompts()
    author_stage1 = verify_author_stage1_candidate()
    stage1 = prepare_stage1_images()
    ppft = prepare_ppft_data()
    return {"prompts": load_and_validate_prompts(PROMPTS), "author_stage1_reuse": author_stage1,
            "stage1_coco": stage1, "ppft": ppft}


if __name__ == "__main__":
    print(json.dumps(prepare_all(), indent=2))
