"""Teacher data, training, key materialization, merge verification and sampling."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from aqualora_sd21.audit import atomic_json, load_and_validate_prompts
from aqualora_sd21.data_assets import DATA, PROMPTS, WORK, prepare_all
from aqualora_sd21.protocol import MODELS, WATERMARK_SCALE
from aqualora_sd21.process_env import child_environment

ROOT = Path(__file__).resolve().parent
TEACHER_REPO, TEACHER_REVISION = MODELS["teacher_sd21"]
UPSTREAM = ROOT / "vendor" / "upstream" / "AquaLoRA"
TRAIN = UPSTREAM / "train"
TEACHER = WORK / "teacher"
MODEL_DIR = WORK / "models" / "sd21_teacher"
LEGACY_PPFT_TRAINER_SHA256S = (
    "05dcf080ed55c18c3661a0bd442dd34afb93d3c2f296c0a1e2a49cdf536d45a1",
    "24d332e8808e4b4eb4b2e30d4b654c5ad2847617b3ec6a776c13058ebfcf48cf",
    "e56835a50d97e00bf8d32c095eebacd58fcb7b94e404ad2cabb2f13b814715f5",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def python_for() -> str:
    """All subprocess stages intentionally share the active project interpreter."""
    return sys.executable


def download_teacher() -> None:
    from huggingface_hub import snapshot_download
    marker = MODEL_DIR / ".aqualora_revision.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get("revision") == TEACHER_REVISION:
            return
        raise RuntimeError(f"local teacher model revision {old.get('revision')} differs from pinned {TEACHER_REVISION}; use a new work directory")
    snapshot_download(repo_id=TEACHER_REPO, revision=TEACHER_REVISION, local_dir=str(MODEL_DIR),
                      token=os.environ.get("HF_TOKEN"), max_workers=8)
    atomic_json(marker, {"repo_id": TEACHER_REPO, "revision": TEACHER_REVISION})


def run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, env=child_environment())


def migrate_uncheckpointed_ppft_identity(path: Path, identity: dict, identity_hash: str) -> bool:
    """Migrate known compatibility changes only when no PPFT checkpoint exists."""
    old = json.loads(path.read_text(encoding="utf-8"))
    old_identity = old.get("identity", {})
    old_trainer = old_identity.get("trainer_sha256")
    if old_trainer not in LEGACY_PPFT_TRAINER_SHA256S:
        return False
    previous = {**identity, "trainer_sha256": old_trainer}
    previous_hash = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
    def allowed_artifact(item):
        if item == path:
            return True
        if item.name != "logs" or not item.is_dir() or item.is_symlink():
            return False
        # Accelerate's TensorBoardTracker writes both event files and hparams.yml.
        return all(not child.is_symlink() and (
            child.is_dir() or child.name.startswith("events.out.tfevents.") or child.name == "hparams.yml"
        ) for child in item.rglob("*"))

    if (old.get("identity") != previous or old.get("identity_sha256") != previous_hash
            or not all(allowed_artifact(item) for item in path.parent.iterdir())):
        return False
    atomic_json(path, {"identity": identity, "identity_sha256": identity_hash,
                       "previous_identity_sha256": previous_hash,
                       "migration": "PPFT compatibility change with no saved training checkpoint"})
    return True


def describe_ppft_identity_mismatch(path: Path, identity: dict) -> str:
    """Report differences without modifying existing training artifacts."""
    old = json.loads(path.read_text(encoding="utf-8"))
    previous = old.get("identity", {})
    differences = [f"{key}: {previous.get(key)!r} -> {identity.get(key)!r}"
                   for key in sorted(previous.keys() | identity.keys())
                   if previous.get(key) != identity.get(key)]
    artifacts = []
    for item in path.parent.iterdir():
        if item == path:
            continue
        if item.name == "logs" and item.is_dir() and not item.is_symlink():
            artifacts.extend(str(child.relative_to(path.parent)) for child in item.rglob("*")
                             if child.is_symlink() or (not child.is_dir() and
                             not child.name.startswith("events.out.tfevents.") and child.name != "hparams.yml"))
        else:
            artifacts.append(item.name)
    return (f"previous trainer={previous.get('trainer_sha256')}; "
            f"known legacy trainer={previous.get('trainer_sha256') in LEGACY_PPFT_TRAINER_SHA256S}; "
            f"changed fields={differences}; other artifacts={artifacts[:20]}; "
            f"stored identity hash={old.get('identity_sha256')}")


def train_stage1() -> None:
    out = TEACHER / "stage1"
    final = out / "checkpoints" / "state_dict_39.pth"
    compatible = out / "pretrained_latentwm.pth"
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    dataset_manifest = DATA / "stage1_coco" / "train" / "subset_manifest.json"
    if not dataset_manifest.is_file(): raise FileNotFoundError(dataset_manifest)
    dataset_info = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    image_count = int(dataset_info["count"])
    if image_count < 5: raise RuntimeError(f"Stage 1 usable COCO subset too small: {image_count}")
    steps = 40 * (image_count // 5)
    vae_dir = MODEL_DIR / "vae"
    vae_config = vae_dir / "config.json"
    vae_weights = sorted(p for p in vae_dir.glob("diffusion_pytorch_model*") if p.suffix in {".bin", ".safetensors"})
    if not vae_config.is_file() or not vae_weights:
        raise RuntimeError(f"pinned SD2.1 snapshot lacks VAE config or weights under {vae_dir}")
    vae_provenance = {"config_sha256": sha(vae_config),
                      "weight_files": {p.name: sha(p) for p in vae_weights}}
    identity = {"model_repo": TEACHER_REPO, "model_revision": TEACHER_REVISION,
                "vae_provenance": vae_provenance,
                "stage1_subset_manifest_sha256": sha(dataset_manifest), "stage1_source_count": dataset_info["source_count"],
                "stage1_used_count": image_count, "stage1_excluded_count": dataset_info["excluded_count"],
                "epochs": 40, "batch_size": 5, "optimizer_steps": steps, "seed": 0,
                "trainer_sha256": sha(TRAIN / "latent_wm_pretrain.py")}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    summary_path = out / "training_summary.json"
    if final.is_file():
        if not summary_path.is_file() or json.loads(summary_path.read_text()).get("identity_sha256") != identity_hash:
            raise RuntimeError("Stage 1 fixed checkpoint exists without matching protocol identity")
        summary = json.loads(summary_path.read_text())
        if sha(final) != summary.get("checkpoint_sha256"):
            raise RuntimeError("Stage 1 final checkpoint hash differs from its committed summary")
        if not compatible.is_file() or sha(compatible) != sha(final):
            temp = compatible.with_suffix(".partial.pth"); temp.write_bytes(final.read_bytes()); temp.replace(compatible)
        return
    latest = out / "checkpoints" / "latest_state.pth"
    args = [python_for(), str(TRAIN / "latent_wm_pretrain.py"),
            "--pretrained_model_name_or_path", str(MODEL_DIR), "--epochs", "40", "--batch_size", "5",
            "--bit_num", "48", "--dataset", str(DATA / "stage1_coco" / "train"), "--output_dir", str(out),
            "--lr", "0.001", "--seed", "0", "--run_identity", identity_hash]
    if latest.is_file():
        args.extend(["--resume_from_ckpt", str(latest)])
    run(args, TRAIN)
    if not final.is_file():
        raise RuntimeError("Stage 1 did not produce the fixed epoch-40 state_dict_39.pth")
    temp = compatible.with_suffix(".partial.pth"); temp.write_bytes(final.read_bytes()); temp.replace(compatible)
    atomic_json(summary_path, {**identity, "identity_sha256": identity_hash,
                "images": image_count, "checkpoint_epoch_index": 39,
                "checkpoint_sha256": sha(final), "resume_state_sha256": sha(out / "checkpoints" / "latest_state.pth")})


def train_ppft() -> None:
    out = TEACHER / "ppft"
    final = out / "pytorch_lora_weights.safetensors"
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "training_summary.json"
    ppft_manifest = json.loads((WORK / "data" / "gustavosta-sample" / ".aqualora_source.json").read_text())
    stage1 = TEACHER / "stage1" / "training_summary.json"
    identity = {"model_repo": TEACHER_REPO, "model_revision": TEACHER_REVISION,
                "ppft_dataset_revision": ppft_manifest["revision"], "ppft_filtered_metadata_sha256": ppft_manifest["filtered_metadata_sha256"],
                "stage1_identity_sha256": json.loads(stage1.read_text())["identity_sha256"],
                "rank": 320, "message_bits": 48, "resolution": 512, "batch_size": 12,
                "epochs": 30, "learning_rate": 1e-4, "seed": 2048,
                "trainer_sha256": sha(TRAIN / "ppft_train.py")}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = out / "protocol_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()).get("identity_sha256") != identity_hash:
        if not migrate_uncheckpointed_ppft_identity(identity_path, identity, identity_hash):
            raise RuntimeError("PPFT output identity differs from current model/data/config; "
                               + describe_ppft_identity_mismatch(identity_path, identity))
    if final.is_file():
        if not summary_path.is_file():
            raise RuntimeError("PPFT output exists without matching protocol identity and step summary")
        summary = json.loads(summary_path.read_text())
        if summary.get("identity_sha256", summary.get("protocol_identity_sha256")) != identity_hash:
            raise RuntimeError("PPFT output exists without matching protocol identity and step summary")
        summary["identity"] = identity
        summary["identity_sha256"] = identity_hash
        for artifact in (final, out / "mapper.pt", out / "msgdecoder.pt"):
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise RuntimeError(f"PPFT completed summary but required artifact is missing: {artifact}")
            summary[artifact.name + "_sha256"] = sha(artifact)
        atomic_json(summary_path, summary)
        return
    if not identity_path.exists():
        atomic_json(identity_path, {"identity": identity, "identity_sha256": identity_hash})
    os.environ["AQUALORA_RUN_IDENTITY"] = identity_hash
    if final.is_file() and not summary_path.is_file():
        raise RuntimeError("PPFT output exists without a verified step summary; refusing to assume it is complete")
    train_dir = Path(ppft_manifest["image_dir"])
    run([python_for(), "-m", "accelerate.commands.launch", "--config_file", str(ROOT / "accelerate_single.yaml"),
         "--num_processes=1", "--gpu_ids=all", "--mixed_precision=fp16",
         str(TRAIN / "ppft_train.py"), "--pretrained_model_name_or_path", str(MODEL_DIR),
         "--revision", TEACHER_REVISION, "--train_data_dir", str(train_dir), "--caption_column", "text",
         "--resolution=512", "--dataloader_num_workers=0", "--train_batch_size=12", "--num_train_epochs=30",
         "--checkpointing_steps=1000", "--checkpoints_total_limit=2", "--learning_rate=1e-4",
         "--lr_scheduler=cosine_with_restarts", "--lr_warmup_steps=0", "--lr_end=0.01", "--seed=2048",
         "--output_dir", str(out), "--start_from_pretrain", str(TEACHER / "stage1" / "pretrained_latentwm.pth"),
         "--validation_prompt=A portrait of a young white woman, masterpiece", "--validation_epochs=1",
         "--rank=320", "--msg_bits=48", "--resume_from_checkpoint=latest"], TRAIN)
    for path in (final, out / "mapper.pt", out / "msgdecoder.pt"):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"PPFT failed to produce required artifact {path}")
    if not summary_path.is_file():
        raise RuntimeError("PPFT trainer exited without its optimizer-step summary")
    summary = json.loads(summary_path.read_text())
    summary["identity"] = identity
    summary["identity_sha256"] = identity_hash
    for artifact in (final, out / "mapper.pt", out / "msgdecoder.pt"):
        summary[artifact.name + "_sha256"] = sha(artifact)
    atomic_json(summary_path, summary)


def fixed_key() -> tuple[str, Path]:
    path = TEACHER / "private" / "key.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        key = path.read_text().strip()
    else:
        rng = random.Random(210548)
        key = "".join(str(rng.getrandbits(1)) for _ in range(48))
        tmp = path.with_suffix(".tmp"); tmp.write_text(key + "\n"); tmp.replace(path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    if len(key) != 48 or set(key) - {"0", "1"}:
        raise ValueError("fixed teacher key is malformed")
    atomic_json(path.with_suffix(".json"), {"seed": 210548, "sha256": hashlib.sha256(key.encode()).hexdigest()})
    return key, path


def materialize_and_merge() -> Path:
    key, _ = fixed_key()
    key_dir = TEACHER / "ppft" / key
    key_lora = key_dir / "pytorch_lora_weights.safetensors"
    if not key_lora.exists():
        run([python_for(), str(UPSTREAM / "scripts" / "create_wm_lora.py"),
             "--train_folder", str(TEACHER / "ppft"), "--scale", str(WATERMARK_SCALE), "--msg_bits", "48", "--hidinfo", key], UPSTREAM / "scripts")
    merged = TEACHER / "merged"
    ready = merged / ".aqualora_merge.json"
    if ready.exists():
        return merged
    run([python_for(), "-m", "aqualora_sd21.merge_teacher", "--base", str(MODEL_DIR),
         "--lora", str(key_dir), "--output", str(merged)], ROOT.parent)
    return merged


def generate_split(model_path: Path, split: str, output: Path, seed_base: int, lora: Path | None = None) -> None:
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image

    prompt_data = json.loads((DATA / "distillation" / "assets" / "prompts.json").read_text(encoding="utf-8"))
    prompt_hash = sha(DATA / "distillation" / "assets" / "prompts.json")
    rows = prompt_data[split]
    source_marker = model_path / (".aqualora_merge.json" if (model_path / ".aqualora_merge.json").is_file()
                                  else ".aqualora_revision.json")
    if not source_marker.is_file():
        raise RuntimeError(f"model lacks a pinned source/merge manifest: {source_marker}")
    source_hash = sha(source_marker)
    split_name = "val" if split == "validation" else split
    output.mkdir(parents=True, exist_ok=True)
    identity = {"source_manifest_sha256": source_hash, "prompt_sha256": prompt_hash,
                "split": split, "seed_base": seed_base, "height": 512, "width": 512,
                "scheduler": "DDIM", "inference_steps": 50, "guidance_scale": 7.5,
                "image_count": len(rows)}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = output / ".generation_identity.json"
    progress_path = output / ".generation_progress.jsonl"
    if identity_path.exists():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing.get("identity_sha256") != identity_hash:
            raise RuntimeError(f"generation identity mismatch at {output}; refusing to reuse/overwrite existing images")
    else:
        if any(output.glob("sample_*.png")):
            raise RuntimeError(f"unmanifested images already exist at {output}; refusing to trust them")
        atomic_json(identity_path, {"identity": identity, "identity_sha256": identity_hash, "status": "in_progress"})
    verified: dict[int, str] = {}
    if progress_path.exists():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item.get("identity_sha256") == identity_hash:
                    verified[int(item["index"])] = item["sha256"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    device = "cuda"
    pipe = StableDiffusionPipeline.from_pretrained(str(model_path), torch_dtype=torch.float16,
                                                   safety_checker=None, local_files_only=True).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    for i, row in enumerate(rows):
        target = output / f"sample_{i:06d}.png"
        if target.is_file() and i in verified:
            try:
                with Image.open(target) as im:
                    im.verify()
                if sha(target) == verified[i]:
                    continue
            except Exception:
                pass
        target.unlink(missing_ok=True)
        generator = torch.Generator(device=device).manual_seed(seed_base + i)
        with torch.inference_mode():
            image = pipe(row["text"], height=512, width=512, num_inference_steps=50,
                         guidance_scale=7.5, generator=generator).images[0].convert("RGB")
        tmp = target.with_suffix(".partial.png"); image.save(tmp, format="PNG"); tmp.replace(target)
        image_hash = sha(target)
        with progress_path.open("a", encoding="utf-8") as progress:
            progress.write(json.dumps({"identity_sha256": identity_hash, "index": i,
                                       "image_id": row["image_id"], "file_name": target.name,
                                       "sha256": image_hash}) + "\n")
            progress.flush()
        verified[i] = image_hash
        if i % 100 == 0:
            print(f"{split} {i + 1}/{len(rows)}", flush=True)
    manifest = [{"image_id": r["image_id"], "caption_id": r["caption_id"], "text": r["text"],
                 "file_name": f"sample_{i:06d}.png", "sha256": sha(output / f"sample_{i:06d}.png")}
                for i, r in enumerate(rows)]
    atomic_json(output / "image_hashes.json", manifest)
    atomic_json(identity_path, {"identity": identity, "identity_sha256": identity_hash,
                                "status": "complete", "manifest_sha256": sha(output / "image_hashes.json")})
    del pipe
    torch.cuda.empty_cache()


def prepare_teacher() -> dict:
    load_and_validate_prompts(PROMPTS)
    prepare_all()
    download_teacher()
    train_stage1()
    train_ppft()
    merged = materialize_and_merge()
    return {"merged": str(merged), "key_sha256": hashlib.sha256(fixed_key()[0].encode()).hexdigest()}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "generate", "generate-clean"))
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    args = parser.parse_args()
    if args.stage == "train":
        print(json.dumps(prepare_teacher(), indent=2))
        return
    if args.stage == "generate":
        model = TEACHER / "merged"
        if not (model / ".aqualora_merge.json").is_file():
            raise RuntimeError("merged AquaLoRA teacher has not passed equivalence validation")
        split = args.split
        target_split = "val" if split == "validation" else split
        generate_split(model, split, DATA / "distillation" / target_split, 500000)
    else:
        if args.split != "test":
            raise ValueError("clean negative-control sampling is defined only for the benchmark test prompts")
        generate_split(MODEL_DIR, "test", TEACHER / "clean_test", 500000)


if __name__ == "__main__":
    main()
