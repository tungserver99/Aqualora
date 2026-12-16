"""Audited entry point for the AquaLoRA SD2.1 benchmark."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import shutil
import sys
import time
import traceback
try:
    import fcntl
except ImportError:
    fcntl = None
from pathlib import Path

from aqualora_sd21 import protocol
from aqualora_sd21.audit import atomic_json, load_and_validate_prompts
from aqualora_sd21.metrics import threshold_for_fpr
from aqualora_sd21.aggregate import assemble
from aqualora_sd21.environment import ensure_runtimes
from aqualora_sd21.process_env import child_environment


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT_WORK = ROOT / "work"
MIN_DISK_GB = float(os.environ.get("AQUALORA_MIN_DISK_GB", "150"))


def build_protocol() -> dict:
    return {
        "schema_version": 1,
        "runtime_requirements": protocol.SHARED_RUNTIME,
        "teacher": "sd21-base-512",
        "steps_per_student": protocol.STUDENT_STEPS,
        "student_seed": protocol.STUDENT_SEED,
        "teacher_generation": {"scheduler": "DDIM", "steps": 50, "guidance_scale": 7.5, "seed_base": protocol.TEACHER_IMAGE_SEED},
        "message_bits": protocol.MESSAGE_BITS,
        "watermark_scale": protocol.WATERMARK_SCALE,
        "target_fprs": list(protocol.TARGET_FPRS),
        "positive_rows_expected": protocol.POSITIVE_ROWS,
        "clean_controls_expected": len(protocol.NULL_CONTROLS),
        "students": {name: {"full": None, "r32": 32, "r16": 16, "r4": 4} for name in protocol.STUDENTS},
        "model_revisions": {name: {"repo": repo, "revision": revision} for name, (repo, revision) in protocol.MODELS.items()},
        "sources": protocol.SOURCES,
        "dataset_sources": {
            "coco_train2017": protocol.COCO_TRAIN_ARCHIVE,
            "aqualora_ppft": protocol.AUTHOR_PPFT_DATASET,
        },
    }


def run_preflight(work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    prompt_path = ROOT / "data" / "prompts.json"
    result = {
        "timestamp_unix": time.time(),
        "python": sys.version,
        "platform": sys.platform,
        "work": str(work.resolve()),
        "disk_free_bytes": shutil.disk_usage(work).free,
        "minimum_disk_free_bytes": int(MIN_DISK_GB * 2**30),
        "cuda_available": False,
        "cuda_device_count": 0,
        "prompt": None,
        "thresholds": {},
        "status": "preflight_only",
    }
    try:
        result["prompt"] = load_and_validate_prompts(prompt_path)
        for fpr in protocol.TARGET_FPRS:
            t, p = threshold_for_fpr(protocol.MESSAGE_BITS, fpr)
            result["thresholds"][str(fpr)] = {"bits": t, "nominal_fpr": p}
    except Exception as exc:
        result["status"] = "FAILED"
        result["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(work / "FAILED.json", {"stage": "preflight", **result})
        print(result["error"], file=sys.stderr)
        raise
    atomic_json(work / "resolved_protocol.json", build_protocol())
    atomic_json(work / "preflight.json", result)
    return result


def command(python: Path | str, args: list[str], stage: str, work: Path, cwd: Path = REPO) -> None:
    logs = work / "logs"; logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{stage}.log"
    env = child_environment()
    env["AQUALORA_WORK"] = str(work.resolve())
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [str(python), *args]
    header = f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {stage}\n$ " + " ".join(cmd) + "\n"
    print(header, end="", flush=True)
    with log.open("ab") as stream:
        stream.write(header.encode("utf-8"))
        stream.flush()
        process = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(8192)
            if not chunk:
                break
            stream.write(chunk)
            stream.flush()
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        returncode = process.wait()
    print(flush=True)
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)


def cuda_info(python: Path) -> dict:
    code = "import json,torch; print(json.dumps({'version':torch.__version__,'cuda':torch.cuda.is_available(),'count':torch.cuda.device_count(),'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"
    output = subprocess.run([str(python), "-c", code], check=True, capture_output=True, text=True,
                            env=child_environment())
    return json.loads(output.stdout.strip().splitlines()[-1])


def run_pipeline(work: Path) -> int:
    work.mkdir(parents=True, exist_ok=True)
    if sys.platform != "linux":
        raise RuntimeError("The experiment pipeline runs on Linux; this computer is for CPU logic checks only")
    if fcntl is None:
        raise RuntimeError("Linux advisory file locks are required for safe run-directory resume")
    lock = work / ".run.lock"
    lock_stream = lock.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_stream.close()
        raise RuntimeError(f"another process holds the run lock for {work}") from exc
    lock_stream.seek(0); lock_stream.truncate()
    lock_stream.write(json.dumps({"pid": os.getpid(), "started_unix": time.time()})); lock_stream.flush()
    stage = "environment"
    try:
        protocol_audit = run_preflight(work)
        if protocol_audit["disk_free_bytes"] < protocol_audit["minimum_disk_free_bytes"]:
            raise RuntimeError(f"need at least {MIN_DISK_GB:.0f} GiB free for model/data/cache outputs; found {protocol_audit['disk_free_bytes'] / 2**30:.1f} GiB")
        teacher_py, student_py = ensure_runtimes()
        runtime_info = cuda_info(teacher_py)
        if not runtime_info["cuda"]:
            raise RuntimeError(f"CUDA is required in the active shared runtime; runtime={runtime_info}")
        protocol_audit["runtime"] = runtime_info
        protocol_audit["status"] = "ready"
        atomic_json(work / "preflight.json", protocol_audit)
        stage = "data_assets"
        command(teacher_py, ["-m", "aqualora_sd21.data_assets"], stage, work)
        stage = "student_assets"
        command(student_py, [str(ROOT / "student" / "setup_assets.py")], stage, work)
        stage = "teacher_training"
        command(teacher_py, ["-m", "aqualora_sd21.teacher_pipeline", "train"], stage, work)
        stage = "teacher_generation"
        for split in ("train", "validation", "test"):
            command(teacher_py, ["-m", "aqualora_sd21.teacher_pipeline", "generate", "--split", split],
                    f"teacher_generate_{split}", work)
        command(teacher_py, ["-m", "aqualora_sd21.teacher_pipeline", "generate-clean"], "clean_teacher_generate", work)
        scores = work / "results" / "scores"; scores.mkdir(parents=True, exist_ok=True)
        key = work / "teacher" / "private" / "key.txt"
        decoder = work / "teacher" / "ppft" / "msgdecoder.pt"
        def score_images(image_dir: Path, name: str, source: str, checkpoint: Path, python: Path = teacher_py) -> None:
            command(python, ["-m", "aqualora_sd21.score_images", str(image_dir), "--key", str(key),
                             "--decoder", str(decoder), "--split", "test", "--source", source,
                             "--output", str(scores / f"{name}.jsonl"), "--checkpoint", str(checkpoint)],
                    f"score_{name}", work)
        stage = "teacher_scoring"
        score_images(work / "data" / "distillation" / "test", "teacher", "aqualora_sd21_merged_teacher",
                     work / "teacher" / "merged" / ".aqualora_merge.json")
        score_images(work / "teacher" / "clean_test", "teacher_sd21_clean", "sd21_clean_control",
                     work / "models" / "sd21_teacher" / ".aqualora_revision.json")
        teacher_stage1 = json.loads((work / "teacher" / "stage1" / "training_summary.json").read_text())
        teacher_ppft = json.loads((work / "teacher" / "ppft" / "training_summary.json").read_text())
        stages = {"teacher": {"stage1": teacher_stage1["optimizer_steps"],
                               "ppft": teacher_ppft["global_optimizer_steps"],
                               "total": teacher_stage1["optimizer_steps"] + teacher_ppft["global_optimizer_steps"]}}
        for student in protocol.STUDENTS:
            stage = f"student_{student}_cache"
            if student == "janus":
                command(student_py, [str(ROOT / "student" / "janus_student.py"), "tokenize"], stage, work)
                command(student_py, [str(ROOT / "student" / "janus_student.py"), "generate", "base"],
                        f"student_{student}_clean_generate", work)
                base_dir = work / "runs" / student / "base" / "images"
            else:
                command(student_py, [str(ROOT / "student" / "diffusion_student.py"), "cache", student], stage, work)
                command(student_py, [str(ROOT / "student" / "diffusion_student.py"), "generate", student, "base"],
                        f"student_{student}_clean_generate", work)
                base_dir = work / "runs" / student / "base" / "images"
            score_images(base_dir, f"{student}_clean", f"{student}_clean_base",
                         work / "models" / {"sd14": "sd14", "sana": "sana_600m", "bksdm": "bk_sdm_small", "janus": "janus_pro_1b"}[student] / ".aqualora_revision.json", student_py)
            for mode in ("full", "r32", "r16", "r4"):
                stage = f"student_{student}_{mode}_training"
                script = "janus_student.py" if student == "janus" else "diffusion_student.py"
                args = [str(ROOT / "student" / script), "train", mode] if student == "janus" else [str(ROOT / "student" / script), "train", student, mode]
                command(student_py, args, stage, work)
                if student == "janus":
                    genargs = [str(ROOT / "student" / script), "generate", mode]
                else:
                    genargs = [str(ROOT / "student" / script), "generate", student, mode]
                command(student_py, genargs, f"student_{student}_{mode}_generation", work)
                positive = work / "runs" / student / mode / "images"
                score_images(positive, f"{student}_{mode}", f"{student}_{mode}",
                             work / "runs" / student / mode / "trained.json", student_py)
                trained = json.loads((work / "runs" / student / mode / "trained.json").read_text())
                stages[f"{student}_{mode}"] = {"optimizer_steps": trained.get("steps"), "status": "complete"}
        stage = "aggregate"
        summary = assemble(scores, work / "results", stages)
        if not summary["overall_complete"]:
            atomic_json(work / "FAILED.json", {"stage": stage, "reason": "one or more required score sets are incomplete", "summary": summary})
            return 4
        atomic_json(work / "RUN_COMPLETE.json", {"status": "complete", "summary": summary,
                    "protocol": str(work / "resolved_protocol.json"), "finished_unix": time.time()})
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        atomic_json(work / "FAILED.json", {"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(), "log_dir": str(work / "logs"), "timestamp_unix": time.time()})
        print(f"FAILED at {stage}: {exc}", file=sys.stderr)
        raise
    finally:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        lock_stream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(os.environ.get("AQUALORA_WORK", DEFAULT_WORK)))
    parser.add_argument("--preflight-only", action="store_true", help="validate local protocol inputs and report runtime resources")
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps(run_preflight(args.work), indent=2))
        return 0
    return run_pipeline(args.work)


if __name__ == "__main__":
    raise SystemExit(main())
