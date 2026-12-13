# AquaLoRA SD2.1 benchmark

This independent project evaluates the official AquaLoRA watermark teacher on SD2.1 and transfers its image-only outputs into the fixed 16 student configurations described in the project guide.

## Run on a Linux GPU server

From the repository root, run:

```bash
bash aqualora_sd21/run.sh
```

The shell file contains only the Python entrypoint. Python environments are managed outside this repository: AquaLoRA's legacy API and current student harness need separate package pins. Provision a teacher environment (Python 3.10 or 3.11, Torch 2.0.1 / torchvision 0.15.2 with CUDA 11.8) and a student environment (Torch 2.5.1 / torchvision 0.20.1 with CUDA 12.1), install the matching `requirements-teacher.txt` and `requirements-student.txt`, then point the runner at their Python executables:

```bash
export AQUALORA_TEACHER_PYTHON=/path/to/aqualora-teacher/bin/python
```

The student runtime defaults to the currently active Python; set `AQUALORA_STUDENT_PYTHON` only when it is elsewhere. The runner validates all pinned packages and CUDA, but does not create environments or install packages. It then downloads pinned models and author data, runs all stages in order, resumes verified artifacts after interruption, and writes results as they complete. It never submits a PBS job.

The node needs a working NVIDIA driver compatible with CUDA 11.8 and CUDA 12.1 PyTorch wheels, at least 150 GiB free in the work filesystem by default, network access to the pinned Git/Hugging Face/COCO sources, and a valid Hugging Face token only for gated assets. `HF_TOKEN`, `AQUALORA_WORK`, `COCO2017_TRAIN`, and `AQUALORA_MIN_DISK_GB` are optional environment variables. `AQUALORA_TEACHER_PYTHON` must point to the external teacher runtime; the student runtime defaults to the active Python unless `AQUALORA_STUDENT_PYTHON` is set. Install the CUDA-enabled Torch wheels in those environments; do not use CPU-only wheels.

The fixed prompt file is `data/prompts.json`; its SHA256 is checked before running. COCO Stage 1 uses only the official AquaLoRA metadata subset and records image/caption exclusions. PPFT uses the author dataset and records its immutable Hub commit. The project keeps downloaded model weights, datasets, checkpoints, PNGs, and logs under the ignored work directory.

## Outputs

`work/results/scores/` contains raw per-image decoded bits, bit counts, and image hashes. `summary_long.csv`, `clean_controls.csv`, and the three ordered main tables are written under `work/results/`. `RUN_COMPLETE.json` is written only after all 17 positive and 5 negative-control sets have the required image counts and verified image hashes. Failures write `FAILED.json` and retain completed artifacts.

CPU logic checks can be run with `python -m unittest aqualora_sd21.tests.test_metrics -v`. No training or GPU smoke should be run on the code-authoring computer.
