# AquaLoRA SD2.1 benchmark

This independent project evaluates the official AquaLoRA watermark teacher on SD2.1 and transfers its image-only outputs into the fixed 16 student configurations described in the project guide.

## Run on a Linux GPU server

From the repository root, run:

```bash
bash aqualora_sd21/run.sh
```

The shell file contains only the Python entrypoint. The Python runner checks available space and CUDA, creates separate pinned teacher/student environments under `AQUALORA_WORK` (default `aqualora_sd21/work`), downloads pinned models and author data, runs all stages in order, resumes verified artifacts after interruption, and writes results as they complete. It never submits a PBS job.

The node needs a working NVIDIA driver compatible with CUDA 11.8 and CUDA 12.1 PyTorch wheels, at least 150 GiB free in the work filesystem by default, network access to the pinned Git/Hugging Face/COCO sources, and a valid Hugging Face token only for gated assets. `HF_TOKEN`, `AQUALORA_WORK`, `COCO2017_TRAIN`, and `AQUALORA_MIN_DISK_GB` are optional environment variables. The default PyTorch wheels target CUDA-enabled Linux, not CPU-only installation.

The fixed prompt file is `data/prompts.json`; its SHA256 is checked before running. COCO Stage 1 uses only the official AquaLoRA metadata subset and records image/caption exclusions. PPFT uses the author dataset and records its immutable Hub commit. The project keeps downloaded model weights, datasets, checkpoints, PNGs, and logs under the ignored work directory.

## Outputs

`work/results/scores/` contains raw per-image decoded bits, bit counts, and image hashes. `summary_long.csv`, `clean_controls.csv`, and the three ordered main tables are written under `work/results/`. `RUN_COMPLETE.json` is written only after all 17 positive and 5 negative-control sets have the required image counts and verified image hashes. Failures write `FAILED.json` and retain completed artifacts.

CPU logic checks can be run with `python -m unittest aqualora_sd21.tests.test_metrics -v`. No training or GPU smoke should be run on the code-authoring computer.
