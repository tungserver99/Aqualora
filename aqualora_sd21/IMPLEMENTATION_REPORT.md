# AquaLoRA SD2.1 implementation report

## Project and sources

The standalone project is under `aqualora_sd21/`; it does not import SleeperMark. Upstream source snapshots are vendored under `vendor/upstream/` and pinned in `protocol.py`:

- AquaLoRA `62fb5cf186050dd4e3bce0bfe15068872fc57d62` (official trainer, model, conversion, evaluation and utilities).
- Baseline `6773aa73fd36c93df4be921e112a960bbe75b289` (unchanged prompts and protocol assets).
- Malicious_quantization `b43138075e6dbccf9fa6fc6ca95a0870aa203639` (guide-requested harness/source paths; sparse vendoring avoids unrelated historical weights and Windows path-length failures).

The PMLR paper page is available, but the linked PDF could not be opened by the configured web reader (internal error on the PDF URL). The implementation follows the guide's explicit paper/code audit points and the official pinned source. The paper reports AquaLoRA's white-box model protection goal; this project documents image-only student distillation as a separate adaptation benchmark, not a result claimed by the paper.

## Protocol decisions and patches

- Teacher and diffusion students use the exact SD2.1/base and student model revisions in `protocol.py`. Student matrix is SD1.4, SANA-0.6B, BK-SDM-Small and Janus-Pro-1B, with full FT and LoRA ranks 32/16/4, each at 12,500 optimizer steps.
- The baseline prompt JSON is preserved byte-for-byte and checked against SHA256 `5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2`; split counts/disjoint IDs and captions are validated. Stage 1 and PPFT manifests audit/exclude available ID and normalized-caption overlaps.
- The author's Stage 1 candidate is pinned to Hub revision `98688b2a1e762339593ee8fe96ed13762f06b732`, SHA256 `5afd156bed5a4450891966d6baf6a5cd55c5f0946dfcdabfacfefa22edc1a90b`. It is downloaded and verified for audit, then rejected for reuse: published provenance does not identify the training VAE revision/config/weight fingerprint, so compatibility with the SD2.1 VAE cannot be established. Stage 1 therefore trains against the pinned SD2.1 VAE. The author PPFT dataset is pinned to `a9f0ca01b5a9e8c624d45369e6ef78e1068c3da7` and its tar/zip archive is extracted with path/link checks.
- Official Stage 1 losses and epoch schedule are retained. The source's final PRVL coefficient is 1.5 although the paper describes 0.5; no silent change was made. The full-state resume patch persists optimizer/scheduler, RNG and sampler/order/cursor state and restores the absolute epoch/step. PPFT's load hook now restores mapper and decoder in addition to supported model weights; project identity and summary checks prevent accepting incomplete outputs.
- One shared runtime is pinned in `requirements.txt`: PyTorch 2.5.1 / torchvision 0.20.1, Diffusers 0.32.2, Transformers 4.44.2 and common teacher/student dependencies. The active Python 3.10-3.12 interpreter is used for every stage; the runner validates its pins and CUDA without creating environments or installing packages. Diffusers 0.32.2 retains AquaLoRA's deprecated legacy LoRA layer/loader API, but SD U-Nets construct ordinary PyTorch linear/convolution modules. The vendored trainer wraps only the official whitelist targets with parameter-preserving legacy-compatible layers, preserving official custom scaling and base parameter names.
- PPFT stays at rank 320, 48 bits, resolution 512, batch 12, 30 epochs and official cosine schedule. It uses the native SD2.1 scheduler prediction type and retains the official v-prediction conversion. The fixed key is seeded once with 210548; key-specific AquaLoRA conversion uses paper scale 1.05 and merge coefficient 1.0. A FP32 pre/post-fusion equivalence gate is implemented and blocks sampling unless it passes.
- Shared sampling uses DDIM 50, CFG 7.5 and `500000 + split-local index`. Clean teacher test uses matched prompts/seeds. Janus keeps its native generation path. Clean controls are separate from the 17 primary rows.
- Decoder scoring uses the official EfficientNet-B1 state and preprocessing, records per-image decoded bits/hash, and calculates both analytical thresholds from the same 48-bit scores. The inclusive rule `K >= t` fixes the official `calculate_fpr` / `simple_decode` off-by-one discrepancy. Main 1% threshold is 33 bits; nominal native `1e-6` threshold is 41 bits. Aggregation emits the requested long CSV, controls and ordered tables while preserving incomplete statuses.
- `.sh` contains only the Python invocation. Runtime downloads, checkpoints, data, credentials and logs are ignored by Git.

## Verification and limits

CPU logic tests and Python syntax/static checks are run with `D:\anaconda3\envs\topmost\python.exe`. `bash -n` could not run: the available `bash.exe` is the WSL launcher and reports that no Linux distribution is installed. No model training, GPU smoke test, checkpoint merge execution, or real data download is run on this GPU-less authoring machine. Thus library/runtime integration at GPU scale remains to be confirmed by the first server run; the pipeline fails fast and leaves stage logs/identity manifests if an upstream compatibility issue appears.

The default server pipeline requires Linux, the one active Python environment matching `requirements.txt` (Python 3.10-3.12), an NVIDIA driver compatible with the CUDA 12.1 Torch build, network access to the pinned Hub/Git/COCO assets, and 150 GiB free in `AQUALORA_WORK` by default. It does not create environments, install packages, or submit PBS jobs. Rerunning `bash aqualora_sd21/run.sh` resumes only artifacts whose protocol identity and hashes validate. A completed benchmark marker is written only after the expected 17 positive image sets and 5 clean controls each have 1,000 verified scores.
