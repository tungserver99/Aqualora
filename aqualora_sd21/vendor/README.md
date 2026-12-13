# Vendored sources

The upstream files below are snapshots taken on 2026-12-13. Their original nested `.git` metadata has been removed so the parent AquaLoRA project can track them as ordinary source files. `../protocol.py` records the immutable source URLs and commit IDs.

| Source | Commit | Included content |
|---|---|---|
| [Georgefwt/AquaLoRA](https://github.com/Georgefwt/AquaLoRA) | `62fb5cf186050dd4e3bce0bfe15068872fc57d62` | Full repository checkout |
| [ducthinhh1002/baseline](https://github.com/ducthinhh1002/baseline) | `6773aa73fd36c93df4be921e112a960bbe75b289` | Full repository checkout |
| [ducthinhh1002/Malicious_quantization](https://github.com/ducthinhh1002/Malicious_quantization) | `b43138075e6dbccf9fa6fc6ca95a0870aa203639` | Guide-requested student/harness paths; sparse checkout used to avoid unrelated historical assets and Windows path-length failures |

The vendored snapshots keep their original commit identities. AquaLoRA has focused compatibility/resume edits in `train/latent_wm_pretrain.py`, `train/ppft_train.py`, and `utils/lora_modules.py`; these are documented in `../IMPLEMENTATION_REPORT.md`. The other source snapshots are unchanged. Project orchestration and tests belong outside this directory.
