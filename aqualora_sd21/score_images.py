"""Score saved RGB images with the official AquaLoRA SecretDecoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from aqualora_sd21.audit import atomic_json
from aqualora_sd21.metrics import score_counts
from aqualora_sd21.protocol import MESSAGE_BITS, TARGET_FPRS


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    if len(key) != MESSAGE_BITS or any(c not in "01" for c in key):
        raise ValueError("key file must contain exactly 48 binary digits")
    return key


def score_folder(image_dir: Path, key: str, decoder_state: Path, split: str, source: str, output: Path,
                 batch_size: int = 8, checkpoint: Path | None = None) -> dict:
    import torch
    from torchvision.models import efficientnet_b1

    paths = sorted(image_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"no PNG images found in {image_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Match AquaLoRA's SecretDecoder EfficientNet-B1 architecture exactly.
    class SecretDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_size = MESSAGE_BITS
            self.model = efficientnet_b1(weights=None)
            self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features,
                                                        MESSAGE_BITS * 2, bias=True)

        def forward(self, value):
            value = torch.nn.functional.interpolate(value, size=(512, 512), mode="bilinear")
            return self.model(value).view(-1, self.output_size, 2)

    model = SecretDecoder()
    state = torch.load(decoder_state, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    expected = torch.tensor([int(c) for c in key], dtype=torch.long, device=device)
    manifest_path = image_dir / "image_hashes.json"
    id_map = {}
    if manifest_path.is_file():
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            id_map[item["file_name"]] = item.get("image_id", item["file_name"])
    checkpoint_hash = file_sha256(checkpoint) if checkpoint is not None and checkpoint.is_file() else ""
    scored = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            rows, tensors = [], []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as im:
                    rgb = im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
                    arr = np.asarray(rgb, dtype=np.uint8).astype(np.float32) / 127.5 - 1.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
                rows.append({"image_id": id_map.get(path.name, path.stem), "split": split, "source_model": source,
                             "image_sha256": file_sha256(path)})
            logits = model(torch.stack(tensors).to(device))
            bits = logits.view(-1, MESSAGE_BITS, 2).argmax(dim=-1)
            for row, prediction in zip(rows, bits):
                pred = prediction.cpu().tolist()
                k = sum(int(a == b) for a, b in zip(pred, expected.cpu().tolist()))
                row.update({"decoded_bits": "".join(map(str, pred)), "correct_bits": k,
                            "bit_accuracy": k / MESSAGE_BITS, "checkpoint_sha256": checkpoint_hash})
                scored.append(row)
    result = score_counts([r["correct_bits"] for r in scored], MESSAGE_BITS, TARGET_FPRS)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text("\n".join(json.dumps(r, sort_keys=True) for r in scored) + "\n", encoding="utf-8")
    temp.replace(output)
    report = {**result, "source": source, "split": split, "n_images": len(paths),
              "decoder_sha256": file_sha256(decoder_state), "scores_jsonl": str(output)}
    atomic_json(output.with_suffix(".summary.json"), report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_folder(args.image_dir, load_key(args.key), args.decoder, args.split,
                                  args.source, args.output, args.batch_size, args.checkpoint), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
