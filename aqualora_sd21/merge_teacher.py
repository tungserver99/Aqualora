"""Load, fuse, and numerically verify the author-created fixed-key AquaLoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from aqualora_sd21.audit import atomic_json


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def merge(base: Path, lora: Path, output: Path, device: str = "cuda") -> dict:
    weight_file = lora / "pytorch_lora_weights.safetensors"
    if not weight_file.is_file():
        raise FileNotFoundError(weight_file)
    output.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(str(base), torch_dtype=torch.float32,
                                                   safety_checker=None, local_files_only=True).to(device)
    pipe.load_lora_weights(str(lora), weight_name=weight_file.name, adapter_name="aqualora_fixed_key")
    pipe.set_adapters(["aqualora_fixed_key"], adapter_weights=[1.0])
    pipe.unet.eval()
    prompt_embeds, _ = pipe.encode_prompt(["a studio photograph of a blue ceramic cup"], device=device,
                                          num_images_per_prompt=1, do_classifier_free_guidance=False)
    generator = torch.Generator(device=device).manual_seed(91731)
    sample = torch.randn((1, 4, 64, 64), generator=generator, device=device, dtype=torch.float32)
    timestep = torch.tensor([321], device=device, dtype=torch.long)
    with torch.inference_mode():
        clean = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds,
                          cross_attention_kwargs={"scale": 0.0}).sample.float()
        active = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds,
                           cross_attention_kwargs={"scale": 1.0}).sample.float()
    if not torch.isfinite(active).all() or torch.equal(clean, active):
        raise RuntimeError("key-specific LoRA did not make a finite, nonzero UNet output change")
    pipe.fuse_lora(lora_scale=1.0, safe_fusing=True)
    with torch.inference_mode():
        fused = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds).sample.float()
    delta = active - fused
    max_error = float(delta.abs().max().item())
    rms_error = float(delta.square().mean().sqrt().item())
    if not torch.isfinite(fused).all() or max_error > 2e-4:
        raise RuntimeError(f"fused AquaLoRA UNet fails output equivalence (max={max_error:.6g}, rms={rms_error:.6g})")
    pipe.save_pretrained(str(output), safe_serialization=True)
    manifest = {"status": "verified", "base_model": str(base), "lora_sha256": digest(weight_file),
                "key_scale": 1.05, "fuse_coefficient": 1.0, "equivalence_max_abs_error": max_error,
                "equivalence_rms_error": rms_error, "equivalence_dtype": "float32",
                "sample_seed": 91731, "prompt": "a studio photograph of a blue ceramic cup",
                "timesteps": 321}
    atomic_json(output / ".aqualora_merge.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(merge(args.base, args.lora, args.output, args.device), indent=2))


if __name__ == "__main__":
    main()
