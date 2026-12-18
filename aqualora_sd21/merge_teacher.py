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


def verify_fusion(clean: torch.Tensor, active: torch.Tensor, fused: torch.Tensor) -> dict:
    """Check FP32 fusion against both absolute error and the watermark signal."""
    if not all(torch.isfinite(t).all().item() for t in (clean, active, fused)):
        raise RuntimeError("non-finite UNet output during AquaLoRA fusion verification")
    signal = active.float() - clean.float()
    error = active.float() - fused.float()
    signal_rms = float(signal.square().mean().sqrt().item())
    max_error = float(error.abs().max().item())
    rms_error = float(error.square().mean().sqrt().item())
    relative_error = rms_error / signal_rms if signal_rms > 0 else float("inf")
    if max_error > 1e-3 or rms_error > 1e-4 or relative_error > 0.01:
        raise RuntimeError(
            f"fused AquaLoRA UNet fails output equivalence (max={max_error:.6g}, "
            f"rms={rms_error:.6g}, watermark_rms={signal_rms:.6g}, relative={relative_error:.6g})"
        )
    return {"equivalence_max_abs_error": max_error, "equivalence_rms_error": rms_error,
            "watermark_rms": signal_rms, "equivalence_relative_rms_error": relative_error}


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
    # Separate adapter matmuls and fused weights accumulate FP32 rounding differently.
    # Disable reduced-precision CUDA matmuls during the comparison.
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            clean = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds,
                              cross_attention_kwargs={"scale": 0.0}).sample.float()
            active = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds,
                               cross_attention_kwargs={"scale": 1.0}).sample.float()
            pipe.fuse_lora(lora_scale=1.0, safe_fusing=True)
            # Save a standalone pipeline with the fused weights.
            pipe.unload_lora_weights()
            fused = pipe.unet(sample, timestep, encoder_hidden_states=prompt_embeds).sample.float()
        verification = verify_fusion(clean, active, fused)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    pipe.save_pretrained(str(output), safe_serialization=True)
    manifest = {"status": "verified", "base_model": str(base), "lora_sha256": digest(weight_file),
                "key_scale": 1.05, "fuse_coefficient": 1.0, **verification, "equivalence_dtype": "float32",
                "equivalence_max_abs_limit": 1e-3, "equivalence_rms_limit": 1e-4,
                "equivalence_relative_rms_limit": 0.01, "tf32_during_verification": False,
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
