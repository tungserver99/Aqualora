"""Preserve Diffusers' legacy LoRA target modules on newer Diffusers UNets."""

from __future__ import annotations

import types
from contextvars import ContextVar
import torch
from torch import nn

_ACTIVE_LEGACY_LORA_SCALE = ContextVar("aqualora_legacy_lora_scale", default=None)


def wrap_legacy_target(module, legacy_conv_cls, legacy_linear_cls):
    """Wrap a plain Linear/Conv2d without changing its base parameters or state keys."""
    if isinstance(module, (legacy_conv_cls, legacy_linear_cls)):
        return module
    if isinstance(module, nn.Conv2d):
        wrapped = legacy_conv_cls(
            module.in_channels, module.out_channels, module.kernel_size, module.stride,
            module.padding, module.dilation, module.groups, module.bias is not None,
            module.padding_mode, device=module.weight.device, dtype=module.weight.dtype,
        )
    elif isinstance(module, nn.Linear):
        wrapped = legacy_linear_cls(
            module.in_features, module.out_features, module.bias is not None,
            device=module.weight.device, dtype=module.weight.dtype,
        )
    else:
        raise TypeError(f"AquaLoRA whitelist module must be Linear/Conv2d, got {type(module).__name__}")
    wrapped.weight = module.weight
    wrapped.bias = module.bias
    wrapped.train(module.training)
    return wrapped


def wrap_legacy_target_at_path(root, key, legacy_conv_cls, legacy_linear_cls):
    """Wrap a named UNet target in place while preserving its pretrained parameters."""
    parts = key.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    name = parts[-1]
    module = getattr(parent, name)
    wrapped = wrap_legacy_target(module, legacy_conv_cls, legacy_linear_cls)
    if wrapped is not module:
        setattr(parent, name, wrapped)
    return wrapped


def legacy_scale_for(module, fallback=1.0):
    """Read per-call AquaLoRA scale, retained on the module for checkpoint recompute."""
    return getattr(module, "_aqualora_lora_scale", fallback)


def watermark_pipeline_kwargs(scale, num_images_per_prompt=1, classifier_free_guidance=True):
    """Pass per-image watermark scales to the UNet without scaling the text encoder."""
    if not isinstance(scale, torch.Tensor) or scale.ndim != 2:
        raise ValueError("watermark scale must have shape [batch, rank]")
    if num_images_per_prompt < 1:
        raise ValueError("num_images_per_prompt must be positive")
    scale = scale.repeat_interleave(num_images_per_prompt, dim=0)
    if classifier_free_guidance:
        scale = torch.cat((scale, scale), dim=0)
    return {"cross_attention_kwargs": {"aqualora_scale": scale}}


def install_legacy_scale_forward(unet):
    """Keep vector watermark scales out of Diffusers' scalar/PEFT scale handling.

    Diffusers 0.32 pops ``scale`` from cross_attention_kwargs and applies it as a
    scalar PEFT multiplier. AquaLoRA instead needs the [batch, rank] tensor in
    its legacy adapter forwards. The per-module tensor is retained after forward
    because gradient checkpointing recomputes these layers during backward. A
    scoped checkpoint shim adds the scale tensor as an explicit checkpoint input
    so gradients continue to reach the mapper during recomputation.
    """
    if getattr(unet, "_aqualora_legacy_scale_forward_installed", False):
        return unet

    original_forward = unet.forward
    legacy_layers = tuple(layer for layer in unet.modules()
                         if getattr(layer, "lora_layer", None) is not None)

    from torch.utils import checkpoint as checkpoint_api
    original_checkpoint = checkpoint_api.checkpoint
    if not getattr(original_checkpoint, "_aqualora_scale_aware", False):
        def checkpoint_with_legacy_scale(function, *args, **kwargs):
            active = _ACTIVE_LEGACY_LORA_SCALE.get()
            if active is None or not isinstance(active[0], torch.Tensor):
                return original_checkpoint(function, *args, **kwargs)
            _scale, layers = active

            def recompute_with_scale(*checkpoint_args):
                *function_args, checkpoint_scale = checkpoint_args
                for layer in layers:
                    layer._aqualora_lora_scale = checkpoint_scale
                token = _ACTIVE_LEGACY_LORA_SCALE.set((checkpoint_scale, layers))
                try:
                    return function(*function_args)
                finally:
                    _ACTIVE_LEGACY_LORA_SCALE.reset(token)

            return original_checkpoint(recompute_with_scale, *args, _scale, **kwargs)

        checkpoint_with_legacy_scale._aqualora_scale_aware = True
        checkpoint_api.checkpoint = checkpoint_with_legacy_scale

    def forward_with_legacy_scale(self, *args, **kwargs):
        cross_kwargs = kwargs.get("cross_attention_kwargs")
        scale = 1.0
        if isinstance(cross_kwargs, dict):
            cross_kwargs = dict(cross_kwargs)
            if "aqualora_scale" in cross_kwargs:
                if "scale" in cross_kwargs:
                    raise ValueError("pass either aqualora_scale or scale, not both")
                scale = cross_kwargs.pop("aqualora_scale")
            else:
                scale = cross_kwargs.pop("scale", 1.0)
            kwargs["cross_attention_kwargs"] = cross_kwargs or None
        self._aqualora_active_scale = scale
        for layer in legacy_layers:
            layer._aqualora_lora_scale = scale
        token = _ACTIVE_LEGACY_LORA_SCALE.set((scale, legacy_layers) if isinstance(scale, torch.Tensor) else None)
        try:
            return original_forward(*args, **kwargs)
        finally:
            _ACTIVE_LEGACY_LORA_SCALE.reset(token)

    unet.forward = types.MethodType(forward_with_legacy_scale, unet)
    unet._aqualora_legacy_scale_forward_installed = True
    return unet
