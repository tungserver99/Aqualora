"""Preserve Diffusers' legacy LoRA target modules on newer Diffusers UNets."""

from __future__ import annotations

from torch import nn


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
