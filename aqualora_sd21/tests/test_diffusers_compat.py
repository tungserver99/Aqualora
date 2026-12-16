"""CPU integration checks for the pinned Diffusers version when installed."""

import importlib.util
import json
import types
import unittest
import warnings
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("diffusers"), "Diffusers is not installed")
class DiffusersCompatibilityTests(unittest.TestCase):
    def test_official_targets_and_mapper_gradient(self):
        import torch
        from diffusers import UNet2DConditionModel
        from diffusers.models.lora import (LoRACompatibleConv, LoRACompatibleLinear,
                                           LoRAConv2dLayer, LoRALinearLayer)
        from aqualora_sd21.lora_compat import install_legacy_scale_forward, wrap_legacy_target_at_path

        upstream = Path(__file__).parents[1] / "vendor" / "upstream" / "AquaLoRA"
        spec = importlib.util.spec_from_file_location("aqualora_upstream_lora", upstream / "utils" / "lora_modules.py")
        forwards = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(forwards)
        keys = json.loads((upstream / "utils" / "unet_keys.json").read_text(encoding="utf-8"))
        checkpoint = torch.utils.checkpoint.checkpoint
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for linear_projection in (True, False):
                    with self.subTest(linear_projection=linear_projection):
                        unet = UNet2DConditionModel(
                            sample_size=8, in_channels=4, out_channels=4, layers_per_block=2,
                            block_out_channels=(8, 16, 32, 32), norm_num_groups=4,
                            down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
                            up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
                            cross_attention_dim=16, attention_head_dim=(1, 2, 4, 4),
                            use_linear_projection=linear_projection)
                        unet.requires_grad_(False)
                        unet.enable_gradient_checkpointing()
                        for key in keys:
                            target = wrap_legacy_target_at_path(unet, key, LoRACompatibleConv, LoRACompatibleLinear)
                            if isinstance(target, LoRACompatibleConv):
                                layer = LoRAConv2dLayer(target.in_channels, target.out_channels, rank=2,
                                                       kernel_size=target.kernel_size, stride=target.stride,
                                                       padding=target.padding)
                                target.forward = types.MethodType(forwards.CustomLoRACompatibleConvforward, target)
                                layer.forward = types.MethodType(forwards.CustomLoRAConv2dLayerforward, layer)
                            else:
                                layer = LoRALinearLayer(target.in_features, target.out_features, rank=2)
                                target.forward = types.MethodType(forwards.CustomLoRACompatibleLinearforward, target)
                                layer.forward = types.MethodType(forwards.CustomLoRALinearLayerforward, layer)
                            torch.nn.init.normal_(layer.up.weight, std=0.01)
                            target.set_lora_layer(layer)
                        install_legacy_scale_forward(unet)
                        mapper = torch.nn.Linear(3, 2, bias=False)
                        scale = mapper(torch.randn(2, 3))
                        output = unet(torch.randn(2, 4, 8, 8), torch.tensor([1, 2]),
                                      encoder_hidden_states=torch.randn(2, 4, 16),
                                      cross_attention_kwargs={"scale": scale}).sample
                        output.square().mean().backward()
                        self.assertTrue(torch.isfinite(output).all())
                        self.assertIsNotNone(mapper.weight.grad)
                        self.assertGreater(float(mapper.weight.grad.abs().sum()), 0)
        finally:
            torch.utils.checkpoint.checkpoint = checkpoint
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
