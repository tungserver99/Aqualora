"""CPU integration checks for the pinned Diffusers version when installed."""

import importlib.util
import json
import types
import unittest
import warnings
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("diffusers"), "Diffusers is not installed")
class DiffusersCompatibilityTests(unittest.TestCase):
    def test_sana_uses_local_sentencepiece_tokenizer(self):
        import sys
        from unittest.mock import MagicMock, patch
        from diffusers import SanaPipeline
        from transformers import GemmaTokenizer

        student_dir = Path(__file__).parents[1] / "student"
        spec = importlib.util.spec_from_file_location("student_sana_test", student_dir / "diffusion_student.py")
        student = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(student_dir), *sys.path]), patch.dict(sys.modules):
            spec.loader.exec_module(student)
            pipeline = MagicMock()
            tokenizer = object()
            with patch.object(student, "path", return_value="local-sana"), \
                 patch.object(GemmaTokenizer, "from_pretrained", return_value=tokenizer) as load_tokenizer, \
                 patch.object(SanaPipeline, "from_pretrained", return_value=pipeline) as load_pipeline:
                pipeline.to.return_value = pipeline
                self.assertIs(student.pipe_for("sana", device="cpu"), pipeline)
            load_tokenizer.assert_called_once_with(Path("local-sana") / "tokenizer", local_files_only=True)
            self.assertIs(load_pipeline.call_args.kwargs["tokenizer"], tokenizer)
            self.assertTrue(load_pipeline.call_args.kwargs["local_files_only"])

    def test_merge_teacher_verification_rejects_wrong_fusion(self):
        import torch
        from aqualora_sd21.merge_teacher import verify_fusion

        clean = torch.zeros(10)
        active = torch.ones(10)
        fused = active + 5e-5
        result = verify_fusion(clean, active, fused)
        self.assertLess(result["equivalence_relative_rms_error"], 0.01)
        for invalid in (clean, active + 0.01, torch.full_like(active, float("nan"))):
            with self.assertRaises(RuntimeError):
                verify_fusion(clean, active, invalid)
        with self.assertRaises(RuntimeError):
            verify_fusion(clean, clean, clean)

    def test_merge_teacher_saves_standalone_pipeline(self):
        import tempfile
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig, get_peft_model_state_dict
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import CLIPTextConfig, CLIPTextModel, PreTrainedTokenizerFast
        from aqualora_sd21.merge_teacher import merge

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            torch.manual_seed(7)
            unet = UNet2DConditionModel(
                sample_size=8, block_out_channels=(8, 16), norm_num_groups=4, layers_per_block=1,
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16,
                attention_head_dim=2)
            vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=4, latent_channels=4,
                                down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",))
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")),
                unk_token="[UNK]", pad_token="[PAD]", model_max_length=8)
            encoder = CLIPTextModel(CLIPTextConfig(vocab_size=2, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8))
            pipe = StableDiffusionPipeline(vae=vae, text_encoder=encoder, tokenizer=tokenizer, unet=unet,
                scheduler=DDIMScheduler(num_train_timesteps=1000), safety_checker=None,
                feature_extractor=None, requires_safety_checker=False)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pipe.save_pretrained(root / "base")
                # Reproduce an SD1.4 snapshot whose optional feature extractor was not downloaded.
                import sys
                from unittest.mock import patch
                index = root / "base" / "model_index.json"
                original_index = index.read_text(encoding="utf-8")
                config = json.loads(original_index)
                config["feature_extractor"] = ["transformers", "CLIPImageProcessor"]
                config["safety_checker"] = ["stable_diffusion", "StableDiffusionSafetyChecker"]
                index.write_text(json.dumps(config), encoding="utf-8")
                student_dir = Path(__file__).parents[1] / "student"
                spec = importlib.util.spec_from_file_location("student_diffusion_test", student_dir / "diffusion_student.py")
                student_module = importlib.util.module_from_spec(spec)
                try:
                    with patch.object(sys, "path", [str(student_dir), *sys.path]), patch.dict(sys.modules):
                        spec.loader.exec_module(student_module)
                        with patch.object(student_module, "path", return_value=str(root / "base")):
                            student_pipe = student_module.pipe_for("sd14", device="cpu")
                        self.assertIsNone(student_pipe.feature_extractor)
                        self.assertIsNone(student_pipe.safety_checker)
                finally:
                    index.write_text(original_index, encoding="utf-8")
                unet.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q"]))
                for name, param in unet.named_parameters():
                    if "lora_B" in name:
                        torch.nn.init.normal_(param, std=0.1)
                state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
                StableDiffusionPipeline.save_lora_weights(root / "lora", unet_lora_layers=state)
                manifest = merge(root / "base", root / "lora", root / "merged", device="cpu")
                self.assertEqual(manifest["status"], "verified")
                restored = StableDiffusionPipeline.from_pretrained(root / "merged", local_files_only=True,
                                                                    safety_checker=None)
                self.assertFalse(any("lora_" in name for name, _ in restored.unet.named_parameters()))
        finally:
            torch.set_num_threads(threads)

    def test_fixed_key_materialization_and_fusion_for_linear_projections(self):
        import sys
        import tempfile
        from unittest.mock import patch

        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from safetensors.torch import load_file

        upstream = Path(__file__).parents[1] / "vendor" / "upstream" / "AquaLoRA"

        class TestMapper(torch.nn.Module):
            def __init__(self, input_size, output_size):
                super().__init__()
                self.values = torch.nn.Parameter(torch.linspace(0.5, 1.5, output_size))

            def forward(self, bits):
                return self.values.unsqueeze(0).expand(bits.shape[0], -1)

        utils = types.ModuleType("utils")
        models = types.ModuleType("utils.models")
        models.MapperNet = TestMapper
        spec = importlib.util.spec_from_file_location("aqualora_create_wm_test", upstream / "scripts" / "create_wm_lora.py")
        materialize = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"utils": utils, "utils.models": models}):
            spec.loader.exec_module(materialize)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            torch.manual_seed(5)
            unet = UNet2DConditionModel(
                sample_size=8, block_out_channels=(8, 16), norm_num_groups=4, layers_per_block=1,
                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16,
                attention_head_dim=2, use_linear_projection=True)
            vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=4, latent_channels=4,
                                down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",))
            pipe = StableDiffusionPipeline(vae=vae, text_encoder=None, tokenizer=None, unet=unet,
                                           scheduler=DDIMScheduler(num_train_timesteps=10), safety_checker=None,
                                           feature_extractor=None, requires_safety_checker=False)
            targets = {
                "down_blocks.0.attentions.0.proj_in": "down_blocks.0.attentions.0.proj_in.lora",
                "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q":
                    "down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor.to_q_lora",
                "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj":
                    "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj.lora",
            }
            raw = {}
            for target, exported in targets.items():
                layer = unet.get_submodule(target)
                raw["unet." + exported + ".down.weight"] = torch.randn(320, layer.in_features) * 0.01
                raw["unet." + exported + ".up.weight"] = torch.randn(layer.out_features, 320) * 0.01
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                from safetensors.torch import save_file
                save_file(raw, str(folder / "pytorch_lora_weights.safetensors"))
                torch.save(TestMapper(48, 320).state_dict(), folder / "mapper.pt")
                key, scaled = materialize.create_watermark_lora(str(folder), 1.05, 48, "0" * 48)
                saved = load_file(str(folder / key / "pytorch_lora_weights.safetensors"))
                for name, weight in raw.items():
                    expected = weight * torch.linspace(0.5, 1.5, 320)[:, None] * 1.05 if name.endswith("down.weight") else weight
                    torch.testing.assert_close(saved[name], expected)
                    torch.testing.assert_close(scaled[name], expected)
                sample, context = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 16)
                with torch.no_grad():
                    baseline = unet(sample, 1, encoder_hidden_states=context).sample
                pipe.load_lora_weights(str(folder / key), adapter_name="watermark")
                for target in targets:
                    self.assertIn("watermark", unet.get_submodule(target).lora_A)
                with torch.no_grad():
                    active = unet(sample, 1, encoder_hidden_states=context).sample
                    self.assertGreater(float((active - baseline).abs().max()), 1e-6)
                    pipe.fuse_lora(safe_fusing=True)
                    fused = unet(sample, 1, encoder_hidden_states=context).sample
                torch.testing.assert_close(active, fused, rtol=1e-4, atol=1e-5)
        finally:
            torch.set_num_threads(threads)

    def test_watermarked_pipeline_generation_with_cfg(self):
        import numpy as np
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.models.lora import LoRACompatibleConv, LoRACompatibleLinear, LoRAConv2dLayer
        from diffusers.utils import USE_PEFT_BACKEND
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import CLIPTextConfig, CLIPTextModel, PreTrainedTokenizerFast
        from aqualora_sd21.lora_compat import (install_legacy_scale_forward, watermark_pipeline_kwargs,
                                              wrap_legacy_target_at_path)

        upstream = Path(__file__).parents[1] / "vendor" / "upstream" / "AquaLoRA"
        spec = importlib.util.spec_from_file_location("aqualora_upstream_lora", upstream / "utils" / "lora_modules.py")
        forwards = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(forwards)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            torch.manual_seed(3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                unet = UNet2DConditionModel(
                    sample_size=8, block_out_channels=(8, 16), norm_num_groups=4, layers_per_block=1,
                    down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16,
                    attention_head_dim=2)
                target = wrap_legacy_target_at_path(unet, "down_blocks.0.attentions.0.proj_in",
                                                    LoRACompatibleConv, LoRACompatibleLinear)
                layer = LoRAConv2dLayer(target.in_channels, target.out_channels, rank=2,
                                       kernel_size=target.kernel_size, stride=target.stride, padding=target.padding)
                torch.nn.init.normal_(layer.up.weight, std=0.1)
                target.set_lora_layer(layer)
                target.forward = types.MethodType(forwards.CustomLoRACompatibleConvforward, target)
                layer.forward = types.MethodType(forwards.CustomLoRAConv2dLayerforward, layer)
                install_legacy_scale_forward(unet)
                vae = AutoencoderKL(block_out_channels=(8,), norm_num_groups=4, latent_channels=4,
                                    down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
                                    sample_size=8)
                tokenizer = PreTrainedTokenizerFast(
                    tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "red": 2, "blue": 3},
                                                         unk_token="[UNK]")),
                    unk_token="[UNK]", pad_token="[PAD]", model_max_length=8)
                text_encoder = CLIPTextModel(CLIPTextConfig(vocab_size=4, hidden_size=16, intermediate_size=32,
                                                            num_hidden_layers=1, num_attention_heads=4,
                                                            max_position_embeddings=8))
                pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet,
                                               scheduler=DDIMScheduler(num_train_timesteps=10), safety_checker=None,
                                               feature_extractor=None, requires_safety_checker=False)
                pipe.set_progress_bar_config(disable=True)
                scale = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
                expanded = watermark_pipeline_kwargs(scale, num_images_per_prompt=2)["cross_attention_kwargs"]["aqualora_scale"]
                torch.testing.assert_close(expanded, scale.repeat_interleave(2, dim=0).repeat(2, 1))
                kwargs = dict(prompt=["red", "blue"], height=8, width=8, num_inference_steps=2,
                              guidance_scale=7.5, output_type="np")
                if USE_PEFT_BACKEND:
                    with self.assertRaisesRegex(RuntimeError, "Boolean value of Tensor"):
                        pipe(**kwargs, cross_attention_kwargs={"scale": scale})
                active = pipe(**kwargs, **watermark_pipeline_kwargs(scale),
                              generator=torch.Generator().manual_seed(4)).images
                clean = pipe(**kwargs, **watermark_pipeline_kwargs(torch.zeros_like(scale)),
                             generator=torch.Generator().manual_seed(4)).images
                self.assertTrue(np.isfinite(active).all())
                self.assertGreater(float(np.max(np.abs(active - clean))), 1e-6)
        finally:
            torch.set_num_threads(threads)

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
