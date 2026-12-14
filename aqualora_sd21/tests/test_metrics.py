import unittest
import csv
import json
import tempfile
from pathlib import Path

from aqualora_sd21.audit import load_and_validate_prompts
from aqualora_sd21.aggregate import assemble
from aqualora_sd21.environment import ensure_runtimes, pinned_packages
from aqualora_sd21.lora_compat import install_legacy_scale_forward, legacy_scale_for, wrap_legacy_target
from aqualora_sd21.metrics import binomial_tail, score_counts, threshold_for_fpr


class ThresholdTests(unittest.TestCase):
    def test_requested_threshold_boundaries(self):
        self.assertEqual(threshold_for_fpr(48, 0.01)[0], 33)
        self.assertEqual(threshold_for_fpr(48, 1e-6)[0], 41)
        self.assertGreater(binomial_tail(48, 32), 0.01)
        self.assertLessEqual(binomial_tail(48, 33), 0.01)
        self.assertGreater(binomial_tail(48, 40), 1e-6)
        self.assertLessEqual(binomial_tail(48, 41), 1e-6)
        self.assertAlmostEqual(binomial_tail(48, 33), 0.006641640781122507, places=14)
        self.assertAlmostEqual(binomial_tail(48, 41), 3.1202042194422596e-7, places=19)

    def test_scores_use_image_level_decisions_and_reuse_counts(self):
        result = score_counts([32, 33, 40, 41])
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean_bit_accuracy"], sum([32, 33, 40, 41]) / (4 * 48))
        self.assertEqual(result["tpr_0.01"], 0.75)
        self.assertEqual(result["tpr_native"], 0.25)

    def test_rejects_invalid_scores(self):
        with self.assertRaises(ValueError):
            score_counts([])
        with self.assertRaises(ValueError):
            score_counts([49])


class ArtifactTests(unittest.TestCase):
    def test_canonical_prompts_are_hash_pinned_and_calibration_is_excluded(self):
        path = Path(__file__).parents[1] / "data" / "prompts.json"
        result = load_and_validate_prompts(path)
        self.assertEqual(result["counts"], {"train": 5000, "validation": 1000, "test": 1000})
        self.assertEqual(result["excluded_split"], "calibration")

    def test_missing_scores_remain_pending_and_tables_have_seventeen_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = assemble(root / "scores", root / "results")
            self.assertEqual(summary["positive_rows"], 17)
            self.assertEqual(summary["clean_controls"], 5)
            self.assertFalse(summary["overall_complete"])
            with (root / "results" / "summary_long.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 17)
            self.assertEqual(rows[0]["status"], "pending")
            self.assertEqual(rows[0]["mean_bit_accuracy"], "")
            with (root / "results" / "main_table_tpr_1pct.csv").open(newline="", encoding="utf-8") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 1)
            self.assertEqual(len(table[0]), 18)


class StudentImageLoaderTests(unittest.TestCase):
    def test_project_loader_preserves_source_rgb_normalization(self):
        import importlib.util
        import sys
        import types
        import numpy as np
        import torch
        from unittest.mock import patch

        student_dir = Path(__file__).parents[1] / "student"
        spec = importlib.util.spec_from_file_location("aqualora_student_common", student_dir / "common.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class FakeImage:
            size = (2, 2)

            def __init__(self):
                self.rgb = np.array([
                    [[0, 127, 255], [255, 127, 0]],
                    [[32, 64, 96], [96, 64, 32]],
                ], dtype=np.uint8)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def convert(self, mode):
                if mode != "RGB":
                    raise AssertionError(f"expected RGB conversion, got {mode}")
                return self

            def __array__(self, dtype=None):
                return np.asarray(self.rgb, dtype=dtype)

        image_api = types.SimpleNamespace(open=lambda _path: FakeImage(), Resampling=types.SimpleNamespace(LANCZOS=1))
        pil_module = types.ModuleType("PIL")
        pil_module.Image = image_api
        with patch.dict(sys.modules, {"PIL": pil_module}), patch.object(torch.Tensor, "cuda", lambda self: self):
            actual = module.load_images("unused", [0], size=2)

        expected = torch.from_numpy(FakeImage().rgb.copy()).permute(2, 0, 1).float() / 127.5 - 1
        torch.testing.assert_close(actual, expected.unsqueeze(0), rtol=0, atol=0)


class CocoDownloadTests(unittest.TestCase):
    def test_download_uses_official_http_url_and_atomic_partial_file(self):
        from io import BytesIO
        from unittest.mock import patch
        from aqualora_sd21 import data_assets
        from aqualora_sd21.protocol import COCO_TRAIN_ARCHIVE

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "train2017.zip"
            payload = b"small mocked official archive payload"
            with patch.object(data_assets.urllib.request, "urlopen", return_value=BytesIO(payload)) as urlopen, \
                 patch.object(data_assets, "sha", return_value="ab" * 32):
                source = data_assets.download_coco_archive(archive)

            self.assertEqual(archive.read_bytes(), payload)
            self.assertEqual(source["source"], "official")
            request, = urlopen.call_args.args
            self.assertEqual(request.full_url, COCO_TRAIN_ARCHIVE["official_url"])
            self.assertTrue(request.full_url.startswith("http://"))
            self.assertEqual(urlopen.call_args.kwargs["timeout"], 60)


class JanusSourceTests(unittest.TestCase):
    def test_pinned_janus_source_installs_from_archive_without_git(self):
        import importlib.util
        import sys
        import types
        import zipfile
        from io import BytesIO
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deps = root / "deps"
            common = types.ModuleType("common")
            common.DEPS = deps
            common.MODELS = root / "models"
            common.WORK = root / "work"

            def write(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value), encoding="utf-8")

            common.write = write
            script = Path(__file__).parents[1] / "student" / "setup_assets.py"
            spec = importlib.util.spec_from_file_location("aqualora_setup_assets_test", script)
            module = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {"common": common}):
                spec.loader.exec_module(module)
            archive = BytesIO()
            with zipfile.ZipFile(archive, "w") as source:
                source.writestr(f"Janus-{module.JANUS_COMMIT}/janus/models/__init__.py", "# pinned Janus source\n")
            payload = archive.getvalue()

            with patch.object(module.urllib.request, "urlopen", return_value=BytesIO(payload)) as urlopen:
                module.ensure_janus_source()

            installed = deps / "Janus" / "janus" / "models" / "__init__.py"
            self.assertEqual(installed.read_text(encoding="utf-8"), "# pinned Janus source\n")
            marker = json.loads((deps / "janus_source.json").read_text(encoding="utf-8"))
            self.assertEqual(marker["commit"], module.JANUS_COMMIT)
            request, = urlopen.call_args.args
            self.assertIn(module.JANUS_COMMIT, request.full_url)


class LegacyLoraCompatibilityTests(unittest.TestCase):
    def test_conv_wrapper_preserves_parameters_training_state_and_forward(self):
        import torch

        class LegacyConv(torch.nn.Conv2d):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.lora_layer = None

        source = torch.nn.Conv2d(2, 3, 3, padding=1)
        source.eval()
        sample = torch.randn(1, 2, 5, 5)
        expected = source(sample)
        wrapped = wrap_legacy_target(source, LegacyConv, torch.nn.Linear)
        self.assertIsInstance(wrapped, LegacyConv)
        self.assertIs(wrapped.weight, source.weight)
        self.assertIs(wrapped.bias, source.bias)
        self.assertFalse(wrapped.training)
        self.assertEqual(set(wrapped.state_dict()), set(source.state_dict()))
        torch.testing.assert_close(wrapped(sample), expected, rtol=0, atol=0)

    def test_linear_wrapper_preserves_parameters_and_output(self):
        import torch

        class LegacyLinear(torch.nn.Linear):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.lora_layer = None

        source = torch.nn.Linear(5, 3)
        sample = torch.randn(4, 5)
        expected = source(sample)
        wrapped = wrap_legacy_target(source, torch.nn.Conv2d, LegacyLinear)
        self.assertIsInstance(wrapped, LegacyLinear)
        self.assertIs(wrapped.weight, source.weight)
        self.assertIs(wrapped.bias, source.bias)
        self.assertEqual(set(wrapped.state_dict()), set(source.state_dict()))
        torch.testing.assert_close(wrapped(sample), expected, rtol=0, atol=0)

    def test_vector_scale_reaches_legacy_adapter_and_mapper_gradient_survives_checkpointing(self):
        import torch
        from torch import nn

        class LegacyAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_layer = nn.Linear(2, 1, bias=False)
                nn.init.ones_(self.lora_layer.weight)

            def forward(self, sample):
                scale = legacy_scale_for(self)
                return self.lora_layer(sample) * scale.sum(dim=-1, keepdim=True)

        class DiffusersLikeUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.target = LegacyAdapter()

            def forward(self, sample, cross_attention_kwargs=None):
                scale = (cross_attention_kwargs or {}).get("scale", 1.0)
                # Diffusers 0.32 checks scalar scale values here before PEFT handling.
                if scale == 1.0:
                    pass
                return torch.utils.checkpoint.checkpoint(self.target, sample, use_reentrant=False)

        unet = install_legacy_scale_forward(DiffusersLikeUNet())
        mapper = nn.Linear(2, 2, bias=False)
        nn.init.ones_(mapper.weight)
        secret = torch.tensor([[1.0, -0.25]])
        sample = torch.tensor([[2.0, 3.0]], requires_grad=True)
        scale = mapper(secret)
        output = torch.utils.checkpoint.checkpoint(
            lambda x: unet(x, cross_attention_kwargs={"scale": scale}), sample, use_reentrant=False
        )
        output.sum().backward()
        self.assertIsNotNone(mapper.weight.grad)
        self.assertGreater(float(mapper.weight.grad.abs().sum()), 0.0)


class SharedRuntimeTests(unittest.TestCase):
    def test_one_manifest_pins_shared_diffusion_stack(self):
        manifest = Path(__file__).parents[1] / "requirements.txt"
        pins = pinned_packages(manifest)
        self.assertEqual(pins["torch"], "2.5.1")
        self.assertEqual(pins["torchvision"], "0.20.1")
        self.assertEqual(pins["diffusers"], "0.32.2")
        self.assertEqual(pins["transformers"], "4.44.2")
        self.assertFalse((manifest.parent / "requirements-teacher.txt").exists())
        self.assertFalse((manifest.parent / "requirements-student.txt").exists())

    def test_all_stages_share_the_active_python(self):
        import sys
        from unittest.mock import patch

        with patch("aqualora_sd21.environment.validate_active_runtime", return_value=Path(sys.executable)):
            teacher, student = ensure_runtimes()
        self.assertEqual(teacher, student)
        self.assertEqual(teacher, Path(sys.executable))


if __name__ == "__main__":
    unittest.main()
