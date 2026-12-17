import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aqualora_sd21.process_env import PROJECT_ROOT, child_environment
from aqualora_sd21 import teacher_pipeline
from aqualora_sd21.teacher_pipeline import LEGACY_PPFT_TRAINER_SHA256S, migrate_uncheckpointed_ppft_identity


class LaunchTests(unittest.TestCase):
    def test_child_environment_preserves_pbs_gpu_and_existing_pythonpath(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3", "PYTHONPATH": "existing"}):
            env = child_environment()
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["PYTHONPATH"], str(PROJECT_ROOT) + os.pathsep + "existing")

    def test_only_uncheckpointed_ppft_identity_can_migrate(self):
        identity = {"trainer_sha256": "new", "batch_size": 12, "stage1_identity_sha256": "stage1"}
        previous = {**identity, "trainer_sha256": LEGACY_PPFT_TRAINER_SHA256S[-1]}
        previous_hash = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
        current_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol_identity.json"
            original = json.dumps({"identity": previous, "identity_sha256": previous_hash})
            path.write_text(original, encoding="utf-8")
            checkpoint = path.parent / "checkpoint-1000"
            checkpoint.mkdir()
            self.assertFalse(migrate_uncheckpointed_ppft_identity(path, identity, current_hash))
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            checkpoint.rmdir()
            logs = path.parent / "logs" / "run"
            logs.mkdir(parents=True)
            (logs / "events.out.tfevents.test").write_text("log", encoding="utf-8")
            (logs / "hparams.yml").write_text("batch_size: 12", encoding="utf-8")
            unexpected = logs / "model.pt"
            unexpected.write_text("weights", encoding="utf-8")
            self.assertFalse(migrate_uncheckpointed_ppft_identity(path, identity, current_hash))
            unexpected.unlink()
            changed = {**identity, "batch_size": 13}
            self.assertFalse(migrate_uncheckpointed_ppft_identity(path, changed, current_hash))
            self.assertTrue(migrate_uncheckpointed_ppft_identity(path, identity, current_hash))
            migrated = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(migrated["identity"], identity)
            self.assertEqual(migrated["previous_identity_sha256"], previous_hash)

    def test_ppft_launch_uses_one_process_and_preserves_gpu_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher = root / "teacher"
            (teacher / "stage1").mkdir(parents=True)
            (teacher / "stage1" / "training_summary.json").write_text(
                json.dumps({"identity_sha256": "stage1"}), encoding="utf-8")
            data = root / "data" / "gustavosta-sample"
            data.mkdir(parents=True)
            (data / ".aqualora_source.json").write_text(json.dumps({
                "revision": "revision", "filtered_metadata_sha256": "metadata", "image_dir": str(data)
            }), encoding="utf-8")
            train = root / "train"
            train.mkdir()
            (train / "ppft_train.py").write_text("# test", encoding="utf-8")
            with patch.object(teacher_pipeline, "WORK", root), patch.object(teacher_pipeline, "TEACHER", teacher), \
                 patch.object(teacher_pipeline, "TRAIN", train), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}), \
                 patch.object(teacher_pipeline, "run", side_effect=RuntimeError("launch intercepted")) as run:
                with self.assertRaisesRegex(RuntimeError, "launch intercepted"):
                    teacher_pipeline.train_ppft()
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
            cmd = run.call_args.args[0]
            self.assertIn("--num_processes=1", cmd)
            self.assertIn("--gpu_ids=all", cmd)
            config = Path(cmd[cmd.index("--config_file") + 1]).read_text(encoding="utf-8")
            self.assertIn('distributed_type: "NO"', config)


if __name__ == "__main__":
    unittest.main()
