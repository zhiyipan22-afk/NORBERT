"""Offline migration checks; no cloud credentials, deletion, or GPU required."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from shared_drive_runner import trainer_arguments, validate_run

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "NFR_classification_project/colab/train_transformer.py"
DATA_SCRIPT = SCRIPT.with_name("task_data.py")
spec = importlib.util.spec_from_file_location("test_source_data", DATA_SCRIPT)
data_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data_module)


class SharedDriveTests(unittest.TestCase):
    def test_original_configuration_and_splits_are_required(self):
        data = data_module.load_task(3)
        config = {"task": 3, "model": "microsoft/deberta-v3-base", "seed": 42,
                  "split_seed": 42, "n_splits": 10, "epochs": 24, "batch_size": 4,
                  "accumulation": 4, "max_length": 128, "lr": 2e-5,
                  "weight_decay": 0.01, "class_weight": "sqrt", "precision": "fp32",
                  "smoke": False, "validation_only": False,
                  "dataset_sha256": data["sha256"], "label_names": data["names"],
                  "protocol": "outer_cv_inner_20pct_epoch_selection_v1",
                  "runner_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                  "data_loader_sha256": hashlib.sha256(DATA_SCRIPT.read_bytes()).hexdigest()}
        identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        name = "task3_microsoft_deberta-v3-base_" + identifier
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / (name + ".download")
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps(config))
            splits = data_module.make_splits(data)
            (folder / "splits.json").write_text(json.dumps(splits))
            restored, script = validate_run(folder, REPO, name)
            self.assertEqual(restored, config)
            args = trainer_arguments(restored, script, Path(temp))
            self.assertEqual(args[args.index("--class-weight") + 1], "sqrt")
            self.assertEqual(args[args.index("--epochs") + 1], "24")
            self.assertNotIn("--validation-only", args)
            splits[0]["train"][0] = splits[0]["test"][0]
            (folder / "splits.json").write_text(json.dumps(splits))
            with self.assertRaisesRegex(ValueError, "splits"):
                validate_run(folder, REPO, name)


if __name__ == "__main__":
    unittest.main()
