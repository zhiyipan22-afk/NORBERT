"""Continue an existing experiment via private Drive; preserve the original trainer bytes.

Only one platform may own a run at a time. Downloads occur before training;
checkpoint uploads block at every completed epoch. No Drive deletion is performed.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys


def validate_run(run_dir, repo, expected_name=None):
    config = json.loads((run_dir / "config.json").read_text())
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    name = f"task{config['task']}_{config['model'].replace('/', '_')}_{run_id}"
    if (expected_name or run_dir.name) != name:
        raise ValueError("Run folder name does not match its original configuration")
    script = repo / "NFR_classification_project/colab/train_transformer.py"
    data_script = script.with_name("task_data.py")
    for path, key in [(script, "runner_sha256"), (data_script, "data_loader_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Original source differs: {path.name}. Do not rename folders or edit hashes.")
    spec = importlib.util.spec_from_file_location("shared_drive_task_data", data_script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = module.load_task(config["task"])
    if data["sha256"] != config["dataset_sha256"] or data["names"] != config["label_names"]:
        raise ValueError("Dataset or label mapping differs")
    actual = module.make_splits(data, config["n_splits"], config["split_seed"])
    if actual != json.loads((run_dir / "splits.json").read_text()):
        raise ValueError("Saved data splits differ")
    return config, script


def trainer_arguments(config, script, local_root):
    args = [str(script), "--output-dir", str(local_root), "--folds", "all"]
    keys = ["task", "model", "seed", "split_seed", "n_splits", "epochs", "batch_size",
            "accumulation", "max_length", "lr", "weight_decay", "class_weight", "precision"]
    for key in keys:
        if key in config:
            args += ["--" + key.replace("_", "-"), str(config[key])]
    for key in ("smoke", "validation_only"):
        if config.get(key):
            args.append("--" + key.replace("_", "-"))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default="gdrive:NORBERT_experiments")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--local-root", type=Path, default=Path("/kaggle/working/NORBERT_experiments"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config-path", type=Path, required=True, help="Private rclone config; never commit it")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--use-local", action="store_true", help="Explicitly retain an already downloaded workspace")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or not re.fullmatch(r"task[1-5]_[A-Za-z0-9_.-]+_[a-f0-9]{12}", args.run_name):
        parser.error("Invalid experiment directory name")
    if not args.config_path.is_file():
        parser.error("Missing private rclone config. Complete Google authorization first.")
    root = args.local_root.resolve()
    run_dir = root / args.run_name
    remote = args.remote.rstrip("/") + "/" + args.run_name
    base = ["rclone", "--config", str(args.config_path), "--retries", "3", "--contimeout", "30s"]

    def transfer(*parts):
        subprocess.run(base + list(parts), check=True)

    if run_dir.exists():
        if not args.use_local:
            raise RuntimeError("Workspace already exists. Use --use-local only if no other platform has advanced this experiment. Otherwise use a fresh local root to download Drive progress.")
        print("Using existing local workspace; Drive progress has NOT been downloaded again.", flush=True)
    else:
        root.mkdir(parents=True, exist_ok=True)
        staging = root / (args.run_name + ".download")
        # copy is additive; never sync/delete the remote or copy partial checkpoint files.
        transfer("copy", remote, str(staging), "--include", "/*.json", "--include", "/*.csv",
                 "--include", "/resume.pt")
        # Invalid or incomplete downloads are not promoted to active workspaces.
        config_path = staging / "config.json"
        if not config_path.exists() or not (staging / "splits.json").exists():
            raise RuntimeError("Drive experiment is missing configuration/splits. No training started.")
        validate_run(staging, args.repo, args.run_name)
        staging.rename(run_dir)
    config, script = validate_run(run_dir, args.repo)
    complete = [i for i in range(config["n_splits"]) if (run_dir / f"fold_{i}.json").exists()]
    print("Completed folds:", complete, flush=True)
    print("Local workspace:", run_dir, flush=True)
    print("Shared Drive directory:", remote, flush=True)
    print("Checkpoint available:", (run_dir / "resume.pt").exists(), flush=True)
    if args.prepare_only:
        print("READY. Stop other writers before starting training. No GPU training started.", flush=True)
        return

    def upload_file(path):
        transfer("copyto", str(path), remote + "/" + path.name)

    def upload_small_files():
        for path in run_dir.iterdir():
            if path.is_file() and path.suffix in (".json", ".csv"):
                upload_file(path)

    # Preserve original environment before the legacy trainer replaces environment.json.
    origin = run_dir / "shared_drive_origin_environment.json"
    environment = run_dir / "environment.json"
    if environment.exists() and not origin.exists():
        origin.write_bytes(environment.read_bytes())
    original_replace = os.replace
    original_argv = sys.argv
    original_path = list(sys.path)

    def replace_and_upload(source, destination, *positional, **keyword):
        value = original_replace(source, destination, *positional, **keyword)
        path = Path(destination).resolve()
        if path.parent == run_dir and path.name == "resume.pt":
            print("Uploading completed-epoch checkpoint to Drive (training waits)...", flush=True)
            upload_file(path)
            print("DRIVE CHECKPOINT SAVED", flush=True)
        elif path.parent == run_dir and re.fullmatch(r"fold_\d+\.json", path.name):
            upload_small_files()
            print("DRIVE FOLD RESULT SAVED", flush=True)
        return value

    try:
        sys.path.insert(0, str(script.parent))
        sys.argv = trainer_arguments(config, script, root)
        os.replace = replace_and_upload
        runpy.run_path(str(script), run_name="__main__")
        upload_small_files()
        print("SHARED DRIVE RUN COMPLETE. Results uploaded; inspect summary status.", flush=True)
    finally:
        os.replace = original_replace
        sys.argv = original_argv
        sys.path[:] = original_path


if __name__ == "__main__":
    main()
