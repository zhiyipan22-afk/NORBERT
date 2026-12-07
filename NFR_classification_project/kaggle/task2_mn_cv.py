# 作用：用六类训练 DeBERTa，将 MN 合回 Other 后完成 Task 2 外层十折评估。
"""Run with --split-config pointing to the three-fold replay config.json."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from task2_replay import MODEL, NAMES, PROJECT, save_json

EPOCHS = 12
TARGETS = [0, 1, 2, 3]


def weighted_f1(truth, predictions):
    return float(f1_score(
        truth, predictions, labels=TARGETS, average="weighted", zero_division=0,
    ))


@torch.inference_mode()
def predict(net, loader):
    net.eval()
    predictions = []
    for _, inputs in loader:
        logits = net(**inputs).logits
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite prediction logits")
        probabilities = logits.softmax(dim=1)
        merged = torch.cat([probabilities[:, :4], probabilities[:, 4:].sum(dim=1, keepdim=True)], dim=1)
        predictions.extend(merged.argmax(dim=1).cpu().tolist())
    return predictions


def run_fold(fold, collate, train_labels, truth):
    seed = 42 + fold["fold"]
    set_seed(seed)
    net = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=6, dtype=torch.float32,
    ).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01)
    train = DataLoader(
        fold["train"], batch_size=16, shuffle=True,
        generator=torch.Generator().manual_seed(seed), collate_fn=collate,
    )
    validation = DataLoader(fold["validation"], batch_size=16, collate_fn=collate)
    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for indices, inputs in train:
            optimizer.zero_grad(set_to_none=True)
            labels = torch.as_tensor(train_labels[indices], device="cuda")
            loss = net(**inputs, labels=labels).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Fold {fold['fold']} epoch {epoch}: non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        score = weighted_f1(truth[fold["validation"]], predict(net, validation))
        history.append({"epoch": epoch, "validation_weighted_f1": score})
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {name: value.detach().to("cpu", copy=True) for name, value in net.state_dict().items()}
        print(f"Fold {fold['fold']} epoch {epoch}/{EPOCHS}: validation F1 {score:.2%}", flush=True)

    net.load_state_dict(best_state)
    test = DataLoader(fold["test"], batch_size=16, collate_fn=collate)
    return {
        "fold": fold["fold"], "best_epoch": best_epoch,
        "best_validation_weighted_f1": best_score, "history": history,
        "test_indices": fold["test"], "predictions": predict(net, test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Enable a CUDA GPU before running the experiment")

    source = args.split_config.read_bytes()
    manifest = json.loads(source)
    csv = PROJECT / "data/Code/Task1_to_3_original_Promise_NFR_dataset/promise_nfr.csv"
    csv_hash = hashlib.sha256(csv.read_bytes()).hexdigest()
    if csv_hash != manifest["csv_sha256"]:
        parser.error("CSV hash does not match the split configuration")
    frame = pd.read_csv(csv).loc[manifest["source_csv_rows"]].copy()
    original = frame["class"].to_numpy()
    truth = frame["class"].map({name: i for i, name in enumerate(NAMES)}).fillna(4).to_numpy(dtype=np.int64)
    train_labels = truth.copy()
    train_labels[(truth == 4) & (original != "MN")] = 5
    folds = manifest["splits"]
    rows = list(range(len(frame)))
    if not frame.index.is_unique or not frame["NFR"].eq(1).all():
        parser.error("Unexpected rows in the split configuration")
    if np.bincount(train_labels).tolist() != [67, 66, 62, 54, 17, 104] or len(folds) != 10:
        parser.error("Unexpected class counts or fold count")
    for i, fold in enumerate(folds):
        if fold["fold"] != i or sorted(fold["train"] + fold["validation"] + fold["test"]) != rows:
            parser.error(f"Invalid training, validation or test indices in fold {i}")
    if sorted(index for fold in folds for index in fold["test"]) != rows:
        parser.error("Outer test folds must cover each sample exactly once")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        "source_config_sha256": hashlib.sha256(source).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "csv_sha256": csv_hash, "model": MODEL,
        "train_labels": [*NAMES[:4], "MN", "Other"], "test_labels": NAMES,
        "epochs": EPOCHS, "batch_size": 16, "max_length": 128,
        "learning_rate": 2e-5, "weight_decay": 0.01, "gradient_clip": 1.0,
        "precision": "float32", "seed": "42 + fold",
        "selection": "Highest inner four-target weighted F1, earliest epoch on tie",
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "sklearn": sklearn.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != settings:
        parser.error("Existing output has different settings. Choose another output directory.")
    save_json(config_path, settings)
    save_json(out / "splits.json", {"source_csv_rows": frame.index.tolist(), "splits": folds})

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    texts = frame["RequirementText"].tolist()

    def collate(indices):
        inputs = tokenizer(
            [texts[i] for i in indices], padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        )
        return indices, {name: tensor.cuda() for name, tensor in inputs.items()}

    oof = np.full(len(frame), -1, dtype=int)
    fold_ids = np.full(len(frame), -1, dtype=int)
    for fold in folds:
        fold_id = fold["fold"]
        path = out / f"mn_fold_{fold_id}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            record = run_fold(fold, collate, train_labels, truth)
            save_json(path, record)
        indices, predictions = fold["test"], record["predictions"]
        if (
            record["fold"] != fold_id or record["test_indices"] != indices
            or len(predictions) != len(indices) or not np.isin(predictions, range(5)).all()
        ):
            raise ValueError(f"Invalid predictions for fold {fold_id}")
        oof[indices] = predictions
        fold_ids[indices] = fold_id
        print(f"Fold {fold_id}: outer F1 {weighted_f1(truth[indices], predictions):.2%}", flush=True)

    scores = f1_score(truth, oof, labels=range(5), average=None, zero_division=0)
    summary = {
        "test_examples": len(oof), "four_target_weighted_f1": weighted_f1(truth, oof),
        "four_target_macro_f1": float(scores[:4].mean()),
        "five_class_accuracy": float(accuracy_score(truth, oof)),
        "class_f1": {name: float(score) for name, score in zip(NAMES, scores)},
        "mn_to_o": int(((original == "MN") & (oof == 2)).sum()),
        "mn_total": int((original == "MN").sum()),
        "other_to_o": int(((truth == 4) & (oof == 2)).sum()),
        "o_to_other": int(((truth == 2) & (oof == 4)).sum()),
    }
    pd.DataFrame({
        "fold": fold_ids, "source_csv_row": frame.index, "original_label": original,
        "true_label": [NAMES[i] for i in truth], "predicted_label": [NAMES[i] for i in oof],
    }).to_csv(out / "oof_predictions.csv", index=False)
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
