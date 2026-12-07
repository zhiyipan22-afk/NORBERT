# 作用：重建 Task 2 的划分，复跑前三折的两个 DeBERTa 方案，并保存配对预测。
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "colab"))
from task_data import make_splits

NAMES = ["US", "SE", "O", "PE", "Other"]
MODEL = "microsoft/deberta-v3-base"
REFERENCE = [
    {"base": (9, 92.79), "mn": (10, 94.18)},
    {"base": (10, 87.01), "mn": (12, 89.26)},
    {"base": (10, 87.94), "mn": (11, 85.97)},
]


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def replay(tokenizer, texts, labels, fold, scheme, epochs):
    seed = 42 + fold["fold"]
    set_seed(seed)
    net = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=6 if scheme == "mn" else 5, dtype=torch.float32,
    ).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01)

    def collate(indices):
        inputs = tokenizer(
            [texts[i] for i in indices], padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        )
        return indices, {name: tensor.cuda() for name, tensor in inputs.items()}

    train = DataLoader(
        fold["train"], batch_size=16, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    validation = DataLoader(fold["validation"], batch_size=16, collate_fn=collate)
    for epoch in range(1, epochs + 1):
        net.train()
        for indices, inputs in train:
            optimizer.zero_grad(set_to_none=True)
            loss = net(**inputs, labels=torch.as_tensor(labels[indices], device="cuda")).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"{scheme} 折 {fold['fold']} 第 {epoch} 轮损失异常")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        net.eval()
        predictions = []
        with torch.inference_mode():
            for _, inputs in validation:
                logits = net(**inputs).logits
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError("验证预测出现非有限数值")
                if scheme == "mn":
                    probabilities = logits.softmax(dim=1)
                    logits = torch.cat(
                        [probabilities[:, :4], probabilities[:, 4:].sum(dim=1, keepdim=True)],
                        dim=1,
                    )
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        print(f"{scheme} 折 {fold['fold']} 轮 {epoch}/{epochs}", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("请先启用 GPU")
    csv = PROJECT / "data/Code/Task1_to_3_original_Promise_NFR_dataset/promise_nfr.csv"
    raw = pd.read_csv(csv)
    frame = raw.loc[raw["NFR"].eq(1)].copy()
    original = frame["class"]
    labels = original.map({name: i for i, name in enumerate(NAMES)}).fillna(4).to_numpy(dtype=int)
    mn_labels = labels.copy()
    mn_labels[(labels == 4) & ~original.eq("MN").to_numpy()] = 5
    if len(raw) != 625 or pd.Series(labels).value_counts().reindex(range(5)).tolist() != [67, 66, 62, 54, 121]:
        raise ValueError("原始 CSV 的样本数量与历史实验不符")
    splits = make_splits({"task": 2, "labels": labels, "names": NAMES}, n_splits=10, seed=42)
    if [int(original.iloc[f["validation"]].eq("MN").sum()) for f in splits[:3]] != [2, 0, 4]:
        raise ValueError("前三折验证集的 MN 数量与历史日志不符")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "provenance": "Splits reconstructed from seed 42 and original CSV. Best epochs and comparison scores transcribed from logs.",
        "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_csv_rows": frame.index.tolist(), "splits": splits,
        "model": MODEL, "reference_pct_and_epoch": [dict(
            (key, {"epoch": value[0], "weighted_f1_pct": value[1]}) for key, value in row.items()
        ) for row in REFERENCE],
        "torch": str(torch.__version__), "sklearn": sklearn.__version__,
        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    config_path = out / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("已有结果的代码、数据或环境不同，请使用新的输出目录")
    else:
        save_json(config_path, config)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    metrics, details = [], []
    for fold, reference in zip(splits[:3], REFERENCE):
        fold_id = fold["fold"]
        indices = fold["validation"]
        truth = labels[indices]
        is_mn = original.iloc[indices].eq("MN").to_numpy()
        for scheme, (epochs, prior) in reference.items():
            path = out / f"{scheme}_fold_{fold_id}.json"
            if path.is_file():
                record = json.loads(path.read_text(encoding="utf-8"))
                assert record["indices"] == indices and record["epoch"] == epochs
                predictions = record["predictions"]
            else:
                predictions = replay(
                    tokenizer, frame["RequirementText"].tolist(),
                    mn_labels if scheme == "mn" else labels, fold, scheme, epochs,
                )
                save_json(path, {"indices": indices, "epoch": epochs, "predictions": predictions})

            pred = pd.Series(predictions).to_numpy(dtype=int)
            score = 100 * f1_score(truth, pred, labels=range(4), average="weighted", zero_division=0)
            metrics.append({
                "fold": fold_id, "scheme": scheme, "epoch": epochs,
                "weighted_f1_pct": score, "historical_f1_pct": prior,
                "delta_from_history_pp": score - prior,
                "o_f1_pct": 100 * f1_score(truth == 2, pred == 2, zero_division=0),
                "mn_to_o": int((is_mn & (pred == 2)).sum()),
                "other_to_o": int(((truth == 4) & (pred == 2)).sum()),
                "o_to_other": int(((truth == 2) & (pred == 4)).sum()),
                "mn_count": int(is_mn.sum()),
            })
            for index, predicted in zip(indices, predictions):
                details.append({
                    "fold": fold_id, "scheme": scheme,
                    "source_csv_row": int(frame.index[index]), "original_label": original.iloc[index],
                    "true_label": NAMES[labels[index]], "predicted_label": NAMES[predicted],
                })

    table = pd.DataFrame(metrics)
    table.to_csv(out / "paired_metrics.csv", index=False)
    pd.DataFrame(details).to_csv(out / "paired_predictions.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
