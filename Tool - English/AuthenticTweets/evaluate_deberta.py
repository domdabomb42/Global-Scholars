"""Run the completed combined four-class DeBERTa on 1,000 election tweets."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "ModelCode" / "PromptDiversityV2" / "fourClassCombined" / "run"
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")


def latest_checkpoint():
    runs = [path for path in RUNS.iterdir() if (path / "DeBERTa" / "complete.json").is_file()
            and (path / "DeBERTa" / "model" / "model.safetensors").is_file()]
    if not runs:
        raise FileNotFoundError(f"No completed combined DeBERTa checkpoint in {RUNS}")
    run = max(runs, key=lambda path: (path / "DeBERTa" / "complete.json").stat().st_mtime)
    return run / "DeBERTa" / "model"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    sample_path = HERE / "election2020_sample_5000.jsonl"
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 5000 or [row["sample_index"] for row in rows] != list(range(1, 5001)):
        raise ValueError("Expected ordered 5,000-tweet sample")
    if any(row["experiment_partition"] != "inference_1000" for row in rows[:1000]):
        raise ValueError("First 1,000 sample rows are not the inference partition")
    if any(row["experiment_partition"] != "reserved_4000" for row in rows[1000:]):
        raise ValueError("Remaining 4,000 sample rows are not reserved")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else latest_checkpoint()
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if [config["id2label"][str(i)] for i in range(4)] != list(CLASSES):
        raise ValueError("Checkpoint class mapping does not match the four-class task")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint,
        local_files_only=True).to(device).eval()
    inference_rows = rows[:1000]
    scores = []
    for start in range(0, 1000, args.batch_size):
        texts = [row["text"] for row in inference_rows[start:start + args.batch_size]]
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=128,
                           return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits
        scores.extend(torch.softmax(logits.float(), dim=-1).cpu().numpy().tolist())
    probability = np.asarray(scores, dtype=float)
    if probability.shape != (1000, 4):
        raise RuntimeError(f"Unexpected probability shape: {probability.shape}")
    frame = pd.DataFrame(inference_rows)
    predicted = probability.argmax(axis=1)
    frame["predicted_class"] = [CLASSES[index] for index in predicted]
    for index, name in enumerate(CLASSES):
        frame[f"probability_{name}"] = probability[:, index]
    frame["probability_non_Original"] = probability[:, 1:].sum(axis=1)
    frame["predicted_Original_vs_non_Original"] = np.where(
        probability[:, 0] >= .5, "Original", "non-Original")
    output = HERE / "election2020_deberta_predictions_first_1000.parquet"
    frame.to_parquet(output, index=False)
    report = {"model": "DeBERTa v3 base, fine-tuned four-class combined run",
              "checkpoint": str(checkpoint),
              "checkpoint_sha256": file_hash(checkpoint / "model.safetensors"),
              "sample_sha256": file_hash(sample_path), "n": len(frame),
              "device": str(device), "prediction_counts": dict(Counter(frame.predicted_class)),
              "binary_prediction_counts": dict(Counter(frame.predicted_Original_vs_non_Original)),
              "mean_probabilities": {name: float(probability[:, index].mean())
                                     for index, name in enumerate(CLASSES)},
              "mean_probability_non_Original": float(probability[:, 1:].sum(axis=1).mean()),
              "interpretation": "Unlabeled authentic tweets: these are model outputs, not accuracy measurements. The model was trained on generated tweets and has no human-authored class."}
    (HERE / "election2020_deberta_summary_first_1000.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(frame)} predictions to {output}")
    print("Four-class predictions:", report["prediction_counts"])
    print("Original vs non-Original:", report["binary_prediction_counts"])


if __name__ == "__main__":
    main()
