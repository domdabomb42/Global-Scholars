"""Train BERTweet then DeBERTa on four generators; evaluate four classes plus unseen languages.

Run from any directory with the project Python environment. No network data generation occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

HERE = Path(__file__).resolve().parent
MODEL_CODE = HERE.parent
DATA = MODEL_CODE.parent / "QWENDataGeneration"
sys.path.insert(0, str(MODEL_CODE))
from shared.core import TweetDataset  # noqa: E402

CLASSES = ("Original", "NoHide", "Hide", "HideSmart")
OTHER = "otherLanguages"
BASE = {"BERTweet": "vinai/bertweet-base", "DeBERTa": "microsoft/deberta-v3-base",
        "mBERT": "google-bert/bert-base-multilingual-cased"}
MBERT_REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
SOURCES = {
    "Gemini": DATA / "Gemini" / "PromptDiversityV2",
    "Groq": DATA / "Groq" / "PromptDiversityV2",
    "Cloudflare": DATA / "CloudflareWorkersAI" / "PromptDiversityV2",
}
QWEN = DATA / "PromptDiversityV2" / "data"


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return pd.DataFrame(json.loads(line) for line in stream if line.strip())


def normalize(frame, source, split=None):
    frame = frame.copy()
    if "tweet_text" in frame:
        frame["text"] = frame["tweet_text"]
    if "four_class_label" not in frame:
        frame["four_class_label"] = frame["class"]
    frame["label4"] = frame["label4"].astype(int)
    frame["source"] = source
    if split is not None:
        frame["split"] = split
    needed = {"tweet_id", "text", "label4", "four_class_label", "task_family_id", "split"}
    if not needed.issubset(frame) or frame.empty:
        raise ValueError(f"Missing columns or rows for {source}: {needed - set(frame)}")
    if (frame.tweet_id.duplicated().any() or frame.text.isna().any()
            or frame.text.astype(str).str.strip().eq("").any()
            or not frame.apply(lambda row: row.four_class_label == CLASSES[row.label4], axis=1).all()):
        raise ValueError(f"Invalid IDs, text, or labels in {source}")
    return frame[["tweet_id", "text", "label4", "four_class_label", "task_family_id", "split", "source"]]


def family_splits(seed):
    rng = random.Random(seed)
    families = [f"TF-{i:03d}" for i in range(26, 51)]
    rng.shuffle(families)
    return {family: ("train" if i < 17 else "validation" if i < 21 else "test")
            for i, family in enumerate(families)}


def load_data(seed):
    parts = []
    paths = []
    qwen_family = {}
    for split in ("train", "validation", "test"):
        path = QWEN / "primaryEnglish" / "splits" / f"{split}.parquet"
        paths.append(path)
        frame = normalize(pd.read_parquet(path), "Qwen", split)
        parts.append(frame)
        for family in frame.task_family_id.unique():
            if family in qwen_family:
                raise ValueError(f"Qwen family in multiple splits: {family}")
            qwen_family[family] = split
    if len(qwen_family) != 25:
        raise ValueError("Expected 25 Qwen task families")
    later_family = family_splits(seed)
    for source, root in SOURCES.items():
        files = [root / "data" / cls / "tweets.jsonl" for cls in CLASSES]
        paths.extend(files)
        frame = pd.concat([jsonl(path) for path in files], ignore_index=True)
        mapping = qwen_family if source == "Groq" else later_family
        if not set(frame.task_family_id).issubset(mapping):
            raise ValueError(f"Unexpected task family in {source}")
        frame["split"] = frame.task_family_id.map(mapping)
        parts.append(normalize(frame, source))
    combined = pd.concat(parts, ignore_index=True)
    if combined.tweet_id.duplicated().any():
        raise ValueError("Duplicate tweet IDs across generators")
    for (source, split), frame in combined.groupby(["source", "split"]):
        if set(frame.label4) != set(range(4)):
            raise ValueError(f"{source} {split} lacks one or more classes")
    overlap = combined.assign(key=combined.text.str.strip().str.casefold()).groupby("key").split.nunique()
    if (overlap > 1).any():
        raise ValueError(f"Exact text leakage across splits: {(overlap > 1).sum()} texts")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(DATA)).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return {split: combined[combined.split == split].reset_index(drop=True)
            for split in ("train", "validation", "test")}, digest.hexdigest()[:12]


def load_other_languages(test_families):
    parts = []
    qwen_path = QWEN / "promptLanguageEvaluation" / "evaluation.parquet"
    qwen = pd.read_parquet(qwen_path)
    qwen["text"] = qwen.tweet_text
    qwen["source"] = "Qwen"
    parts.append(qwen)
    for source, root in SOURCES.items():
        path = root / "languageEvaluationData" / "splits" / "test.jsonl"
        frame = jsonl(path)
        frame["source"] = source
        parts.append(frame)
    other = pd.concat(parts, ignore_index=True, sort=False)
    other = other[other.task_family_id.isin(test_families)
                  & other.prompt_language.isin({"Spanish", "Ukrainian", "Chinese"})].copy().reset_index(drop=True)
    if other.empty or set(other.prompt_language) != {"Spanish", "Ukrainian", "Chinese"}:
        raise ValueError("Invalid held-out otherLanguages data")
    if other.tweet_id.duplicated().any() or other.text.isna().any():
        raise ValueError("Invalid otherLanguages IDs or text")
    return other[["tweet_id", "text", "task_family_id", "prompt_language", "source"]]


def language_digest():
    paths = [QWEN / "promptLanguageEvaluation" / "evaluation.parquet"]
    paths += [root / "languageEvaluationData" / "splits" / "test.jsonl"
              for root in SOURCES.values()]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(DATA)).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()[:12]


def predict(model, tokenizer, frame, batch_size, device):
    model.eval()
    pieces = []
    for start in range(0, len(frame), batch_size):
        encoded = tokenizer(frame.text.iloc[start:start + batch_size].tolist(), padding=True,
                            truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**encoded).logits
        pieces.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(pieces)


def evaluate(model, tokenizer, frames, other, output, batch_size):
    device = next(model.parameters()).device
    val_prob = predict(model, tokenizer, frames["validation"], batch_size, device)
    val_true = frames["validation"].label4.to_numpy()
    # Set the rejection cutoff using known-class validation data only.
    cutoff = float(np.quantile(val_prob[np.arange(len(val_true)), val_true], .05))
    reports = {"rejection_cutoff": cutoff, "cutoff_rule": "5th percentile of true-class probability on known-class validation"}
    predictions = []
    for name, frame in (("test", frames["test"]), (OTHER, other)):
        prob = predict(model, tokenizer, frame, batch_size, device)
        raw = prob.argmax(axis=1)
        rejected = prob.max(axis=1) < cutoff
        labels = np.where(rejected, 4, raw)
        result = frame.drop(columns="text").copy()
        result["dataset"] = name
        result["true_class"] = frame.four_class_label if name == "test" else OTHER
        result["predicted_class"] = [(*CLASSES, OTHER)[i] for i in labels]
        result["predicted_four_class"] = [CLASSES[i] for i in raw]
        for i, cls in enumerate(CLASSES):
            result[f"probability_{cls}"] = prob[:, i]
        predictions.append(result)
        if name == "test":
            truth = frame.label4.to_numpy()
            reports["known_four_class"] = {
                "n": len(frame), "accuracy": accuracy_score(truth, raw),
                "macro_f1": f1_score(truth, raw, average="macro"),
                "classification_report": classification_report(truth, raw, labels=list(range(4)),
                    target_names=CLASSES, output_dict=True, zero_division=0),
                "by_source": {source: {"n": len(group),
                    "accuracy": accuracy_score(group.label4, raw[group.index.to_numpy()])}
                    for source, group in frame.groupby("source")}}
            reports["known_rejection_rate"] = float(rejected.mean())
        else:
            reports["other_languages"] = {"n": len(frame), "rejection_recall": float(rejected.mean()),
                "by_source": {source: {"n": len(group),
                    "rejection_recall": float(rejected[group.index.to_numpy()].mean())}
                    for source, group in frame.groupby("source")}}
    all_predictions = pd.concat(predictions, ignore_index=True)
    reports["five_class_accuracy"] = accuracy_score(all_predictions.true_class, all_predictions.predicted_class)
    reports["five_class_confusion"] = confusion_matrix(all_predictions.true_class,
        all_predictions.predicted_class, labels=[*CLASSES, OTHER]).tolist()
    reports["confusion_label_order"] = [*CLASSES, OTHER]
    all_predictions.to_parquet(output / "predictions.parquet", index=False)
    (output / "metrics.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


def train_one(name, frames, other, root, args):
    output = root / name
    if (output / "complete.json").exists():
        print(f"Already complete: {output}", flush=True)
        return
    if output.exists():
        raise RuntimeError(f"Incomplete run exists; inspect it before retrying: {output}")
    base = BASE[name]
    load_options = {"local_files_only": name != "mBERT"}
    if name == "mBERT":
        load_options["revision"] = MBERT_REVISION
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=name != "DeBERTa", **load_options)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=4,
        ignore_mismatched_sizes=True, **load_options)
    output.mkdir(parents=True)
    model.config.id2label = dict(enumerate(CLASSES))
    model.config.label2id = {cls: i for i, cls in enumerate(CLASSES)}
    train = frames["train"] if not args.smoke else pd.concat([
        group.head(1) for _, group in frames["train"].groupby(["source", "label4"])], ignore_index=True)
    validation = frames["validation"] if not args.smoke else pd.concat([
        group.head(1) for _, group in frames["validation"].groupby(["source", "label4"])], ignore_index=True)
    test_frames = frames if not args.smoke else {**frames,
        "test": pd.concat([group.head(1) for _, group in frames["test"].groupby(["source", "label4"])], ignore_index=True)}
    eval_other = other if not args.smoke else other.groupby(["source", "prompt_language"]).head(1).reset_index(drop=True)
    config = TrainingArguments(output_dir=str(output / "work"),
        num_train_epochs=args.epochs, max_steps=2 if args.smoke else -1,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=2 if args.smoke else (4 if name == "BERTweet" else 2),
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=2 if args.smoke else (8 if name == "BERTweet" else 16),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch" if not args.smoke else "no", save_strategy="no",
        logging_steps=1 if args.smoke else 100, report_to="none", seed=args.seed,
        dataloader_num_workers=0)
    trainer = Trainer(model=model, args=config,
        train_dataset=TweetDataset(train, tokenizer, False, 128),
        eval_dataset=TweetDataset(validation, tokenizer, False, 128),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids,
            p.predictions.argmax(axis=1), average="macro")})
    trainer.train()
    checkpoint = output / "model"
    trainer.save_model(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    evaluate(model, tokenizer, {**test_frames, "validation": validation}, eval_other,
             output, args.eval_batch_size)
    (output / "complete.json").write_text(json.dumps({"model": name, "base": base,
        "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test_frames["test"]),
        "other_languages_rows": len(eval_other), "smoke": args.smoke}, indent=2) + "\n", encoding="utf-8")
    print(f"Finished {name}: {output / 'metrics.json'}", flush=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_existing(name, frames, other, root, batch_size):
    output = root / name
    checkpoint = output / "model"
    if not (output / "complete.json").is_file() or not checkpoint.is_dir():
        raise FileNotFoundError(f"Completed {name} model missing: {checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                              use_fast=name != "DeBERTa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint,
        local_files_only=True).to(device)
    evaluate(model, tokenizer, frames, other, output, batch_size)
    print(f"Evaluated {name}: {output / 'metrics.json'}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "fourClassCombined")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--model", choices=["BERTweet", "DeBERTa", "mBERT", "both"], default="both")
    parser.add_argument("--evaluate-only", action="store_true", help="Re-evaluate completed checkpoints without training")
    parser.add_argument("--smoke", action="store_true", help="One optimizer step per model and tiny evaluation samples")
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0 or args.eval_batch_size < 1:
        parser.error("epochs, learning rate, and evaluation batch size must be positive")
    if not torch.cuda.is_available() and not (args.allow_cpu or args.smoke or args.evaluate_only):
        parser.error("CUDA unavailable; pass --allow-cpu to train on CPU")
    frames, digest = load_data(args.seed)
    train_families = set(frames["train"].task_family_id)
    val_families = set(frames["validation"].task_family_id)
    test_families = set(frames["test"].task_family_id)
    if train_families & val_families or train_families & test_families or val_families & test_families:
        raise ValueError("Task family leakage across splits")
    other = load_other_languages(test_families)
    lang_hash = language_digest()
    root = args.output.resolve() / ("smoke" if args.smoke else "run") / f"seed_{args.seed}_{digest}_{lang_hash}"
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"input_hash": digest, "language_input_hash": lang_hash,
        "seed": args.seed, "epochs": args.epochs, "learning_rate": args.learning_rate,
        "classes_trained": list(CLASSES),
        "evaluation_only_class": OTHER,
        "row_counts": {split: frame.groupby(["source", "four_class_label"]).size().to_dict()
                       for split, frame in frames.items()},
        "other_languages_rows": len(other)}
    manifest["row_counts"] = {split: {f"{source}:{cls}": int(count)
        for (source, cls), count in counts.items()} for split, counts in manifest["row_counts"].items()}
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError(f"Run settings changed for existing output: {root}")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for split, frame in frames.items():
        snapshot = root / f"{split}.parquet"
        if not snapshot.exists():
            frame.to_parquet(snapshot, index=False)
    if not (root / "otherLanguages.parquet").exists():
        other.to_parquet(root / "otherLanguages.parquet", index=False)
    print(f"Input snapshot {digest}; split rows: " + str({k: len(v) for k, v in frames.items()}), flush=True)
    selected = ("BERTweet", "DeBERTa") if args.model == "both" else (args.model,)
    evaluation_frames = frames
    evaluation_other = other
    if args.smoke and args.evaluate_only:
        evaluation_frames = {split: pd.concat([group.head(1)
            for _, group in frame.groupby(["source", "label4"])], ignore_index=True)
            for split, frame in frames.items()}
        evaluation_other = other.groupby(["source", "prompt_language"]).head(1).reset_index(drop=True)
    for name in selected:  # insertion order: BERTweet, then DeBERTa
        if args.evaluate_only:
            evaluate_existing(name, evaluation_frames, evaluation_other, root, args.eval_batch_size)
        else:
            train_one(name, frames, other, root, args)


if __name__ == "__main__":
    main()
