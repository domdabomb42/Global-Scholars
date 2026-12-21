"""Train BERTweet, DeBERTa, and mBERT on four generated classes plus election tweets.

Uses the same base checkpoints, tokenization length, batch/accumulation sizes,
optimizer defaults, learning rate, and held-out synthetic splits as the
combined four-class runner. Election tweet accounts are disjoint across splits.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

HERE = Path(__file__).resolve().parent
MODEL_CODE = HERE.parent
FOUR_SCRIPT = MODEL_CODE / "PromptDiversityV2" / "train_evaluate_four_class.py"
AUTHENTIC_PATH = MODEL_CODE.parent / "AuthenticTweets" / "election2020_sample_5000.jsonl"
sys.path.insert(0, str(MODEL_CODE))
sys.path.insert(0, str(HERE))
from shared.core import TweetDataset  # noqa: E402
from text_cleaning import HASHTAG_MARK, MENTION, URL, clean_text, is_retweet  # noqa: E402

spec = importlib.util.spec_from_file_location("combined_four_class", FOUR_SCRIPT)
four = importlib.util.module_from_spec(spec)
spec.loader.exec_module(four)

CLASSES = (*four.CLASSES, "AuthenticAmerican")
OTHER = "otherLanguages"
BASE = {**four.BASE, "mBERT": "google-bert/bert-base-multilingual-cased"}
DEFAULT_EPOCHS = {"BERTweet": 3, "DeBERTa": 3, "mBERT": 3}
MBERT_REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def authentic_splits(seed):
    rows = [json.loads(line) for line in AUTHENTIC_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 5000 or [row.get("sample_index") for row in rows] != list(range(1, 5001)):
        raise ValueError("Expected the ordered, complete 5,000-row election tweet sample")
    frame = pd.DataFrame(rows)
    if frame.account_id.isna().any() or frame.text.isna().any() or frame.text.str.strip().eq("").any():
        raise ValueError("Election tweet sample has missing account IDs or text")
    if frame.text.str.strip().str.casefold().duplicated().any():
        raise ValueError("Election tweet sample contains duplicate text")
    groups = frame.groupby("account_id").size().to_dict()
    accounts = sorted(groups)
    random.Random(seed).shuffle(accounts)
    assignment = {}
    train_count = validation_count = 0
    for account in accounts:
        if train_count < 3500:
            split = "train"
            train_count += groups[account]
        elif validation_count < 750:
            split = "validation"
            validation_count += groups[account]
        else:
            split = "test"
        assignment[account] = split
    frame["split"] = frame.account_id.map(assignment)
    frame["tweet_id"] = frame.sample_index.map(lambda index: f"E20-{index:05d}")
    frame["label4"] = 4  # TweetDataset reads this numeric column for any class count.
    frame["four_class_label"] = CLASSES[4]
    frame["source"] = "Election2020"
    frame["task_family_id"] = "Election2020:" + frame.account_id.astype(str)
    keep = ["tweet_id", "text", "label4", "four_class_label", "task_family_id", "split", "source", "account_id", "sample_index"]
    return {split: frame.loc[frame.split.eq(split), keep].reset_index(drop=True)
            for split in ("train", "validation", "test")}


def clean_frame(frame):
    frame = frame.loc[~frame.text.map(is_retweet)].copy()
    frame["text"] = frame.text.map(clean_text)
    frame = frame.loc[frame.text.ne("")].reset_index(drop=True)
    if (frame.text.str.contains(URL).any() or frame.text.str.contains(MENTION).any()
            or frame.text.str.contains(HASHTAG_MARK).any()
            or frame.text.str.contains(r"\s{2,}").any()):
        raise ValueError("A cleaned tweet retains a URL, username, hashtag marker, or repeated whitespace")
    return frame


def load_data(seed):
    synthetic, synthetic_hash = four.load_data(seed)
    authentic = authentic_splits(seed)
    frames = {split: clean_frame(pd.concat([synthetic[split], authentic[split]], ignore_index=True, sort=False))
              for split in synthetic}
    combined = pd.concat(frames.values(), ignore_index=True).assign(
        key=lambda frame: frame.text.str.casefold())
    groups = combined.groupby("key").agg(splits=("split", "nunique"), labels=("label4", "nunique"))
    ambiguous = set(groups.index[(groups.splits > 1) | (groups.labels > 1)])
    if ambiguous:
        print(f"Excluding {combined.key.isin(ambiguous).sum()} cleaned tweets in "
              f"{len(ambiguous)} texts shared across splits or classes", flush=True)
        frames = {split: frame.loc[~frame.text.str.casefold().isin(ambiguous)].reset_index(drop=True)
                  for split, frame in frames.items()}
    families = {split: set(frame.task_family_id) for split, frame in frames.items()}
    if any(families[left] & families[right] for left, right in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Account/task-family leakage across splits")
    if any(set(frame.label4) != set(range(5)) for frame in frames.values()):
        raise ValueError("A combined split lacks a trained class")
    if pd.concat(frames.values()).assign(key=lambda x: x.text.str.casefold()).groupby("key").split.nunique().gt(1).any():
        raise ValueError("Exact tweet text crosses splits")
    return frames, synthetic_hash, sha256(AUTHENTIC_PATH)


def evaluate(model, tokenizer, frames, other, output, batch_size):
    device = next(model.parameters()).device
    validation = frames["validation"]
    val_prob = four.predict(model, tokenizer, validation, batch_size, device)
    val_true = validation.label4.to_numpy(dtype=int)
    cutoff = float(np.quantile(val_prob[np.arange(len(val_true)), val_true], .05))
    report = {"classes_trained": list(CLASSES), "evaluation_only_class": OTHER,
              "rejection_cutoff": cutoff,
              "cutoff_rule": "5th percentile of true-class probability on known-class validation"}
    outputs = []
    for dataset, frame in (("test", frames["test"]), (OTHER, other)):
        prob = four.predict(model, tokenizer, frame, batch_size, device)
        raw = prob.argmax(axis=1)
        rejected = prob.max(axis=1) < cutoff
        predicted = np.where(rejected, len(CLASSES), raw)
        result = frame.drop(columns="text").copy()
        result["dataset"] = dataset
        result["true_class"] = frame.four_class_label if dataset == "test" else OTHER
        result["predicted_class"] = [(*CLASSES, OTHER)[index] for index in predicted]
        result["predicted_five_class"] = [CLASSES[index] for index in raw]
        for index, name in enumerate(CLASSES):
            result[f"probability_{name}"] = prob[:, index]
        outputs.append(result)
        if dataset == "test":
            truth = frame.label4.to_numpy(dtype=int)
            report["known_five_class"] = {"n": len(frame),
                "accuracy": float(accuracy_score(truth, raw)),
                "macro_f1": float(f1_score(truth, raw, average="macro")),
                "confusion_label_order": list(CLASSES),
                "confusion_matrix": confusion_matrix(truth, raw, labels=list(range(5))).tolist(),
                "classification_report": classification_report(truth, raw, labels=list(range(5)),
                    target_names=CLASSES, output_dict=True, zero_division=0),
                "by_source": {source: {"n": len(group), "accuracy": float(accuracy_score(
                    group.label4, raw[group.index.to_numpy()]))}
                    for source, group in frame.groupby("source")}}
            report["known_rejection_rate"] = float(rejected.mean())
        else:
            report["other_languages"] = {"n": len(frame),
                "rejection_recall": float(rejected.mean()),
                "by_source": {source: {"n": len(group),
                    "rejection_recall": float(rejected[group.index.to_numpy()].mean())}
                    for source, group in frame.groupby("source")}}
    all_predictions = pd.concat(outputs, ignore_index=True)
    report["six_way_accuracy_with_other_languages"] = float(accuracy_score(
        all_predictions.true_class, all_predictions.predicted_class))
    all_predictions.to_parquet(output / "predictions.parquet", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def train_one(name, frames, other, root, args):
    output = root / name
    if (output / "complete.json").is_file():
        print(f"Already complete: {output}", flush=True)
        return
    if output.exists():
        raise RuntimeError(f"Incomplete run exists; inspect before retrying: {output}")
    load_options = {"local_files_only": name != "mBERT"}
    if name == "mBERT":
        load_options["revision"] = MBERT_REVISION
    tokenizer = AutoTokenizer.from_pretrained(BASE[name], use_fast=name != "DeBERTa", **load_options)
    model = AutoModelForSequenceClassification.from_pretrained(BASE[name], num_labels=5,
        ignore_mismatched_sizes=True, **load_options)
    model.config.id2label = dict(enumerate(CLASSES))
    model.config.label2id = {label: index for index, label in enumerate(CLASSES)}
    output.mkdir(parents=True)
    train = frames["train"] if not args.smoke else pd.concat([
        group.head(1) for _, group in frames["train"].groupby(["source", "label4"])], ignore_index=True)
    validation = frames["validation"] if not args.smoke else pd.concat([
        group.head(1) for _, group in frames["validation"].groupby(["source", "label4"])], ignore_index=True)
    test = frames["test"] if not args.smoke else pd.concat([
        group.head(1) for _, group in frames["test"].groupby(["source", "label4"])], ignore_index=True)
    eval_other = other if not args.smoke else other.groupby(["source", "prompt_language"]).head(1).reset_index(drop=True)
    early_stop = args.early_stopping_patience is not None
    config = TrainingArguments(output_dir=str(output / "work"), num_train_epochs=args.epoch_map[name],
        max_steps=2 if args.smoke else -1, learning_rate=args.learning_rate,
        per_device_train_batch_size=2 if args.smoke else (4 if name == "BERTweet" else 2),
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=2 if args.smoke else (8 if name == "BERTweet" else 16),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if args.smoke else "epoch",
        save_strategy="epoch" if early_stop else "no",
        load_best_model_at_end=early_stop,
        metric_for_best_model="macro_f1" if early_stop else None,
        greater_is_better=True if early_stop else None,
        save_total_limit=2 if early_stop else None,
        logging_steps=1 if args.smoke else 100, report_to="none", seed=args.seed,
        dataloader_num_workers=0)
    trainer = Trainer(model=model, args=config,
        train_dataset=TweetDataset(train, tokenizer, False, 128),
        eval_dataset=TweetDataset(validation, tokenizer, False, 128),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda result: {"macro_f1": f1_score(result.label_ids,
            result.predictions.argmax(axis=1), average="macro")},
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]
        if early_stop else None)
    trainer.train()
    checkpoint = output / "model"
    trainer.save_model(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    evaluate(model, tokenizer, {"validation": validation, "test": test}, eval_other,
             output, args.eval_batch_size)
    (output / "complete.json").write_text(json.dumps({"model": name, "base": BASE[name],
        "epochs": args.epoch_map[name], "epochs_completed": trainer.state.epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "best_validation_macro_f1": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
        "other_languages_rows": len(eval_other), "smoke": args.smoke}, indent=2) + "\n", encoding="utf-8")
    print(f"Finished {name}: {output / 'metrics.json'}", flush=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, help="Override epoch count for selected model(s)")
    parser.add_argument("--early-stopping-patience", type=int,
                        help="Stop after this many validation epochs without macro-F1 improvement")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--model", choices=["BERTweet", "DeBERTa", "mBERT", "all"], default="all")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Two optimizer steps per model with tiny evaluation")
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs < 1) or args.learning_rate <= 0 or args.eval_batch_size < 1:
        parser.error("epochs, learning rate, and eval batch size must be positive")
    if args.early_stopping_patience is not None and args.early_stopping_patience < 1:
        parser.error("early stopping patience must be positive")
    if args.smoke and args.early_stopping_patience is not None:
        parser.error("early stopping requires full epoch evaluation; omit --smoke")
    args.epoch_map = DEFAULT_EPOCHS.copy()
    if args.epochs is not None:
        for name in BASE if args.model == "all" else (args.model,):
            args.epoch_map[name] = args.epochs
    if not torch.cuda.is_available() and not (args.allow_cpu or args.smoke):
        parser.error("CUDA unavailable; use --allow-cpu for CPU training")
    frames, synthetic_hash, authentic_hash = load_data(args.seed)
    other = clean_frame(four.load_other_languages(set(frames["test"].task_family_id)))
    language_hash = four.language_digest()
    schedule = "_".join(str(args.epoch_map[name]) for name in BASE)
    cleaning_hash = sha256(HERE / "text_cleaning.py")[:12]
    early_stop_suffix = (f"_es{args.early_stopping_patience}"
                         if args.early_stopping_patience is not None else "")
    root = HERE / ("smoke" if args.smoke else "run") / f"epochs_{schedule}_seed_{args.seed}_{synthetic_hash}_{authentic_hash[:12]}_{language_hash}_clean_{cleaning_hash}{early_stop_suffix}"
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "epochs": args.epoch_map, "learning_rate": args.learning_rate,
        "synthetic_input_hash": synthetic_hash, "authentic_input_sha256": authentic_hash,
        "language_input_hash": language_hash, "cleaning_sha256_prefix": cleaning_hash,
        "cleaning": "Remove retweets, URLs, usernames, hashtag markers, and repeated whitespace uniformly",
        "classes_trained": list(CLASSES),
        "evaluation_only_class": OTHER,
        "row_counts": {split: {f"{source}:{label}": int(count) for (source, label), count in
            frame.groupby(["source", "four_class_label"]).size().items()}
            for split, frame in frames.items()}, "other_languages_rows": len(other)}
    if args.early_stopping_patience is not None:
        manifest["early_stopping_patience"] = args.early_stopping_patience
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError(f"Run settings changed for existing output: {root}")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for split, frame in frames.items():
        path = root / f"{split}.parquet"
        if not path.exists():
            frame.to_parquet(path, index=False)
    if not (root / "otherLanguages.parquet").exists():
        other.to_parquet(root / "otherLanguages.parquet", index=False)
    print("Rows:", {split: len(frame) for split, frame in frames.items()}, flush=True)
    for name in BASE if args.model == "all" else (args.model,):
        train_one(name, frames, other, root, args)


if __name__ == "__main__":
    main()
