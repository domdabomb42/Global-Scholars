"""Balanced BERTweet/DeBERTa binary training for Qwen Prompt Diversity V2."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import Sampler
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_CODE = ROOT.parent
QROOT = MODEL_CODE.parent / "QWENDataGeneration" / "PromptDiversityV2"
GEMINI_V2 = MODEL_CODE.parent / "QWENDataGeneration" / "Gemini" / "PromptDiversityV2" / "data" / "splits" / "test.jsonl"
GEMINI_DATA = GEMINI_V2.parent.parent
sys.path.insert(0, str(MODEL_CODE))
from shared.core import TweetDataset  # noqa: E402
from shared.step_early_stopping import StepEarlyStopping  # noqa: E402

BASE = {"BERTweet": "vinai/bertweet-base", "DeBERTa": "microsoft/deberta-v3-base"}
COUNTS = {"Original": 10000, "NoHide": 3334, "Hide": 3333, "HideSmart": 3333}


def run_name(rate, seed):
    return f"lr_{rate:.0e}_seed_{seed}"


def load_primary(split):
    path = QROOT / "data" / "primaryEnglish" / "splits" / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Finalize V2 generation first: {path}")
    frame = pd.read_parquet(path)
    if (frame.empty or set(frame.four_class_label) != set(COUNTS)
            or set(frame.dataset_role) != {"primaryEnglish"}
            or any(int(family.split("-")[1]) > 25 for family in frame.task_family_id)):
        raise RuntimeError(f"Invalid primary split: {path}")
    frame["text"] = frame.tweet_text
    return frame


def freeze_partial_gemini():
    """Capture currently saved complete Gemini rows in a content-addressed snapshot."""
    rows = []
    for name in COUNTS:
        path = GEMINI_DATA / name / "tweets.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"No saved Gemini tweets for {name}: {path}")
        with path.open(encoding="utf-8") as file:
            rows.extend(json.loads(line) for line in file if line.strip())
    rows.sort(key=lambda row: row["tweet_id"])
    if not rows or len({row["tweet_id"] for row in rows}) != len(rows):
        raise RuntimeError("Gemini partial snapshot is empty or has duplicate IDs")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    snapshot = ROOT / "trainingOutputCombined" / "snapshots" / f"gemini_{digest}.jsonl"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.exists():
        if snapshot.read_text(encoding="utf-8") != payload:
            raise RuntimeError(f"Snapshot hash collision: {snapshot}")
    else:
        temporary = snapshot.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(snapshot)
    print(f"Frozen {len(rows)} Gemini tweets at {snapshot}")
    return snapshot, digest


def load_combined(split, seed, gemini_path=GEMINI_V2, partial=False):
    """Mix Qwen primary splits with family-disjoint Gemini V2 splits."""
    qwen = load_primary(split).copy()
    qwen["generator"] = "Qwen"
    if not gemini_path.exists():
        raise FileNotFoundError(f"Gemini V2 data missing: {gemini_path}")
    gemini = pd.read_json(gemini_path, lines=True)
    families = [f"TF-{number:03d}" for number in range(26, 51)]
    if ((not partial and len(gemini) != 4000)
            or (not partial and not gemini["class"].value_counts().reindex(COUNTS).eq(1000).all())
            or (not partial and not gemini.task_family_id.value_counts().reindex(families).eq(160).all())
            or not set(gemini.task_family_id).issubset(set(families))
            or set(gemini["class"]) != set(COUNTS)
            or not (gemini.label4 == gemini["class"].map(
                {name: index for index, name in enumerate(COUNTS)})).all()
            or gemini.tweet_id.duplicated().any()
            or set(gemini.generator) != {"Gemini"}):
        raise RuntimeError("Gemini V2 final file is incomplete or invalid")
    rng = random.Random(seed)
    rng.shuffle(families)
    selected = {"train": set(families[:17]), "validation": set(families[17:21]),
                "test": set(families[21:])}[split]
    gemini = gemini[gemini.task_family_id.isin(selected)].copy()
    gemini["four_class_label"] = gemini["class"]
    if gemini.empty or set(gemini.four_class_label) != set(COUNTS):
        raise RuntimeError(f"Gemini V2 {split} split lacks a class")
    combined = pd.concat([qwen, gemini], ignore_index=True, sort=False)
    if combined.tweet_id.duplicated().any():
        raise RuntimeError("Duplicate tweet IDs across generators")
    combined["text"] = combined["text"].fillna(combined.get("tweet_text"))
    combined["binary_label"] = (combined.label4.astype(int) > 0).astype(int)
    if combined.text.isna().any():
        raise RuntimeError("Missing tweet text in combined data")
    return combined


class BalancedEpochSampler(Sampler[int]):
    """Exactly 10k Original and 10k rotating positive exposures per epoch."""
    def __init__(self, frame, seed, exposure_path, smoke=False):
        self.frame = frame.reset_index(drop=True)
        self.seed = seed
        self.exposure_path = exposure_path
        self.smoke = smoke
        self.epoch = 0
        self.rng = random.Random(seed)
        self.indices = {cls: self.frame.index[self.frame.four_class_label == cls].tolist()
                        for cls in COUNTS}
        if any(not values for values in self.indices.values()):
            raise ValueError("Balanced sampler requires all four classes")
        self.queue = {cls: [] for cls in COUNTS}

    def __len__(self):
        return 16 if self.smoke else 20000

    def draw(self, cls, count):
        result = []
        while len(result) < count:
            if not self.queue[cls]:
                self.queue[cls] = self.indices[cls].copy()
                self.rng.shuffle(self.queue[cls])
            take = min(count - len(result), len(self.queue[cls]))
            result.extend(self.queue[cls][-take:])
            del self.queue[cls][-take:]
        return result

    def __iter__(self):
        self.epoch += 1
        targets = {cls: 4 for cls in COUNTS} if self.smoke else COUNTS
        sampled = [index for cls, count in targets.items() for index in self.draw(cls, count)]
        self.rng.shuffle(sampled)
        self.exposure_path.parent.mkdir(parents=True, exist_ok=True)
        with self.exposure_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"epoch": self.epoch, "seed": self.seed,
                                   "class_exposures": targets,
                                   "unique_tweets": len(set(sampled)),
                                   "total_exposures": len(sampled)}) + "\n")
        return iter(sampled)


class SourceBalancedEpochSampler(BalancedEpochSampler):
    """Draw equal counts per class and generator each epoch."""
    def __init__(self, frame, seed, exposure_path, smoke=False, per_cell=1000):
        super().__init__(frame, seed, exposure_path, smoke)
        self.per_cell = per_cell
        self.indices = {(source, cls): self.frame.index[
            (self.frame.generator == source) & (self.frame.four_class_label == cls)
        ].tolist() for source in ("Qwen", "Gemini") for cls in COUNTS}
        if any(not values for values in self.indices.values()):
            raise ValueError("Combined sampler requires all classes from both generators")
        self.queue = {key: [] for key in self.indices}

    def __len__(self):
        return 8 * self.per_cell

    def __iter__(self):
        self.epoch += 1
        targets = {key: self.per_cell for key in self.indices}
        sampled = [index for key, count in targets.items() for index in self.draw(key, count)]
        self.rng.shuffle(sampled)
        self.exposure_path.parent.mkdir(parents=True, exist_ok=True)
        with self.exposure_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"epoch": self.epoch, "seed": self.seed,
                                   "source_class_exposures": {f"{source}:{cls}": count
                                                              for (source, cls), count in targets.items()},
                                   "unique_tweets": len(set(sampled)),
                                   "total_exposures": len(sampled)}) + "\n")
        return iter(sampled)


class BalancedTrainer(Trainer):
    def __init__(self, *args, balanced_sampler=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.balanced_sampler = balanced_sampler

    def _get_train_sampler(self, train_dataset=None):
        return self.balanced_sampler


def train_one(args, model_name, learning_rate, seed):
    combined_root = ROOT / "trainingOutputCombined"
    if args.gemini_partial:
        combined_root = combined_root / f"partial_{args.snapshot_digest}"
    output = (combined_root if args.dataset == "qwen-gemini-v2" else ROOT / "trainingOutput") / ("smoke_step" if args.smoke else model_name) / (
        model_name if args.smoke else run_name(learning_rate, seed))
    if (output / "complete.json").exists():
        print(f"Already complete: {output}")
        return
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Partial training directory exists; review before retrying: {output}")
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; use --allow-cpu only for a tiny smoke test")
    loader = (lambda split: load_combined(split, seed, args.gemini_path, args.gemini_partial)) if args.dataset == "qwen-gemini-v2" else load_primary
    train = loader("train") if not args.smoke else args.smoke_frame
    validation = loader("validation") if not args.smoke else args.smoke_frame
    if not args.smoke:
        test_families = set(loader("test").task_family_id)
        if set(train.task_family_id) & set(validation.task_family_id) or (
                set(train.task_family_id) | set(validation.task_family_id)) & test_families:
            raise RuntimeError("Task family crosses primary splits")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    base = BASE[model_name]
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=model_name == "BERTweet", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2,
                                                               ignore_mismatched_sizes=True, local_files_only=True)
    model.config.id2label = {0: "Original", 1: "RussianPrompted"}
    model.config.label2id = {"Original": 0, "RussianPrompted": 1}
    sampler_class = SourceBalancedEpochSampler if args.dataset == "qwen-gemini-v2" and not args.smoke else BalancedEpochSampler
    sampler = sampler_class(train, seed, output / "epoch_exposures.jsonl", smoke=args.smoke,
                            per_cell=500 if args.gemini_partial else 1000) if sampler_class is SourceBalancedEpochSampler else sampler_class(
                                train, seed, output / "epoch_exposures.jsonl", smoke=args.smoke)
    callback = StepEarlyStopping(output, tokenizer, patience=args.patience,
                                 min_delta=args.early_stopping_threshold,
                                 checkpoint_steps=1 if args.smoke else args.checkpoint_steps)
    physical = 4 if model_name == "BERTweet" else 2
    accumulation = 8 if model_name == "BERTweet" else 16
    config = {"model": model_name, "base_checkpoint": base, "seed": seed,
              "learning_rate": learning_rate, "max_epochs": args.max_epochs,
              "warmup_ratio": .06, "weight_decay": .01,
              "evaluation_steps": 1 if args.smoke else args.eval_steps,
              "checkpoint_steps": 1 if args.smoke else args.checkpoint_steps,
              "early_stopping_patience": args.patience,
              "early_stopping_threshold": args.early_stopping_threshold,
              "physical_batch_size": physical, "gradient_accumulation": accumulation,
              "dataset": args.dataset,
              "gemini_snapshot": str(args.gemini_path) if args.dataset == "qwen-gemini-v2" else None,
              "balanced_epoch_exposures": ({f"{source}:{cls}": 500 if args.gemini_partial else 1000 for source in ("Qwen", "Gemini") for cls in COUNTS}
                                           if args.dataset == "qwen-gemini-v2" else COUNTS),
              "class_weighting": False,
              "train_rows": len(train), "validation_rows": len(validation),
              "train_families": sorted(set(train.task_family_id)),
              "validation_families": sorted(set(validation.task_family_id))}
    (output / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    arguments = TrainingArguments(
        output_dir=str(output / "work"), num_train_epochs=1 if args.smoke else args.max_epochs,
        max_steps=2 if args.smoke else -1, learning_rate=learning_rate,
        per_device_train_batch_size=physical, per_device_eval_batch_size=physical,
        gradient_accumulation_steps=1 if args.smoke else accumulation,
        weight_decay=.01, warmup_ratio=.06, seed=seed, data_seed=seed,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not args.smoke,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported() and not args.smoke,
        gradient_checkpointing=not args.smoke,
        gradient_checkpointing_kwargs={"use_reentrant": False} if not args.smoke else None,
        eval_strategy="steps", eval_steps=1 if args.smoke else args.eval_steps,
        save_strategy="no", logging_steps=1 if args.smoke else 50,
        report_to="none", dataloader_num_workers=0)
    def validation_metrics(pred):
        y = pred.label_ids
        logits = pred.predictions
        probability = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
        labels = (probability >= .5).astype(int)
        return {"auroc": roc_auc_score(y, probability),
                "macro_f1": f1_score(y, labels, average="macro", zero_division=0),
                "accuracy": accuracy_score(y, labels)}
    trainer = BalancedTrainer(model=model, args=arguments,
                              train_dataset=TweetDataset(train, tokenizer, True, 128),
                              eval_dataset=TweetDataset(validation, tokenizer, True, 128),
                              data_collator=DataCollatorWithPadding(tokenizer),
                              compute_metrics=validation_metrics, callbacks=[callback],
                              balanced_sampler=sampler)
    started = time.monotonic()
    trainer.train()
    if callback.best_step is None:
        trainer.evaluate()
    callback.restore_best(trainer.model)
    callback.finish(output / "best_loss")
    (output / "complete.json").write_text(json.dumps({"seconds": time.monotonic() - started,
                                                       "best_validation_loss": callback.best_loss,
                                                       "best_checkpoint_step": callback.best_step,
                                                       "patience_counter": callback.patience_counter,
                                                       "epochs_sampled": sampler.epoch,
                                                       "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30
                                                       if torch.cuda.is_available() else 0}, indent=2), encoding="utf-8")
    shutil.rmtree(output / "work", ignore_errors=True)
    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Saved balanced {model_name} best-loss checkpoint: {output / 'best_loss'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["BERTweet", "DeBERTa", "both"], default="both")
    parser.add_argument("--dataset", choices=["qwen-v2", "qwen-gemini-v2"], default="qwen-v2")
    parser.add_argument("--gemini-partial", action="store_true", help="Freeze currently saved Gemini V2 rows and train on that snapshot")
    parser.add_argument("--learning-rates", default="1e-5,2e-5,3e-5")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--checkpoint-steps", type=int, default=100)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--early-stopping-threshold", type=float, default=.001)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.gemini_partial and args.dataset != "qwen-gemini-v2":
        parser.error("--gemini-partial requires --dataset qwen-gemini-v2")
    if not 1 <= args.max_epochs <= 5 or args.eval_steps < 1 or args.checkpoint_steps < 1 or args.patience < 1 or args.early_stopping_threshold < 0:
        parser.error("--max-epochs must be 1..5; steps and patience must be positive; threshold must be nonnegative")
    if args.smoke:
        sample = [{"text": f"A synthetic English post about local history item {i} and community discussion.",
                   "label4": i % 4, "four_class_label": list(COUNTS)[i % 4],
                   "task_family_id": f"SMOKE-{i//4}"} for i in range(24)]
        args.smoke_frame = pd.DataFrame(sample)
    if args.dataset == "qwen-gemini-v2":
        args.gemini_path, args.snapshot_digest = freeze_partial_gemini() if args.gemini_partial else (GEMINI_V2, None)
    rates = [float(x) for x in args.learning_rates.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    for name in (BASE if args.model == "both" else (args.model,)):
        for rate in rates[:1] if args.smoke else rates:
            for seed in seeds[:1] if args.smoke else seeds:
                train_one(args, name, rate, seed)


if __name__ == "__main__":
    main()
