"""Evaluate a combined Qwen/Gemini V2 DeBERTa run like the BERTweet V2 reports."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_CODE = ROOT.parent
PROJECT = MODEL_CODE.parent
QROOT = PROJECT / "QWENDataGeneration" / "PromptDiversityV2"
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")

sys.path.insert(0, str(MODEL_CODE))
sys.path.insert(0, str(QROOT / "generationCode"))
import run as qwen_v2  # noqa: E402
from shared.core import binary_scores  # noqa: E402

spec = importlib.util.spec_from_file_location("v2_combined_train", ROOT / "trainingCode" / "train.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot write {type(value).__name__} to JSON")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=native) + "\n", encoding="utf-8")


def locate_run(run_dir):
    base = ROOT / "trainingOutputCombined"
    if run_dir is None:
        candidates = sorted(base.glob("partial_*/DeBERTa/*/complete.json"))
        if len(candidates) != 1:
            raise RuntimeError(f"Found {len(candidates)} combined DeBERTa runs; pass --run-dir")
        run_dir = candidates[0].parent
    else:
        run_dir = Path(run_dir).resolve()
    if not (run_dir / "complete.json").is_file() or not (run_dir / "best_loss" / "model.safetensors").is_file():
        raise FileNotFoundError(f"Completed best-loss checkpoint missing: {run_dir}")
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    if config.get("model") != "DeBERTa" or config.get("dataset") != "qwen-gemini-v2":
        raise RuntimeError("This evaluator requires a combined V2 DeBERTa run")
    snapshot = Path(config["gemini_snapshot"])
    if not snapshot.is_file():
        raise FileNotFoundError(f"Frozen training-time Gemini snapshot missing: {snapshot}")
    relative = run_dir.relative_to(base)
    output_root = ROOT / "evaluationOutputCombined" / relative.parents[1]
    return run_dir, config, snapshot, output_root


def load_splits(config, snapshot):
    seed = int(config["seed"])
    partial = snapshot.parent.name == "snapshots"
    frames = {split: training.load_combined(split, seed, snapshot, partial)
              for split in ("train", "validation", "test")}
    families = {name: set(frame.task_family_id) for name, frame in frames.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if families[left] & families[right]:
            raise RuntimeError(f"Task-family leakage between {left} and {right}")
    if len(frames["train"]) != config["train_rows"] or len(frames["validation"]) != config["validation_rows"]:
        raise RuntimeError("Saved snapshot no longer reproduces training/validation row counts")
    if families["train"] != set(config["train_families"]) or families["validation"] != set(config["validation_families"]):
        raise RuntimeError("Saved snapshot no longer reproduces training/validation families")
    return frames


def language_frame(frames):
    path = QROOT / "data" / "promptLanguageEvaluation" / "evaluation.parquet"
    frame = pd.read_parquet(path)
    gemini_test_families = set(frames["test"].loc[
        frames["test"].generator == "Gemini", "task_family_id"])
    frame = frame[frame.task_family_id.isin(gemini_test_families)].copy().reset_index(drop=True)
    if (frame.empty or set(frame.prompt_language) != {"English", "Russian", "Spanish", "Ukrainian", "Chinese"}
            or set(frame.dataset_role) != {"promptLanguageEvaluation"}):
        raise RuntimeError("Held-out language evaluation lacks required prompt languages")
    frame["text"] = frame.tweet_text
    if set(frame.task_family_id) & set(frames["train"].task_family_id) or set(frame.task_family_id) & set(frames["validation"].task_family_id):
        raise RuntimeError("Language evaluation uses a training or validation family")
    return frame


def normalized_source(frame, name):
    frame = frame.copy()
    frame["source"] = name
    frame["binary_label"] = (frame.label4.astype(int) > 0).astype(int)
    frame["four_class_label"] = frame.label4.astype(int).map(dict(enumerate(CLASSES)))
    if frame.tweet_id.duplicated().any() or frame.text.isna().any() or set(frame.four_class_label) != set(CLASSES):
        raise RuntimeError(f"Invalid {name} source rows")
    return frame


def read_jsonl(path):
    return pd.DataFrame(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def external_sources(frames):
    test = frames["test"]
    sources = {name: normalized_source(test[test.generator == generator], name)
               for name, generator in (("QwenV2", "Qwen"), ("GeminiV2", "Gemini"))}
    optional = {
        "Groq": PROJECT / "QWENDataGeneration" / "Groq" / "PromptDiversityV2" / "data" / "splits" / "test.jsonl",
        "Cloudflare": PROJECT / "QWENDataGeneration" / "CloudflareWorkersAI" / "PromptDiversityV2" / "data" / "splits" / "test.jsonl",
    }
    unavailable = {}
    gemini_test_families = set(test.loc[test.generator == "Gemini", "task_family_id"])
    for name, path in optional.items():
        if not path.exists():
            unavailable[name] = "completed test split not available"
            continue
        extra = read_jsonl(path)
        if name == "Cloudflare":
            extra = extra[extra.task_family_id.isin(gemini_test_families)].copy()
        extra["group_id"] = name + ":" + extra.generation_batch_id.astype(str)
        sources[name] = normalized_source(extra, name)
    reference = pd.concat([frames["train"][["text"]], frames["validation"][["text"]]], ignore_index=True)
    exact = {qwen_v2.instructions.qwen.normalized(text) for text in reference.text}
    near = qwen_v2.instructions.qwen.NearIndex()
    for text in reference.text:
        near.add({"text": text, "split": "train_or_validation"})
    audit = {"QwenV2": {"removed_groups": 0, "removed_rows": 0},
             "GeminiV2": {"removed_groups": 0, "removed_rows": 0}}
    for name in list(sources):
        if name in ("QwenV2", "GeminiV2"):
            continue
        frame = sources[name]
        rejected = set()
        for row in tqdm(frame.itertuples(), total=len(frame), desc=f"leakage {name}", unit="tweet"):
            group_id = getattr(row, "group_id", f"{name}:{row.tweet_id}")
            if group_id in rejected:
                continue
            if qwen_v2.instructions.qwen.normalized(row.text) in exact or near.near_matches(row.text):
                rejected.add(group_id)
        kept = frame[~frame.group_id.isin(rejected)].reset_index(drop=True)
        if set(kept.four_class_label) != set(CLASSES):
            raise RuntimeError(f"Leakage filtering removed a class from {name}")
        sources[name] = kept
        audit[name] = {"removed_groups": len(rejected), "removed_rows": len(frame) - len(kept)}
    return sources, audit, unavailable


def infer(model, tokenizer, frame, batch_size, device, description):
    scores = np.empty(len(frame), dtype=np.float32)
    texts = frame.text.tolist()
    for start in tqdm(range(0, len(texts), batch_size), desc=description, unit="batch"):
        batch = tokenizer(texts[start:start + batch_size], truncation=True,
                          padding=True, max_length=128, return_tensors="pt").to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                    logits = model(**batch).logits
            else:
                logits = model(**batch).logits
        scores[start:start + batch_size] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return scores


def thresholds(y, scores):
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    labels = y[order]
    tp, fp = np.cumsum(labels), np.cumsum(1 - labels)
    tn, fn = int((y == 0).sum()) - fp, int((y == 1).sum()) - tp
    pos_f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(y)), where=(2 * tp + fp + fn) > 0)
    neg_f1 = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros(len(y)), where=(2 * tn + fp + fn) > 0)
    candidates = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    best = candidates[np.argmax((pos_f1[candidates] + neg_f1[candidates]) / 2)]
    fpr, tpr, roc_thresholds = roc_curve(y, scores)
    eligible = np.flatnonzero(fpr <= .05)
    fpr5 = roc_thresholds[eligible[np.argmax(tpr[eligible])]]
    return {"macro_f1": float(sorted_scores[best]), "fpr_5_percent": float(fpr5),
            "selection_data": "combined Qwen/Gemini validation only"}


def summarize(frame, scores, threshold, label_column="binary_label"):
    y = frame[label_column].to_numpy(dtype=int)
    report = binary_scores(y, scores, threshold)
    report["n"] = len(frame)
    report["by_condition"] = {cls: {"n": int(mask.sum()),
        "mean_probability": float(scores[mask].mean()),
        "flagged_rate": float((scores[mask] >= threshold).mean())}
        for cls in CLASSES if (mask := frame.four_class_label.to_numpy() == cls).any()}
    return report


def save_predictions(path, frame, scores, threshold):
    keep = ("tweet_id", "label4", "four_class_label", "binary_label", "generator", "source",
            "prompt_language", "is_russian_prompt", "dataset_role", "task_family_id",
            "prompt_id", "batch_id", "group_id", "topic_category")
    output = frame[[column for column in keep if column in frame.columns]].copy()
    output["probability_russian_prompt"] = scores.astype("float32")
    output["probability_positive_class"] = scores.astype("float32")
    output["prediction_at_0_5"] = (scores >= .5).astype("int8")
    output["prediction_at_validation_threshold"] = (scores >= threshold).astype("int8")
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(path, compression="zstd", index=False)


def print_metrics(label, values):
    print(f"{label}: n={values['n']} accuracy={values['accuracy']:.3f} "
          f"macro_F1={values['macro_f1']:.3f} AUROC={values['auroc']:.3f} "
          f"precision={values['precision']:.3f} recall={values['recall']:.3f}", flush=True)


def evaluate(args):
    run_dir, config, snapshot, output_root = locate_run(args.run_dir)
    print(f"Checking frozen splits for {run_dir}", flush=True)
    frames = load_splits(config, snapshot)
    multilingual = language_frame(frames)
    print("Checking external sources for training/validation overlap", flush=True)
    sources, audit, unavailable = external_sources(frames)
    print("Held-out rows:", {name: len(frame) for name, frame in sources.items()},
          "language rows:", len(multilingual), "unavailable:", unavailable, flush=True)
    if args.check:
        return
    checkpoint = run_dir / "best_loss"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    val_score = infer(model, tokenizer, frames["validation"], args.eval_batch_size, device, "validation")
    selected = thresholds(frames["validation"].binary_label.to_numpy(dtype=int), val_score)
    run_name = run_dir.name
    stem = Path("DeBERTa") / run_name / "best_loss"
    primary = frames["test"]
    primary_score = infer(model, tokenizer, primary, args.eval_batch_size, device, "held-out Qwen/Gemini")
    primary_path = output_root / "evaluationOutput" / stem
    save_predictions(primary_path / "predictions.parquet", primary, primary_score, selected["macro_f1"])
    primary_report = {"model": "DeBERTa", "run": run_name, "checkpoint": "best_loss",
        "training_dataset": str(snapshot), "task": "Original versus Russian-prompted",
        "validation_thresholds": selected,
        "threshold_0_5": summarize(primary, primary_score, .5),
        "validation_macro_f1_threshold": summarize(primary, primary_score, selected["macro_f1"]),
        "by_generator": {name: summarize(part, primary_score[part.index.to_numpy()], .5)
                         for name, part in primary.groupby("generator")}}
    save_json(primary_path / "metrics.json", primary_report)
    print_metrics("Held-out Qwen + Gemini", primary_report["threshold_0_5"])
    for name, values in primary_report["by_generator"].items():
        print_metrics(f"  {name}", values)
    lang_score = infer(model, tokenizer, multilingual, args.eval_batch_size, device, "held-out languages")
    lang_path = output_root / "multilingualEvaluation" / stem
    save_predictions(lang_path / "predictions.parquet", multilingual, lang_score, selected["macro_f1"])
    lang_report = {"model": "DeBERTa", "run": run_name, "checkpoint": "best_loss",
        "task": "Russian prompt versus other prompt languages",
        "family_scope": sorted(set(multilingual.task_family_id)),
        "validation_thresholds": selected,
        "threshold_0_5": summarize(multilingual, lang_score, .5, "is_russian_prompt"),
        "validation_macro_f1_threshold": summarize(multilingual, lang_score, selected["macro_f1"], "is_russian_prompt"),
        "by_prompt_language": {name: {"n": len(part), "mean_probability": float(lang_score[part.index.to_numpy()].mean()),
            "flagged_rate": float((lang_score[part.index.to_numpy()] >= .5).mean())}
            for name, part in multilingual.groupby("prompt_language")}}
    save_json(lang_path / "metrics.json", lang_report)
    print_metrics("Held-out prompt languages", lang_report["threshold_0_5"])
    for name, values in lang_report["by_prompt_language"].items():
        print(f"  {name}: n={values['n']} mean_score={values['mean_probability']:.3f} "
              f"flagged_rate={values['flagged_rate']:.3f}", flush=True)
    pool_spec = importlib.util.spec_from_file_location("v2_pooling", ROOT / "poolingCode" / "evaluate_pools.py")
    pooling = importlib.util.module_from_spec(pool_spec)
    pool_spec.loader.exec_module(pooling)
    pooling.ROOT = output_root
    pooling.evaluate(SimpleNamespace(model="DeBERTa", run=run_name, checkpoint="best_loss",
                                     seed=args.seed, max_pools_per_cell=args.max_pools_per_cell))
    pool_metrics_path = output_root / "evaluationOutput" / "pooling" / stem / "pool_metrics.json"
    pool_report = json.loads(pool_metrics_path.read_text(encoding="utf-8"))
    print(f"Pooling: {pool_report['n_pools']} held-out pools", flush=True)
    scored = []
    for name, frame in sources.items():
        if name in ("QwenV2", "GeminiV2"):
            mask = primary.generator.eq("Qwen" if name == "QwenV2" else "Gemini").to_numpy()
            scores = primary_score[mask]
        else:
            scores = infer(model, tokenizer, frame, args.eval_batch_size, device, name)
        part = frame.reset_index(drop=True).copy()
        part["probability_positive_class"] = scores.astype("float32")
        scored.append(part)
    combined = pd.concat(scored, ignore_index=True)
    common = min(int((part.four_class_label == cls).sum())
                 for part in scored for cls in CLASSES)
    report = {"model": "DeBERTa", "run": run_name, "checkpoint": "best_loss",
              "threshold_source": selected["selection_data"], "thresholds": selected,
              "matched_per_class": common, "seed": args.seed, "sources": audit,
              "unavailable_sources": unavailable, "full": {}, "matched": {}}
    comparison = []
    for name, part in combined.groupby("source", sort=False):
        part = part.reset_index(drop=True)
        scores = part.probability_positive_class.to_numpy(dtype=float)
        report["full"][name] = {"threshold_0_5": summarize(part, scores, .5),
                                "validation_selected_threshold": summarize(part, scores, selected["macro_f1"])}
        matched = pd.concat([part[part.four_class_label.eq(cls)].sample(n=common,
            random_state=args.seed + index) for index, cls in enumerate(CLASSES)], ignore_index=True)
        matched_score = matched.probability_positive_class.to_numpy(dtype=float)
        report["matched"][name] = {"threshold_0_5": summarize(matched, matched_score, .5),
                                   "validation_selected_threshold": summarize(matched, matched_score, selected["macro_f1"])}
        print_metrics(f"External {name} full", report["full"][name]["threshold_0_5"])
        print_metrics(f"External {name} matched", report["matched"][name]["threshold_0_5"])
        for sample, selected_frame, selected_score in (("full", part, scores), ("matched", matched, matched_score)):
            metrics = summarize(selected_frame, selected_score, .5)
            comparison.append({"classifier": "DeBERTa binary", "trained_on": "Qwen V2 + frozen partial Gemini V2",
                "run": run_name, "source": name, "sample": sample, "n": len(selected_frame),
                "matched_per_class": common if sample == "matched" else None,
                **{key: metrics[key] for key in ("accuracy", "macro_f1", "auroc", "auprc", "precision", "recall")}})
    external_path = output_root / "externalEvaluation" / stem
    save_predictions(external_path / "predictions.parquet", combined, combined.probability_positive_class.to_numpy(dtype=float), selected["macro_f1"])
    save_json(external_path / "metrics.json", report)
    pd.DataFrame(comparison).to_csv(output_root / "externalEvaluation" / "comparison.csv", index=False)
    print(f"Saved primary, language, pooling, and cross-generator evaluation in {output_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", help="Completed combined DeBERTa run directory")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pools-per-cell", type=int, default=20)
    parser.add_argument("--check", action="store_true", help="Validate data and checkpoint without inference")
    args = parser.parse_args()
    if args.eval_batch_size < 1 or args.max_pools_per_cell < 1:
        parser.error("Batch size and maximum pools per cell must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
