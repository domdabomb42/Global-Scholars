"""Compare held-out V2 Qwen, Gemini, and ChatGPT data with a V2 binary model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_CODE = ROOT.parent
PROJECT = MODEL_CODE.parent
QROOT = PROJECT / "QWENDataGeneration" / "PromptDiversityV2"
GEMINI_V2_ROOT = PROJECT / "QWENDataGeneration" / "Gemini" / "PromptDiversityV2" / "data"
sys.path.insert(0, str(PROJECT / "QWENDataGeneration" / "code"))
import run as old_qwen  # noqa: E402

CLASSES = ("Original", "NoHide", "Hide", "HideSmart")


def v2_frame(split):
    import evaluate as v2
    frame = v2.load_frame(QROOT / "data" / "primaryEnglish" / "splits" / f"{split}.parquet", "primary")
    frame["source"] = "QwenV2"
    frame["group_id"] = "QwenV2:" + frame.batch_id.astype(str)
    return frame


def gemini_frame():
    path = GEMINI_V2_ROOT / "splits" / "test.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No held-out Gemini V2 split: {path}")
    with path.open(encoding="utf-8") as stream:
        frame = pd.DataFrame(json.loads(line) for line in stream)
    if frame.empty or set(frame["split"]) != {"test"} or set(frame["class"]) != set(CLASSES):
        raise RuntimeError(f"Invalid held-out Gemini split: {path}")
    if len(frame) != 4000 or not frame.task_family_id.str.extract(r"TF-(\d+)")[0].astype(int).between(26, 50).all():
        raise RuntimeError("Master-bank Gemini test split is incomplete or uses training task families")
    frame["four_class_label"] = frame["class"]
    frame["binary_label"] = (frame.label4.astype(int) > 0).astype(int)
    frame["group_id"] = "Gemini:" + frame.generation_batch_id.astype(str)
    frame["source"] = "Gemini"
    return frame[["tweet_id", "text", "four_class_label", "binary_label", "group_id", "source"]].copy(), path


def chatgpt_frame():
    path = MODEL_CODE / "splits" / "test.csv"
    if not path.exists():
        raise FileNotFoundError(f"Prepare the held-out ChatGPT source split first: {path}")
    frame = pd.read_csv(path, dtype={"sample_id": str})
    if frame.empty or set(frame.label4.astype(int)) != set(range(4)):
        raise RuntimeError("ChatGPT test split lacks a four-class condition")
    sources = {str(value) for value in frame.source_file}
    if len(sources) != 4 or any(not (PROJECT / source).exists() for source in sources):
        raise RuntimeError("ChatGPT split does not point to all four original spreadsheet/CSV source files")
    frame["tweet_id"] = "CHAT-" + frame.sample_id.astype(str) + "-" + frame.label4.astype(str)
    frame["four_class_label"] = frame.label4.astype(int).map(dict(enumerate(CLASSES)))
    frame["binary_label"] = (frame.label4.astype(int) > 0).astype(int)
    frame["group_id"] = "ChatGPT:" + frame.base_subtopic.astype(str)
    frame["source"] = "ChatGPT"
    return frame[["tweet_id", "text", "four_class_label", "binary_label", "group_id", "source"]].copy(), path


def remove_train_validation_overlap(frame, reference):
    exact = {old_qwen.normalized(text) for text in reference.text}
    near = old_qwen.NearIndex()
    for text in reference.text:
        near.add({"text": text, "split": "train_or_validation"})
    rejected = set()
    for row in frame.itertuples():
        if row.group_id in rejected:
            continue
        if old_qwen.normalized(row.text) in exact or near.near_matches(row.text):
            rejected.add(row.group_id)
    kept = frame.loc[~frame.group_id.isin(rejected)].reset_index(drop=True)
    return kept, {"removed_groups": len(rejected), "removed_rows": len(frame) - len(kept)}


def source_frames(seed):
    train, validation = v2_frame("train"), v2_frame("validation")
    reference = pd.concat([train[["text"]], validation[["text"]]], ignore_index=True)
    qwen = v2_frame("test")
    qwen = qwen[["tweet_id", "text", "four_class_label", "binary_label", "group_id", "source"]].copy()
    gemini, gemini_path = gemini_frame()
    chatgpt, chatgpt_path = chatgpt_frame()
    sources = {"QwenV2": qwen}
    audit = {"QwenV2": {"path": str(QROOT / "data" / "primaryEnglish" / "splits" / "test.parquet"),
                         "removed_groups": 0, "removed_rows": 0}}
    external = [("Gemini", gemini, gemini_path), ("ChatGPT", chatgpt, chatgpt_path)]
    for name, frame, path in external:
        kept, removed = remove_train_validation_overlap(frame, reference)
        if set(kept.four_class_label) != set(CLASSES):
            raise RuntimeError(f"Leakage filtering removed a class from {name}")
        sources[name] = kept
        audit[name] = {"path": str(path), **removed}
    for name, frame in sources.items():
        if frame.tweet_id.duplicated().any() or frame.text.isna().any() or frame.text.eq("").any():
            raise RuntimeError(f"Invalid or duplicate IDs in {name} evaluation")
    common_per_class = min(int((frame.four_class_label == cls).sum())
                           for frame in sources.values() for cls in CLASSES)
    if common_per_class < 1:
        raise RuntimeError("No common four-class comparison sample")
    matched = {}
    for name, frame in sources.items():
        matched[name] = pd.concat([
            frame.loc[frame.four_class_label == cls].sort_values("tweet_id").sample(
                n=common_per_class, random_state=seed + index)
            for index, cls in enumerate(CLASSES)], ignore_index=True)
    return sources, matched, audit, common_per_class, validation


def summarize(frame, score, threshold):
    import evaluate as v2
    y = frame.binary_label.to_numpy(dtype=int)
    report = v2.base.metrics(y, score, threshold=threshold)
    report["by_condition"] = {
        cls: {"n": int((frame.four_class_label == cls).sum()),
              "mean_probability": float(score[frame.four_class_label.to_numpy() == cls].mean()),
              "flagged_rate": float((score[frame.four_class_label.to_numpy() == cls] >= threshold).mean())}
        for cls in CLASSES}
    return report


def evaluate_run(run_name, sources, matched, audit, common_per_class, validation, batch_size, seed):
    import evaluate as v2
    checkpoint = ROOT / "trainingOutput" / "BERTweet" / run_name / "best_loss"
    if not checkpoint.exists() or not (checkpoint.parent / "complete.json").exists():
        raise FileNotFoundError(f"Completed V2 BERTweet checkpoint missing: {checkpoint}")
    val_scores = v2.base.infer(checkpoint, validation, batch_size)
    thresholds = v2.validation_thresholds(validation.binary_label.to_numpy(dtype=int), val_scores)
    combined = pd.concat(sources.values(), ignore_index=True)
    scores = v2.base.infer(checkpoint, combined, batch_size)
    combined["probability_positive_class"] = scores.astype("float32")
    output = ROOT / "externalEvaluation" / "BERTweet" / run_name / "best_loss"
    output.mkdir(parents=True, exist_ok=True)
    report = {"model": "BERTweet", "run": run_name, "checkpoint": "best_loss",
              "task": "Original versus NoHide/Hide/HideSmart across generators",
              "threshold_source": "V2 Qwen primary validation only",
              "thresholds": thresholds, "matched_per_class": common_per_class,
              "seed": seed, "sources": audit, "full": {}, "matched": {}}
    for name, part in combined.groupby("source", sort=False):
        part = part.reset_index(drop=True)
        score = part.probability_positive_class.to_numpy(dtype=float)
        report["full"][name] = {"threshold_0_5": summarize(part, score, .5),
                                "validation_selected_threshold": summarize(part, score, thresholds["macro_f1"])}
        selected_ids = set(matched[name].tweet_id)
        subset = part.loc[part.tweet_id.isin(selected_ids)].reset_index(drop=True)
        if len(subset) != 4 * common_per_class:
            raise RuntimeError(f"Matched {name} subset has missing IDs")
        matched_score = subset.probability_positive_class.to_numpy(dtype=float)
        report["matched"][name] = {"threshold_0_5": summarize(subset, matched_score, .5),
                                   "validation_selected_threshold": summarize(subset, matched_score, thresholds["macro_f1"])}
    combined.drop(columns=["text"]).to_parquet(output / "predictions.parquet", compression="zstd", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{run_name}: compared {', '.join(sources)}; matched {common_per_class} per class and generator")


def write_comparison(runs):
    """Summarize saved per-run metrics without loading models or running inference."""
    training_root = ROOT / "trainingOutput" / "BERTweet"
    output = ROOT / "externalEvaluation" / "BERTweet"
    configurations = {}
    reports = {}
    for run in runs:
        run_root = training_root / run
        config_path = run_root / "training_config.json"
        complete_path = run_root / "complete.json"
        metrics_path = output / run / "best_loss" / "metrics.json"
        for path in (config_path, complete_path, metrics_path):
            if not path.exists():
                raise FileNotFoundError(f"Comparison input missing: {path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        configurations[run] = {"learning_rate": config["learning_rate"],
                               "validation_loss": complete["best_validation_loss"],
                               "checkpoint_step": complete["best_checkpoint_step"]}
        reports[run] = json.loads(metrics_path.read_text(encoding="utf-8"))
    best_run = min(runs, key=lambda run: configurations[run]["validation_loss"])
    rows = []
    names = {"QwenV2": "Qwen V2 held-out test", "Gemini": "Gemini held-out test",
             "ChatGPT": "ChatGPT spreadsheet-derived held-out test"}
    for run in runs:
        config = configurations[run]
        report = reports[run]
        for sample in ("full", "matched"):
            for source in ("QwenV2", "Gemini", "ChatGPT"):
                if source not in report[sample]:
                    continue
                values = report[sample][source]["threshold_0_5"]
                rows.append({"classifier": "BERTweet binary", "trained_on": "Qwen3.5:4b PromptDiversityV2",
                             "run": run, "learning_rate": config["learning_rate"],
                             "best_validation_loss": config["validation_loss"],
                             "best_checkpoint_step": config["checkpoint_step"],
                             "best_run_by_validation_loss": run == best_run,
                             "source": source, "test_dataset": names[source], "sample": sample,
                             "sample_definition": "entire held-out split" if sample == "full"
                             else f"{report['matched_per_class']} tweets per class per generator",
                             "n": values["n"], "threshold": 0.5,
                             "negative_class": "Original", "positive_class": "NoHide + Hide + HideSmart",
                             **{key: values[key] for key in ("accuracy", "macro_f1", "auroc", "auprc")}})
    output.mkdir(parents=True, exist_ok=True)
    path = output / "comparison.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved labeled cross-generator comparison: {path}; best validation-loss run: {best_run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Exact run name; default: all completed V2 BERTweet runs")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh-summary-only", action="store_true",
                        help="Rebuild comparison.csv from saved metrics without model inference")
    args = parser.parse_args()
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    parent = ROOT / "trainingOutput" / "BERTweet"
    runs = [args.run] if args.run else sorted(p.name for p in parent.glob("*") if (p / "complete.json").exists())
    if not runs:
        raise FileNotFoundError("No completed V2 BERTweet runs")
    if not args.refresh_summary_only:
        sources, matched, audit, common, validation = source_frames(args.seed)
        for run in runs:
            evaluate_run(run, sources, matched, audit, common, validation, args.eval_batch_size, args.seed)
    write_comparison(runs)


if __name__ == "__main__":
    main()
