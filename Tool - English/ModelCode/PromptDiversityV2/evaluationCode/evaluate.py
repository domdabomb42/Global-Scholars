"""Individual and Russian-specific zero-shot evaluation for V2 checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_CODE = ROOT.parent
QROOT = MODEL_CODE.parent / "QWENDataGeneration" / "PromptDiversityV2"
sys.path.insert(0, str(MODEL_CODE / "BERTweetBinaryQWEN" / "code"))
import train_evaluate as base  # noqa: E402


def load_frame(path, role):
    if not path.exists():
        raise FileNotFoundError(f"Finalize V2 generation first: {path}")
    frame = pd.read_parquet(path)
    expected = "primaryEnglish" if role == "primary" else "promptLanguageEvaluation"
    if frame.empty or set(frame.dataset_role) != {expected}:
        raise RuntimeError(f"Invalid {role} data: {path}")
    families = {int(x.split("-")[1]) for x in frame.task_family_id}
    if (role == "primary" and max(families) > 25) or (role == "multilingual" and min(families) < 26):
        raise RuntimeError(f"Task-family leakage in {path}")
    frame["text"] = frame.tweet_text
    return frame


def validation_thresholds(y, score):
    order = np.argsort(-score)
    labels = y[order]
    sorted_scores = score[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    positive, negative = int(y.sum()), int(len(y) - y.sum())
    tn = negative - fp
    fn = positive - tp
    f1_pos = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(y)), where=(2 * tp + fp + fn) > 0)
    f1_neg = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros(len(y)), where=(2 * tn + fp + fn) > 0)
    candidates = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    best = candidates[np.argmax((f1_pos[candidates] + f1_neg[candidates]) / 2)]
    fpr, tpr, thresholds = roc_curve(y, score)
    eligible = np.flatnonzero(fpr <= .05)
    fpr5 = thresholds[eligible[np.argmax(tpr[eligible])]]
    return {"macro_f1": float(sorted_scores[best]), "fpr_5_percent": float(fpr5),
            "selection_data": "primary English validation only"}


def group_rates(frame, scores, group_columns, threshold):
    result = {}
    for column in group_columns:
        result[column] = {}
        for value, indices in frame.groupby(column).indices.items():
            part = frame.iloc[indices]
            selected = scores[indices]
            result[column][str(value)] = {"n": int(len(part)),
                                          "mean_probability": float(selected.mean()),
                                          "flagged_rate": float((selected >= threshold).mean()),
                                          "true_russian_prompt_rate": float(part.is_russian_prompt.mean())}
    return result


def metrics_at_threshold(frame, score, label_column, threshold):
    y = frame[label_column].to_numpy(dtype=int)
    return base.metrics(y, score, threshold=threshold)


def run_checkpoint(model_name, run_name, checkpoint, eval_batch_size):
    training = ROOT / "trainingOutput" / model_name / run_name
    model = training / checkpoint
    if not (training / "complete.json").exists() or not model.exists():
        raise FileNotFoundError(f"Completed checkpoint missing: {model}")
    validation = load_frame(QROOT / "data" / "primaryEnglish" / "splits" / "validation.parquet", "primary")
    test = load_frame(QROOT / "data" / "primaryEnglish" / "splits" / "test.parquet", "primary")
    multilingual = load_frame(QROOT / "data" / "promptLanguageEvaluation" / "evaluation.parquet", "multilingual")
    val_score = base.infer(model, validation, eval_batch_size)
    thresholds = validation_thresholds(validation.binary_label.to_numpy(dtype=int), val_score)
    outputs = []
    for role, frame, label_column, root in (
            ("primary", test, "binary_label", ROOT / "evaluationOutput"),
            ("multilingual", multilingual, "is_russian_prompt", ROOT / "multilingualEvaluation")):
        output = root / model_name / run_name / checkpoint
        output.mkdir(parents=True, exist_ok=True)
        score = base.infer(model, frame, eval_batch_size)
        prediction = frame.drop(columns=["text", "tweet_text"]).copy()
        prediction["probability_russian_prompt"] = score.astype("float32")
        prediction["prediction_at_0_5"] = (score >= .5).astype("int8")
        prediction["prediction_at_validation_threshold"] = (score >= thresholds["macro_f1"]).astype("int8")
        prediction.to_parquet(output / "predictions.parquet", compression="zstd", index=False)
        default = metrics_at_threshold(frame, score, label_column, .5)
        selected = metrics_at_threshold(frame, score, label_column, thresholds["macro_f1"])
        fpr5 = metrics_at_threshold(frame, score, label_column, thresholds["fpr_5_percent"])
        report = {"model": model_name, "run": run_name, "checkpoint": checkpoint,
                  "task": "Original versus Russian-prompted" if role == "primary" else "Russian prompt versus all other prompt languages",
                  "positive_label": label_column,
                  "validation_thresholds": thresholds,
                  "threshold_0_5": default,
                  "validation_macro_f1_threshold": selected,
                  "recall_at_validation_5_percent_fpr": fpr5["recall"],
                  "validation_fpr5_threshold_metrics": fpr5,
                  "breakdowns_at_0_5": group_rates(frame, score,
                      ("four_class_label", "prompt_language", "task_family_id", "topic_category"), .5)}
        (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        outputs.append({"model": model_name, "run": run_name, "checkpoint": checkpoint,
                        "dataset": role, "n": len(frame),
                        **{key: default[key] for key in ("accuracy", "balanced_accuracy", "macro_f1",
                                                           "precision", "recall", "auroc", "auprc",
                                                           "false_positive_rate", "false_negative_rate")}})
        print(f"{model_name} {run_name} {checkpoint} {role}: n={len(frame)} "
              f"AUROC={default['auroc']:.3f} macro_F1={default['macro_f1']:.3f}")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["BERTweet", "DeBERTa", "both"], default="both")
    parser.add_argument("--run", help="Exact training run directory, e.g. lr_1e-05_seed_42; default: all completed")
    parser.add_argument("--checkpoint", choices=["best_loss", "best_auroc", "best_macro_f1", "both"], default="best_loss")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    args = parser.parse_args()
    rows = []
    for model in ("BERTweet", "DeBERTa") if args.model == "both" else (args.model,):
        parent = ROOT / "trainingOutput" / model
        runs = [args.run] if args.run else sorted(p.name for p in parent.glob("*") if (p / "complete.json").exists())
        if not runs:
            raise FileNotFoundError(f"No completed V2 training runs for {model}")
        for run in runs:
            for checkpoint in ("best_auroc", "best_macro_f1") if args.checkpoint == "both" else (args.checkpoint,):
                rows.extend(run_checkpoint(model, run, checkpoint, args.eval_batch_size))
    pd.DataFrame(rows).to_csv(ROOT / "evaluationOutput" / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
