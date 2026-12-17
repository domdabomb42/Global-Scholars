"""Held-out Russian-specific account-pool evaluation with disjoint tweets per cell."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
SIZES = (1, 5, 10, 20, 50, 100)
MIXES = (0, .10, .25, .50, .75, 1)
CONTROLS = ("English", "Spanish", "Ukrainian", "Chinese")


def pool_score(values, method):
    values = np.asarray(values, dtype=float)
    if method == "mean_probability":
        return float(values.mean())
    if method == "median_probability":
        return float(np.median(values))
    if method == "mean_logit":
        clipped = np.clip(values, 1e-6, 1 - 1e-6)
        logit = np.log(clipped / (1 - clipped)).mean()
        return float(1 / (1 + np.exp(-logit)))
    return float((values >= .5).mean())


def metrics(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = (score >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, score)
    eligible = tpr[fpr <= .05]
    return {"n_pools": len(y), "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "auroc": roc_auc_score(y, score), "auprc": average_precision_score(y, score),
            "false_positive_rate": fp / (fp + tn), "false_negative_rate": fn / (fn + tp),
            "recall_at_5_percent_fpr": float(max(eligible)) if len(eligible) else 0.0,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def construct(frame, seed, max_pools):
    rng = random.Random(seed)
    rows = []
    for size in SIZES:
        for control in CONTROLS:
            for proportion in MIXES:
                if proportion == 1 and control != "English":
                    continue  # A 100% Russian pool has no negative-control language.
                positive_n = round(size * proportion)
                negative_n = size - positive_n
                positives = frame[frame.prompt_language == "Russian"].index.tolist()
                negatives = frame[frame.prompt_language == control].index.tolist()
                rng.shuffle(positives)
                rng.shuffle(negatives)
                limits = [max_pools]
                if positive_n:
                    limits.append(len(positives) // positive_n)
                if negative_n:
                    limits.append(len(negatives) // negative_n)
                count = min(limits)
                if count < 2:
                    continue
                for number in range(count):
                    selected = positives[number * positive_n:(number + 1) * positive_n] + \
                               negatives[number * negative_n:(number + 1) * negative_n]
                    pool_id = f"N{size}-{control}-R{int(proportion*100)}-{number:02d}"
                    for index in selected:
                        rows.append({"pool_id": pool_id, "tweet_id": frame.at[index, "tweet_id"],
                                     "prompt_id": frame.at[index, "prompt_id"],
                                     "task_family_id": frame.at[index, "task_family_id"],
                                     "prompt_language": frame.at[index, "prompt_language"],
                                     "pool_size": size, "control_language": control,
                                     "target_russian_fraction": proportion,
                                     "actual_russian_fraction": positive_n / size,
                                     "is_russian_prompt": int(frame.at[index, "is_russian_prompt"]),
                                     "probability": float(frame.at[index, "probability_russian_prompt"])})
    return pd.DataFrame(rows)


def evaluate(args):
    source = ROOT / "multilingualEvaluation" / args.model / args.run / args.checkpoint
    path = source / "predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Run individual multilingual evaluation first: {path}")
    frame = pd.read_parquet(path)
    if set(frame.dataset_role) != {"promptLanguageEvaluation"} or set(frame.prompt_language) != set(CONTROLS) | {"Russian"}:
        raise RuntimeError("Pool source must be the separate held-out multilingual evaluation")
    membership = construct(frame.reset_index(drop=True), args.seed, args.max_pools_per_cell)
    if membership.empty:
        raise RuntimeError("No valid held-out pools")
    grouped = membership.groupby("pool_id", sort=False)
    summary = grouped.agg(pool_size=("tweet_id", "size"), unique_tweets=("tweet_id", "nunique"),
                          control_language=("control_language", "first"),
                          target_russian_fraction=("target_russian_fraction", "first"),
                          actual_russian_fraction=("actual_russian_fraction", "first"),
                          russian_tweets=("is_russian_prompt", "sum")).reset_index()
    if not (summary.pool_size == summary.unique_tweets).all():
        raise RuntimeError("Repeated tweet within a pool")
    methods = ("mean_probability", "median_probability", "mean_logit", "majority_vote")
    reports = {}
    for method in methods:
        summary[method] = [pool_score(group.probability, method) for _, group in grouped]
        by_size_control = {}
        for (size, control), part in summary.groupby(["pool_size", "control_language"]):
            if part.actual_russian_fraction.eq(0).sum() == 0 or part.actual_russian_fraction.gt(0).sum() == 0:
                continue
            y = part.russian_tweets.gt(0).to_numpy(dtype=int)
            score = part[method].to_numpy(dtype=float)
            by_size_control[f"{size}|{control}"] = {
                "metrics": metrics(y, score),
                "by_russian_fraction": {str(fraction): {"n_pools": len(section),
                    "flagged_rate": float((section[method] >= .5).mean()),
                    "mean_score": float(section[method].mean())}
                    for fraction, section in part.groupby("target_russian_fraction")}}
        reports[method] = by_size_control
    output = ROOT / "evaluationOutput" / "pooling" / args.model / args.run / args.checkpoint
    output.mkdir(parents=True, exist_ok=True)
    membership.to_parquet(output / "pool_members.parquet", compression="zstd", index=False)
    summary.to_parquet(output / "pool_scores.parquet", compression="zstd", index=False)
    report = {"model": args.model, "run": args.run, "checkpoint": args.checkpoint,
              "source": "separate held-out multilingual evaluation only",
              "pool_label": "positive if at least one tweet has a Russian-language instruction",
              "note": "Within each size/control/fraction cell, tweets are used in at most one pool. Across cells tweets may repeat; no cross-cell confidence intervals are computed.",
              "seed": args.seed, "sizes": SIZES, "requested_russian_fractions": MIXES,
              "n_pools": len(summary), "methods": reports}
    (output / "pool_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(summary)} multilingual held-out pools: {output / 'pool_metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["BERTweet", "DeBERTa"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", choices=["best_loss", "best_auroc", "best_macro_f1"], default="best_loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pools-per-cell", type=int, default=20)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
