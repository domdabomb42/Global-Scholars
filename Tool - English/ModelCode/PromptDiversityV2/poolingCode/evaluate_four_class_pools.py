"""Print pooled held-out accuracy for the latest combined four-class models.

Pools contain disjoint tweets within each model/source/class/size cell. Pool
probabilities are the mean of member probabilities. Different sizes may reuse
the same held-out tweets; no training or model inference occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "fourClassCombined" / "run"
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")
SIZES = (1, 5, 10, 20)
MODELS = ("BERTweet", "DeBERTa")


def latest_run():
    runs = [path for path in ROOT.iterdir() if path.is_dir() and all(
        (path / model / "complete.json").is_file()
        and (path / model / "predictions.parquet").is_file() for model in MODELS)]
    if not runs:
        raise FileNotFoundError(f"No completed two-model run with predictions under {ROOT}")
    return max(runs, key=lambda path: max((path / model / "complete.json").stat().st_mtime
                                          for model in MODELS))


def load_predictions(path):
    frame = pd.read_parquet(path)
    needed = {"tweet_id", "source", "dataset", "true_class", *(f"probability_{c}" for c in CLASSES)}
    if not needed.issubset(frame):
        raise ValueError(f"Missing prediction columns in {path}: {needed - set(frame)}")
    frame = frame.loc[frame.dataset.eq("test")].copy()
    if frame.empty or frame.tweet_id.duplicated().any() or not set(frame.true_class).issubset(CLASSES):
        raise ValueError(f"Invalid held-out test predictions in {path}")
    probabilities = frame[[f"probability_{c}" for c in CLASSES]].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(f"Invalid class probabilities in {path}")
    for source, group in frame.groupby("source"):
        if set(group.true_class) != set(CLASSES):
            raise ValueError(f"{source} lacks a class in {path}")
    return frame.reset_index(drop=True)


def construct(frame, seed, max_pools):
    records = []
    columns = [f"probability_{c}" for c in CLASSES]
    for size in SIZES:
        for (source, true_class), group in frame.groupby(["source", "true_class"], sort=True):
            # Stable independent shuffle per cell, without Python's randomized hash().
            key = f"{seed}:{size}:{source}:{true_class}".encode()
            cell_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            rng = np.random.default_rng(cell_seed)
            indices = rng.permutation(len(group))
            count = min(max_pools, len(group) // size)
            if count < 1:
                raise ValueError(f"No size-{size} pool for {source}/{true_class}")
            for number in range(count):
                members = group.iloc[indices[number * size:(number + 1) * size]]
                mean = members[columns].to_numpy(dtype=float).mean(axis=0)
                predicted = CLASSES[int(mean.argmax())]
                predicted_binary = "Original" if mean[0] >= .5 else "non-Original"
                true_binary = "Original" if true_class == "Original" else "non-Original"
                records.append({"model_source": source, "pool_size": size, "pool_number": number,
                    "true_class": true_class, "predicted_class": predicted,
                    "true_binary": true_binary, "predicted_binary": predicted_binary,
                    "tweet_ids": json.dumps(members.tweet_id.tolist()),
                    **{f"mean_probability_{c}": float(mean[i]) for i, c in enumerate(CLASSES)}})
    return pd.DataFrame(records)


def summarize(pools):
    rows = []
    for (size, source), group in pools.groupby(["pool_size", "model_source"], sort=True):
        rows.append({"pool_size": int(size), "source": source, "n_pools": len(group),
            "four_class_accuracy": float(group.true_class.eq(group.predicted_class).mean()),
            "original_vs_non_original_accuracy": float(group.true_binary.eq(group.predicted_binary).mean())})
    for size, group in pools.groupby("pool_size", sort=True):
        rows.append({"pool_size": int(size), "source": "ALL", "n_pools": len(group),
            "four_class_accuracy": float(group.true_class.eq(group.predicted_class).mean()),
            "original_vs_non_original_accuracy": float(group.true_binary.eq(group.predicted_binary).mean())})
    return pd.DataFrame(rows).sort_values(["pool_size", "source"], kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Completed run directory; default: most recent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pools-per-cell", type=int, default=20)
    parser.add_argument("--output", type=Path, help="Optional directory for CSV and pool membership files")
    args = parser.parse_args()
    if args.max_pools_per_cell < 1:
        parser.error("--max-pools-per-cell must be positive")
    run = args.run_dir.resolve() if args.run_dir else latest_run()
    results = []
    for model in MODELS:
        if not (run / model / "complete.json").is_file():
            raise FileNotFoundError(f"Completed {model} checkpoint missing in {run}")
        frame = load_predictions(run / model / "predictions.parquet")
        pools = construct(frame, args.seed, args.max_pools_per_cell)
        summary = summarize(pools)
        summary.insert(0, "model", model)
        results.append(summary)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            pools.to_parquet(args.output / f"{model}_pool_members.parquet", index=False)
    combined = pd.concat(results, ignore_index=True)
    print(f"Run: {run}")
    print("Mean class probabilities; same-class, same-generator held-out pools. "
          "Binary decision: P(Original) >= 0.5.")
    print(combined.to_string(index=False, formatters={
        "four_class_accuracy": "{:.3%}".format,
        "original_vs_non_original_accuracy": "{:.3%}".format}))
    if args.output:
        combined.to_csv(args.output / "pool_accuracy.csv", index=False)
        print(f"Saved: {args.output / 'pool_accuracy.csv'}")


if __name__ == "__main__":
    main()
