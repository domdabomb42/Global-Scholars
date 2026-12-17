"""Plot average mBERT and Bifrost tweet scores over time."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/model_scores_over_time.png"))
    p.add_argument("--frequency", choices=("auto", "hour", "day", "week", "month"), default="auto")
    p.add_argument("--model", choices=("mbert", "both"), default="both")
    args = p.parse_args()
    columns = ["created_at", "ai_generated_probability"]
    if args.model == "both":
        columns += ["non_english_source_probability", "russian_source_probability", "ukrainian_source_probability"]
    df = pd.read_parquet(args.input, columns=columns)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df = df.dropna(subset=["created_at"])
    if df.empty:
        raise SystemExit("No usable timestamps in the input")
    span_days = (df["created_at"].max() - df["created_at"].min()).total_seconds() / 86400
    frequency = args.frequency
    if frequency == "auto":
        frequency = "hour" if span_days <= 2 else "day" if span_days <= 60 else "week" if span_days <= 365 else "month"
    rules = {"hour": "h", "day": "D", "week": "W", "month": "MS"}
    aggregations = {"ai_mean": ("ai_generated_probability", "mean"),
                    "tweet_count": ("ai_generated_probability", "size")}
    if args.model == "both":
        aggregations.update(non_english_mean=("non_english_source_probability", "mean"),
                            russian_mean=("russian_source_probability", "mean"),
                            ukrainian_mean=("ukrainian_source_probability", "mean"))
    grouped = df.set_index("created_at").resample(rules[frequency]).agg(**aggregations)
    grouped = grouped[grouped["tweet_count"] > 0]
    fig, axes = plt.subplots(2 if args.model == "both" else 1, 1, figsize=(11, 7 if args.model == "both" else 4),
                             sharex=True, constrained_layout=True)
    if args.model == "mbert":
        axes = [axes]
    axes[0].plot(grouped.index, grouped["ai_mean"], color="#9b2c2c", marker="o", markersize=3)
    axes[0].set_title("mBERT: mean AI-generated text score")
    if args.model == "both":
        axes[1].plot(grouped.index, grouped["non_english_mean"], label="Non-English source", color="#2b6cb0")
        axes[1].plot(grouped.index, grouped["russian_mean"], label="Russian source", color="#805ad5")
        axes[1].plot(grouped.index, grouped["ukrainian_mean"], label="Ukrainian source", color="#d69e2e")
        axes[1].set_title("Bifrost: mean source-language scores")
        axes[1].legend(loc="best")
    for ax in axes:
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean score")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel(f"Time (UTC, grouped by {frequency})")
    fig.suptitle(f"{len(df):,} tweets; {grouped.index.min():%Y-%m-%d} to {grouped.index.max():%Y-%m-%d}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    grouped.to_csv(args.output.with_suffix(".csv"))
    print(f"Saved {args.output} and {args.output.with_suffix('.csv')} ({frequency} groups)")


if __name__ == "__main__":
    main()
