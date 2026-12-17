"""Daily mBERT mean score dots and linear trends for the combined English data."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from plot_opinion_graph import TAGS, COLORS, pattern


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--replace-months", nargs="*", default=[])
    p.add_argument("--output", type=Path, default=Path("results/opinion_graph_all_56data_daily.png"))
    args = p.parse_args()
    sums, counts = defaultdict(float), defaultdict(int)
    patterns = {label: pattern(tags) for label, tags in TAGS.items()}
    for file_index, path in enumerate(args.input):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=50000,
                                                     columns=["sample_date", "text", "language", "ai_generated_probability"]):
            df = batch.to_pandas()
            if file_index < len(args.input) - 1 and args.replace_months:
                df = df[~df["sample_date"].str[:7].isin(args.replace_months)]
            df = df[df["language"].fillna("").str.lower().isin(("en", "english"))]
            df = df.dropna(subset=["sample_date", "ai_generated_probability"])
            groups = {"All tweets": df}
            for label, regex in patterns.items():
                groups[label] = df[df["text"].fillna("").str.contains(regex)]
            for label, subset in groups.items():
                grouped = subset.groupby("sample_date")["ai_generated_probability"].agg(["sum", "count"])
                for day, row in grouped.iterrows():
                    sums[(day, label)] += row["sum"]
                    counts[(day, label)] += int(row["count"])
        print(f"Read {path}", flush=True)
    days = sorted({day for day, _ in counts})
    dates = pd.to_datetime(days)
    table = pd.DataFrame(index=dates)
    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    for label in ("All tweets", *TAGS):
        key = label.lower().replace(" / ", "_").replace("-", "_").replace(" ", "_")
        values = np.array([sums[(day, label)] / counts[(day, label)] if counts[(day, label)] else np.nan
                           for day in days])
        table[f"{key}_mean"] = values
        table[f"{key}_count"] = [counts[(day, label)] for day in days]
        valid = np.isfinite(values)
        ax.scatter(dates[valid], values[valid], color=COLORS[label],
                   s=18 if label == "All tweets" else 13, alpha=.7,
                   label=f"{label} (n={sum(counts[(d, label)] for d in days):,})")
        if valid.sum() >= 2:
            x = np.asarray((dates[valid] - dates.min()).days, dtype=float)
            slope, intercept = np.polyfit(x, values[valid], 1)
            full_x = np.asarray((dates - dates.min()).days, dtype=float)
            fitted = slope * full_x + intercept
            table[f"{key}_best_fit"] = fitted
            ax.plot(dates, fitted, color=COLORS[label], linestyle="--",
                    linewidth=2.3 if label == "All tweets" else 1.7)
    ax.set(title="Daily mean mBERT AI-generated text score by hashtag group",
           xlabel="Day (UTC); dashed lines are linear best fits", ylabel="Mean score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    table.to_csv(args.output.with_suffix(".csv"))
    print(f"Saved {args.output}; {len(days)} observed days")


if __name__ == "__main__":
    main()
