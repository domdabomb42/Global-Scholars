"""Stream classified Parquet files into the four-line monthly opinion graph."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from plot_opinion_graph import TAGS, COLORS, pattern


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+", required=True,
                    help="Earlier sample first, replacement months in the last input")
    ap.add_argument("--replace-months", nargs="*", default=[])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sums = defaultdict(float)
    counts = defaultdict(int)
    regexes = {label: pattern(tags) for label, tags in TAGS.items()}
    retained = 0
    for file_index, path in enumerate(args.input):
        parquet = pq.ParquetFile(path)
        needed = ["sample_date", "text", "language", "ai_generated_probability"]
        for batch in parquet.iter_batches(batch_size=50000, columns=needed):
            df = batch.to_pandas()
            df["month"] = df["sample_date"].str[:7]
            if file_index < len(args.input) - 1 and args.replace_months:
                df = df[~df["month"].isin(args.replace_months)]
            df = df[df["language"].fillna("").str.lower().isin(("en", "english"))]
            df = df.dropna(subset=["ai_generated_probability", "month"])
            if df.empty:
                continue
            retained += len(df)
            groups = {"All tweets": df}
            for label, regex in regexes.items():
                groups[label] = df[df["text"].fillna("").str.contains(regex)]
            for label, subset in groups.items():
                values = subset.groupby("month")["ai_generated_probability"].agg(["sum", "count"])
                for month, row in values.iterrows():
                    sums[(month, label)] += row["sum"]
                    counts[(month, label)] += int(row["count"])
        print(f"Read {path}", flush=True)
    months = sorted({month for month, _ in counts})
    table = pd.DataFrame(index=pd.to_datetime(months))
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    for label in ("All tweets", *TAGS):
        key = label.lower().replace(" / ", "_").replace("-", "_").replace(" ", "_")
        values = [sums[(month, label)] / counts[(month, label)] if counts[(month, label)] else float("nan")
                  for month in months]
        table[f"{key}_mean"] = values
        table[f"{key}_count"] = [counts[(month, label)] for month in months]
        ax.plot(table.index, values, linewidth=2.8 if label == "All tweets" else 1.9,
                marker="o", markersize=4 if label == "All tweets" else 3,
                color=COLORS[label], label=f"{label} (n={sum(counts[(m, label)] for m in months):,})")
    ax.set(title="Monthly mean mBERT AI-generated text score by hashtag group",
           xlabel="Month (UTC) · hashtag groups may overlap", ylabel="Mean score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    table.to_csv(args.output.with_suffix(".csv"))
    print(f"Saved {args.output}; {retained:,} English tweets included")


if __name__ == "__main__":
    main()
