"""Text-free monthly/daily opinion and account activity summaries."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm

GROUPS = ("all", "pro-Russian", "pro-Ukrainian", "neutral", "unclassified")
COLORS = {"all": "#252b36", "pro-Russian": "#a32f3a", "pro-Ukrainian": "#2864b4",
          "neutral": "#8a6a1b", "unclassified": "#75808f"}


def plot_opinion(directory, output, frequency):
    sums, counts = defaultdict(float), defaultdict(int)
    files = sorted([*directory.glob("part-*.parquet"), *directory.glob("day-*.parquet")])
    for file in tqdm(files, desc="Aggregating opinion", unit="file"):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=50000,
                                                       columns=["timestamp", "mbert_score", "hashtag_classification"]):
            df = batch.to_pandas()
            df["date"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True, errors="coerce")
            df = df.dropna(subset=["date", "mbert_score"])
            df["period"] = df["date"].dt.strftime("%Y-%m-%d" if frequency == "day" else "%Y-%m")
            for label in GROUPS:
                subset = df if label == "all" else df[df["hashtag_classification"] == label]
                grouped = subset.groupby("period")["mbert_score"].agg(["sum", "count"])
                for period, row in grouped.iterrows():
                    sums[(period, label)] += row["sum"]
                    counts[(period, label)] += int(row["count"])
    periods = sorted({period for period, _ in counts})
    if not periods:
        raise RuntimeError("No scored rows found")
    dates = pd.to_datetime(periods)
    table = pd.DataFrame(index=dates)
    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    for label in GROUPS:
        values = np.asarray([sums[(period, label)] / counts[(period, label)] if counts[(period, label)] else np.nan
                             for period in periods])
        key = label.replace("-", "_")
        table[f"{key}_mean"] = values
        table[f"{key}_count"] = [counts[(period, label)] for period in periods]
        valid = np.isfinite(values)
        if frequency == "day":
            ax.scatter(dates[valid], values[valid], s=13, alpha=.65, color=COLORS[label],
                       label=f"{label} (n={table[f'{key}_count'].sum():,})")
            if valid.sum() >= 2:
                x = np.asarray((dates[valid] - dates.min()).days, dtype=float)
                slope, intercept = np.polyfit(x, values[valid], 1)
                full_x = np.asarray((dates - dates.min()).days, dtype=float)
                fit = slope * full_x + intercept
                table[f"{key}_best_fit"] = fit
                ax.plot(dates, fit, linestyle="--", color=COLORS[label], linewidth=2 if label == "all" else 1.5)
        else:
            ax.plot(dates, values, marker="o", markersize=3, color=COLORS[label],
                    linewidth=2.4 if label == "all" else 1.6,
                    label=f"{label} (n={table[f'{key}_count'].sum():,})")
    ax.set(title=f"{frequency.title()} mean mBERT AI-generated text score",
           xlabel="Day (UTC); dashed lines are linear fits" if frequency == "day" else "Month (UTC)",
           ylabel="Mean score", ylim=(0, 1))
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    table.to_csv(output.with_suffix(".csv"))
    print(f"Saved {output} and {output.with_suffix('.csv')}")


def account_summary(directory, output):
    import duckdb
    pattern = "part-*.parquet" if any(directory.glob("part-*.parquet")) else "day-*.parquet"
    files = str((directory / pattern).resolve()).replace("'", "''")
    con = duckdb.connect()
    con.execute("PRAGMA enable_progress_bar")
    con.execute("SET progress_bar_time=0")
    con.execute("SET memory_limit='4GB'")
    con.execute("SET temp_directory='" + str((output.parent / "duckdb_tmp").resolve()).replace("'", "''") + "'")
    query = f"""
      WITH account_month AS (
        SELECT user_id, strftime(try_cast(timestamp AS TIMESTAMP), '%Y-%m') AS month,
               COUNT(*) AS tweets
        FROM read_parquet('{files}')
        WHERE user_id IS NOT NULL AND user_id <> ''
        GROUP BY user_id, month
      )
      SELECT month, COUNT(*) AS active_accounts, SUM(tweets) AS observed_tweets,
             AVG(tweets) AS mean_tweets_per_account,
             quantile_cont(tweets, .5) AS median,
             quantile_cont(tweets, .9) AS p90,
             quantile_cont(tweets, .99) AS p99
      FROM account_month WHERE month IS NOT NULL GROUP BY month ORDER BY month
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query).df().to_csv(output, index=False)
    print(f"Saved {output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("opinion", "accounts"))
    p.add_argument("--input-dir", type=Path, default=Path("results/efficient_all_english"))
    p.add_argument("--frequency", choices=("day", "month"), default="month")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "opinion":
        plot_opinion(args.input_dir, args.output or Path("results/efficient_opinion.png"), args.frequency)
    else:
        account_summary(args.input_dir, args.output or Path("results/efficient_account_month.csv"))


if __name__ == "__main__":
    main()
