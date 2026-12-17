"""Distribution of observed English tweets per account-month across the combined sample."""
import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sql_path(path):
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--earlier", type=Path, default=Path("results/mbert_20gb.parquet"))
    p.add_argument("--may-june", type=Path, default=Path("results/mbert_may_june_2023.parquet"))
    p.add_argument("--output", type=Path, default=Path("results/tweets_per_account_month.png"))
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET memory_limit='4GB'")
    db.execute("SET temp_directory='" + str((args.output.parent / "duckdb_tmp").resolve()).replace("'", "''") + "'")
    old, new = sql_path(args.earlier), sql_path(args.may_june)
    db.execute(f"""
        CREATE TEMP TABLE account_month AS
        SELECT user_id, month, COUNT(*)::BIGINT AS tweets
        FROM (
            SELECT user_id, substr(sample_date, 1, 7) AS month
            FROM read_parquet({old})
            WHERE sample_date NOT LIKE '2023-05%' AND sample_date NOT LIKE '2023-06%'
              AND lower(language) IN ('en', 'english')
            UNION ALL
            SELECT user_id, substr(sample_date, 1, 7) AS month
            FROM read_parquet({new})
            WHERE lower(language) IN ('en', 'english')
        ) AS source
        WHERE user_id IS NOT NULL AND user_id <> ''
        GROUP BY user_id, month
    """)
    frequency = db.execute("SELECT tweets, COUNT(*) AS account_months FROM account_month GROUP BY tweets ORDER BY tweets").df()
    monthly = db.execute("""
        SELECT month, COUNT(*) AS active_accounts, SUM(tweets) AS observed_tweets,
               avg(tweets) AS mean_tweets_per_account,
               quantile_cont(tweets, 0.5) AS median,
               quantile_cont(tweets, 0.9) AS p90,
               quantile_cont(tweets, 0.99) AS p99,
               max(tweets) AS max_tweets
        FROM account_month GROUP BY month ORDER BY month
    """).df()
    overall = db.execute("""
        SELECT COUNT(*) AS account_months, COUNT(DISTINCT user_id) AS unique_accounts,
               SUM(tweets) AS observed_tweets, avg(tweets) AS mean_tweets_per_account_month,
               quantile_cont(tweets, 0.5) AS median, quantile_cont(tweets, 0.9) AS p90,
               quantile_cont(tweets, 0.99) AS p99, max(tweets) AS max_tweets
        FROM account_month
    """).df().iloc[0]
    frequency.to_csv(args.output.with_name(args.output.stem + "_frequency.csv"), index=False)
    monthly.to_csv(args.output.with_name(args.output.stem + "_monthly.csv"), index=False)
    x = frequency["tweets"].to_numpy()
    w = frequency["account_months"].to_numpy()
    edges = np.unique(np.r_[0.5, np.geomspace(1, max(2, x.max()), 45), x.max() + 0.5])
    histogram, edges = np.histogram(x, bins=edges, weights=w)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    axes[0].stairs(histogram, edges, fill=True, color="#3f6688", alpha=.8)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set(xlabel="Observed tweets per account in one month", ylabel="Account-months",
                title="Distribution across all observed account-months")
    month_dates = pd.to_datetime(monthly["month"])
    for field, label, color in (("median", "Median", "#3f6688"), ("p90", "90th percentile", "#b27028"),
                                ("p99", "99th percentile", "#a33e3e")):
        axes[1].plot(month_dates, monthly[field], marker="o", markersize=3, label=label, color=color)
    axes[1].set_yscale("log")
    axes[1].set(xlabel="Month (UTC)", ylabel="Observed tweets per active account",
                title="Monthly distribution among accounts appearing that month")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(args.output, dpi=160)
    print(overall.to_string())
    print(f"Saved {args.output} and two CSV summaries")


if __name__ == "__main__":
    main()
