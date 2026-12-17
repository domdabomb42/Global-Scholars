"""Summaries for uncertain tweet-level classifier scores."""
import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

SCORES = ["ai_generated_probability", "human_probability", "russian_source_probability",
          "ukrainian_source_probability", "english_source_probability", "non_english_source_probability"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("results/tweets_sample_classified.parquet"))
    ap.add_argument("--state", type=Path, default=Path("results/inference.sqlite"))
    ap.add_argument("--outdir", type=Path, default=Path("results/summary"))
    ap.add_argument("--ai-threshold", type=float, default=0.5)
    ap.add_argument("--source-threshold", type=float, default=0.5)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.input)
    df["month"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    if "sample_date" in df:
        df["month"] = df["month"].fillna(df["sample_date"].str[:7])
    for field in SCORES:
        if field not in df:
            df[field] = float("nan")
    monthly = df.groupby("month", dropna=False).agg(tweet_count=("text", "size"), unique_accounts=("user_id", "nunique"))
    means = df.groupby("month", dropna=False)[SCORES].mean().add_suffix("_mean")
    medians = df.groupby("month", dropna=False)[SCORES].median().add_suffix("_median")
    monthly.join(means).join(medians).to_csv(args.outdir / "monthly_scores.csv")
    df[SCORES].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).to_csv(args.outdir / "score_distributions.csv")
    df[SCORES].corr().to_csv(args.outdir / "score_correlations.csv")
    thresholds = {"ai_generated_probability": args.ai_threshold,
                  "russian_source_probability": args.source_threshold,
                  "ukrainian_source_probability": args.source_threshold,
                  "non_english_source_probability": args.source_threshold}
    pd.DataFrame([{"score": field, "threshold": threshold,
                   "percent_exceeding": 100 * df[field].gt(threshold).mean()}
                  for field, threshold in thresholds.items()]).to_csv(args.outdir / "thresholds.csv", index=False)
    df["period"] = df["month"].where(df["month"].isna(), "")
    dates = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df.loc[dates < pd.Timestamp("2022-11-30", tz="UTC"), "period"] = "before_2022-11-30"
    df.loc[dates >= pd.Timestamp("2022-11-30", tz="UTC"), "period"] = "on_or_after_2022-11-30"
    df.groupby("period")[SCORES].agg(["count", "mean", "median"]).to_csv(args.outdir / "before_after.csv")
    retweeted = df["retweeted_status_id"].fillna("").ne("") if "retweeted_status_id" in df else pd.Series(False, index=df.index)
    if "is_retweet" in df:
        retweeted |= df["is_retweet"].fillna("").str.lower().isin(["true", "1", "yes"])
    df["tweet_type"] = retweeted.map({True: "retweet", False: "original_or_unknown"})
    df.groupby("tweet_type")[SCORES].agg(["count", "mean", "median"]).to_csv(args.outdir / "retweet_comparison.csv")
    status = {"rows": len(df), "missing_scores": {s: int(df[s].isna().sum()) for s in SCORES},
              "failed_predictions": {m: int(df[f"{m}_error"].notna().sum()) for m in ("mbert", "bifrost")},
              "interpretation": "Scores are uncertain text-level signals, not verified account or state affiliation labels."}
    if args.state.exists():
        con = sqlite3.connect(args.state)
        status["models"] = {name: json.loads(detail) for name, detail in con.execute("SELECT model,detail FROM run_meta")}
        con.close()
    (args.outdir / "run_summary.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in status.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
