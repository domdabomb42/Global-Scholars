"""Monthly mBERT means for all tweets and three hashtag-defined groups."""
import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

TAGS = {
    "Pro-Russian": ["#IStandWithRussia", "#StandWithRussia", "#IStandWithPutin", "#StandWithPutin",
                    "#IndiaStandsWithRussia", "#SurrenderUkraine", "#NaziUkraine", "#AzovNazis",
                    "#StopNATO", "#AbolishNATO"],
    "Pro-Ukrainian": ["#SlavaUkraini", "#StopPutinNow", "#StandWithUkraine", "#IStandWithUkraine",
                     "#SupportUkraine", "#SaveUkraine", "#GloryToUkraine", "#StopRussianAggression",
                     "#StopRussia", "#UkraineUnderAttack"],
    "Neutral / ambiguous": ["#Russia", "#Ukraine", "#RussiaUkraineWar", "#RussiaUkraine", "#RussianWar",
                            "#UkraineWar", "#UkraineRussia", "#UkraineConflict", "#RussianConflict",
                            "#RussianUkrainianWar", "#Putin", "#WW3", "#Moscow", "#Kharkiv", "#Z"],
}
COLORS = {"All tweets": "#252b36", "Pro-Russian": "#a32f3a", "Pro-Ukrainian": "#2864b4",
          "Neutral / ambiguous": "#8a6a1b"}


def pattern(tags):
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(tag) for tag in tags) + r")(?!\w)", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("results/mbert_all.parquet"))
    ap.add_argument("--output", type=Path, default=Path("results/opinion_graph1mil.png"))
    ap.add_argument("--english-only", action="store_true")
    args = ap.parse_args()
    df = pd.read_parquet(args.input, columns=["text", "created_at", "language", "ai_generated_probability"])
    original_count = len(df)
    if args.english_only:
        df = df[df["language"].fillna("").str.lower().isin(("en", "english"))].copy()
    df["date"] = pd.to_datetime(df["created_at"], format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["date", "ai_generated_probability"])
    if df.empty:
        raise SystemExit("No scored tweets with valid dates")
    df["month"] = df["date"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("month")["ai_generated_probability"].agg(["mean", "size"])
    output = pd.DataFrame(index=monthly.index)
    output["all_mean"] = monthly["mean"]
    output["all_count"] = monthly["size"]
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.plot(monthly.index, monthly["mean"], color=COLORS["All tweets"], linewidth=2.8,
            marker="o", markersize=4, label=f"All tweets (n={len(df):,})")
    for label, tags in TAGS.items():
        matched = df[df["text"].fillna("").str.contains(pattern(tags), regex=True)]
        grouped = matched.groupby("month")["ai_generated_probability"].agg(["mean", "size"])
        key = label.lower().replace(" / ", "_").replace("-", "_").replace(" ", "_")
        output[f"{key}_mean"] = grouped["mean"]
        output[f"{key}_count"] = grouped["size"].fillna(0).astype(int)
        ax.plot(grouped.index, grouped["mean"], color=COLORS[label], linewidth=1.9,
                marker="o", markersize=3, label=f"{label} (n={len(matched):,})")
    ax.set(title="Monthly mean mBERT AI-generated text score by hashtag group",
           xlabel="Month (UTC) · hashtag groups may overlap", ylabel="Mean score")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.25)
    ax.legend(loc="best")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    output.to_csv(args.output.with_suffix(".csv"))
    print(f"Saved {args.output}; {len(df):,}/{original_count:,} tweets retained")


if __name__ == "__main__":
    main()
