"""Extrapolate benchmark wall time; dataset-wide figure is file-size based."""
import argparse
import json
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", type=Path, default=Path("results/benchmark.sqlite"))
    p.add_argument("--input", type=Path, default=Path("data/tweets_sample.parquet"))
    p.add_argument("--plan", type=Path, default=Path("data/tweets_sample_progress/plan.json"))
    args = p.parse_args()
    con = sqlite3.connect(args.state)
    meta = {name: json.loads(detail) for name, detail in con.execute("SELECT model,detail FROM run_meta")}
    con.close()
    sample_rows = pq.ParquetFile(args.input).metadata.num_rows
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    chosen = {name for entry in plan["selected_days"] for name in entry["files"]}
    chosen_bytes = sum(f["bytes"] or 0 for f in plan["manifest"] if f["name"] in chosen)
    all_bytes = sum(f["bytes"] or 0 for f in plan["manifest"])
    estimate = {"sample_rows": sample_rows, "file_size_ratio_full_to_selected": all_bytes / chosen_bytes,
                "caution": "Full-dataset estimate assumes English-tweet density per byte matches selected files."}
    for name, detail in meta.items():
        rate = detail.get("throughput_tweets_per_second")
        if rate:
            estimate[name] = {"benchmark_tweets_per_second": rate, "sample_hours": sample_rows / rate / 3600,
                              "one_million_hours": 1000000 / rate / 3600,
                              "full_dataset_hours_rough": sample_rows * all_bytes / chosen_bytes / rate / 3600}
    print(json.dumps(estimate, indent=2))


if __name__ == "__main__":
    main()
