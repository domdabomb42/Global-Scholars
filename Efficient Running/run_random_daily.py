"""Uniformly sample up to K unique English tweets per day, then score with mBERT."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classify_tweets import model_bundle, predict_adaptive
from sample_tweets import DATASET, dates_for_file, kaggle_manifest
from run_all_english import SCHEMA, classify_hashtag, source_rows, tweet_day


def build_days(manifest, source, test_day):
    if source == "parquet":
        if not test_day:
            raise ValueError("--test-day is required for local Parquet testing")
        return {test_day: [manifest[0]["name"]]}
    days = defaultdict(list)
    for item in manifest:
        dates = dates_for_file(item["name"])
        if not dates and "20220227-131611" in item["name"]:
            dates = ["2022-02-27"]
        if not dates:
            raise RuntimeError(f"Unmapped Kaggle file: {item['name']}")
        for day in dates:
            days[day].append(item["name"])
    return dict(sorted(days.items()))


def reservoir_for_day(args, day, names, work_dir):
    rng = random.Random(f"{args.seed}:{day}")
    reservoir, scanned, english_seen, eligible_unique = [], 0, 0, 0
    ids = sqlite3.connect(work_dir / "day_ids.sqlite")
    ids.execute("CREATE TABLE ids(tweet_id TEXT PRIMARY KEY)")
    for name in names:
        with tempfile.TemporaryDirectory(prefix="_source_tmp_", dir=args.output_dir) as temp_name:
            for row in source_rows(args.source, args.input, name, Path(temp_name)):
                scanned += 1
                if (row.get("language") or "").strip().lower() not in ("en", "english"):
                    continue
                if tweet_day(row.get("created_at")) != day:
                    continue
                english_seen += 1
                ident = row.get("tweet_id")
                if ident:
                    if ids.execute("INSERT OR IGNORE INTO ids VALUES (?)", (ident,)).rowcount == 0:
                        continue
                eligible_unique += 1
                item = (ident, row.get("user_id"), row.get("created_at"), row.get("text") or "")
                if len(reservoir) < args.tweets_per_day:
                    reservoir.append(item)
                else:
                    slot = rng.randrange(eligible_unique)
                    if slot < args.tweets_per_day:
                        reservoir[slot] = item
                if args.test_scan_rows and scanned >= args.test_scan_rows:
                    break
        print(f"{day}: read {name}; scanned={scanned:,} English={english_seen:,} unique={eligible_unique:,}", flush=True)
        if args.test_scan_rows and scanned >= args.test_scan_rows:
            break
    ids.close()
    return reservoir, scanned, english_seen, eligible_unique


def process_day(con, args, day, names, tokenizer, model, labels, device, max_length,
                totals, started, day_index, total_days):
    with tempfile.TemporaryDirectory(prefix="_day_work_", dir=args.output_dir) as work_name:
        reservoir, scanned, english_seen, eligible_unique = reservoir_for_day(args, day, names, Path(work_name))
    prior = set()
    ids = [item[0] for item in reservoir if item[0]]
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        prior.update(row[0] for row in con.execute(
            "SELECT tweet_id FROM selected_ids WHERE tweet_id IN (" + ",".join("?" for _ in chunk) + ")", chunk))
    selected = [item for item in reservoir if not item[0] or item[0] not in prior]
    unique_texts = list(dict.fromkeys(item[3] for item in selected if item[3]))
    predictions = predict_adaptive(unique_texts, tokenizer, model, labels, "mbert", device,
                                   args.batch_size, max_length) if unique_texts else []
    scores = dict(zip(unique_texts, predictions))
    output, failures = [], []
    for ident, user, timestamp, text in selected:
        result, error = scores.get(text, (None, "missing text"))
        output.append({"tweet_id": ident, "user_id": user, "timestamp": timestamp,
                       "mbert_score": result["ai_generated_probability"] if result else None,
                       "hashtag_classification": classify_hashtag(text), "tweet_length": len(text)})
        if error:
            failures.append((day, ident, error[:500]))
    filename = f"day-{day}.parquet"
    path = args.output_dir / filename
    if output:
        temporary = path.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(output, schema=SCHEMA), temporary, compression="zstd")
        temporary.replace(path)
    output_bytes = path.stat().st_size if output else 0
    with con:
        con.executemany("INSERT INTO selected_ids VALUES (?)", [(item[0],) for item in selected if item[0]])
        con.executemany("INSERT INTO failures VALUES (?,?,?)", failures)
        con.execute("INSERT INTO days VALUES (?,?,?,?,?,?,?,?)",
                    (day, filename, scanned, english_seen, eligible_unique, len(output), output_bytes,
                     json.dumps(names)))
    totals["scanned"] += scanned
    totals["english_seen"] += english_seen
    totals["selected"] += len(output)
    totals["output_bytes"] += output_bytes
    elapsed = max(time.monotonic() - started, .001)
    speed = totals["english_seen"] / elapsed
    eta = elapsed * (total_days - day_index) / day_index if day_index else None
    print(f"completed {day_index}/{total_days} days; scanned={totals['scanned']:,}; "
          f"English={totals['english_seen']:,}; sampled={totals['selected']:,}; "
          f"speed={speed:.1f} English/s; elapsed={elapsed/3600:.2f}h; "
          f"ETA={eta/3600:.2f}h; output={totals['output_bytes']/1e9:.2f} GB", flush=True)


def run_locked(args):
    import torch
    con = sqlite3.connect(args.output_dir / "checkpoint.sqlite")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY,value TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS days(day TEXT PRIMARY KEY, filename TEXT, scanned INTEGER, "
                "english_seen INTEGER, eligible_unique INTEGER, selected INTEGER, output_bytes INTEGER, files TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS selected_ids(tweet_id TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS failures(day TEXT,tweet_id TEXT,message TEXT)")
    config = {"source": args.source, "input": str(args.input.resolve()) if args.input else None,
              "tweets_per_day": args.tweets_per_day, "seed": args.seed, "batch_size_request": args.batch_size,
              "revision_requested": args.revision, "test_day": args.test_day,
              "test_scan_rows": args.test_scan_rows}
    saved = con.execute("SELECT value FROM settings WHERE name='config'").fetchone()
    if saved:
        if json.loads(saved[0]) != config:
            raise RuntimeError("Checkpoint settings differ; use another --output-dir")
        manifest = json.loads(con.execute("SELECT value FROM settings WHERE name='manifest'").fetchone()[0])
        by_day = json.loads(con.execute("SELECT value FROM settings WHERE name='by_day'").fetchone()[0])
    else:
        manifest = kaggle_manifest() if args.source == "kaggle" else [{"name": args.input.name, "bytes": args.input.stat().st_size}]
        by_day = build_days(manifest, args.source, args.test_day)
        with con:
            for key, value in (("config", config), ("manifest", manifest), ("by_day", by_day)):
                con.execute("INSERT INTO settings VALUES (?,?)", (key, json.dumps(value)))
    for stale in list(args.output_dir.glob("_source_tmp_*")) + list(args.output_dir.glob("_day_work_*")):
        if stale.is_dir() and stale.resolve().parent == args.output_dir.resolve():
            shutil.rmtree(stale)
    for path in args.output_dir.glob("day-*.parquet"):
        if not con.execute("SELECT 1 FROM days WHERE filename=?", (path.name,)).fetchone():
            path.unlink()
    for (filename,) in con.execute("SELECT filename FROM days WHERE selected>0"):
        if not (args.output_dir / filename).is_file():
            raise RuntimeError(f"Committed shard missing: {filename}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.batch_size == 0:
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if device == "cuda" else 0
        args.batch_size = 256 if vram >= 24 else 128 if vram >= 12 else 64 if vram >= 6 else 32 if vram >= 3 else 8
        print(f"Auto batch size: {args.batch_size} ({vram:.1f} GiB VRAM)", flush=True)
    tokenizer, model, labels, revision, max_length = model_bundle("mbert", args.revision, device)
    model_meta = {"repo": "trokhymovych/mbert-ai-bot-detector", "revision": revision,
                  "labels": labels, "max_length": max_length, "torch": torch.__version__,
                  "transformers": importlib.metadata.version("transformers"),
                  "device": device, "fp16_autocast": device == "cuda",
                  "sampling": "Algorithm R, seed combined with ISO date; unique tweet IDs within each day"}
    saved_model = con.execute("SELECT value FROM settings WHERE name='model'").fetchone()
    if saved_model and json.loads(saved_model[0])["revision"] != revision:
        raise RuntimeError("Model revision changed since checkpoint; use another --output-dir")
    with con:
        con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", ("model", json.dumps(model_meta)))
    totals = {"scanned": 0, "english_seen": 0, "selected": 0, "output_bytes": 0}
    for scanned, english, selected, size in con.execute("SELECT scanned,english_seen,selected,output_bytes FROM days"):
        totals["scanned"] += scanned
        totals["english_seen"] += english
        totals["selected"] += selected
        totals["output_bytes"] += size
    started = time.monotonic()
    for index, (day, names) in enumerate(by_day.items(), 1):
        if con.execute("SELECT 1 FROM days WHERE day=?", (day,)).fetchone():
            continue
        print(f"Day {index}/{len(by_day)}: {day} ({len(names)} files)", flush=True)
        process_day(con, args, day, names, tokenizer, model, labels, device, max_length,
                    totals, started, index, len(by_day))
    con.close()
    print(f"Finished: {totals}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("kaggle", "parquet"), default="kaggle")
    p.add_argument("--input", type=Path, help="Local test Parquet")
    p.add_argument("--test-day", help="Date to test when using local Parquet")
    p.add_argument("--test-scan-rows", type=int, help="Limit source rows for a local test only")
    p.add_argument("--output-dir", type=Path, default=Path("results/efficient_random_50k"))
    p.add_argument("--tweets-per-day", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--revision", default="main")
    args = p.parse_args()
    if args.tweets_per_day < 1 or args.batch_size < 0:
        p.error("Tweets per day must be positive and batch size nonnegative")
    if args.source == "parquet" and (not args.input or not args.test_day):
        p.error("Local test requires --input and --test-day")
    if args.source == "kaggle" and args.test_scan_rows:
        p.error("--test-scan-rows is only for local testing")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / "run.lock"), timeout=0):
        run_locked(args)


if __name__ == "__main__":
    main()
