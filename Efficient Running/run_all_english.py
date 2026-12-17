"""Stream every Kaggle CSV through the existing mBERT detector into text-free Parquet shards."""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock
from dateutil.parser import parse as parse_date

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classify_tweets import model_bundle, predict_adaptive  # unchanged model/tokenizer/scoring
from plot_opinion_graph import TAGS, pattern
from sample_tweets import ALIASES, DATASET, csv_readers, kaggle_manifest

SCHEMA = pa.schema([
    ("tweet_id", pa.string()), ("user_id", pa.string()), ("timestamp", pa.string()),
    ("mbert_score", pa.float32()), ("hashtag_classification", pa.string()),
    ("tweet_length", pa.int32()),
])
PATTERNS = {name: pattern(tags) for name, tags in TAGS.items()}


def classify_hashtag(text):
    russian = bool(PATTERNS["Pro-Russian"].search(text))
    ukrainian = bool(PATTERNS["Pro-Ukrainian"].search(text))
    neutral = bool(PATTERNS["Neutral / ambiguous"].search(text))
    if russian and ukrainian:
        return "neutral"
    if russian:
        return "pro-Russian"
    if ukrainian:
        return "pro-Ukrainian"
    return "neutral" if neutral else "unclassified"


def state_db(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS shards(name TEXT PRIMARY KEY, file_index INTEGER, row_end INTEGER, "
                "scanned_delta INTEGER, english_delta INTEGER, output_rows INTEGER, output_bytes INTEGER)")
    con.execute("CREATE TABLE IF NOT EXISTS seen_ids(tweet_id TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS day_counts(day TEXT PRIMARY KEY, tweets INTEGER NOT NULL)")
    con.execute("CREATE TABLE IF NOT EXISTS failures(file_index INTEGER, source_row INTEGER, message TEXT, "
                "PRIMARY KEY(file_index,source_row))")
    return con


def source_rows(source, input_file, name, temp_dir):
    if source == "parquet":
        parquet = pq.ParquetFile(input_file)
        needed = [x for x in ("tweet_id", "user_id", "created_at", "text", "language")
                  if x in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=10000, columns=needed):
            columns = {key: batch.column(i).to_pylist() for i, key in enumerate(needed)}
            for i in range(batch.num_rows):
                yield {key: values[i] for key, values in columns.items()}
        return
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    api.dataset_download_file(DATASET, name, path=str(temp_dir), quiet=False)
    paths = [p for p in temp_dir.rglob("*") if p.is_file()]
    if not paths:
        raise RuntimeError(f"Download produced no files: {name}")
    for path in paths:
        for reader in csv_readers(path):
            columns = {key.lower().lstrip("\ufeff"): key for key in (reader.fieldnames or [])}
            mapped = {field: next((columns[a] for a in aliases if a in columns), None)
                      for field, aliases in ALIASES.items()}
            if not all(mapped[x] for x in ("tweet_id", "text", "language")):
                raise RuntimeError(f"Required columns missing in {name}: {reader.fieldnames}")
            for row in reader:
                yield {field: row.get(column) if column else None for field, column in mapped.items()}


def existing_ids(con, ids):
    found = set()
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        if chunk:
            found.update(row[0] for row in con.execute(
                "SELECT tweet_id FROM seen_ids WHERE tweet_id IN (" + ",".join("?" for _ in chunk) + ")", chunk))
    return found


def tweet_day(timestamp):
    if timestamp:
        value = str(timestamp)
        try:
            return date.fromisoformat(value[:10]).isoformat()
        except ValueError:
            try:
                return parse_date(value).date().isoformat()
            except (ValueError, OverflowError):
                pass
    return "unknown"


def flush(con, args, file_index, row_end, scanned_delta, english_seen_delta, rows,
          tokenizer, model, labels, device, max_length, counters, started, source_bytes_done, total_bytes):
    ids = [r[0] for r in rows if r[0]]
    prior = existing_ids(con, ids)
    within = set()
    selected = []
    daily = {}
    for row in rows:
        ident = row[0]
        if ident and (ident in prior or ident in within):
            continue
        day = tweet_day(row[2])
        if day not in daily:
            existing = con.execute("SELECT tweets FROM day_counts WHERE day=?", (day,)).fetchone()
            daily[day] = [existing[0] if existing else 0, 0]
        if args.max_tweets_per_day and sum(daily[day]) >= args.max_tweets_per_day:
            continue
        if ident:
            within.add(ident)
        daily[day][1] += 1
        selected.append(row)
    unique_texts = list(dict.fromkeys(row[3] for row in selected if row[3]))
    predictions = predict_adaptive(unique_texts, tokenizer, model, labels, "mbert", device,
                                   args.batch_size, max_length) if unique_texts else []
    scores = dict(zip(unique_texts, predictions))
    output, failures = [], []
    for ident, user, timestamp, text, source_row in selected:
        result, error = scores.get(text, (None, "missing text"))
        output.append({"tweet_id": ident, "user_id": user, "timestamp": timestamp,
                       "mbert_score": result["ai_generated_probability"] if result else None,
                       "hashtag_classification": classify_hashtag(text), "tweet_length": len(text)})
        if error:
            failures.append((file_index, source_row, error[:500]))
    shard_name = f"part-{file_index:04d}-{row_end:012d}.parquet"
    shard_path = args.output_dir / shard_name
    if output:
        temporary = shard_path.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(output, schema=SCHEMA), temporary, compression="zstd")
        temporary.replace(shard_path)
    output_bytes = shard_path.stat().st_size if output else 0
    with con:
        con.executemany("INSERT INTO seen_ids(tweet_id) VALUES (?)", [(x,) for x in within])
        con.executemany("INSERT INTO day_counts(day,tweets) VALUES (?,?) "
                        "ON CONFLICT(day) DO UPDATE SET tweets=excluded.tweets",
                        [(day, previous + added) for day, (previous, added) in daily.items() if added])
        con.executemany("INSERT OR REPLACE INTO failures VALUES (?,?,?)", failures)
        con.execute("INSERT INTO shards VALUES (?,?,?,?,?,?,?)",
                    (shard_name, file_index, row_end, scanned_delta, english_seen_delta, len(output), output_bytes))
    counters["scanned"] += scanned_delta
    counters["english_seen"] += english_seen_delta
    counters["processed"] += len(output)
    counters["output_bytes"] += output_bytes
    elapsed = max(time.monotonic() - started, .001)
    speed = counters["processed"] / elapsed
    eta = (total_bytes - source_bytes_done) / (source_bytes_done / elapsed) if source_bytes_done else None
    eta_text = f"{eta/3600:.1f}h" if eta is not None else "pending"
    print(f"scanned={counters['scanned']:,} English={counters['english_seen']:,} "
          f"unique_processed={counters['processed']:,} speed={speed:.1f}/s "
          f"elapsed={elapsed/3600:.2f}h ETA={eta_text} output={counters['output_bytes']/1e9:.2f} GB",
          flush=True)


def run_locked(args):
    import torch
    if args.batch_size == 0:
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
        args.batch_size = 256 if vram >= 24 else 128 if vram >= 12 else 64 if vram >= 6 else 32 if vram >= 3 else 8
        print(f"Auto batch size: {args.batch_size} ({vram:.1f} GiB GPU VRAM)", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = state_db(args.output_dir / "checkpoint.sqlite")
    config = {"dataset": DATASET, "source": args.source, "input": str(args.input.resolve()) if args.input else None,
              "batch_size": args.batch_size, "checkpoint_rows": args.checkpoint_rows,
              "revision_requested": args.revision, "limit_english": args.limit_english,
              "max_tweets_per_day": args.max_tweets_per_day}
    existing = con.execute("SELECT value FROM settings WHERE name='config'").fetchone()
    if existing:
        saved_config = json.loads(existing[0])
        saved_config.setdefault("max_tweets_per_day", 0)  # checkpoints written before the optional cap existed
        if saved_config != config:
            raise RuntimeError("Checkpoint settings differ. Use a new --output-dir for a new run.")
        manifest = json.loads(con.execute("SELECT value FROM settings WHERE name='manifest'").fetchone()[0])
    else:
        manifest = kaggle_manifest() if args.source == "kaggle" else [{"name": args.input.name, "bytes": args.input.stat().st_size}]
        with con:
            con.execute("INSERT INTO settings VALUES (?,?)", ("config", json.dumps(config)))
            con.execute("INSERT INTO settings VALUES (?,?)", ("manifest", json.dumps(manifest)))
    if args.check_resume:
        print(f"Checkpoint compatible: {len(manifest)} source files; existing output preserved")
        con.close()
        return
    for stale in args.output_dir.glob("_source_tmp_*"):
        if stale.is_dir() and stale.resolve().parent == args.output_dir.resolve():
            shutil.rmtree(stale)
    for path in args.output_dir.glob("part-*.parquet"):
        committed = con.execute("SELECT 1 FROM shards WHERE name=? AND output_rows>0", (path.name,)).fetchone()
        if not committed:
            path.unlink()  # uncommitted shard from an interrupted write
    for (name,) in con.execute("SELECT name FROM shards WHERE output_rows>0"):
        if not (args.output_dir / name).is_file():
            raise RuntimeError(f"Committed shard missing: {name}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model, labels, revision, max_length = model_bundle("mbert", args.revision, device)
    previous = con.execute("SELECT value FROM settings WHERE name='model'").fetchone()
    model_meta = {"repo": "trokhymovych/mbert-ai-bot-detector", "revision": revision,
                  "labels": labels, "max_length": max_length, "torch": torch.__version__,
                  "transformers": importlib.metadata.version("transformers"),
                  "fp16_autocast": device == "cuda", "device": device,
                  "scoring": "Existing classify_tweets.model_bundle and predict_adaptive; P(LABEL_1)",
                  "tweet_length": "Unicode character count", "hashtag_method": "Existing tag lists; opposing side tags collapse to neutral"}
    if previous and json.loads(previous[0])["revision"] != revision:
        raise RuntimeError("Model revision changed since checkpoint; use a new --output-dir")
    with con:
        con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", ("model", json.dumps(model_meta)))
    counters = {"scanned": 0, "english_seen": 0, "processed": 0, "output_bytes": 0}
    for scanned, english, processed, size in con.execute("SELECT scanned_delta,english_delta,output_rows,output_bytes FROM shards"):
        counters["scanned"] += scanned
        counters["english_seen"] += english
        counters["processed"] += processed
        counters["output_bytes"] += size
    started = time.monotonic()
    total_bytes = sum(item["bytes"] or 0 for item in manifest)
    bytes_done = 0
    if args.limit_english and counters["english_seen"] >= args.limit_english:
        print(f"Test limit already reached: {counters['english_seen']:,} English rows")
        con.close()
        return
    for file_index, item in enumerate(manifest):
        name = item["name"]
        last = con.execute("SELECT MAX(row_end) FROM shards WHERE file_index=?", (file_index,)).fetchone()[0] or 0
        completed = con.execute("SELECT value FROM settings WHERE name=?", (f"done:{file_index}",)).fetchone()
        if completed:
            bytes_done += item["bytes"] or 0
            continue
        print(f"file {file_index+1}/{len(manifest)}: {name}; resume after source row {last:,}", flush=True)
        with tempfile.TemporaryDirectory(prefix="_source_tmp_", dir=args.output_dir) as temp_name:
            pending, scanned_delta, english_delta = [], 0, 0
            source_row = last
            for source_row, row in enumerate(source_rows(args.source, args.input, name, Path(temp_name)), 1):
                if source_row <= last:
                    continue
                scanned_delta += 1
                if (row.get("language") or "").strip().lower() in ("en", "english"):
                    english_delta += 1
                    text = row.get("text") or ""
                    pending.append((row.get("tweet_id"), row.get("user_id"), row.get("created_at"), text, source_row))
                if scanned_delta >= args.checkpoint_rows:
                    flush(con, args, file_index, source_row, scanned_delta, english_delta, pending,
                          tokenizer, model, labels, device, max_length, counters, started, bytes_done, total_bytes)
                    pending, scanned_delta, english_delta = [], 0, 0
                if args.limit_english and counters["english_seen"] + english_delta >= args.limit_english:
                    break
            if scanned_delta:
                flush(con, args, file_index, source_row, scanned_delta, english_delta, pending,
                      tokenizer, model, labels, device, max_length, counters, started, bytes_done, total_bytes)
        if args.limit_english and counters["english_seen"] >= args.limit_english:
            break
        with con:
            con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (f"done:{file_index}", json.dumps({"rows": source_row})))
        bytes_done += item["bytes"] or 0
    print(f"Finished: {counters}")
    con.close()


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / "run.lock"), timeout=0):
        run_locked(args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("kaggle", "parquet"), default="kaggle")
    p.add_argument("--input", type=Path, help="Local Parquet for the small test")
    p.add_argument("--output-dir", type=Path, default=Path("results/efficient_all_english"))
    p.add_argument("--batch-size", type=int, default=0, help="0 chooses from available VRAM; CUDA OOM halves batches")
    p.add_argument("--checkpoint-rows", type=int, default=10000)
    p.add_argument("--revision", default="main")
    p.add_argument("--limit-english", type=int, help="Small test limit; omit for full dataset")
    p.add_argument("--max-tweets-per-day", type=int, default=0,
                   help="Keep at most this many unique English tweets per timestamp day; 0 means no cap")
    p.add_argument("--check-resume", action="store_true", help="Validate checkpoint settings without running inference")
    args = p.parse_args()
    if args.source == "parquet" and not args.input:
        p.error("--input is required with --source parquet")
    if args.batch_size < 0 or args.checkpoint_rows < 1 or args.max_tweets_per_day < 0:
        p.error("Batch size and day cap must be nonnegative; checkpoint rows must be positive")
    run(args)


if __name__ == "__main__":
    main()
