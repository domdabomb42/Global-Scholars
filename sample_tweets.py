"""Resumable two-stage date-stratified sampling for BwandoWando Kaggle tweets."""
import argparse
import csv
import gzip
import io
import json
import random
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from dateutil.parser import parse as parse_date

DATASET = "bwandowando/ukraine-russian-crisis-twitter-dataset-1-2-m-rows"
ALIASES = {
    "tweet_id": ("tweetid", "tweet_id", "id", "id_str", "status_id"),
    "user_id": ("userid", "user_id", "user_id_str", "author_id"),
    "created_at": ("tweetcreatedts", "created_at", "tweet_created_at", "timestamp", "date"),
    "text": ("text", "full_text", "tweet", "content"),
    "language": ("language", "lang", "tweet_language"),
    "retweet_count": ("retweetcount", "retweet_count", "retweets"),
    "retweeted_status_id": ("retweeted_status_id", "retweeted_tweet_id", "retweetid"),
    "is_retweet": ("is_retweet", "retweeted"),
}


def kaggle_manifest():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    files, token = [], None
    while True:
        kw = {"page_size": 200}
        if token:
            kw["page_token"] = token
        page = api.dataset_list_files(DATASET, **kw)
        files += [{"name": f.name, "bytes": f.total_bytes} for f in page.files
                  if f.name.lower().endswith((".csv", ".csv.gz", ".csv.gzip"))]
        token = getattr(page, "next_page_token", None)
        if not token:
            return sorted(files, key=lambda x: x["name"])


def dates_for_file(name):
    base = Path(name).name.upper()
    if "20220227-131611" in base:  # overlapping snapshot of the named FEB27 file
        return []
    match = re.match(r"(20\d{6})(?:_TO_(20\d{6}))?_", base)
    if match:
        a = date.fromisoformat(f"{match[1][:4]}-{match[1][4:6]}-{match[1][6:]}")
        b = date.fromisoformat(f"{match[2][:4]}-{match[2][4:6]}-{match[2][6:]}") if match[2] else a
    else:
        match = re.match(r"(\d{2})(\d{2})(?:_TO_(\d{2})(\d{2})|_TO_(\d{2}))?_", base)
        if match:
            a = date(2022, int(match[1]), int(match[2]))
            b = date(2022, int(match[3]), int(match[4])) if match[3] else date(2022, int(match[1]), int(match[5])) if match[5] else a
        else:
            match = re.search(r"_(FEB|MAR)(\d{2})(?:_TO_(\d{2}))?", base)
            if not match:
                return []
            a = date(2022, {"FEB": 2, "MAR": 3}[match[1]], int(match[2]))
            b = date(2022, a.month, int(match[3])) if match[3] else a
    if b < a or (b - a).days > 7:
        raise ValueError(f"Unexpected date span: {name}")
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def make_plan(files, days_per_month, total_days, seed, target_day_bytes=None, max_total_bytes=None,
              start_date=None, end_date=None, all_days=False):
    by_day, unmapped = defaultdict(list), []
    sizes = {item["name"]: item["bytes"] for item in files}
    for item in files:
        days = dates_for_file(item["name"])
        if not days:
            unmapped.append(item["name"])
        for day in days:
            by_day[day].append(item["name"])
    if not by_day:
        raise RuntimeError("No dated CSV files found")
    first, last = date.fromisoformat(min(by_day)), date.fromisoformat(max(by_day))
    missing = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)
               if (first + timedelta(days=i)).isoformat() not in by_day]
    over_target = [day for day, names in by_day.items() if target_day_bytes is not None and
                   (any(sizes[name] is None for name in names) or sum(sizes[name] for name in names) > target_day_bytes)]
    months = defaultdict(list)
    for day in sorted(by_day):
        if (start_date is None or day >= start_date) and (end_date is None or day <= end_date):
            months[day[:7]].append(day)
    if not months:
        raise RuntimeError("No dates in requested range")
    rng, chosen = random.Random(seed), []
    if all_days:
        allocation = {m: len(days) for m, days in months.items()}
    elif total_days is not None:
        if total_days < len(months) or total_days > len(by_day):
            raise ValueError(f"--total-days must be between {len(months)} and {len(by_day)}")
        allocation = {m: 1 for m in months}
        remaining = total_days - len(months)
        weights = {m: len(days) / sum(len(v) for v in months.values()) for m, days in months.items()}
        for _ in range(remaining):
            month = max(sorted(months), key=lambda m: (weights[m] * (total_days - len(months)) - (allocation[m] - 1),
                                                       len(months[m]) - allocation[m]))
            if allocation[month] >= len(months[month]):
                month = max((m for m in months if allocation[m] < len(months[m])),
                            key=lambda m: weights[m] * (total_days - len(months)) - (allocation[m] - 1))
            allocation[month] += 1
    else:
        allocation = {m: min(days_per_month, len(days)) for m, days in months.items()}
    for month, days in sorted(months.items()):
        k = allocation[month]
        for bucket in range(k):
            candidates = days[bucket * len(days) // k:(bucket + 1) * len(days) // k]
            preferred = [day for day in candidates if day not in over_target] if not all_days else candidates
            day = rng.choice(preferred or candidates)
            chosen.append({"date": day, "month": month, "files": by_day[day],
                           "day_probability": 1 / len(preferred or candidates),
                           "bucket_size": len(candidates), "preferred_days_in_bucket": len(preferred)})
    selected_files = {name for entry in chosen for name in entry["files"]}
    selected_bytes = sum(sizes[name] or 0 for name in selected_files)
    if max_total_bytes is not None and selected_bytes > max_total_bytes:
        raise RuntimeError(f"Selected files total {selected_bytes:,} bytes, above the {max_total_bytes:,}-byte cap")
    return {"dataset": DATASET, "manifest": files, "date_range": [first.isoformat(), last.isoformat()],
            "missing_dates": missing, "days_over_target": sorted(over_target),
            "selected_days_over_target": [entry["date"] for entry in chosen if entry["date"] in over_target],
            "unmapped_files": unmapped, "selected_days": chosen,
            "selected_source_bytes": selected_bytes, "target_day_bytes": target_day_bytes,
            "max_total_bytes": max_total_bytes, "days_per_month": days_per_month,
            "total_days": total_days, "all_days": all_days, "start_date": start_date,
            "end_date": end_date, "seed": seed}


def csv_readers(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if member.lower().endswith((".csv", ".csv.gz", ".csv.gzip")):
                    with archive.open(member) as raw:
                        binary = gzip.GzipFile(fileobj=raw) if member.lower().endswith((".gz", ".gzip")) else raw
                        with io.TextIOWrapper(binary, encoding="utf-8-sig", errors="replace", newline="") as text:
                            yield csv.DictReader(text)
    elif path.name.lower().endswith((".csv.gz", ".csv.gzip")):
        with gzip.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="") as text:
            yield csv.DictReader(text)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as text:
            yield csv.DictReader(text)


def sample_day(day, names, cap, seed, source, dataset_dir):
    rng = random.Random(f"{seed}:{day}")
    rows, eligible, columns, downloads = [], 0, {}, []
    for name in names:
        if source == "kaggle":
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi(); api.authenticate()
            temp = tempfile.TemporaryDirectory(prefix="tweet_day_")
            downloads.append(temp)
            try:
                api.dataset_download_file(DATASET, name, path=temp.name, quiet=False)
                paths = [p for p in Path(temp.name).rglob("*") if p.is_file()]
                if not paths:
                    raise RuntimeError(f"No downloaded file: {name}")
                rows, eligible = consume(paths, name, day, cap, rng, rows, eligible, columns)
            except Exception:
                for item in downloads:
                    item.cleanup()
                raise
        else:
            path = Path("/kaggle/input") / dataset_dir / name
            if not path.is_file():
                raise FileNotFoundError(path)
            rows, eligible = consume([path], name, day, cap, rng, rows, eligible, columns)
    return rows, eligible, columns, downloads


def consume(paths, name, day, cap, rng, rows, eligible, columns):
    for path in paths:
        for reader in csv_readers(path):
            lower = {x.lower().lstrip("\ufeff"): x for x in (reader.fieldnames or [])}
            mapping = {field: next((lower[x] for x in aliases if x in lower), None)
                       for field, aliases in ALIASES.items()}
            columns[name] = reader.fieldnames
            if not all(mapping[x] for x in ("text", "created_at", "language")):
                raise RuntimeError(f"Required columns missing in {name}: {reader.fieldnames}")
            for row in reader:
                if (row.get(mapping["language"]) or "").strip().lower() not in ("en", "english"):
                    continue
                try:
                    actual = parse_date(row[mapping["created_at"]]).date().isoformat()
                except (TypeError, ValueError, OverflowError):
                    continue
                if actual != day:
                    continue
                eligible += 1
                slot = len(rows) if cap == 0 or len(rows) < cap else rng.randrange(eligible)
                if cap != 0 and slot >= cap:
                    continue
                record = {field: row.get(col) if col else None for field, col in mapping.items()}
                record.update(sample_date=day, source_file=name, metadata_json=json.dumps(row, ensure_ascii=False))
                if cap == 0 or len(rows) < cap:
                    rows.append(record)
                else:
                    rows[slot] = record
    return rows, eligible


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def write_final(plan, progress, output, cap):
    seen, accounts, dropped, detail, monthly, total = set(), set(), 0, [], Counter(), 0
    temp = output.with_suffix(".parquet.tmp")
    writer = None
    output_schema = pa.schema([(x, pa.string()) for x in ALIASES] +
                              [(x, pa.string()) for x in ("sample_date", "source_file", "metadata_json")] +
                              [(x, pa.float64()) for x in ("day_sampling_probability", "tweet_sampling_probability",
                                                          "sampling_probability", "sampling_weight")])
    try:
        for entry in plan["selected_days"]:
            day = entry["date"]
            info = json.loads((progress / f"{day}.json").read_text(encoding="utf-8"))
            detail.append({**entry, **info})
            batch = []
            for row in pq.read_table(progress / f"{day}.parquet").to_pylist():
                ident = row["tweet_id"]
                if ident:
                    if ident in seen:
                        dropped += 1
                        continue
                    seen.add(ident)
                row["day_sampling_probability"] = entry["day_probability"]
                row["tweet_sampling_probability"] = (1.0 if cap == 0 else min(1.0, cap / info["eligible_tweets"])) if info["eligible_tweets"] else 0.0
                row["sampling_probability"] = row["day_sampling_probability"] * row["tweet_sampling_probability"]
                row["sampling_weight"] = 1 / row["sampling_probability"] if row["sampling_probability"] else None
                batch.append(row)
                monthly[day[:7]] += 1
                total += 1
                if row["user_id"]:
                    accounts.add(row["user_id"])
            if batch:
                table = pa.Table.from_pylist(batch, schema=output_schema)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                writer.write_table(table)
        if writer is None:
            raise RuntimeError("No sampled tweets found")
    finally:
        if writer is not None:
            writer.close()
    temp.replace(output)
    report = {"method": "One random available day per evenly spaced monthly bucket; Algorithm R per selected day",
              "date_range": plan["date_range"], "missing_dates": plan["missing_dates"],
              "days_over_target": plan.get("days_over_target", []),
              "selected_days_over_target": plan.get("selected_days_over_target", []),
              "selected_source_bytes": plan.get("selected_source_bytes"),
              "unmapped_files": plan["unmapped_files"], "manifest_file_count": len(plan["manifest"]),
              "selected_days": detail, "monthly_tweet_counts": dict(sorted(monthly.items())),
              "unique_accounts": len(accounts),
              "total_sample_size": total, "duplicate_tweet_ids_removed": dropped,
              "output_bytes": output.stat().st_size, "created_utc": datetime.now(timezone.utc).isoformat(),
              "weight_note": "Nominal two-stage inclusion weights before cross-file tweet-ID deduplication."}
    save_json(output.with_suffix(".report.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "selected_days"}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("kaggle", "input"), default="kaggle")
    ap.add_argument("--input-dataset", help="Folder name under /kaggle/input")
    ap.add_argument("--days-per-month", type=int)
    ap.add_argument("--total-days", type=int, default=50)
    ap.add_argument("--all-days", action="store_true", help="Use every available date in the requested range")
    ap.add_argument("--start-date", help="First file date, YYYY-MM-DD")
    ap.add_argument("--end-date", help="Last file date, YYYY-MM-DD")
    ap.add_argument("--tweets-per-day", type=int, default=25000)
    ap.add_argument("--target-day-mb", type=float, help="Prefer dates at or below this many decimal MB; larger days remain eligible")
    ap.add_argument("--max-total-gb", type=float, help="Reject plans above this many decimal GB")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("data/tweets_sample.parquet"))
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    if args.all_days:
        args.days_per_month = None
        args.total_days = None
    elif args.days_per_month is not None:
        args.total_days = None
    for value in (args.start_date, args.end_date):
        if value:
            date.fromisoformat(value)
    if (args.days_per_month is not None and args.days_per_month < 1) or args.tweets_per_day < 0:
        ap.error("Days must be positive and tweets per day must be nonnegative (0 means all)")
    if (args.target_day_mb is not None and args.target_day_mb <= 0) or (args.max_total_gb is not None and args.max_total_gb <= 0):
        ap.error("Size limits must be positive")
    target_day_bytes = int(args.target_day_mb * 1_000_000) if args.target_day_mb else None
    max_total_bytes = int(args.max_total_gb * 1_000_000_000) if args.max_total_gb else None
    if args.source == "input" and not args.input_dataset:
        ap.error("--input-dataset is required for --source input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    progress = args.output.parent / (args.output.stem + "_progress")
    progress.mkdir(parents=True, exist_ok=True)
    plan_path = progress / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        current = (args.seed, args.days_per_month, args.total_days, args.all_days,
                   args.start_date, args.end_date, args.tweets_per_day,
                   target_day_bytes, max_total_bytes, args.source, args.input_dataset)
        previous = (plan["seed"], plan["days_per_month"], plan.get("total_days"), plan.get("all_days", False),
                    plan.get("start_date"), plan.get("end_date"), plan["tweets_per_day"],
                    plan.get("target_day_bytes"), plan.get("max_total_bytes"), plan["source"], plan.get("input_dataset"))
        if current != previous:
            ap.error("Existing progress uses different parameters; choose a different --output")
    else:
        if args.source == "kaggle":
            files = kaggle_manifest()
        else:
            root = Path("/kaggle/input") / args.input_dataset
            files = [{"name": p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
                     for p in root.rglob("*") if p.is_file()]
        plan = make_plan(files, args.days_per_month, args.total_days, args.seed,
                         target_day_bytes, max_total_bytes, args.start_date, args.end_date, args.all_days)
        plan.update(tweets_per_day=args.tweets_per_day, source=args.source, input_dataset=args.input_dataset)
        save_json(plan_path, plan)
    print(f"{len(plan['manifest'])} files; {plan['date_range'][0]} to {plan['date_range'][1]}; "
          f"{len(plan['selected_days'])} selected days; {len(plan['missing_dates'])} missing dates; "
          f"{plan.get('selected_source_bytes', 0)/1e9:.2f} GB selected source files")
    if args.plan_only:
        print(f"Plan saved: {plan_path}")
        return
    schema = pa.schema([(x, pa.string()) for x in ALIASES] +
                       [(x, pa.string()) for x in ("sample_date", "source_file", "metadata_json")])
    for i, entry in enumerate(plan["selected_days"], 1):
        day = entry["date"]
        part, info = progress / f"{day}.parquet", progress / f"{day}.json"
        if part.exists() and info.exists():
            print(f"[{i}/{len(plan['selected_days'])}] {day}: already saved")
            continue
        rows, eligible, columns, downloads = sample_day(day, entry["files"], args.tweets_per_day, args.seed,
                                                         args.source, args.input_dataset)
        temp = part.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), temp, compression="zstd")
        temp.replace(part)
        save_json(info, {"eligible_tweets": eligible, "sampled_tweets": len(rows), "columns_by_file": columns})
        for item in downloads:
            item.cleanup()
        print(f"[{i}/{len(plan['selected_days'])}] {day}: {eligible:,} eligible, {len(rows):,} sampled", flush=True)
    write_final(plan, progress, args.output, args.tweets_per_day)


if __name__ == "__main__":
    main()
