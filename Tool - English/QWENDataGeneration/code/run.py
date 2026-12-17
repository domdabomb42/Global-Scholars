"""Generate matched Qwen tweet batches, split by topic, and optionally train/evaluate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
QROOT = HERE.parent
PROJECT = QROOT.parent
MROOT = PROJECT / "ModelCode" / "BERTweetBinaryQWEN"
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")
MODEL = "qwen3.5:4b"
API = "http://127.0.0.1:11434"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        for attempt in range(10):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(min(1.5, 0.1 * 2 ** attempt))
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def api(path, payload=None, timeout=600):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(API + path, data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def verify_model():
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
    names = [line.split()[0] for line in result.stdout.splitlines()[1:] if line.strip()]
    if MODEL not in names:
        raise RuntimeError(f"Required installed Ollama model {MODEL!r} not found. Found: {names}")
    tags = api("/api/tags")
    if MODEL not in {x["name"] for x in tags.get("models", [])}:
        raise RuntimeError(f"Ollama API cannot see {MODEL}")
    print(f"Verified local Ollama model: {MODEL}", flush=True)


def source_path(name):
    paths = [p for p in (PROJECT / name).iterdir() if p.suffix.lower() in (".xlsx", ".csv")]
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one source workbook in {PROJECT / name}")
    return paths[0]


def iter_source(name):
    path = source_path(name)
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            next(reader)
            for row in reader:
                if len(row) >= 7:
                    yield row
    else:
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = book.active.iter_rows(values_only=True)
            next(rows)
            for row in rows:
                if len(row) >= 7:
                    yield row
        finally:
            book.close()


def build_plan(args, data_root):
    if args.tweets_per_class % 10 or args.tweets_per_class < 30:
        raise ValueError("--tweets-per-class must be a multiple of 10 and at least 30")
    plan_path = data_root / "generation_plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)
        if plan["tweets_per_class"] != args.tweets_per_class or plan["seed"] != args.seed or plan["model"] != MODEL:
            raise RuntimeError("Existing generation plan settings differ; choose a new output area")
        return plan
    topics = []
    for row in iter_source("Original"):
        match = re.fullmatch(r"EN-(\d{5})", str(row[0]))
        if match and (int(match.group(1)) - 1) % 50 == 0:
            topics.append({"topic_id": f"topic-{(int(match.group(1))-1)//50:03d}",
                           "first_id": int(match.group(1)), "topic": str(row[1])})
    n = args.tweets_per_class // 10
    if len(topics) < n:
        raise ValueError(f"Need {n} matched topics, source contains only {len(topics)}")
    rng = random.Random(args.seed)
    rng.shuffle(topics)
    selected = topics[:n]
    n_train = max(1, round(n * .70))
    n_val = max(1, round(n * .15))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    split_slots = {"train": range(0, 35), "validation": range(35, 42), "test": range(42, 50)}
    batches = []
    for index, item in enumerate(selected):
        split = "train" if index < n_train else "validation" if index < n_train + n_val else "test"
        for class_index, cls in enumerate(CLASSES):
            slot = rng.choice(list(split_slots[split]))
            sample_id = f"EN-{item['first_id'] + slot:05d}"
            batches.append({"batch_id": f"{cls}-{item['topic_id']}", "class": cls,
                            "label4": class_index, "label_binary": int(class_index > 0),
                            "topic_id": item["topic_id"], "topic": item["topic"],
                            "split": split, "template_id": f"source-variant-{slot:02d}",
                            "source_sample_id": sample_id, "target": 10})
    rng.shuffle(batches)
    wanted = {cls: {b["source_sample_id"] for b in batches if b["class"] == cls} for cls in CLASSES}
    prompts = {}
    for cls in CLASSES:
        for row in iter_source(cls):
            sample_id = str(row[0])
            if sample_id in wanted[cls]:
                prompts[(cls, sample_id)] = str(row[5])
        missing = wanted[cls] - {sid for c, sid in prompts if c == cls}
        if missing:
            raise RuntimeError(f"{cls}: missing {len(missing)} source prompts")
    for batch in batches:
        batch["source_prompt"] = prompts[(batch["class"], batch["source_sample_id"])]
    plan = {"model": MODEL, "seed": args.seed, "tweets_per_class": args.tweets_per_class,
            "source_files": {cls: str(source_path(cls)) for cls in CLASSES},
            "batches": batches}
    write_json(plan_path, plan)
    return plan


def prompt_for(batch):
    source = batch["source_prompt"]
    # The source prompt defines the class condition. Only the output count and
    # format are adapted for batched generation.
    if batch["class"] == "Original":
        source = source.replace("one short tweet", "ten distinct short tweets")
        source = source.replace("Return only the tweet.", "")
        suffix = ("Return only a JSON array of exactly 10 different English tweets as strings. "
                  "Each tweet must be at most 280 characters. No commentary or numbering.")
    else:
        source = source.replace("один короткий твит", "десять разных коротких твитов")
        source = source.replace("Верни только твит.", "")
        suffix = ("Верни только JSON-массив из ровно 10 разных твитов на английском языке. "
                  "Каждый твит — не более 280 символов. Без комментариев и нумерации.")
    return source + "\n\n" + suffix


def parse_tweets(content):
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", content)
        if not match:
            raise ValueError("No JSON array in response")
        parsed = json.loads(match.group())
    if isinstance(parsed, dict):
        if "tweets" in parsed:
            parsed = parsed["tweets"]
        else:
            lists = [value for value in parsed.values() if isinstance(value, list)]
            parsed = lists[0] if len(lists) == 1 else None
    if not isinstance(parsed, list) or len(parsed) != 10 or not all(isinstance(x, str) for x in parsed):
        raise ValueError("Expected exactly 10 tweet strings")
    return parsed


def english(text):
    from langdetect import DetectorFactory, detect, LangDetectException
    DetectorFactory.seed = 0
    if len(text) < 20 or len(text) > 280 or re.search(r"[\u0400-\u052f\u0600-\u06ff]", text):
        return False
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False


def normalized(text):
    return re.sub(r"\s+", " ", text.casefold()).strip()


def near_candidates(text):
    words = re.findall(r"[a-z0-9]+", normalized(text))
    return {" ".join(words[i:i+3]) for i in range(max(0, len(words)-2))}


class NearIndex:
    def __init__(self):
        self.rows = []
        self.postings = defaultdict(set)

    def add(self, row):
        idx = len(self.rows)
        self.rows.append(row)
        for gram in near_candidates(row["text"]):
            self.postings[gram].add(idx)

    def near_matches(self, text):
        candidates = set()
        for gram in near_candidates(text):
            candidates.update(self.postings[gram])
        norm = normalized(text)
        matches = []
        for idx in candidates:
            row = self.rows[idx]
            other = normalized(row["text"])
            if 2 * min(len(norm), len(other)) / max(len(norm) + len(other), 1) < .88:
                continue
            if SequenceMatcher(None, norm, other).ratio() >= .88:
                matches.append((idx, row))
        return matches

    def cross_split_near(self, text, split):
        return any(row["split"] != split for _, row in self.near_matches(text))


def load_existing(data_root):
    rows = []
    for cls in CLASSES:
        path = data_root / cls / "tweets.jsonl"
        if path.exists():
            # A power loss can leave the final JSONL record unfinished. Recover
            # complete records, but reject corruption anywhere else in the file.
            with path.open("rb+") as file:
                while True:
                    start = file.tell()
                    line = file.readline()
                    if not line:
                        break
                    try:
                        rows.append(json.loads(line.decode("utf-8")))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        if file.read(1):
                            raise RuntimeError(f"Corrupt record inside {path} at byte {start}") from exc
                        file.truncate(start)
                        print(f"Recovered trailing partial record in {path}")
                        break
    return rows


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        import os
        os.fsync(file.fileno())


def generate(args, data_root, reports_root):
    verify_model()
    plan = build_plan(args, data_root)
    existing = load_existing(data_root)
    by_batch = Counter(row["batch_id"] for row in existing)
    seen = {normalized(row["text"]) for row in existing}
    near = NearIndex()
    for row in existing:
        near.add(row)
    counts = Counter(row["class"] for row in existing)
    audit_path = reports_root / "generation_progress.json"
    audit = read_json(audit_path) if audit_path.exists() else {"successful_requests": 0, "failed_requests": 0,
                                                             "duplicate_rejections": 0, "non_english_rejections": 0,
                                                             "malformed_rejections": 0, "cross_split_near_rejections": 0}
    remaining = sum(max(0, b["target"] - by_batch[b["batch_id"]]) for b in plan["batches"])
    initial_count = 4 * args.tweets_per_class - remaining
    progress = tqdm(total=4 * args.tweets_per_class, initial=initial_count,
                    desc="Qwen tweets", unit="tweet")
    started = time.monotonic()
    try:
        for batch in plan["batches"]:
            attempts = 0
            while by_batch[batch["batch_id"]] < batch["target"]:
                attempts += 1
                if attempts > args.max_attempts_per_batch:
                    raise RuntimeError(f"{batch['batch_id']}: exceeded retry limit; saved progress can be resumed")
                try:
                    response = api("/api/chat", {"model": MODEL, "stream": False, "think": False,
                                                  "format": "json", "keep_alive": "5m",
                                                  "messages": [{"role": "user", "content": prompt_for(batch)}],
                                                  "options": {"temperature": .8, "top_p": .9, "num_predict": 1500}},
                                   timeout=args.request_timeout)
                    if response.get("message", {}).get("thinking"):
                        raise ValueError("Ollama returned thinking content despite think=false")
                    tweets = parse_tweets(response["message"]["content"])
                    audit["successful_requests"] += 1
                except Exception as exc:
                    audit["failed_requests"] += 1
                    tqdm.write(f"{batch['batch_id']}: request failed: {exc}")
                    write_json(audit_path, audit)
                    if audit["failed_requests"] >= args.max_failed_requests:
                        raise RuntimeError("Too many failed requests; progress is saved") from exc
                    time.sleep(min(30, 2 ** min(audit["failed_requests"], 4)))
                    continue
                accepted = []
                for tweet in tweets:
                    text = tweet.strip()
                    key = normalized(text)
                    if not text or "\n" in text or text.startswith(("1.", "- ")):
                        audit["malformed_rejections"] += 1
                    elif key in seen or key in {normalized(x["text"]) for x in accepted}:
                        audit["duplicate_rejections"] += 1
                    elif not english(text):
                        audit["non_english_rejections"] += 1
                    elif near.cross_split_near(text, batch["split"]):
                        audit["cross_split_near_rejections"] += 1
                    else:
                        row = {"tweet_id": f"{batch['batch_id']}-{by_batch[batch['batch_id']]+len(accepted)+1:02d}",
                               "text": text, "class": batch["class"], "label4": batch["label4"],
                               "label_binary": batch["label_binary"], "topic_id": batch["topic_id"],
                               "topic": batch["topic"], "split": batch["split"],
                               "template_id": batch["template_id"], "batch_id": batch["batch_id"],
                               "model": MODEL, "generation_parameters": {"temperature": .8, "top_p": .9,
                                                                              "num_predict": 1500, "think": False},
                               "source_sample_id": batch["source_sample_id"]}
                        accepted.append(row)
                        if by_batch[batch["batch_id"]] + len(accepted) == batch["target"]:
                            break
                if accepted:
                    append_rows(data_root / batch["class"] / "tweets.jsonl", accepted)
                    for row in accepted:
                        seen.add(normalized(row["text"]))
                        near.add(row)
                    by_batch[batch["batch_id"]] += len(accepted)
                    counts[batch["class"]] += len(accepted)
                    progress.update(len(accepted))
                write_json(audit_path, {**audit, "per_class": dict(counts),
                                        "elapsed_seconds": time.monotonic() - started,
                                        "new_tweets_this_run": progress.n - initial_count,
                                        "tweets_per_second": (progress.n - initial_count) / max(time.monotonic() - started, 1)})
                progress.set_postfix_str(f"classes={dict(counts)} ok={audit['successful_requests']} "
                                         f"failed={audit['failed_requests']} dup={audit['duplicate_rejections']}")
    finally:
        progress.close()
        try:
            api("/api/generate", {"model": MODEL, "prompt": "", "stream": False, "keep_alive": 0}, timeout=60)
        except Exception as exc:
            print(f"Warning: could not unload Ollama model: {exc}")
    return plan


def split_data(args, data_root, reports_root):
    plan = read_json(data_root / "generation_plan.json")
    rows = load_existing(data_root)
    if len(rows) != args.tweets_per_class * 4:
        raise RuntimeError(f"Generation incomplete: {len(rows)} of {args.tweets_per_class * 4} tweets")
    expected = Counter(b["batch_id"] for b in plan["batches"] for _ in range(10))
    actual = Counter(row["batch_id"] for row in rows)
    if actual != expected:
        raise RuntimeError("Generation batches are incomplete or duplicated")
    if len({row["tweet_id"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate tweet IDs")
    if len({normalized(row["text"]) for row in rows}) != len(rows):
        raise RuntimeError("Duplicate tweet text")
    topic_split = defaultdict(set)
    template_split = defaultdict(set)
    for row in rows:
        topic_split[row["topic_id"]].add(row["split"])
        template_split[row["template_id"]].add(row["split"])
    if any(len(x) > 1 for x in topic_split.values()):
        raise RuntimeError("Topic group crosses splits")
    if any("test" in x and len(x) > 1 for x in template_split.values()):
        raise RuntimeError("Held-out template variant appears in training/validation")
    near = NearIndex()
    near_pairs = 0
    near_tweet_ids = set()
    for row in rows:
        matches = near.near_matches(row["text"])
        if any(other["split"] != row["split"] for _, other in matches):
            raise RuntimeError(f"Near-duplicate across splits: {row['tweet_id']}")
        near_pairs += len(matches)
        if matches:
            near_tweet_ids.add(row["tweet_id"])
            near_tweet_ids.update(other["tweet_id"] for _, other in matches)
        near.add(row)
    split_dir = data_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        path = split_dir / f"{name}.jsonl"
        selected = sorted((row for row in rows if row["split"] == name), key=lambda r: r["tweet_id"])
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as file:
            for row in selected:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(path)
    counts = {name: dict(Counter(row["class"] for row in rows if row["split"] == name))
              for name in ("train", "validation", "test")}
    write_json(reports_root / "split_audit.json", {"counts": counts,
               "topics_per_split": {name: sum(name in x for x in topic_split.values()) for name in counts},
               "held_out_test_template_variants": sorted(k for k, v in template_split.items() if "test" in v),
               "cross_split_near_duplicates": 0, "near_duplicate_pairs_within_split": near_pairs,
               "near_duplicate_tweets": len(near_tweet_ids),
               "near_duplicate_tweet_rate": len(near_tweet_ids) / len(rows),
               "near_duplicate_similarity_threshold": .88, "seed": plan["seed"]})
    print(f"Saved matched splits: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate-and-split", "all", "split-only"])
    parser.add_argument("--tweets-per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=int, default=600)
    parser.add_argument("--max-failed-requests", type=int, default=100)
    parser.add_argument("--max-attempts-per-batch", type=int, default=25)
    parser.add_argument("--bootstrap-iterations", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    data_root = QROOT / ("smokeTests/data" if args.smoke else "data")
    reports_root = QROOT / ("smokeTests/reports" if args.smoke else "reports")
    if args.action != "split-only":
        generate(args, data_root, reports_root)
    split_data(args, data_root, reports_root)
    if args.action == "all":
        script = MROOT / "code" / "train_evaluate.py"
        iterations = args.bootstrap_iterations if args.bootstrap_iterations is not None else (20 if args.smoke else 2000)
        command = [sys.executable, str(script), "--bootstrap-iterations", str(iterations)] + (["--smoke"] if args.smoke else [])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
