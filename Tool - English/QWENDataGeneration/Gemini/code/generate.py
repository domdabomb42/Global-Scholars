"""Gemini counterpart of the matched Qwen tweet generator. No key is stored."""
from __future__ import annotations

import argparse
import importlib.util
import json
import msvcrt
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
GROOT = HERE.parent
QROOT = GROOT.parent
QGEN_PATH = QROOT / "code" / "run.py"
spec = importlib.util.spec_from_file_location("qwen_generation_helpers", QGEN_PATH)
qgen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qgen)

CLASSES = qgen.CLASSES
FREE_MODELS = {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}


def paths(smoke):
    root = GROOT / ("smokeTests" if smoke else "data")
    return root, root / "generation_plan.json", root / "progress.json"


def source_plan(tweets_per_class, seed, batch_size, smoke):
    """Reproduce Qwen's seeded topic/variant selection without writing Qwen data."""
    if smoke:
        qpath = QROOT / "smokeTests" / "data" / "generation_plan.json"
        if not qpath.exists():
            raise FileNotFoundError("Qwen smoke plan is needed for matched Gemini smoke prompts")
        source = qgen.read_json(qpath)
        topic = source["batches"][0]["topic_id"]
        batches = [dict(b) for b in source["batches"] if b["topic_id"] == topic]
        for b in batches:
            b["target"] = 5
            b["split"] = "smoke"
        return batches
    if tweets_per_class % 10 or tweets_per_class < 30:
        raise ValueError("Full --tweets-per-class must be a multiple of 10 and at least 30")
    topics = []
    for row in qgen.iter_source("Original"):
        name = str(row[0])
        if name.startswith("EN-") and name[3:].isdigit():
            number = int(name[3:])
            if (number - 1) % 50 == 0:
                topics.append({"topic_id": f"topic-{(number-1)//50:03d}",
                               "first_id": number, "topic": str(row[1])})
    n = tweets_per_class // 10
    if n > len(topics):
        raise ValueError(f"Only {len(topics)} matched topics are available")
    rng = random.Random(seed)
    rng.shuffle(topics)
    n_train = max(1, round(n * .70))
    n_val = max(1, round(n * .15))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    slots = {"train": range(35), "validation": range(35, 42), "test": range(42, 50)}
    batches = []
    for i, topic in enumerate(topics[:n]):
        split = "train" if i < n_train else "validation" if i < n_train+n_val else "test"
        for class_index, cls in enumerate(CLASSES):
            slot = rng.choice(list(slots[split]))
            batches.append({"batch_id": f"{cls}-{topic['topic_id']}", "class": cls,
                            "label4": class_index, "label_binary": int(class_index > 0),
                            "topic_id": topic["topic_id"], "topic": topic["topic"],
                            "split": split, "template_id": f"source-variant-{slot:02d}",
                            "source_sample_id": f"EN-{topic['first_id']+slot:05d}", "target": 10})
    rng.shuffle(batches)
    wanted = {cls: {b["source_sample_id"] for b in batches if b["class"] == cls} for cls in CLASSES}
    prompts = {}
    for cls in CLASSES:
        for row in qgen.iter_source(cls):
            if str(row[0]) in wanted[cls]:
                prompts[(cls, str(row[0]))] = str(row[5])
    for b in batches:
        b["source_prompt"] = prompts[(b["class"], b["source_sample_id"])]
    return batches


def build_plan(args):
    root, plan_file, _ = paths(args.smoke)
    if plan_file.exists():
        plan = qgen.read_json(plan_file)
        expected = {"seed": args.seed, "model": args.model,
                    "tweets_per_class": 5 if args.smoke else args.tweets_per_class,
                    "batch_size": args.batch_size}
        if any(plan.get(k) != v for k, v in expected.items()):
            raise RuntimeError("Existing Gemini plan settings differ; choose the original settings to resume")
        return plan
    batches = source_plan(args.tweets_per_class, args.seed, args.batch_size, args.smoke)
    plan = {"seed": args.seed, "model": args.model,
            "tweets_per_class": 5 if args.smoke else args.tweets_per_class,
            "batch_size": args.batch_size, "batches": batches}
    qgen.write_json(plan_file, plan)
    return plan


def request_groups(batches, batch_size, seed):
    grouped = defaultdict(list)
    for b in batches:
        grouped[(b["class"], b["split"])].append(b)
    rng = random.Random(seed + 2718)
    chunks = []
    topics_per_request = max(1, batch_size // 10)
    for members in grouped.values():
        rng.shuffle(members)
        for i in range(0, len(members), topics_per_request):
            chunks.append(members[i:i+topics_per_request])
    rng.shuffle(chunks)
    return chunks


def prompt_for(batches, remaining):
    sections = []
    for i, (batch, count) in enumerate(zip(batches, remaining)):
        source = batch["source_prompt"]
        # Match the source class instruction; only the count and output format change.
        if batch["class"] == "Original":
            source = source.replace("one short tweet", f"{count} distinct short tweets")
            source = source.replace("Return only the tweet.", "")
        else:
            source = source.replace("один короткий твит", f"{count} разных коротких твитов")
            source = source.replace("Верни только твит.", "")
        sections.append(f"Section {i+1}, key topic_{i}: {source}")
    counts = ", ".join(f"topic_{i}: {n}" for i, n in enumerate(remaining))
    return ("Generate distinct English tweets for each section. Follow each section's original topic and language/instruction conditions. "
            "Return only a JSON object whose topic_0, topic_1, ... fields are arrays of tweet strings. "
            f"Required counts: {counts}. Each tweet must be at most 280 characters. No commentary.\n\n" +
            "\n\n".join(sections))


def schema_for(counts):
    properties = {f"topic_{i}": {"type": "array", "items": {"type": "string"},
                                  "minItems": n, "maxItems": n} for i, n in enumerate(counts)}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def parse_response(response, counts):
    parsed = getattr(response, "parsed", None)
    if not isinstance(parsed, dict):
        parsed = json.loads(response.text or "")
    result = []
    for i, count in enumerate(counts):
        values = parsed.get(f"topic_{i}")
        if not isinstance(values, list) or len(values) != count or not all(isinstance(x, str) for x in values):
            raise ValueError(f"Malformed topic_{i} response")
        result.append(values)
    return result


def state_now(path):
    state = qgen.read_json(path) if path.exists() else {"requests": {}, "successful_requests": 0,
                                                       "failed_requests": 0, "duplicate_rejections": 0,
                                                       "invalid_rejections": 0, "quota_exhausted": False}
    state.setdefault("requests", {})
    return state


def rate_wait(last_at, rpm):
    minimum = 60 / rpm
    delay = minimum - (time.monotonic() - last_at)
    if delay > 0:
        time.sleep(delay)


def generate(args):
    if not args.free_tier_confirmed:
        raise RuntimeError("Confirm this API project is on the Free tier in Google AI Studio, then add --free-tier-confirmed")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    if args.model not in FREE_MODELS:
        raise ValueError(f"Model is not on the explicit free-tier allowlist: {args.model}")
    from google import genai
    from google.genai import types
    from google.genai import errors
    client = genai.Client(api_key=key)
    try:
        available = {str(item.name).removeprefix("models/") for item in client.models.list()}
    except errors.APIError as exc:
        client.close()
        raise RuntimeError(f"Gemini model discovery failed with API status {getattr(exc, 'code', 'unknown')}") from None
    if args.model not in available:
        raise RuntimeError(f"Selected free-tier model {args.model} is not available to this API key")
    plan = build_plan(args)
    root, _, progress_path = paths(args.smoke)
    response_checkpoint = root / "pending_response.json"
    rows = qgen.load_existing(root)
    counts = Counter(r["batch_id"] for r in rows)
    class_counts = Counter(r["class"] for r in rows)
    seen = {qgen.normalized(r["text"]) for r in rows}
    near = qgen.NearIndex()
    for row in rows:
        near.add(row)
    state = state_now(progress_path)
    target = sum(b["target"] for b in plan["batches"])
    bar = tqdm(total=target, initial=len(rows), desc="Gemini tweets", unit="tweet")
    last_at = 0.0
    started = time.monotonic()
    exhausted = False
    groups = request_groups(plan["batches"], args.batch_size, args.seed)
    if state.get("pending_response"):
        pending_ids = state["pending_response"]["group_ids"]
        groups.sort(key=lambda group: [b["batch_id"] for b in group] != pending_ids)
    try:
        for group in groups:
            attempts = 0
            while True:
                pending = [(b, b["target"] - counts[b["batch_id"]]) for b in group]
                pending = [(b, n) for b, n in pending if n > 0]
                if not pending:
                    saved = state.get("pending_response")
                    if saved and saved.get("group_ids") == [b["batch_id"] for b in group]:
                        state.pop("pending_response", None)
                        qgen.write_json(progress_path, state)
                        response_checkpoint.unlink(missing_ok=True)
                    break
                attempts += 1
                if attempts > args.max_attempts_per_group:
                    raise RuntimeError(f"Group retry limit reached for {group[0]['batch_id']}; progress saved")
                checkpoint = state.get("pending_response")
                if checkpoint and checkpoint.get("group_ids") == [b["batch_id"] for b in group]:
                    saved = qgen.read_json(response_checkpoint)
                    selected = [b for b in group if b["batch_id"] in saved["batch_ids"]]
                    generated = saved["generated"]
                    version = saved["model_version"]
                    request_id = saved["request_id"]
                    request_seed = saved["request_seed"]
                else:
                    now_day = datetime.now(timezone.utc).date().isoformat()
                    daily_key = f"{now_day}:{args.model}"
                    if state["requests"].get(daily_key, 0) >= args.max_requests_per_day:
                        exhausted = True
                        break
                    rate_wait(last_at, args.requests_per_minute)
                    state["requests"][daily_key] = state["requests"].get(daily_key, 0) + 1
                    request_seed = args.seed + sum(state["requests"].values())
                    qgen.write_json(progress_path, state)  # count ambiguous failures conservatively
                    last_at = time.monotonic()
                    selected = [b for b, _ in pending]
                    needed = [n for _, n in pending]
                    try:
                        response = client.models.generate_content(
                            model=args.model, contents=prompt_for(selected, needed),
                            config=types.GenerateContentConfig(
                                temperature=.8, top_p=.9, seed=request_seed,
                                max_output_tokens=max(1024, 180 * sum(needed)),
                                response_mime_type="application/json",
                                response_json_schema=schema_for(needed)))
                        generated = parse_response(response, needed)
                        state["successful_requests"] += 1
                    except errors.APIError as exc:
                        state["failed_requests"] += 1
                        code = getattr(exc, "code", None)
                        message = str(exc).lower()
                        if code == 429 and any(word in message for word in ("per day", "per_day", "daily", "quota exhausted")):
                            exhausted = True
                        elif code == 429 and attempts >= args.max_rate_retries:
                            exhausted = True
                        elif code not in (429, 500, 502, 503, 504):
                            qgen.write_json(progress_path, state)
                            raise RuntimeError(f"Gemini API error status {code}; generation stopped") from None
                        qgen.write_json(progress_path, state)
                        if exhausted:
                            break
                        time.sleep(min(120, 2 ** min(attempts, 6)))
                        continue
                    except (ValueError, json.JSONDecodeError):
                        state["failed_requests"] += 1
                        qgen.write_json(progress_path, state)
                        time.sleep(min(30, 2 ** min(attempts, 5)))
                        continue
                    version = str(getattr(response, "model_version", None) or args.model)
                    request_id = f"gemini-request-{now_day}-{state['requests'][daily_key]:04d}"
                    qgen.write_json(response_checkpoint, {"batch_ids": [b["batch_id"] for b in selected],
                                                          "generated": generated, "model_version": version,
                                                          "request_id": request_id, "request_seed": request_seed})
                    state["pending_response"] = {"group_ids": [b["batch_id"] for b in group]}
                    qgen.write_json(progress_path, state)
                accepted = []
                for batch, texts in zip(selected, generated):
                    for text in texts:
                        if counts[batch["batch_id"]] + sum(r["batch_id"] == batch["batch_id"] for r in accepted) >= batch["target"]:
                            break
                        value = text.strip()
                        norm = qgen.normalized(value)
                        if not qgen.english(value) or "\n" in value:
                            state["invalid_rejections"] += 1
                        elif norm in seen or norm in {qgen.normalized(r["text"]) for r in accepted}:
                            state["duplicate_rejections"] += 1
                        elif near.cross_split_near(value, batch["split"]):
                            state["invalid_rejections"] += 1
                        else:
                            number = counts[batch["batch_id"]] + sum(r["batch_id"] == batch["batch_id"] for r in accepted) + 1
                            accepted.append({"tweet_id": f"GEM-{batch['batch_id']}-{number:02d}",
                                             "text": value, "class": batch["class"], "label4": batch["label4"],
                                             "label_binary": batch["label_binary"], "topic_id": batch["topic_id"],
                                             "topic": batch["topic"], "split": batch["split"],
                                             "template_id": batch["template_id"], "batch_id": batch["batch_id"],
                                             "generation_batch_id": request_id,
                                             "model": args.model, "model_version": version, "generator": "Gemini",
                                             "generation_parameters": {"temperature": .8, "top_p": .9, "seed": request_seed,
                                                                        "response_mime_type": "application/json"},
                                             "source_sample_id": batch["source_sample_id"]})
                if accepted:
                    # A request contains only one class and one preassigned split.
                    qgen.append_rows(root / accepted[0]["class"] / "tweets.jsonl", accepted)
                    for row in accepted:
                        counts[row["batch_id"]] += 1
                        class_counts[row["class"]] += 1
                        seen.add(qgen.normalized(row["text"]))
                        near.add(row)
                    bar.update(len(accepted))
                state["per_class"] = dict(class_counts)
                state["elapsed_seconds"] = time.monotonic() - started
                state["quota_exhausted"] = False
                state.pop("pending_response", None)
                qgen.write_json(progress_path, state)
                response_checkpoint.unlink(missing_ok=True)
                bar.set_postfix_str(f"tweets={sum(class_counts.values())} success={state['successful_requests']} "
                                    f"api={sum(state['requests'].values())} failed={state['failed_requests']} "
                                    f"dup={state['duplicate_rejections']}")
            if exhausted:
                break
    finally:
        bar.close()
        client.close()
    if exhausted:
        state["quota_exhausted"] = True
        qgen.write_json(progress_path, state)
        print("Free-tier request cap or quota reached. Progress saved; rerun after quota resets.")
        return 2
    if bar.n != target:
        raise RuntimeError(f"Generation incomplete: {bar.n}/{target}")
    if not args.smoke:
        split_data(root, plan)
    print(f"Gemini generation complete: {bar.n} tweets")
    return 0


def split_data(root, plan):
    rows = qgen.load_existing(root)
    if len(rows) != 4 * plan["tweets_per_class"]:
        raise RuntimeError("Cannot split incomplete Gemini data")
    expected = Counter(b["batch_id"] for b in plan["batches"] for _ in range(b["target"]))
    actual = Counter(r["batch_id"] for r in rows)
    if actual != expected or len({r["tweet_id"] for r in rows}) != len(rows):
        raise RuntimeError("Gemini batch counts or tweet IDs are inconsistent")
    if len({qgen.normalized(r["text"]) for r in rows}) != len(rows):
        raise RuntimeError("Duplicate Gemini texts detected")
    by_topic = defaultdict(set)
    by_request = defaultdict(set)
    for row in rows:
        by_topic[row["topic_id"]].add(row["split"])
        by_request[row["generation_batch_id"]].add(row["split"])
    if any(len(x) != 1 for x in by_topic.values()) or any(len(x) != 1 for x in by_request.values()):
        raise RuntimeError("Topic or generation request crosses splits")
    near = qgen.NearIndex()
    for row in rows:
        if near.cross_split_near(row["text"], row["split"]):
            raise RuntimeError("Near-duplicate across Gemini splits")
        near.add(row)
    output = root / "splits"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        selected = sorted((r for r in rows if r["split"] == name), key=lambda x: x["tweet_id"])
        temp = output / f"{name}.jsonl.tmp"
        with temp.open("w", encoding="utf-8") as file:
            for row in selected:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(output / f"{name}.jsonl")
    qgen.write_json(root / "split_audit.json", {
        "counts": {name: dict(Counter(r["class"] for r in rows if r["split"] == name))
                   for name in ("train", "validation", "test")},
        "topics": {name: sum(name in x for x in by_topic.values()) for name in ("train", "validation", "test")},
        "cross_split_near_duplicates": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-3.5-flash-lite", choices=sorted(FREE_MODELS))
    parser.add_argument("--tweets-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--requests-per-minute", type=float, default=5)
    parser.add_argument("--max-requests-per-day", type=int, default=200)
    parser.add_argument("--max-rate-retries", type=int, default=3)
    parser.add_argument("--max-attempts-per-group", type=int, default=12)
    parser.add_argument("--free-tier-confirmed", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Generate five real tweets per class in isolated smokeTests")
    args = parser.parse_args()
    if args.batch_size < 10 or args.batch_size % 10 or args.requests_per_minute <= 0 or args.max_requests_per_day <= 0:
        parser.error("Batch size must be a multiple of 10; rate and daily cap must be positive")
    root, _, _ = paths(args.smoke)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "generation.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another Gemini generation process is already running") from exc
        try:
            return generate(args)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    sys.exit(main())
