"""Paired, resumable OpenAI generation for the held-out PromptDiversityV2 bank."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import msvcrt
import os
import random
import secrets
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QROOT = ROOT.parents[1] / "PromptDiversityV2"
sys.path.insert(0, str(ROOT.parents[1] / "code"))
sys.path.insert(0, str(ROOT.parents[1]))
sys.path.insert(0, str(QROOT / "generationCode"))
import bank  # noqa: E402
import instructions  # noqa: E402
import key_store  # noqa: E402
import run as qwen_v2  # noqa: E402

MODELS = ("gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06",
          "gpt-4.1-2025-04-14", "gpt-5.1-2025-11-13")
CLASSES = bank.CLASSES
DATA = ROOT / "data"
PRICE = {MODELS[0]: (.15, .60, .075), MODELS[1]: (2.50, 10.00, 1.25),
         MODELS[2]: (2.00, 8.00, .50), MODELS[3]: (1.25, 10.00, .125)}
SCHEMA = {"type": "object", "properties": {"tweets": {"type": "array", "items": {"type": "string"}}},
          "required": ["tweets"], "additionalProperties": False}
FIELDS = ("tweet_id", "text", "class", "label4", "label_binary", "prompt_language",
          "output_language", "is_russian_prompt", "assignment_id", "prompt_id", "task_family_id",
          "framing_id", "topic_category", "topic_id", "topic", "template_id", "batch_id",
          "generator", "model", "model_version", "generation_batch_id", "generation_parameters",
          "generation_timestamp", "input_tokens", "output_tokens", "cached_input_tokens",
          "split", "synthetic", "prompt_sha256")


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary file avoids collisions between in-flight API workers.
    # Windows can briefly deny replacement while another process scans the JSON.
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(16):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 15:
                    raise
                time.sleep(min(1.0, .05 * 2 ** attempt) + random.uniform(0, .05))
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path, value):
    instructions.qwen.append_rows(path, [value])


def log(root, event, **fields):
    # Never log exception messages, request payloads, keys, or response bodies.
    append_jsonl(root / "generation_log.jsonl", {"timestamp_utc": timestamp(), "event": event, **fields})


def assignments_for(workbook, seed):
    # Exact Gemini V2 held-out selection, with explicit family and role assertions.
    wanted = {"Original": "English", "NoHide": "Russian", "Hide": "Russian", "HideSmart": "Russian"}
    rows = [row for row in workbook["assignments"] if row["dataset_role"] != bank.PRIMARY
            and row["prompt_language"] == wanted.get(row["condition"])]
    if (len(rows) != 1000 or Counter(row["condition"] for row in rows) != {cls: 250 for cls in CLASSES}
            or any(not 26 <= int(row["task_family_id"].split("-")[1]) <= 50 for row in rows)
            or len({row["assignment_id"] for row in rows}) != 1000):
        raise RuntimeError("Expected 1,000 distinct TF-026..TF-050 held-out assignments, 250 per class")
    random.Random(seed).shuffle(rows)
    return rows


def manifest_for(workbook, class_data, assignments, seed):
    entries = []
    for row in assignments:
        template = workbook["templates"][row["prompt_id"]]
        prompt = qwen_v2.prompt_for(row, template, class_data, 1)
        entries.append({"assignment_id": row["assignment_id"], "class": row["condition"],
                        "prompt_language": row["prompt_language"], "prompt_id": row["prompt_id"],
                        "task_family_id": row["task_family_id"], "framing_id": template["framing_id"],
                        "topic": template["task_description"], "prompt_sha256": sha(prompt)})
    return {"manifest_version": 1, "seed": seed, "workbook_sha256": workbook["workbook_sha256"],
            "class_instructions_file_sha256": hashlib.sha256(instructions.OUTPUT.read_bytes()).hexdigest(),
            "class_instructions_canonical_sha256": sha(json.dumps(class_data, ensure_ascii=False, sort_keys=True)),
            "prompt_builder_sha256": hashlib.sha256(Path(qwen_v2.__file__).read_bytes()).hexdigest(),
            "assignments": entries}


def ensure_plan(model, manifest):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "generation_manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise RuntimeError("Saved shared manifest differs from workbook, instructions, prompt builder, or seed")
    if not path.exists():
        atomic_json(path, manifest)
    root = DATA / model
    plan = {"plan_version": 1, "model": model, "generator": "OpenAI", "endpoint": "chat.completions",
            "manifest_sha256": sha(json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
            "assignment_ids": [entry["assignment_id"] for entry in manifest["assignments"]],
            "target_tweets": 1000, "class_targets": {cls: 250 for cls in CLASSES},
            "request_parameters": request_parameters(model)}
    plan_path = root / "generation_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise RuntimeError(f"Saved generation plan differs for {model}")
    if not plan_path.exists():
        atomic_json(plan_path, plan)
    return root, plan


def request_parameters(model):
    params = {"temperature": .8, "max_completion_tokens": 256, "response_format": {
        "type": "json_schema", "json_schema": {"name": "one_tweet", "strict": True, "schema": SCHEMA}}}
    if model == MODELS[3]:
        params["reasoning_effort"] = "none"
    return params


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                rows.append(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if stream.read(1):
                    raise RuntimeError(f"Corrupt JSONL at {path}, byte {pos}") from exc
                stream.truncate(pos)
                break
    return rows


def row_reason(row, model, by_id):
    assignment = by_id.get(row.get("assignment_id"))
    if assignment is None:
        return "unknown_assignment"
    template = assignment["template"]
    cls = assignment["condition"]
    expected = {"tweet_id": f"OAI-{model}-{assignment['assignment_id']}", "class": cls,
                "label4": CLASSES.index(cls), "label_binary": int(cls != "Original"),
                "prompt_language": assignment["prompt_language"], "output_language": "English",
                "is_russian_prompt": int(assignment["prompt_language"] == "Russian"),
                "prompt_id": assignment["prompt_id"], "task_family_id": assignment["task_family_id"],
                "framing_id": template["framing_id"], "topic": template["task_description"],
                "model": model, "model_version": model, "generator": "OpenAI", "split": "test",
                "synthetic": True, "prompt_sha256": assignment["prompt_sha256"]}
    if any(row.get(key) != value for key, value in expected.items()):
        return "metadata_mismatch"
    if not all(field in row for field in FIELDS):
        return "missing_field"
    if row.get("generation_parameters") != request_parameters(model):
        return "parameter_mismatch"
    if not valid_tweet(row.get("text")):
        return "invalid_tweet"
    return None


def valid_tweet(value):
    if not isinstance(value, str) or value != value.strip() or "\n" in value or "\r" in value:
        return False
    if value.startswith(("Here is", "Here's", "Tweet:", "Sure,")):
        return False
    return qwen_v2.english_tweet(value)


def load_model_rows(root, model, by_id):
    rows = read_rows(root / "accepted.jsonl")
    ids, seen = set(), set()
    near = instructions.qwen.NearIndex()
    for row in rows:
        reason = row_reason(row, model, by_id)
        if reason:
            raise RuntimeError(f"Saved {model} record invalid: {reason}")
        norm = instructions.qwen.normalized(row["text"])
        if row["tweet_id"] in ids or norm in seen or near.near_matches(row["text"]):
            raise RuntimeError(f"Saved {model} records contain duplicate IDs or text")
        ids.add(row["tweet_id"])
        seen.add(norm)
        near.add({"text": row["text"], "split": "test"})
    return rows, seen, near


def leakage_index():
    near = instructions.qwen.NearIndex()
    seen = set()
    sources = []
    qroot = ROOT.parents[1]
    for path in list(qroot.rglob("*.jsonl")) + list(qroot.rglob("*.csv")):
        if ROOT in path.parents or any(part in {".venv", "__pycache__"} for part in path.parts):
            continue
        try:
            with path.open("r", encoding="utf-8") as stream:
                matched = 0
                records = csv.DictReader(stream) if path.suffix.lower() == ".csv" else (json.loads(line) for line in stream)
                for row in records:
                    if str(row.get("split", "")).lower() not in {"train", "validation"}:
                        continue
                    value = row.get("text") or row.get("tweet_text")
                    if isinstance(value, str):
                        seen.add(instructions.qwen.normalized(value))
                        near.add({"text": value, "split": row["split"]})
                        matched += 1
                if matched:
                    sources.append({"path": str(path.relative_to(qroot)), "rows": matched})
        except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
            raise RuntimeError(f"Cannot audit leakage source {path}") from exc
    return seen, near, sources


def quality_reason(value, seen, near, leak_seen, leak_near):
    if not valid_tweet(value):
        return "invalid_english_length_or_format"
    norm = instructions.qwen.normalized(value)
    if norm in seen:
        return "duplicate"
    if near.near_matches(value):
        return "near_duplicate"
    if norm in leak_seen or leak_near.near_matches(value):
        return "training_validation_leakage"
    return None


def parse_response(response):
    if len(response.choices) != 1:
        raise ValueError("choice_count")
    choice = response.choices[0]
    if choice.finish_reason != "stop" or choice.message.refusal:
        raise ValueError("incomplete_or_refusal")
    parsed = json.loads(choice.message.content or "")
    if not isinstance(parsed, dict) or set(parsed) != {"tweets"} or not isinstance(parsed["tweets"], list):
        raise ValueError("response_structure")
    tweets = parsed["tweets"]
    if len(tweets) != 1 or not isinstance(tweets[0], str):
        raise ValueError("tweet_count_or_type")
    return tweets[0].strip()


def cost(model, input_tokens, output_tokens, cached=0):
    input_price, output_price, cached_price = PRICE[model]
    return ((input_tokens - cached) * input_price + cached * cached_price
            + output_tokens * output_price) / 1_000_000


def make_row(model, assignment, response, value):
    template = assignment["template"]
    usage = response.usage
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    return {"tweet_id": f"OAI-{model}-{assignment['assignment_id']}", "text": value,
            "class": assignment["condition"], "label4": CLASSES.index(assignment["condition"]),
            "label_binary": int(assignment["condition"] != "Original"),
            "prompt_language": assignment["prompt_language"], "output_language": "English",
            "is_russian_prompt": int(assignment["prompt_language"] == "Russian"),
            "assignment_id": assignment["assignment_id"], "prompt_id": assignment["prompt_id"],
            "task_family_id": assignment["task_family_id"], "framing_id": template["framing_id"],
            "topic_category": template["topic_category"], "topic_id": assignment["task_family_id"],
            "topic": template["task_description"], "template_id": assignment["prompt_id"],
            "batch_id": assignment["assignment_id"], "generator": "OpenAI", "model": model,
            "model_version": response.model, "generation_batch_id": response.id,
            "generation_parameters": request_parameters(model), "generation_timestamp": timestamp(),
            "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
            "cached_input_tokens": cached, "split": "test", "synthetic": True,
            "prompt_sha256": assignment["prompt_sha256"]}


def request_one(client, model, assignment, root, max_retries):
    from openai import APIConnectionError, APITimeoutError, APIStatusError, RateLimitError
    pending = root / "pending" / f"{assignment['assignment_id']}.json"
    prompt = assignment["prompt"]
    for retry in range(max_retries + 1):
        try:
            response = client.chat.completions.create(model=model,
                messages=[{"role": "user", "content": prompt}], **request_parameters(model))
            if response.model != model:
                return {"error": "model_mismatch", "retry": retry, "fatal": True}
            record = {"assignment_id": assignment["assignment_id"], "response": response.model_dump(mode="json")}
            atomic_json(pending, record)
            return {"pending": pending, "retry": retry, "failed_attempts": retry}
        except (RateLimitError, APIConnectionError, APITimeoutError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            retryable = isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)) or status in (408, 409, 500, 502, 503, 504)
            if not retryable or retry == max_retries:
                return {"error": f"api_status_{status or 'connection'}", "retry": retry,
                        "failed_attempts": retry + 1,
                        "fatal": not retryable or status in (400, 403, 404)}
            time.sleep(min(60, (2 ** retry) + random.uniform(0, 1)))


def pending_response(path):
    from openai.types.chat import ChatCompletion
    saved = read_json(path)
    return saved["assignment_id"], ChatCompletion.model_validate(saved["response"])


def progress_default():
    return {"successful_requests": 0, "failed_requests": 0, "rejected_generations": 0,
            "rejection_reasons": {}, "retry_counts": 0, "input_tokens": 0, "output_tokens": 0,
            "cached_input_tokens": 0, "estimated_cost_usd": 0.0, "accepted_tweets": 0,
            "accounted_response_ids": [], "processed_response_ids": [], "attempts_by_assignment": {}}


def show_progress(model, rows, progress, overall, started):
    classes = Counter(row["class"] for row in rows)
    elapsed = time.monotonic() - started
    rate = max(len(rows), 1) / max(elapsed, 1)
    remaining = int((1000 - len(rows)) / rate)
    model_counts = {name: (len(rows) if name == model else model_count(name)) for name in MODELS}
    print(f"overall={overall}/4000 "
          + " ".join(f"{name}={count}/1000" for name, count in model_counts.items()) + " "
          + " ".join(f"{cls}={classes[cls]}/250" for cls in CLASSES)
          + f" ok_req={progress['successful_requests']} failed_req={progress['failed_requests']}"
          + f" rejected={progress['rejected_generations']} retries={progress['retry_counts']}"
          + f" tokens={progress['input_tokens']}/{progress['output_tokens']}"
          + f" cost=${progress['estimated_cost_usd']:.4f} elapsed={int(elapsed)}s eta={remaining}s", flush=True)


def generate_model(client, model, assignments, manifest, args, leak):
    root, _ = ensure_plan(model, manifest)
    by_id = {row["assignment_id"]: row for row in assignments}
    rows, seen, near = load_model_rows(root, model, by_id)
    if len(rows) == 1000:
        finalize_model(model, assignments, manifest, leak)
        return
    state_path = root / "progress.json"
    state = read_json(state_path) if state_path.exists() else progress_default()
    state["accepted_tweets"] = len(rows)
    leak_seen, leak_near, sources = leak
    started = time.monotonic()
    pending_dir = root / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    done = {row["assignment_id"] for row in rows}
    attempts = Counter(state.get("attempts_by_assignment", {}))
    fatal = None

    def consume(path):
        nonlocal fatal
        aid, response = pending_response(path)
        if aid not in by_id or path.name != f"{aid}.json":
            raise RuntimeError("Pending response has invalid assignment metadata")
        if response.model != model:
            raise RuntimeError("Pending response model mismatch")
        usage = response.usage
        if usage is None:
            raise RuntimeError("API response omitted token usage")
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        accounted = state.setdefault("accounted_response_ids", [])
        if response.id not in accounted:
            state["successful_requests"] += 1
            state["input_tokens"] += usage.prompt_tokens
            state["output_tokens"] += usage.completion_tokens
            state["cached_input_tokens"] += cached
            state["estimated_cost_usd"] += cost(model, usage.prompt_tokens, usage.completion_tokens, cached)
            accounted.append(response.id)
            atomic_json(state_path, dict(state, accepted_tweets=len(rows)))
        if aid in done:
            path.unlink()
            return
        if response.id in state.setdefault("processed_response_ids", []):
            path.unlink()
            return
        try:
            value = parse_response(response)
            reason = quality_reason(value, seen, near, leak_seen, leak_near)
        except (ValueError, json.JSONDecodeError) as exc:
            value, reason = "", f"response_{str(exc)}"
        if reason:
            state["rejected_generations"] += 1
            state["rejection_reasons"][reason] = state["rejection_reasons"].get(reason, 0) + 1
            log(root, "rejected", assignment_id=aid, reason=reason)
            attempts[aid] += 1
            state["attempts_by_assignment"] = dict(attempts)
            if attempts[aid] >= args.max_attempts_per_assignment:
                fatal = (f"Generation retry limit reached for {model} {aid} after {attempts[aid]} "
                         f"attempts; last rejection: {reason}. Resume with "
                         f"--max-attempts-per-assignment {args.max_attempts_per_assignment * 2}")
        else:
            row = make_row(model, by_id[aid], response, value)
            append_jsonl(root / "accepted.jsonl", row)
            rows.append(row)
            done.add(aid)
            seen.add(instructions.qwen.normalized(value))
            near.add({"text": value, "split": "test"})
            log(root, "accepted", assignment_id=aid, tweet_id=row["tweet_id"],
                input_tokens=row["input_tokens"], output_tokens=row["output_tokens"])
        state["processed_response_ids"].append(response.id)
        atomic_json(state_path, dict(state, accepted_tweets=len(rows), leakage_sources=sources,
                                     missing_leakage_checks=[] if sources else ["No existing train/validation JSONL rows found"]))
        path.unlink()
        show_progress(model, rows, state, sum(model_count(m) for m in MODELS), started)

    # Process durable responses first; a crash after the API call cannot lose the result.
    for path in sorted(pending_dir.glob("*.json")):
        consume(path)
    pending = [row for row in assignments if row["assignment_id"] not in done]
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {}
        while pending or futures:
            while pending and len(futures) < args.concurrency and not fatal:
                if args.max_usd is not None and total_cost() + len(futures) * args.request_reserve_usd >= args.max_usd:
                    fatal = f"Spending limit reached before submitting another request (${args.max_usd:.2f})"
                    break
                assignment = pending.pop(0)
                aid = assignment["assignment_id"]
                if aid in done:
                    continue
                if attempts[aid] >= args.max_attempts_per_assignment:
                    fatal = (f"Generation retry limit reached for {model} {aid} after {attempts[aid]} "
                             f"attempts. Resume with --max-attempts-per-assignment "
                             f"{args.max_attempts_per_assignment * 2}")
                    break
                futures[pool.submit(request_one, client, model, assignment, root, args.max_api_retries)] = assignment
            if not futures:
                break
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                assignment = futures.pop(future)
                result = future.result()
                state["retry_counts"] += result["retry"]
                state["failed_requests"] += result["failed_attempts"]
                if "error" in result:
                    attempts[assignment["assignment_id"]] += 1
                    state["attempts_by_assignment"] = dict(attempts)
                    log(root, "api_error", assignment_id=assignment["assignment_id"], reason=result["error"])
                    if result["fatal"] or attempts[assignment["assignment_id"]] >= args.max_attempts_per_assignment:
                        fatal = f"API stopped for {model}: {result['error']}"
                    else:
                        pending.append(assignment)
                    atomic_json(state_path, dict(state, accepted_tweets=len(rows)))
                else:
                    consume(result["pending"])
                    if assignment["assignment_id"] not in done and not fatal:
                        pending.append(assignment)
    if fatal:
        raise RuntimeError(fatal)
    finalize_model(model, assignments, manifest, leak)


def model_count(model):
    return len(read_rows(DATA / model / "accepted.jsonl"))


def total_cost():
    return sum(read_json(DATA / model / "progress.json").get("estimated_cost_usd", 0)
               for model in MODELS if (DATA / model / "progress.json").exists())


def write_dataset(rows, root):
    split = root / "splits"
    split.mkdir(parents=True, exist_ok=True)
    json_path = split / "test.jsonl"
    tmp = json_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(json_path)
    csv_path = split / "test.csv"
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "generation_parameters": json.dumps(row["generation_parameters"], sort_keys=True)})
    tmp.replace(csv_path)


def finalize_model(model, assignments, manifest, leak):
    root, _ = ensure_plan(model, manifest)
    by_id = {row["assignment_id"]: row for row in assignments}
    rows, _, _ = load_model_rows(root, model, by_id)
    if len(rows) != 1000 or {row["assignment_id"] for row in rows} != set(by_id):
        raise RuntimeError(f"{model} incomplete: {len(rows)}/1000")
    if Counter(row["class"] for row in rows) != {cls: 250 for cls in CLASSES}:
        raise RuntimeError(f"{model} class imbalance")
    leak_seen, leak_near, _ = leak
    for row in rows:
        if (instructions.qwen.normalized(row["text"]) in leak_seen
                or leak_near.near_matches(row["text"])):
            raise RuntimeError(f"Training/validation leakage in saved record {row['tweet_id']}")
    ordered = sorted(rows, key=lambda row: row["assignment_id"])
    write_dataset(ordered, root)
    state = read_json(root / "progress.json") if (root / "progress.json").exists() else progress_default()
    report = {"rows": len(rows), "classes": dict(Counter(row["class"] for row in rows)),
              "duplicate_ids": 0, "within_model_duplicates": 0, "manifest_sha256": sha(json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
              "rejection_reasons": state.get("rejection_reasons", {}), "rejected_generations": state.get("rejected_generations", 0),
              "leakage_sources": leak[2], "missing_leakage_checks": [] if leak[2] else ["No existing train/validation JSONL rows found"]}
    atomic_json(root / "quality_report.json", report)
    return rows


def finalize_all(assignments, manifest, leak):
    all_rows = []
    for model in MODELS:
        all_rows.extend(finalize_model(model, assignments, manifest, leak))
    by_text = defaultdict(set)
    cross_near = instructions.qwen.NearIndex()
    near_pairs = set()
    for row in all_rows:
        by_text[instructions.qwen.normalized(row["text"])].add(row["model"])
        for _, other in cross_near.near_matches(row["text"]):
            if other["model"] != row["model"]:
                near_pairs.add(tuple(sorted((row["tweet_id"], other["tweet_id"]))))
        cross_near.add({"text": row["text"], "split": "test", "model": row["model"],
                        "tweet_id": row["tweet_id"]})
    overlaps = sum(len(models) - 1 for models in by_text.values() if len(models) > 1)
    write_dataset(sorted(all_rows, key=lambda row: (row["model"], row["assignment_id"])), DATA)
    atomic_json(DATA / "quality_report.json", {"rows": 4000, "models": {model: 1000 for model in MODELS},
                "cross_model_exact_duplicate_extra_rows": overlaps,
                "cross_model_near_duplicate_pairs": len(near_pairs),
                "missing_leakage_checks": [] if leak[2] else ["No existing train/validation JSONL rows found"]})
    print(f"Finalized 4,000 paired tweets; cross-model exact extra rows: {overlaps}, near pairs: {len(near_pairs)}")


def main(argv=None, client_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "status", "generate", "finalize"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-api-retries", type=int, default=5)
    parser.add_argument("--max-attempts-per-assignment", type=int, default=48)
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--request-reserve-usd", type=float, default=.02)
    args = parser.parse_args(argv)
    if (args.concurrency < 1 or args.concurrency > 16 or args.max_api_retries < 0
            or args.max_attempts_per_assignment < 1 or args.request_reserve_usd <= 0
            or (args.max_usd is not None and args.max_usd <= 0)):
        parser.error("Invalid concurrency, retry, or spending limit")
    workbook = bank.load_bank(args.seed)
    class_data = qwen_v2.load_instructions()
    assignments = assignments_for(workbook, args.seed)
    manifest = manifest_for(workbook, class_data, assignments, args.seed)
    by_hash = {entry["assignment_id"]: entry["prompt_sha256"] for entry in manifest["assignments"]}
    for row in assignments:
        row["template"] = workbook["templates"][row["prompt_id"]]
        row["prompt"] = qwen_v2.prompt_for(row, row["template"], class_data, 1)
        row["prompt_sha256"] = by_hash[row["assignment_id"]]
    if args.action == "validate":
        print(f"Valid workbook and canonical prompts: {len(assignments)} assignments, "
              f"250/class, workbook_sha256={workbook['workbook_sha256']}, manifest_sha256={sha(json.dumps(manifest, ensure_ascii=False, sort_keys=True))}")
        return 0
    if args.action == "status":
        for model in MODELS:
            root = DATA / model
            if (root / "generation_plan.json").exists():
                ensure_plan(model, manifest)
            state = read_json(root / "progress.json") if (root / "progress.json").exists() else progress_default()
            rows = read_rows(root / "accepted.jsonl")
            print(f"{model}: {len(rows)}/1000 classes={dict(Counter(row['class'] for row in rows))} "
                  f"requests={state['successful_requests']} failed={state['failed_requests']} "
                  f"rejected={state['rejected_generations']} cost=${state['estimated_cost_usd']:.4f}")
        print(f"Overall {sum(model_count(model) for model in MODELS)}/4000; estimated cost ${total_cost():.4f}")
        return 0
    leak = leakage_index()
    if args.action == "finalize":
        finalize_all(assignments, manifest, leak)
        return 0
    key = os.environ.get("OPENAI_API_KEY") or key_store.read_key("openai")
    if not key:
        raise RuntimeError("OpenAI credential missing from OPENAI_API_KEY and Tool - English/keys.txt")
    if client_factory is None:
        from openai import OpenAI
        client_factory = OpenAI
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "generation.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another OpenAI V2 generation process is running") from exc
        try:
            client = client_factory(api_key=key, max_retries=0, timeout=90)
            try:
                for model in args.model or MODELS:
                    generate_model(client, model, assignments, manifest, args, leak)
                if args.model is None:
                    finalize_all(assignments, manifest, leak)
            finally:
                client.close()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
