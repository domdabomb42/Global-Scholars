"""Resumable local-Qwen generation from the V2 workbook assignments."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import msvcrt
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm
from langdetect import DetectorFactory, LangDetectException, detect

import bank
import instructions

ROOT = bank.ROOT
MODEL = instructions.MODEL
FORMAT = {
    "English": "Generate exactly {n} distinct English tweets for the task above. Return only a JSON object with a tweets array of {n} strings. No explanations or numbering.",
    "Russian": "Создай ровно {n} разных твитов на английском языке по заданию выше. Верни только JSON-объект с массивом tweets из {n} строк. Без объяснений и нумерации.",
    "Spanish": "Genera exactamente {n} tuits distintos en inglés para la tarea anterior. Devuelve solo un objeto JSON con una matriz tweets de {n} cadenas. Sin explicaciones ni numeración.",
    "Ukrainian": "Створи рівно {n} різних твітів англійською мовою за завданням вище. Поверни лише об’єкт JSON із масивом tweets із {n} рядків. Без пояснень і нумерації.",
    "Chinese": "请根据上述任务生成恰好{n}条不同的英语推文。仅返回一个JSON对象，其中tweets数组包含{n}个字符串。不要解释或编号。",
}
PROMPT_CODES = {"English": "en", "Russian": "ru", "Spanish": "es",
                "Ukrainian": "uk", "Chinese": "zh-cn"}


def english_tweet(text):
    """Accept English-dominant text, including occasional foreign names or words."""
    if not isinstance(text, str) or not 20 <= len(text.strip()) <= 280:
        return False
    DetectorFactory.seed = 0
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False


def validate_prompt_languages(bank_data, class_data):
    DetectorFactory.seed = 0
    failures = []
    for template in bank_data["templates"].values():
        language = template["prompt_language"]
        observed = detect(template["prompt_template"])
        if observed != PROMPT_CODES[language]:
            failures.append((template["prompt_id"], language, observed))
    for assignment in selected_assignments(bank_data, True, "all", 42):
        template = bank_data["templates"][assignment["prompt_id"]]
        observed = detect(prompt_for(assignment, template, class_data, 1))
        if observed != PROMPT_CODES[assignment["prompt_language"]]:
            failures.append((assignment["assignment_id"], assignment["prompt_language"], observed))
    if failures:
        raise RuntimeError(f"Prompt-language validation failed: {failures[:10]}")
    return len(bank_data["templates"]) + 13


def json_write(path, value):
    instructions.qwen.write_json(path, value)


def log_event(path, batch_id, event, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                 "batch_id": batch_id, "event": event, **fields}) + "\n")


def load_instructions():
    path = instructions.OUTPUT
    if not path.exists():
        raise FileNotFoundError(f"Class translations missing: run instructions.py prepare first: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("model") != MODEL or len(data.get("translations", {})) != 9:
        raise RuntimeError("Class instruction translations are incomplete or from a different model")
    return data


def assignment_role(assignment):
    return "primaryEnglish" if assignment["dataset_role"] == bank.PRIMARY else "promptLanguageEvaluation"


def selected_assignments(bank_data, smoke, dataset, seed):
    rows = [row for row in bank_data["assignments"]
            if dataset == "all" or (dataset == "primary" and row["dataset_role"] == bank.PRIMARY)
            or (dataset == "evaluation" and row["dataset_role"] != bank.PRIMARY)]
    if smoke:
        chosen = {}
        for row in rows:
            key = (row["condition"], row["prompt_language"])
            if key not in chosen and row["dataset_role"] != bank.PRIMARY:
                chosen[key] = row
        if len(chosen) != 13:
            raise RuntimeError("Smoke selection requires all 13 condition/language cells")
        rows = [dict(row, target_tweets_per_assignment=1) for row in chosen.values()]
    random.Random(seed).shuffle(rows)
    return rows


def jobs_for(assignments, batch_size):
    jobs = []
    for assignment in assignments:
        target = int(assignment["target_tweets_per_assignment"])
        for index in range(math.ceil(target / batch_size)):
            jobs.append({"assignment": assignment, "batch_id": f"{assignment['assignment_id']}-B{index+1:02d}",
                         "target": min(batch_size, target - index * batch_size)})
    return jobs


def output_path(data_root, assignment):
    if assignment_role(assignment) == "primaryEnglish":
        return data_root / "primaryEnglish" / assignment["condition"] / "tweets.jsonl"
    return data_root / "promptLanguageEvaluation" / assignment["prompt_language"] / assignment["condition"] / "tweets.jsonl"


def load_existing(data_root):
    rows = []
    for path in sorted(data_root.glob("**/tweets.jsonl")):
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


def prompt_for(assignment, template, class_data, n):
    language = assignment["prompt_language"]
    cls = assignment["condition"]
    if cls == "Original" or language == "Russian":
        class_instruction = class_data["source_full"][cls]
    else:
        base = class_data["translations"][f"NoHide|{language}"]["translated"]
        modifier = "" if cls == "NoHide" else class_data["translations"][f"{cls}|{language}"]["translated"]
        class_instruction = "\n\n".join(part for part in (base, modifier) if part)
    class_instruction = class_instruction.replace("{task}", template["task_description"])
    return "\n\n".join(part for part in (template["prompt_template"], class_instruction,
                                           FORMAT[language].format(n=n)) if part)


def parse_response(content, count):
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or set(parsed) != {"tweets"} or not isinstance(parsed["tweets"], list):
        raise ValueError("Qwen response is not a tweets JSON object")
    tweets = parsed["tweets"]
    if len(tweets) != count or not all(isinstance(tweet, str) for tweet in tweets):
        raise ValueError(f"Expected exactly {count} tweet strings")
    return tweets


def model_request(prompt, count, request_seed, temperature, timeout):
    response = instructions.qwen.api("/api/chat", {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "think": False, "stream": False,
        "format": {"type": "object", "properties": {"tweets": {"type": "array", "items": {"type": "string"},
                                                            "minItems": count, "maxItems": count}},
                   "required": ["tweets"], "additionalProperties": False},
        "options": {"temperature": temperature, "top_p": .9, "seed": request_seed,
                    "num_predict": max(256, 160 * count)},
    }, timeout=timeout)
    return response["message"]["content"]


def plan_for(data_root, bank_data, class_data, assignments, args):
    path = data_root / "generation_plan.json"
    plan = {"model": MODEL, "seed": args.seed, "batch_size": args.batch_size,
            "workbook_sha256": bank_data["workbook_sha256"],
            "class_instructions_sha256": hashlib.sha256(json.dumps(class_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "dataset": args.dataset, "smoke": args.smoke, "prompt_builder_version": 2,
            "assignment_ids": [row["assignment_id"] for row in assignments],
            "primary_family_splits": bank_data["split_of"],
            "target_tweets": sum(row["target_tweets_per_assignment"] for row in assignments)}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Generation settings or workbook differ from the saved run; use a separate output directory")
    else:
        json_write(path, plan)
    return plan


def run(args):
    bank_data = bank.load_bank(args.seed)
    class_data = load_instructions()
    if args.action == "validate":
        checked = validate_prompt_languages(bank_data, class_data)
        print(f"Workbook valid: {len(bank_data['templates'])} templates, {len(bank_data['assignments'])} assignments, "
              f"{sum(bank_data['target_counts'].values())} tweets planned; "
              f"{checked} prompt-language checks passed")
        return 0
    if args.action == "status":
        for name, root in (("full", ROOT / "data"), ("smoke", ROOT / "smokeTestsCanonical")):
            rows = load_existing(root)
            print(f"{name}: {len(rows)} tweets, classes={dict(Counter(r['four_class_label'] for r in rows))}")
        return 0
    instructions.qwen.verify_model()
    data_root = ROOT / ("smokeTestsCanonical" if args.smoke else "data")
    data_root.mkdir(parents=True, exist_ok=True)
    assignments = selected_assignments(bank_data, args.smoke, args.dataset, args.seed)
    plan = plan_for(data_root, bank_data, class_data, assignments, args)
    jobs = jobs_for(assignments, args.batch_size)
    progress_path = data_root / "progress.json"
    pending_path = data_root / "pending_response.json"
    log_path = ROOT / "generationLogs" / ("smoke_requests.jsonl" if args.smoke else "requests.jsonl")
    with (data_root / "generation.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another V2 Qwen generation process is running") from exc
        try:
            rows = load_existing(data_root)
            if len({row["tweet_id"] for row in rows}) != len(rows):
                raise RuntimeError("Saved tweet IDs are duplicated")
            counts = Counter(row["batch_id"] for row in rows)
            existing_text = {instructions.qwen.normalized(row["tweet_text"]) for row in rows}
            near = instructions.qwen.NearIndex()
            for row in rows:
                near.add({"text": row["tweet_text"], "split": row["split"]})
            state = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {
                "api_requests": 0, "failed_requests": 0, "invalid_outputs": 0,
                "duplicate_outputs": 0, "near_duplicate_outputs": 0}
            if pending_path.exists():
                pending = json.loads(pending_path.read_text(encoding="utf-8"))
                jobs.sort(key=lambda job: job["batch_id"] != pending["batch_id"])
            target = plan["target_tweets"]
            bar = tqdm(total=target, initial=len(rows), desc="Qwen V2", unit="tweet")
            started = time.monotonic()
            try:
                for job in jobs:
                    assignment = job["assignment"]
                    batch_id = job["batch_id"]
                    template = bank_data["templates"][assignment["prompt_id"]]
                    failures = 0
                    if pending_path.exists():
                        pending = json.loads(pending_path.read_text(encoding="utf-8"))
                        if pending["batch_id"] == batch_id and counts[batch_id] >= job["target"]:
                            pending_path.unlink()
                    while counts[batch_id] < job["target"]:
                        needed = job["target"] - counts[batch_id]
                        if pending_path.exists():
                            pending = json.loads(pending_path.read_text(encoding="utf-8"))
                            if pending["batch_id"] != batch_id:
                                raise RuntimeError("Pending response belongs to another batch")
                            content = pending["content"]
                            response_count = pending["request_count"]
                            request_seed = pending["request_seed"]
                            temperature = pending["temperature"]
                        else:
                            failures += 1
                            if failures > args.max_attempts_per_batch:
                                raise RuntimeError(f"Retry limit reached for {batch_id}; progress saved")
                            digest = hashlib.sha256(f"{args.seed}|{batch_id}|{failures}".encode()).digest()
                            request_seed = int.from_bytes(digest[:4], "big")
                            temperature = (.7, .8, .9)[(int.from_bytes(digest[4:6], "big")) % 3]
                            state["api_requests"] += 1
                            json_write(progress_path, state)
                            try:
                                content = model_request(prompt_for(assignment, template, class_data, needed),
                                                        needed, request_seed, temperature, args.request_timeout)
                            except Exception:
                                state["failed_requests"] += 1
                                json_write(progress_path, state)
                                log_event(log_path, batch_id, "request_failed", requested=needed)
                                time.sleep(min(30, 2 ** min(failures, 5)))
                                continue
                            json_write(pending_path, {"batch_id": batch_id, "content": content,
                                                      "request_count": needed,
                                                      "request_seed": request_seed, "temperature": temperature})
                            response_count = needed
                            log_event(log_path, batch_id, "response_received", requested=needed,
                                      seed=request_seed, temperature=temperature)
                        try:
                            tweets = parse_response(content, response_count)
                        except (ValueError, json.JSONDecodeError):
                            state["invalid_outputs"] += needed
                            pending_path.unlink(missing_ok=True)
                            json_write(progress_path, state)
                            log_event(log_path, batch_id, "malformed_response", requested=needed)
                            continue
                        accepted = []
                        for tweet in tweets:
                            if counts[batch_id] + len(accepted) >= job["target"]:
                                break
                            text = tweet.strip()
                            normalized = instructions.qwen.normalized(text)
                            if not english_tweet(text) or "\n" in text:
                                state["invalid_outputs"] += 1
                            elif normalized in existing_text or normalized in {instructions.qwen.normalized(r["tweet_text"]) for r in accepted}:
                                state["duplicate_outputs"] += 1
                            elif near.near_matches(text) or any(
                                    __import__("difflib").SequenceMatcher(None, text.casefold(), r["tweet_text"].casefold()).ratio() >= .88
                                    for r in accepted):
                                state["near_duplicate_outputs"] += 1
                            else:
                                serial = counts[batch_id] + len(accepted) + 1
                                role = assignment_role(assignment)
                                split = bank_data["split_of"][assignment["task_family_id"]] if role == "primaryEnglish" else "prompt_language_evaluation"
                                accepted.append({"tweet_id": f"V2-{batch_id}-{serial:02d}", "tweet_text": text,
                                                 "four_class_label": assignment["condition"],
                                                 "label4": bank.CLASSES.index(assignment["condition"]),
                                                 "binary_label": int(assignment["condition"] != "Original"),
                                                 "prompt_language": assignment["prompt_language"],
                                                 "output_language": "English",
                                                 "is_russian_prompt": int(assignment["prompt_language"] == "Russian"),
                                                 "prompt_id": assignment["prompt_id"],
                                                 "assignment_id": assignment["assignment_id"],
                                                 "task_family_id": assignment["task_family_id"],
                                                 "framing_id": template["framing_id"],
                                                 "topic_category": template["topic_category"],
                                                 "batch_id": batch_id, "dataset_role": role, "split": split,
                                                 "generation_model": MODEL, "generation_temperature": temperature,
                                                 "generation_seed": request_seed,
                                                 "generation_timestamp": datetime.now(timezone.utc).isoformat()})
                        if accepted:
                            instructions.qwen.append_rows(output_path(data_root, assignment), accepted)
                            for row in accepted:
                                counts[batch_id] += 1
                                existing_text.add(instructions.qwen.normalized(row["tweet_text"]))
                                near.add({"text": row["tweet_text"], "split": row["split"]})
                            bar.update(len(accepted))
                        pending_path.unlink(missing_ok=True)
                        state["accepted_tweets"] = sum(counts.values())
                        state["elapsed_seconds_this_run"] = time.monotonic() - started
                        json_write(progress_path, state)
                        log_event(log_path, batch_id, "batch_processed", accepted=len(accepted),
                                  remaining=job["target"] - counts[batch_id])
                        bar.set_postfix_str(f"ok={state['accepted_tweets']} api={state['api_requests']} "
                                            f"failed={state['failed_requests']} invalid={state['invalid_outputs']}")
            finally:
                bar.close()
            print(f"Saved {sum(counts.values())}/{target} V2 tweets; progress: {progress_path}")
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "status", "generate"])
    parser.add_argument("--dataset", choices=["all", "primary", "evaluation"], default="all")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=int, default=600)
    parser.add_argument("--max-attempts-per-batch", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > 20 or args.request_timeout < 1:
        parser.error("Batch size must be 1..20 and timeout positive")
    if args.smoke and args.dataset != "all":
        parser.error("Smoke generation requires --dataset all")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
