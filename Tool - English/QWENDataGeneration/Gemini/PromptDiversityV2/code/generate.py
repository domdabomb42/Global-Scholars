"""Generate held-out English Gemini tweets from the Qwen V2 master workbook."""
from __future__ import annotations

import argparse
import hashlib
import json
import msvcrt
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QROOT = ROOT.parents[1] / "PromptDiversityV2"
sys.path.insert(0, str(QROOT / "generationCode"))
sys.path.insert(0, str(ROOT.parents[1]))
import key_store  # noqa: E402
import language_evaluation  # noqa: E402
import bank  # noqa: E402
import instructions  # noqa: E402
import run as qwen_v2  # noqa: E402

CLASSES = bank.CLASSES
FREE_MODELS = {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}


def root_for(smoke, language_eval=False):
    return ROOT / ("smokeTestsLanguageEvaluation" if smoke else "languageEvaluationData") if language_eval else ROOT / ("smokeTests" if smoke else "data")


def selected_assignments(workbook, smoke, seed, language_eval=False):
    if language_eval:
        return language_evaluation.select_assignments(workbook, bank.PRIMARY, seed, smoke)
    wanted = {"Original": "English", "NoHide": "Russian", "Hide": "Russian", "HideSmart": "Russian"}
    assignments = [row for row in workbook["assignments"]
                   if row["dataset_role"] != bank.PRIMARY
                   and row["prompt_language"] == wanted.get(row["condition"])]
    if len(assignments) != 1000 or Counter(row["condition"] for row in assignments) != {cls: 250 for cls in CLASSES}:
        raise RuntimeError("Expected 250 held-out master-bank assignments per class")
    if smoke:
        assignments = [next(row for row in assignments if row["condition"] == cls) for cls in CLASSES]
    random.Random(seed).shuffle(assignments)
    return assignments


def plan_for(args, workbook, assignments, class_data, root):
    if getattr(args, "language_eval", False):
        return language_evaluation.make_plan(args, workbook, assignments, root,
                                             "Gemini", instructions.OUTPUT)
    path = root / "generation_plan.json"
    plan = {"plan_version": 1, "generator": "Gemini", "model": args.model, "seed": args.seed,
            "tweets_per_template": 1 if args.smoke else args.tweets_per_template,
            "target_tweets": 4 if args.smoke else 1000 * args.tweets_per_template,
            "workbook_path": str(bank.WORKBOOK), "workbook_sha256": workbook["workbook_sha256"],
            "class_instructions_sha256": hashlib.sha256(instructions.OUTPUT.read_bytes()).hexdigest(),
            "task_families": "TF-026 through TF-050 only",
            "assignment_ids": [row["assignment_id"] for row in assignments]}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Saved Gemini V2 plan differs; use the same settings to resume")
    else:
        instructions.qwen.write_json(path, plan)
    return plan


def parse_response(response, count):
    parsed = getattr(response, "parsed", None)
    if not isinstance(parsed, dict):
        parsed = json.loads(response.text or "")
    if not isinstance(parsed, dict) or set(parsed) != {"tweets"}:
        raise ValueError("Gemini did not return a tweets JSON object")
    values = parsed["tweets"]
    if not isinstance(values, list) or len(values) != count or not all(isinstance(value, str) for value in values):
        raise ValueError(f"Gemini did not return exactly {count} tweet strings")
    return values


def response_schema(count):
    return {"type": "object", "properties": {"tweets": {"type": "array",
            "items": {"type": "string"}, "minItems": count, "maxItems": count}},
            "required": ["tweets"], "additionalProperties": False}


def state_now(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"requests_by_utc_day": {}, "successful_requests": 0, "failed_requests": 0,
            "invalid_tweets": 0, "duplicate_tweets": 0, "near_duplicate_tweets": 0,
            "quota_exhausted": False}


def save_state(path, state):
    instructions.qwen.write_json(path, state)


def request_count_today(state, model):
    today = datetime.now(timezone.utc).date().isoformat()
    return today, f"{today}:{model}", state["requests_by_utc_day"].get(f"{today}:{model}", 0)


def finalize(root, workbook, plan):
    if plan.get("mode") == "language-evaluation":
        return language_evaluation.finalize(root, workbook, plan, qwen_v2,
                                            instructions, "Gemini")
    rows = qwen_v2.load_existing(root)
    expected = Counter({assignment_id: plan["tweets_per_template"] for assignment_id in plan["assignment_ids"]})
    actual = Counter(row["assignment_id"] for row in rows)
    if actual != expected or len(rows) != plan["target_tweets"]:
        raise RuntimeError(f"Gemini V2 generation incomplete: {len(rows)}/{plan['target_tweets']}")
    if Counter(row["class"] for row in rows) != {cls: plan["target_tweets"] // 4 for cls in CLASSES}:
        raise RuntimeError("Gemini V2 class counts are unbalanced")
    if len({row["tweet_id"] for row in rows}) != len(rows) or len({instructions.qwen.normalized(row["text"]) for row in rows}) != len(rows):
        raise RuntimeError("Duplicate Gemini V2 IDs or tweet text")
    assignment_by_id = {row["assignment_id"]: row for row in workbook["assignments"]}
    for row in rows:
        assignment = assignment_by_id[row["assignment_id"]]
        template = workbook["templates"][assignment["prompt_id"]]
        if (row["prompt_id"] != assignment["prompt_id"] or row["task_family_id"] != template["task_family_id"]
                or row["class"] != assignment["condition"] or row["prompt_language"] != assignment["prompt_language"]
                or row["split"] != "test" or row["output_language"] != "English"
                or not 26 <= int(row["task_family_id"].split("-")[1]) <= 50
                or not qwen_v2.english_tweet(row["text"])):
            raise RuntimeError(f"Invalid Gemini V2 record: {row['tweet_id']}")
    if plan["target_tweets"] == 4:
        print("Validated four isolated Gemini V2 smoke tweets")
        return
    output = root / "splits" / "test.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in sorted(rows, key=lambda item: item["tweet_id"]):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    save_state(root / "quality_report.json", {"rows": len(rows), "classes": dict(Counter(row["class"] for row in rows)),
                                              "families": sorted({row["task_family_id"] for row in rows}),
                                              "workbook_sha256": plan["workbook_sha256"],
                                              "all_output_english": True, "duplicate_ids": 0,
                                              "duplicate_texts": 0})
    print(f"Validated {len(rows)} Gemini V2 English tweets: {output}")


def generate(args, root, workbook, assignments, class_data, plan):
    if not args.free_tier_confirmed:
        raise RuntimeError("Confirm this API project is free-tier with billing disabled, then add --free-tier-confirmed")
    key = os.environ.get("GEMINI_API_KEY") or key_store.read_key("gemini")
    if not key:
        raise RuntimeError("Gemini key missing from GEMINI_API_KEY and Tool - English/keys.txt")
    if args.model not in FREE_MODELS:
        raise RuntimeError(f"Model is outside the free-tier allowlist: {args.model}")
    from google import genai
    from google.genai import errors, types
    client = genai.Client(api_key=key)
    try:
        try:
            available = {str(item.name).removeprefix("models/") for item in client.models.list()}
        except errors.APIError as exc:
            raise RuntimeError(f"Gemini model discovery failed with API status {getattr(exc, 'code', 'unknown')}") from None
        if args.model not in available:
            raise RuntimeError(f"Model {args.model} is unavailable to this API project")
        progress_path = root / "progress.json"
        pending_path = root / "pending_response.json"
        state = state_now(progress_path)
        state["quota_exhausted"] = False
        rows = qwen_v2.load_existing(root)
        counts = Counter(row["assignment_id"] for row in rows)
        if len({row["tweet_id"] for row in rows}) != len(rows):
            raise RuntimeError("Saved Gemini V2 tweet IDs are duplicated")
        seen = {instructions.qwen.normalized(row["text"]) for row in rows}
        near = instructions.qwen.NearIndex()
        for row in rows + language_evaluation.other_rows(root, qwen_v2):
            seen.add(instructions.qwen.normalized(row["text"]))
            near.add({"text": row["text"], "split": "test"})
        if pending_path.exists():
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            assignments.sort(key=lambda item: item["assignment_id"] != pending["assignment_id"])
        started = time.monotonic()
        last_request_at = 0.0
        exhausted = False
        bar = tqdm(total=plan["target_tweets"], initial=len(rows), desc="Gemini master bank", unit="tweet")
        try:
            for assignment in assignments:
                assignment_id = assignment["assignment_id"]
                template = workbook["templates"][assignment["prompt_id"]]
                if pending_path.exists():
                    saved = json.loads(pending_path.read_text(encoding="utf-8"))
                    if saved["assignment_id"] == assignment_id and counts[assignment_id] >= plan["tweets_per_template"]:
                        pending_path.unlink()
                attempts = 0
                while counts[assignment_id] < plan["tweets_per_template"]:
                    needed = plan["tweets_per_template"] - counts[assignment_id]
                    pending = json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.exists() else None
                    if pending and pending["assignment_id"] == assignment_id and counts[assignment_id] >= pending["target"]:
                        pending_path.unlink()
                        pending = None
                    if pending and pending["assignment_id"] != assignment_id:
                        raise RuntimeError("Pending response belongs to another assignment")
                    if pending:
                        generated = pending["tweets"]
                        version = pending["model_version"]
                        request_id = pending["request_id"]
                        request_seed = pending["request_seed"]
                    else:
                        attempts += 1
                        if attempts > args.max_attempts_per_assignment:
                            raise RuntimeError(f"Retry limit reached for {assignment_id}; progress saved")
                        today, day_key, used = request_count_today(state, args.model)
                        if not args.no_daily_cap and used >= args.max_requests_per_day:
                            exhausted = True
                            break
                        delay = 60 / args.requests_per_minute - (time.monotonic() - last_request_at)
                        if delay > 0:
                            time.sleep(delay)
                        state["requests_by_utc_day"][day_key] = used + 1
                        request_seed = args.seed + sum(state["requests_by_utc_day"].values())
                        request_id = f"gemini-v2-{today}-{used + 1:04d}"
                        save_state(progress_path, state)  # Count ambiguous failures conservatively.
                        last_request_at = time.monotonic()
                        try:
                            response = client.models.generate_content(
                                model=args.model,
                                contents=qwen_v2.prompt_for(assignment, template, class_data, needed),
                                config=types.GenerateContentConfig(
                                    temperature=.8, top_p=.9, seed=request_seed,
                                    max_output_tokens=max(1024, 180 * needed),
                                    response_mime_type="application/json",
                                    response_json_schema=response_schema(needed)))
                            generated = parse_response(response, needed)
                            state["successful_requests"] += 1
                        except errors.APIError as exc:
                            state["failed_requests"] += 1
                            code = getattr(exc, "code", None)
                            message = str(exc).lower()
                            save_state(progress_path, state)
                            if code == 429 and (any(word in message for word in ("per day", "per_day", "daily", "quota exhausted"))
                                                or attempts >= args.max_rate_retries):
                                exhausted = True
                                break
                            if code not in (429, 500, 502, 503, 504):
                                raise RuntimeError(f"Gemini API error status {code}; stopped") from None
                            time.sleep(min(120, 2 ** min(attempts, 6)))
                            continue
                        except (ValueError, json.JSONDecodeError):
                            state["failed_requests"] += 1
                            save_state(progress_path, state)
                            time.sleep(min(30, 2 ** min(attempts, 5)))
                            continue
                        version = str(getattr(response, "model_version", None) or args.model)
                        save_state(pending_path, {"assignment_id": assignment_id, "target": plan["tweets_per_template"],
                                                  "tweets": generated, "model_version": version,
                                                  "request_id": request_id, "request_seed": request_seed})
                        save_state(progress_path, state)
                    accepted = []
                    for tweet in generated:
                        if counts[assignment_id] + len(accepted) >= plan["tweets_per_template"]:
                            break
                        value = tweet.strip()
                        normalized = instructions.qwen.normalized(value)
                        if not qwen_v2.english_tweet(value) or "\n" in value:
                            state["invalid_tweets"] += 1
                        elif normalized in seen or normalized in {instructions.qwen.normalized(row["text"]) for row in accepted}:
                            state["duplicate_tweets"] += 1
                        elif near.near_matches(value):
                            state["near_duplicate_tweets"] += 1
                        else:
                            serial = counts[assignment_id] + len(accepted) + 1
                            accepted.append({"tweet_id": f"GEMV2-{assignment_id}-{serial:02d}", "text": value,
                                             "class": assignment["condition"],
                                             "label4": CLASSES.index(assignment["condition"]),
                                             "label_binary": int(assignment["condition"] != "Original"),
                                             "prompt_language": assignment["prompt_language"],
                                             "output_language": "English", "is_russian_prompt": int(assignment["prompt_language"] == "Russian"),
                                             "prompt_id": assignment["prompt_id"], "assignment_id": assignment_id,
                                             "task_family_id": assignment["task_family_id"],
                                             "framing_id": template["framing_id"], "topic_category": template["topic_category"],
                                             "topic_id": assignment["task_family_id"], "topic": template["task_description"],
                                             "template_id": assignment["prompt_id"], "batch_id": assignment_id,
                                             "generation_batch_id": request_id, "split": "test",
                                             "model": args.model, "model_version": version, "generator": "Gemini",
                                             "generation_parameters": {"temperature": .8, "top_p": .9, "seed": request_seed},
                                             "generation_timestamp": datetime.now(timezone.utc).isoformat()})
                    if accepted:
                        instructions.qwen.append_rows(root / assignment["condition"] / "tweets.jsonl", accepted)
                        for row in accepted:
                            counts[assignment_id] += 1
                            seen.add(instructions.qwen.normalized(row["text"]))
                            near.add({"text": row["text"], "split": "test"})
                        bar.update(len(accepted))
                    pending_path.unlink(missing_ok=True)
                    state["accepted_tweets"] = sum(counts.values())
                    state["elapsed_seconds_this_run"] = time.monotonic() - started
                    save_state(progress_path, state)
                    bar.set_postfix_str(f"ok={state['accepted_tweets']} api={sum(state['requests_by_utc_day'].values())} "
                                        f"failed={state['failed_requests']} invalid={state['invalid_tweets']}")
                if exhausted:
                    break
        finally:
            bar.close()
        if exhausted:
            state["quota_exhausted"] = True
            save_state(progress_path, state)
            print(f"Free-tier cap reached at {sum(counts.values())}/{plan['target_tweets']}; rerun this command after quota resets")
            return 2
        finalize(root, workbook, plan)
        return 0
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "status", "generate", "finalize"))
    parser.add_argument("--model", default="gemini-3.5-flash-lite", choices=sorted(FREE_MODELS))
    parser.add_argument("--tweets-per-template", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--requests-per-minute", type=float, default=5)
    parser.add_argument("--max-requests-per-day", type=int, default=200)
    parser.add_argument("--no-daily-cap", action="store_true",
                        help="Continue until assignments finish or the API rate/quota limit stops requests")
    parser.add_argument("--max-rate-retries", type=int, default=3)
    parser.add_argument("--max-attempts-per-assignment", type=int, default=12)
    parser.add_argument("--free-tier-confirmed", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Four real requests in isolated smokeTests")
    parser.add_argument("--language-eval", action="store_true", help="Generate 100 tweets each for Spanish, Ukrainian, and Chinese prompt tests")
    args = parser.parse_args()
    if args.tweets_per_template < 1 or args.tweets_per_template > 20 or args.requests_per_minute <= 0 or args.max_requests_per_day < 1:
        parser.error("Tweets per template must be 1..20; request limits must be positive")
    workbook = bank.load_bank(args.seed)
    class_data = qwen_v2.load_instructions()
    assignments = selected_assignments(workbook, args.smoke, args.seed, args.language_eval)
    if args.action == "validate":
        checked = qwen_v2.validate_prompt_languages(workbook, class_data)
        target = len(assignments) if args.language_eval else (4 if args.smoke else 1000 * args.tweets_per_template)
        print(f"Master bank valid: {checked} prompt-language checks; {len(assignments)} assignments; "
              f"{target} English tweets planned")
        return 0
    root = root_for(args.smoke, args.language_eval)
    if args.action == "status":
        rows = qwen_v2.load_existing(root)
        target = len(assignments) if args.language_eval else (4 if args.smoke else 1000 * args.tweets_per_template)
        print(f"Gemini V2: {len(rows)}/{target} tweets; "
              f"classes={dict(Counter(row['class'] for row in rows))}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    plan = plan_for(args, workbook, assignments, class_data, root)
    if args.action == "finalize":
        finalize(root, workbook, plan)
        return 0
    with (root / "generation.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another Gemini V2 generation process is running") from exc
        try:
            return generate(args, root, workbook, assignments, class_data, plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    sys.exit(main())
