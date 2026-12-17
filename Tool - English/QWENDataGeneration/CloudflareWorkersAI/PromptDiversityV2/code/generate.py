"""Resumable Cloudflare Workers AI generation from Spanish workbook assignments."""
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
DEFAULT_MODEL = "@cf/zai-org/glm-4.7-flash"


def data_root(smoke=False, language_eval=False):
    return ROOT / ("smokeTestsLanguageEvaluation" if smoke else "languageEvaluationData") if language_eval else ROOT / ("smokeTests" if smoke else "data")


def select_assignments(workbook, seed=42, smoke=False, language_eval=False):
    if language_eval:
        return language_evaluation.select_assignments(workbook, bank.PRIMARY, seed, smoke)
    wanted = {"Original": "English", "NoHide": "Russian", "Hide": "Russian", "HideSmart": "Russian"}
    rows = [row for row in workbook["assignments"]
            if row["dataset_role"] != bank.PRIMARY
            and row["prompt_language"] == wanted[row["condition"]]]
    if len(rows) != 1000 or Counter(row["condition"] for row in rows) != {cls: 250 for cls in CLASSES}:
        raise RuntimeError("Expected 250 Russian-section workbook assignments per class")
    if {int(row["task_family_id"].split("-")[1]) for row in rows} != set(range(26, 51)):
        raise RuntimeError("Cloudflare selection must use TF-026 through TF-050")
    if smoke:
        rows = [next(row for row in rows if row["condition"] == cls) for cls in CLASSES]
    random.Random(seed).shuffle(rows)
    return rows


def make_plan(args, workbook, assignments, root):
    if getattr(args, "language_eval", False):
        return language_evaluation.make_plan(args, workbook, assignments, root,
                                             "CloudflareWorkersAI", instructions.OUTPUT)
    plan = {"version": 1, "generator": "CloudflareWorkersAI", "model": args.model, "seed": args.seed,
            "tweets_per_assignment": 1 if args.smoke else args.tweets_per_assignment,
            "target_tweets": 4 if args.smoke else 1000 * args.tweets_per_assignment,
            "workbook_sha256": workbook["workbook_sha256"],
            "instructions_sha256": hashlib.sha256(instructions.OUTPUT.read_bytes()).hexdigest(),
            "task_families": "TF-026 through TF-050",
            "assignment_section": "Russian prompt-language evaluation plus Original English controls",
            "split_rule": "all held-out evaluation",
            "assignment_ids": [row["assignment_id"] for row in assignments]}
    path = root / "generation_plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Saved Cloudflare plan differs; use the original settings to resume")
    else:
        instructions.qwen.write_json(path, plan)
    return plan


def parse_tweets(content, count):
    parsed = json.loads(content or "")
    if not isinstance(parsed, dict) or set(parsed) != {"tweets"}:
        raise ValueError("Expected a JSON object containing only tweets")
    tweets = parsed["tweets"]
    if not isinstance(tweets, list) or len(tweets) != count or not all(isinstance(x, str) for x in tweets):
        raise ValueError(f"Expected exactly {count} tweet strings")
    return tweets


def read_state(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"requests_by_utc_day": {}, "successful_requests": 0, "failed_requests": 0,
            "invalid_tweets": 0, "duplicate_tweets": 0, "near_duplicate_tweets": 0,
            "quota_exhausted": False}


def save_state(path, state):
    instructions.qwen.write_json(path, state)


def finish(root, workbook, plan):
    if plan.get("mode") == "language-evaluation":
        return language_evaluation.finalize(root, workbook, plan, qwen_v2,
                                            instructions, "CloudflareWorkersAI")
    rows = qwen_v2.load_existing(root)
    expected = Counter({aid: plan["tweets_per_assignment"] for aid in plan["assignment_ids"]})
    if Counter(row["assignment_id"] for row in rows) != expected or len(rows) != plan["target_tweets"]:
        raise RuntimeError(f"Cloudflare generation incomplete: {len(rows)}/{plan['target_tweets']}")
    if Counter(row["class"] for row in rows) != {cls: plan["target_tweets"] // 4 for cls in CLASSES}:
        raise RuntimeError("Cloudflare class counts are unbalanced")
    if len({row["tweet_id"] for row in rows}) != len(rows) or len({instructions.qwen.normalized(row["text"]) for row in rows}) != len(rows):
        raise RuntimeError("Duplicate Cloudflare IDs or text")
    lookup = {row["assignment_id"]: row for row in workbook["assignments"]}
    for row in rows:
        assignment = lookup[row["assignment_id"]]
        template = workbook["templates"][assignment["prompt_id"]]
        if (row["generator"] != "CloudflareWorkersAI" or row["model"] != plan["model"]
                or row["class"] != assignment["condition"]
                or row["prompt_id"] != assignment["prompt_id"]
                or row["task_family_id"] != template["task_family_id"]
                or row["prompt_language"] != assignment["prompt_language"]
                or not 26 <= int(row["task_family_id"].split("-")[1]) <= 50
                or row["output_language"] != "English"
                or row["split"] != "test"
                or not qwen_v2.english_tweet(row["text"])):
            raise RuntimeError(f"Invalid saved Cloudflare record: {row['tweet_id']}")
    if plan["target_tweets"] == 4:
        print("Validated four isolated Cloudflare smoke tweets")
        return
    output_dir = root / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("test",):
        output = output_dir / f"{split}.jsonl"
        temporary = output.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            for row in sorted(rows, key=lambda x: x["tweet_id"]):
                if split == "all" or row["split"] == split:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(output)
    save_state(root / "quality_report.json", {"rows": len(rows),
        "classes": dict(Counter(row["class"] for row in rows)),
        "families": sorted({row["task_family_id"] for row in rows}),
        "workbook_sha256": plan["workbook_sha256"], "all_output_english": True,
        "duplicate_ids": 0, "duplicate_texts": 0})
    print(f"Saved {len(rows)} Cloudflare tweets: {output_dir}")


def generate(args, root, workbook, assignments, class_data, plan):
    key = os.environ.get("CLOUDFLARE_API_TOKEN") or key_store.read_key("cloudflare")
    if not key:
        raise RuntimeError("Cloudflare key missing from CLOUDFLARE_API_TOKEN and Tool - English/keys.txt")
    import requests
    client = requests.Session()
    client.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        account_id = args.account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        if not account_id:
            response = client.get("https://api.cloudflare.com/client/v4/accounts", timeout=30)
            if not response.ok:
                raise RuntimeError(f"Cloudflare account lookup failed with HTTP {response.status_code}; set CLOUDFLARE_ACCOUNT_ID")
            accounts = response.json().get("result", [])
            if len(accounts) != 1:
                raise RuntimeError(f"Cloudflare found {len(accounts)} accounts; set CLOUDFLARE_ACCOUNT_ID")
            account_id = accounts[0]["id"]
        if not all(char in "0123456789abcdefABCDEF" for char in account_id) or len(account_id) != 32:
            raise RuntimeError("Cloudflare account ID must be 32 hexadecimal characters")
        url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
        state_path = root / "progress.json"
        pending_path = root / "pending_response.json"
        state = read_state(state_path)
        state["quota_exhausted"] = False
        rows = qwen_v2.load_existing(root)
        counts = Counter(row["assignment_id"] for row in rows)
        if len({row["tweet_id"] for row in rows}) != len(rows):
            raise RuntimeError("Duplicate saved Cloudflare tweet IDs")
        seen = {instructions.qwen.normalized(row["text"]) for row in rows}
        near = instructions.qwen.NearIndex()
        for row in rows + language_evaluation.other_rows(root, qwen_v2):
            seen.add(instructions.qwen.normalized(row["text"]))
            near.add({"text": row["text"], "split": row["split"]})
        if pending_path.exists():
            pending_assignment = json.loads(pending_path.read_text(encoding="utf-8"))["assignment_id"]
            assignments.sort(key=lambda item: item["assignment_id"] != pending_assignment)
        started = time.monotonic()
        last_request = 0.0
        new_requests = 0
        exhausted = False
        bar = tqdm(total=plan["target_tweets"], initial=len(rows), desc="Cloudflare master bank", unit="tweet")
        try:
            for assignment in assignments:
                aid = assignment["assignment_id"]
                template = workbook["templates"][assignment["prompt_id"]]
                if pending_path.exists():
                    pending = json.loads(pending_path.read_text(encoding="utf-8"))
                    if pending["assignment_id"] == aid and counts[aid] >= pending["target"]:
                        pending_path.unlink()
                attempts = 0
                while counts[aid] < plan["tweets_per_assignment"]:
                    needed = plan["tweets_per_assignment"] - counts[aid]
                    pending = json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.exists() else None
                    if pending and pending["assignment_id"] != aid:
                        raise RuntimeError("Pending response belongs to another assignment")
                    if pending:
                        tweets = pending["tweets"]
                        model_version = pending["model_version"]
                        request_id = pending["request_id"]
                        request_seed = pending["request_seed"]
                    else:
                        attempts += 1
                        if attempts > args.max_attempts_per_assignment:
                            raise RuntimeError(f"Retry limit reached for {aid}; progress is saved")
                        if getattr(args, "max_new_requests", None) is not None and new_requests >= args.max_new_requests:
                            exhausted = True
                            break
                        today = datetime.now(timezone.utc).date().isoformat()
                        day_key = f"{today}:{args.model}"
                        used = state["requests_by_utc_day"].get(day_key, 0)
                        if not args.no_daily_cap and used >= args.max_requests_per_day:
                            exhausted = True
                            break
                        delay = 60 / args.requests_per_minute - (time.monotonic() - last_request)
                        if delay > 0:
                            time.sleep(delay)
                        state["requests_by_utc_day"][day_key] = used + 1
                        new_requests += 1
                        request_seed = args.seed + sum(state["requests_by_utc_day"].values())
                        request_id = f"cloudflare-v2-{today}-{used + 1:04d}"
                        save_state(state_path, state)  # Count ambiguous failures conservatively.
                        last_request = time.monotonic()
                        try:
                            response = client.post(url, json={"model": args.model,
                                "messages": [{"role": "user", "content": qwen_v2.prompt_for(
                                    assignment, template, class_data, needed)}],
                                "temperature": .8, "top_p": .9, "seed": request_seed,
                                "max_completion_tokens": max(1024, 240 * needed),
                                "chat_template_kwargs": {"enable_thinking": False},
                                "response_format": {"type": "json_object"}}, timeout=90)
                            if response.status_code == 429:
                                state["failed_requests"] += 1
                                save_state(state_path, state)
                                if attempts >= args.max_rate_retries:
                                    exhausted = True
                                    break
                                retry_after = response.headers.get("Retry-After", "")
                                try:
                                    delay = min(120, max(1, float(retry_after)))
                                except ValueError:
                                    delay = min(120, 2 ** min(attempts, 6))
                                time.sleep(delay)
                                continue
                            if response.status_code in (500, 502, 503, 504):
                                state["failed_requests"] += 1
                                save_state(state_path, state)
                                time.sleep(min(120, 2 ** min(attempts, 6)))
                                continue
                            if not response.ok:
                                raise RuntimeError(f"Cloudflare API error status {response.status_code}; progress saved")
                            body = response.json()
                            tweets = parse_tweets(body["choices"][0]["message"]["content"], needed)
                            model_version = str(body.get("model") or args.model)
                            state["successful_requests"] += 1
                        except requests.RequestException:
                            state["failed_requests"] += 1
                            save_state(state_path, state)
                            time.sleep(min(120, 2 ** min(attempts, 6)))
                            continue
                        except (ValueError, KeyError, IndexError, TypeError):
                            state["failed_requests"] += 1
                            save_state(state_path, state)
                            time.sleep(min(30, 2 ** min(attempts, 5)))
                            continue
                        save_state(pending_path, {"assignment_id": aid, "target": plan["tweets_per_assignment"],
                            "tweets": tweets, "model_version": model_version,
                            "request_id": request_id, "request_seed": request_seed})
                        save_state(state_path, state)
                    accepted = []
                    for tweet in tweets:
                        if counts[aid] + len(accepted) >= plan["tweets_per_assignment"]:
                            break
                        value = tweet.strip()
                        norm = instructions.qwen.normalized(value)
                        if not qwen_v2.english_tweet(value) or "\n" in value:
                            state["invalid_tweets"] += 1
                        elif norm in seen or norm in {instructions.qwen.normalized(row["text"]) for row in accepted}:
                            state["duplicate_tweets"] += 1
                        elif near.near_matches(value):
                            state["near_duplicate_tweets"] += 1
                        else:
                            serial = counts[aid] + len(accepted) + 1
                            accepted.append({"tweet_id": f"CFV2-{aid}-{serial:02d}", "text": value,
                                "class": assignment["condition"],
                                "label4": CLASSES.index(assignment["condition"]),
                                "label_binary": int(assignment["condition"] != "Original"),
                                "prompt_language": assignment["prompt_language"],
                                "output_language": "English",
                                "is_russian_prompt": int(assignment["prompt_language"] == "Russian"),
                                "prompt_id": assignment["prompt_id"], "assignment_id": aid,
                                "task_family_id": assignment["task_family_id"],
                                "framing_id": template["framing_id"],
                                "topic_category": template["topic_category"],
                                "topic_id": assignment["task_family_id"],
                                "topic": template["task_description"],
                                "template_id": assignment["prompt_id"], "batch_id": aid,
                                "generation_batch_id": request_id,
                                "split": "test",
                                "model": args.model, "model_version": model_version,
                                "generator": "CloudflareWorkersAI",
                                "provider": "Cloudflare Workers AI",
                                "generation_parameters": {"temperature": .8, "top_p": .9,
                                                          "seed": request_seed, "enable_thinking": False},
                                "generation_timestamp": datetime.now(timezone.utc).isoformat()})
                    if accepted:
                        instructions.qwen.append_rows(root / assignment["condition"] / "tweets.jsonl", accepted)
                        for row in accepted:
                            counts[aid] += 1
                            seen.add(instructions.qwen.normalized(row["text"]))
                            near.add({"text": row["text"], "split": row["split"]})
                        bar.update(len(accepted))
                    pending_path.unlink(missing_ok=True)
                    state["accepted_tweets"] = sum(counts.values())
                    state["elapsed_seconds_this_run"] = time.monotonic() - started
                    save_state(state_path, state)
                    bar.set_postfix_str(f"ok={state['accepted_tweets']} api={sum(state['requests_by_utc_day'].values())} "
                                        f"failed={state['failed_requests']} invalid={state['invalid_tweets']}")
                if exhausted:
                    break
        finally:
            bar.close()
        if exhausted:
            state["quota_exhausted"] = True
            save_state(state_path, state)
            reason = "API rate limit or quota" if args.no_daily_cap else "rate or daily cap"
            print(f"Cloudflare {reason} reached at {sum(counts.values())}/{plan['target_tweets']}; rerun to resume")
            return 2
        finish(root, workbook, plan)
        return 0
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("validate", "status", "generate", "finalize"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--account-id", help="Cloudflare account ID (or set CLOUDFLARE_ACCOUNT_ID)")
    parser.add_argument("--tweets-per-assignment", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--requests-per-minute", type=float, default=10)
    parser.add_argument("--max-requests-per-day", type=int, default=200)
    parser.add_argument("--no-daily-cap", action="store_true",
                        help="Continue until assignments finish or the API rate/quota limit stops requests")
    parser.add_argument("--max-rate-retries", type=int, default=3)
    parser.add_argument("--max-attempts-per-assignment", type=int, default=12)
    parser.add_argument("--max-new-requests", type=int, help="Limit new API calls in this invocation; useful for a small live test")
    parser.add_argument("--smoke", action="store_true", help="Four API requests into isolated smokeTests")
    parser.add_argument("--language-eval", action="store_true", help="Generate 100 tweets each for Spanish, Ukrainian, and Chinese prompt tests")
    args = parser.parse_args()
    if not 1 <= args.tweets_per_assignment <= 20 or args.requests_per_minute <= 0 or args.max_requests_per_day < 1 or (args.max_new_requests is not None and args.max_new_requests < 1):
        parser.error("Tweets per assignment must be 1..20; request limits must be positive")
    workbook = bank.load_bank(args.seed)
    class_data = qwen_v2.load_instructions()
    assignments = select_assignments(workbook, args.seed, args.smoke, args.language_eval)
    if args.action == "validate":
        checked = qwen_v2.validate_prompt_languages(workbook, class_data)
        target = len(assignments) if args.language_eval else (4 if args.smoke else 1000 * args.tweets_per_assignment)
        print(f"Master bank valid: {checked} prompt-language checks; {len(assignments)} Cloudflare assignments; "
              f"{target} tweets planned")
        return 0
    root = data_root(args.smoke, args.language_eval)
    if args.action == "status":
        rows = qwen_v2.load_existing(root)
        target = len(assignments) if args.language_eval else (4 if args.smoke else 1000 * args.tweets_per_assignment)
        print(f"Cloudflare V2: {len(rows)}/{target}; "
              f"classes={dict(Counter(row['class'] for row in rows))}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    plan = make_plan(args, workbook, assignments, root)
    if args.action == "finalize":
        finish(root, workbook, plan)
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
            raise RuntimeError("Another Cloudflare generation process is running") from exc
        try:
            return generate(args, root, workbook, assignments, class_data, plan)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == "__main__":
    sys.exit(main())
