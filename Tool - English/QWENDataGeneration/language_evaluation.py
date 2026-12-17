"""Shared 300-tweet prompt-language evaluation design for API generators."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

LANGUAGES = ("Spanish", "Ukrainian", "Chinese")
CLASSES = ("NoHide", "Hide", "HideSmart")


def select_assignments(workbook, primary_role, seed=42, smoke=False):
    """Draw 100 tweets per language and 100 per condition across languages."""
    rng = random.Random(seed)
    selected = []
    for language_index, language in enumerate(LANGUAGES):
        for condition_index, condition in enumerate(CLASSES):
            pool = [row for row in workbook["assignments"]
                    if row["dataset_role"] != primary_role
                    and row["condition"] == condition
                    and row["prompt_language"] == language]
            if len(pool) != 250:
                raise RuntimeError(f"Expected 250 workbook assignments for {language}/{condition}")
            rng.shuffle(pool)
            selected.extend(pool[:34 if language_index == condition_index else 33])
    if smoke:
        selected = [next(row for row in selected if row["prompt_language"] == language)
                    for language in LANGUAGES]
    rng.shuffle(selected)
    if len(selected) != (3 if smoke else 300):
        raise RuntimeError("Language evaluation assignment count differs")
    return selected


def make_plan(args, workbook, assignments, root, generator, instructions_path):
    plan = {"version": 2, "mode": "language-evaluation", "generator": generator,
            "model": args.model, "seed": args.seed, "tweets_per_assignment": 1,
            "tweets_per_template": 1, "target_tweets": len(assignments),
            "output_language": "English", "prompt_languages": list(LANGUAGES),
            "workbook_sha256": workbook["workbook_sha256"],
            "instructions_sha256": hashlib.sha256(instructions_path.read_bytes()).hexdigest(),
            "assignment_ids": [row["assignment_id"] for row in assignments]}
    path = root / "generation_plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Saved language-evaluation plan differs; use the original settings to resume")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def finalize(root, workbook, plan, qwen_v2, instructions, generator):
    rows = qwen_v2.load_existing(root)
    expected = Counter(plan["assignment_ids"])
    if len(rows) != plan["target_tweets"] or Counter(row["assignment_id"] for row in rows) != expected:
        raise RuntimeError(f"{generator} language evaluation incomplete: {len(rows)}/{plan['target_tweets']}")
    assignment_by_id = {row["assignment_id"]: row for row in workbook["assignments"]}
    for row in rows:
        assignment = assignment_by_id[row["assignment_id"]]
        if (row["generator"] != generator or row["model"] != plan["model"]
                or row["class"] != assignment["condition"]
                or row["prompt_id"] != assignment["prompt_id"]
                or row["prompt_language"] != assignment["prompt_language"]
                or row["task_family_id"] != assignment["task_family_id"]
                or row["prompt_language"] not in LANGUAGES
                or row["class"] not in CLASSES
                or row["output_language"] != "English" or row["split"] != "test"
                or not qwen_v2.english_tweet(row["text"])):
            raise RuntimeError(f"Invalid language-evaluation row: {row['tweet_id']}")
    if len({row["tweet_id"] for row in rows}) != len(rows) or len({instructions.qwen.normalized(row["text"]) for row in rows}) != len(rows):
        raise RuntimeError("Duplicate IDs or text in language-evaluation set")
    if plan["target_tweets"] == 3:
        print(f"Validated three isolated {generator} language-evaluation smoke tweets")
        return
    counts = Counter((row["prompt_language"], row["class"]) for row in rows)
    expected_counts = {(language, condition): 34 if language_index == condition_index else 33
                       for language_index, language in enumerate(LANGUAGES)
                       for condition_index, condition in enumerate(CLASSES)}
    if counts != expected_counts:
        raise RuntimeError("Language-evaluation cell counts are unbalanced")
    output = root / "splits" / "test.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in sorted(rows, key=lambda item: item["tweet_id"]):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    (root / "quality_report.json").write_text(json.dumps({"rows": len(rows),
        "prompt_language_counts": dict(Counter(row["prompt_language"] for row in rows)),
        "class_counts": dict(Counter(row["class"] for row in rows)),
        "workbook_sha256": plan["workbook_sha256"], "duplicate_ids": 0,
        "duplicate_texts": 0}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} {generator} language-evaluation tweets: {output}")


def other_rows(root, qwen_v2):
    """Read the other stage's accepted records to avoid cross-stage duplicate text."""
    other = root.parent / "data" if root.name == "languageEvaluationData" else root.parent / "languageEvaluationData"
    return qwen_v2.load_existing(other)


def combine(provider_root, qwen_v2, instructions, groq=False):
    base = provider_root / "data" / "splits" / ("all.jsonl" if groq else "test.jsonl")
    extra = provider_root / "languageEvaluationData" / "splits" / "test.jsonl"
    if not base.exists() or not extra.exists():
        return False
    rows = [json.loads(line) for path in (base, extra)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 4300 or len({row["tweet_id"] for row in rows}) != 4300:
        raise RuntimeError(f"Invalid 4,300-tweet combined dataset for {provider_root.name}")
    if len({instructions.qwen.normalized(row["text"]) for row in rows}) != 4300:
        raise RuntimeError(f"Duplicate text across core and language evaluation for {provider_root.name}")
    output = provider_root / "data" / "splits" / "all_4300.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in sorted(rows, key=lambda item: item["tweet_id"]):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    return True
