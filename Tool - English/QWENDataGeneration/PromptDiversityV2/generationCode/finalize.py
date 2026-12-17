"""Verify V2 generation and publish isolated Parquet splits."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

import bank
import instructions
import run


def check_rows(root, smoke=False):
    source = root / ("smokeTestsCanonical" if smoke else "data")
    rows = run.load_existing(source)
    if not rows:
        raise RuntimeError("No generated V2 rows")
    by_id = {row["tweet_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise RuntimeError("Duplicate tweet IDs")
    text_keys = [instructions.qwen.normalized(row["tweet_text"]) for row in rows]
    if len(set(text_keys)) != len(rows):
        raise RuntimeError("Exact duplicate tweet text")
    plan_path = source / "generation_plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"Generation plan missing: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bank_data = bank.load_bank(int(plan["seed"]))
    if plan["workbook_sha256"] != bank_data["workbook_sha256"]:
        raise RuntimeError("Workbook differs from the saved generation plan")
    by_assignment = {row["assignment_id"]: row for row in bank_data["assignments"]}
    counts = Counter()
    for row in rows:
        assignment = by_assignment.get(row["assignment_id"])
        if assignment is None:
            raise RuntimeError(f"Unknown assignment: {row['assignment_id']}")
        template = bank_data["templates"][assignment["prompt_id"]]
        if (row["prompt_id"] != assignment["prompt_id"] or row["task_family_id"] != template["task_family_id"]
                or row["framing_id"] != template["framing_id"]
                or row["prompt_language"] != assignment["prompt_language"]
                or row["output_language"] != "English"
                or row["is_russian_prompt"] != int(row["prompt_language"] == "Russian")
                or row["generation_model"] != instructions.MODEL
                or row["binary_label"] != int(row["four_class_label"] != "Original")
                or row["label4"] != bank.CLASSES.index(row["four_class_label"])):
            raise RuntimeError(f"Metadata conflicts with workbook: {row['tweet_id']}")
        if not run.english_tweet(row["tweet_text"]):
            raise RuntimeError(f"Non-English or invalid tweet: {row['tweet_id']}")
        if (row["dataset_role"] == "primaryEnglish") != (assignment["dataset_role"] == bank.PRIMARY):
            raise RuntimeError(f"Dataset role mismatch: {row['tweet_id']}")
        family = int(row["task_family_id"].split("-")[1])
        if (row["dataset_role"] == "primaryEnglish" and not 1 <= family <= 25) or (
                row["dataset_role"] != "primaryEnglish" and not 26 <= family <= 50):
            raise RuntimeError(f"Family leakage: {row['tweet_id']}")
        counts[row["assignment_id"]] += 1
    if not smoke:
        expected = {assignment["assignment_id"]: assignment["target_tweets_per_assignment"]
                    for assignment in bank_data["assignments"]}
        if counts != expected or len(rows) != 28250:
            missing = sum(max(0, target - counts[identifier]) for identifier, target in expected.items())
            raise RuntimeError(f"Generation incomplete: {len(rows)}/28250 rows, {missing} missing")
    family_splits = {}
    index = instructions.qwen.NearIndex()
    cross_split_near = 0
    for row in rows:
        if row["dataset_role"] == "primaryEnglish":
            split = bank_data["split_of"][row["task_family_id"]]
            if row["split"] != split:
                raise RuntimeError(f"Primary split mismatch: {row['tweet_id']}")
            family_splits.setdefault(row["task_family_id"], set()).add(split)
        matches = index.near_matches(row["tweet_text"])
        cross_split_near += sum(other["split"] != row["split"] for _, other in matches)
        index.add({"text": row["tweet_text"], "split": row["split"]})
    if any(len(splits) != 1 for splits in family_splits.values()) or cross_split_near:
        raise RuntimeError(f"Task-family or near-duplicate split leakage: {cross_split_near} near pairs")
    report = {"rows": len(rows), "model": instructions.MODEL,
              "by_role": dict(Counter(row["dataset_role"] for row in rows)),
              "by_condition": dict(Counter(row["four_class_label"] for row in rows)),
              "by_prompt_language": dict(Counter(row["prompt_language"] for row in rows)),
              "exact_duplicates": 0, "cross_split_near_duplicates": 0,
              "primary_families": len(family_splits),
              "evaluation_families": len({row["task_family_id"] for row in rows
                                          if row["dataset_role"] != "primaryEnglish"})}
    instructions.qwen.write_json(root / "qualityReports" / ("smoke_quality.json" if smoke else "generation_quality.json"), report)
    if not smoke:
        primary = pd.DataFrame(row for row in rows if row["dataset_role"] == "primaryEnglish")
        evaluation = pd.DataFrame(row for row in rows if row["dataset_role"] != "primaryEnglish")
        split_root = root / "data" / "primaryEnglish" / "splits"
        split_root.mkdir(parents=True, exist_ok=True)
        for name in ("train", "validation", "test"):
            primary[primary.split == name].sort_values("tweet_id").to_parquet(
                split_root / f"{name}.parquet", compression="zstd", index=False)
        evaluation.sort_values("tweet_id").to_parquet(
            root / "data" / "promptLanguageEvaluation" / "evaluation.parquet",
            compression="zstd", index=False)
    print(f"Validated {len(rows)} English tweets; report: {root / 'qualityReports'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check_rows(bank.ROOT, smoke=args.smoke)


if __name__ == "__main__":
    main()
