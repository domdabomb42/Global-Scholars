"""Offline checks for workbook selection, response parsing, and finalization."""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import generate as groq_v2


def main():
    workbook = groq_v2.bank.load_bank(42)
    class_data = groq_v2.qwen_v2.load_instructions()
    assignments = groq_v2.select_assignments(workbook, 42)
    assert len(assignments) == 1000
    assert Counter(row["condition"] for row in assignments) == {cls: 250 for cls in groq_v2.CLASSES}
    assert {int(row["task_family_id"].split("-")[1]) for row in assignments} == set(range(1, 26))
    for assignment in assignments:
        template = workbook["templates"][assignment["prompt_id"]]
        prompt = groq_v2.qwen_v2.prompt_for(assignment, template, class_data, 4)
        assert template["prompt_template"] in prompt and "tweets" in prompt
    assert groq_v2.parse_tweets('{"tweets":["first","second"]}', 2) == ["first", "second"]
    try:
        groq_v2.parse_tweets('{"tweets":["first"]}', 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed response was accepted")
    smoke = groq_v2.select_assignments(workbook, 42, smoke=True)
    args = SimpleNamespace(model=groq_v2.DEFAULT_MODEL, seed=42, smoke=True, tweets_per_assignment=4)
    with tempfile.TemporaryDirectory(prefix="groq-v2-test-") as folder:
        root = Path(folder)
        plan = groq_v2.make_plan(args, workbook, smoke, root)
        assert groq_v2.make_plan(args, workbook, smoke, root) == plan
        for index, assignment in enumerate(smoke):
            template = workbook["templates"][assignment["prompt_id"]]
            row = {"tweet_id": f"SMOKE-{index}",
                   "text": f"A distinct English tweet about the neighborhood meeting today, number {index}.",
                   "assignment_id": assignment["assignment_id"],
                   "prompt_id": assignment["prompt_id"],
                   "task_family_id": assignment["task_family_id"],
                   "class": assignment["condition"],
                   "prompt_language": assignment["prompt_language"],
                   "output_language": "English", "split": workbook["split_of"][assignment["task_family_id"]],
                   "model": args.model, "generator": "Groq"}
            groq_v2.instructions.qwen.append_rows(root / assignment["condition"] / "tweets.jsonl", [row])
        groq_v2.finish(root, workbook, plan)
    print("PASS: 1,000 non-Gemini master-bank assignments and four-class Groq finalization")


if __name__ == "__main__":
    main()
