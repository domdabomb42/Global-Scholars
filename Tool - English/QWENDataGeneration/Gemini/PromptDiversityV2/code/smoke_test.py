"""Offline checks for master-bank selection, prompt fidelity, and finalization."""
from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import generate as gemini


def main():
    workbook = gemini.bank.load_bank(42)
    class_data = gemini.qwen_v2.load_instructions()
    assignments = gemini.selected_assignments(workbook, False, 42)
    assert len(assignments) == 1000
    assert Counter(row["condition"] for row in assignments) == {cls: 250 for cls in gemini.CLASSES}
    assert {int(row["task_family_id"].split("-")[1]) for row in assignments} == set(range(26, 51))
    for assignment in assignments:
        template = workbook["templates"][assignment["prompt_id"]]
        prompt = gemini.qwen_v2.prompt_for(assignment, template, class_data, 4)
        assert template["prompt_template"] in prompt and "tweets" in prompt
    assert gemini.parse_response(SimpleNamespace(parsed={"tweets": ["one", "two"]}, text=None), 2) == ["one", "two"]
    try:
        gemini.parse_response(SimpleNamespace(parsed={"tweets": ["one"]}, text=None), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed Gemini response was accepted")

    smoke = gemini.selected_assignments(workbook, True, 42)
    args = SimpleNamespace(model="gemini-3.5-flash-lite", seed=42, smoke=True, tweets_per_template=4)
    with tempfile.TemporaryDirectory(prefix="gemini-v2-smoke-") as folder:
        root = Path(folder)
        plan = gemini.plan_for(args, workbook, smoke, class_data, root)
        assert gemini.plan_for(args, workbook, smoke, class_data, root) == plan
        for number, assignment in enumerate(smoke):
            template = workbook["templates"][assignment["prompt_id"]]
            row = {"tweet_id": f"SMOKE-{number}",
                   "text": f"This is a distinct English tweet about local community news item {number} today.",
                   "assignment_id": assignment["assignment_id"],
                   "prompt_id": assignment["prompt_id"],
                   "task_family_id": template["task_family_id"],
                   "class": assignment["condition"],
                   "prompt_language": assignment["prompt_language"],
                   "output_language": "English", "split": "test"}
            gemini.instructions.qwen.append_rows(root / assignment["condition"] / "tweets.jsonl", [row])
        gemini.finalize(root, workbook, plan)
        # The external comparison must prefer a completed master-bank split.
        evaluation_dir = gemini.ROOT.parents[2] / "ModelCode" / "PromptDiversityV2" / "evaluationCode"
        sys.path.insert(0, str(evaluation_dir))
        try:
            import evaluate_external_llms as external
        except ModuleNotFoundError as exc:
            if exc.name != "train_evaluate":
                raise
            print("Skipping legacy evaluator integration: BERTweetBinaryQWEN/code is absent")
        else:
            v2_data = root / "v2_data"
            path = v2_data / "splits" / "test.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as stream:
                for class_index, cls in enumerate(gemini.CLASSES):
                    for index in range(1000):
                        stream.write(json.dumps({"tweet_id": f"READER-{cls}-{index}",
                                                 "text": f"An English test tweet number {index} about local news.",
                                                 "class": cls, "label4": class_index,
                                                 "split": "test", "generation_batch_id": f"B-{index}",
                                                 "task_family_id": f"TF-{26 + index % 25:03d}"}) + "\n")
            external.GEMINI_V2_ROOT = v2_data
            selected, selected_path = external.gemini_frame()
            assert selected_path == path and len(selected) == 4000
    print("PASS: 1,000 held-out assignments, exact workbook prompts, schema checks, and four-class finalization")


if __name__ == "__main__":
    main()
