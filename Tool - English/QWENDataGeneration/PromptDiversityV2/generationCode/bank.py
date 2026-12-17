"""Read and validate the authoritative prompt-diversity workbook."""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "QWEN_Prompt_Diversity_Master_Bank.xlsx"
SHEETS = {"README", "Prompt_Templates", "Prompt_Frames", "Generation_Assignments",
          "Experiment_Plan", "Class_Instructions"}
CLASSES = ("Original", "NoHide", "Hide", "HideSmart")
LANGUAGES = ("English", "Russian", "Spanish", "Ukrainian", "Chinese")
PRIMARY = "Primary English training"
EVALUATION = "Separate prompt-language evaluation"
CONTROL = "Separate prompt-language evaluation control"


def rows_as_dict(header, records):
    return [dict(zip(header, record)) for record in records]


def load_bank(seed=42):
    if not WORKBOOK.exists():
        raise FileNotFoundError(WORKBOOK)
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        if set(book.sheetnames) != SHEETS:
            raise ValueError(f"Workbook sheets differ: {book.sheetnames}")
        all_rows = {name: list(book[name].iter_rows(values_only=True)) for name in book.sheetnames}
    finally:
        book.close()
    templates = rows_as_dict(*[all_rows["Prompt_Templates"][0], all_rows["Prompt_Templates"][1:]])
    frames = rows_as_dict(*[all_rows["Prompt_Frames"][0], all_rows["Prompt_Frames"][1:]])
    assignments = rows_as_dict(*[all_rows["Generation_Assignments"][0], all_rows["Generation_Assignments"][1:]])
    if len(templates) != 2500 or len(frames) != 50 or len(assignments) != 4250:
        raise ValueError("Workbook template, frame, or assignment count differs from 2500/50/4250")
    by_prompt = {row["prompt_id"]: row for row in templates}
    if len(by_prompt) != len(templates) or len({row["assignment_id"] for row in assignments}) != len(assignments):
        raise ValueError("Duplicate prompt or assignment IDs")
    expected_families = {f"TF-{i:03d}" for i in range(1, 51)}
    combinations = Counter((row["task_family_id"], row["framing_id"], row["prompt_language"])
                           for row in templates)
    if (set(combinations) != {(family, f"F-{frame:02d}", language)
                             for family in expected_families for frame in range(1, 11)
                             for language in LANGUAGES} or set(combinations.values()) != {1}):
        raise ValueError("Prompt bank lacks a unique family/frame/language combination")
    if (len({(row["framing_id"], row["prompt_language"]) for row in frames}) != 50
            or {row["Condition"] for row in rows_as_dict(*[all_rows["Class_Instructions"][0],
                                                             all_rows["Class_Instructions"][1:]])
                if row["Condition"] in CLASSES} != set(CLASSES)):
        raise ValueError("Prompt-frame or class-instruction reference is incomplete")
    if any(row["output_language"] != "English" or not row["prompt_template"]
           or row["class_wrapper_placeholder"] != "{EXISTING_CLASS_INSTRUCTION}"
           for row in templates):
        raise ValueError("Prompt template output language or placeholder differs")
    if len({(row["dataset_role"], row["condition"], row["prompt_id"]) for row in assignments}) != 4250:
        raise ValueError("Duplicate role/condition/prompt assignment")
    targets = Counter()
    for row in assignments:
        template = by_prompt.get(row["prompt_id"])
        if (template is None or row["task_family_id"] != template["task_family_id"]
                or row["prompt_language"] != template["prompt_language"]
                or row["output_language"] != "English"
                or row["condition"] not in CLASSES or row["must_use_unique_generation_batch"] != "Yes"):
            raise ValueError(f"Assignment conflicts with template: {row['assignment_id']}")
        primary = row["dataset_role"] == PRIMARY
        family_number = int(row["task_family_id"].split("-")[1])
        if primary:
            expected_language = "English" if row["condition"] == "Original" else "Russian"
            expected_target = 40 if row["condition"] == "Original" else 20
            if not (1 <= family_number <= 25 and row["prompt_language"] == expected_language
                    and row["target_tweets_per_assignment"] == expected_target
                    and row["binary_label_primary_training"] == int(row["condition"] != "Original")
                    and row["binary_label_russian_specific_eval"] is None):
                raise ValueError(f"Invalid primary assignment: {row['assignment_id']}")
        else:
            if not (26 <= family_number <= 50 and row["target_tweets_per_assignment"] == 1
                    and row["binary_label_primary_training"] is None
                    and row["binary_label_russian_specific_eval"] == int(row["prompt_language"] == "Russian")
                    and row["dataset_role"] in (EVALUATION, CONTROL)):
                raise ValueError(f"Invalid evaluation assignment: {row['assignment_id']}")
        targets[(row["dataset_role"], row["condition"], row["prompt_language"])] += row["target_tweets_per_assignment"]
    if (sum(value for (role, _, _), value in targets.items() if role == PRIMARY) != 25000
            or sum(value for (role, _, _), value in targets.items() if role != PRIMARY) != 3250
            or targets[(PRIMARY, "Original", "English")] != 10000
            or any(targets[(PRIMARY, cls, "Russian")] != 5000 for cls in CLASSES[1:])):
        raise ValueError("Assignment target counts are inconsistent")
    rng = random.Random(seed)
    families = [f"TF-{i:03d}" for i in range(1, 26)]
    rng.shuffle(families)
    split_of = {family: ("train" if i < 17 else "validation" if i < 21 else "test")
                for i, family in enumerate(families)}
    return {"templates": by_prompt, "assignments": assignments, "split_of": split_of,
            "workbook_sha256": hashlib.sha256(WORKBOOK.read_bytes()).hexdigest(),
            "target_counts": {"|".join(key): value for key, value in sorted(targets.items())},
            "sheet_rows": {name: len(rows) for name, rows in all_rows.items()}}
