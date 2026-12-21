"""Load existing data and reject split leakage before fitting anything."""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

from . import CLASSES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Tool - English" / "QWENDataGeneration"
SOURCE_DIRS = {"Gemini": "Gemini", "Groq": "Groq", "Cloudflare": "CloudflareWorkersAI"}
SPLITS = ("train", "validation", "test")


def canonical(text):
    return re.sub(r"\s+", " ", str(text).casefold()).strip()


def shingles(text, n=4):
    words = re.findall(r"\w+", canonical(text))
    return set(zip(*(words[i:] for i in range(n)))) if len(words) >= n else {tuple(words)}


def normalize(frame, source, split=None):
    frame = frame.copy()
    frame["text"] = frame["text"].fillna(frame.get("tweet_text")) if "text" in frame else frame["tweet_text"]
    frame["label"] = frame["label4"].astype(int)
    frame["class_name"] = frame["four_class_label"].fillna(frame.get("class")) if "four_class_label" in frame else frame["class"]
    frame["source"] = source
    frame["model_id"] = frame.get("generation_model", pd.Series(index=frame.index, dtype=object)).fillna(
        frame.get("model", pd.Series(index=frame.index, dtype=object)))
    if split is not None:
        frame["split"] = split
    needed = ("tweet_id", "text", "label", "class_name", "task_family_id", "prompt_id", "assignment_id", "split", "model_id")
    if any(c not in frame for c in needed):
        raise ValueError(f"{source}: missing {set(needed) - set(frame)}")
    if frame.empty or frame[list(needed)].isna().any().any():
        raise ValueError(f"{source}: empty or missing required metadata")
    if not all(0 <= y < 4 and name == CLASSES[y] for y, name in zip(frame.label, frame.class_name)):
        raise ValueError(f"{source}: inconsistent four-class labels")
    columns = ("tweet_id", "text", "label", "class_name", "source", "model_id", "split",
               "task_family_id", "prompt_id", "assignment_id", "batch_id", "generation_batch_id",
               "framing_id", "topic_category", "prompt_language", "generation_timestamp")
    return frame.reindex(columns=columns)


def load_primary(seed=42):
    parts = []
    qwen_splits = {}
    for split in SPLITS:
        path = DATA / "PromptDiversityV2" / "data" / "primaryEnglish" / "splits" / f"{split}.parquet"
        frame = normalize(pd.read_parquet(path), "Qwen", split)
        parts.append(frame)
        qwen_splits.update(dict.fromkeys(frame.task_family_id.unique(), split))
    later = [f"TF-{n:03d}" for n in range(26, 51)]
    random.Random(seed).shuffle(later)
    later_splits = {family: ("train" if i < 17 else "validation" if i < 21 else "test") for i, family in enumerate(later)}
    for source, folder in SOURCE_DIRS.items():
        paths = [DATA / folder / "PromptDiversityV2" / "data" / name / "tweets.jsonl" for name in CLASSES]
        frame = pd.concat((pd.read_json(p, lines=True) for p in paths), ignore_index=True)
        mapping = qwen_splits if source == "Groq" else later_splits
        if not set(frame.task_family_id).issubset(mapping):
            raise ValueError(f"{source}: unknown task families")
        frame["split"] = frame.task_family_id.map(mapping)
        parts.append(normalize(frame, source))
    result = pd.concat(parts, ignore_index=True)
    audit(result)
    return result


def audit(frame, near_threshold=0.88):
    """Fail closed on duplicate IDs/text and near duplicates spanning splits."""
    if frame.tweet_id.duplicated().any():
        raise ValueError("Duplicate tweet IDs")
    if frame.text.astype(str).str.strip().eq("").any():
        raise ValueError("Empty text")
    for key in ("task_family_id", "prompt_id", "assignment_id", "batch_id", "generation_batch_id"):
        if key not in frame:
            continue
        groups = frame.dropna(subset=[key]).groupby(["source", key]).split.nunique()
        if (groups > 1).any():
            raise ValueError(f"Split leakage through {key}: {(groups > 1).sum()} groups")
    exact = frame.assign(normal=frame.text.map(canonical)).groupby("normal").split.nunique()
    if (exact > 1).any():
        raise ValueError(f"Exact cross-split text leakage: {(exact > 1).sum()}")
    # Only pairs sharing a rare 4-word shingle need similarity checks.
    from difflib import SequenceMatcher
    index = {}
    checked = set()
    short_texts = []
    for row in frame.itertuples():
        value = canonical(row.text)
        if len(re.findall(r"\w+", value)) < 4:
            for old_split, old_value in short_texts:
                if old_split != row.split and SequenceMatcher(None, value, old_value).ratio() >= near_threshold:
                    raise ValueError(f"Near-duplicate short text across splits: {value[:90]}")
            short_texts.append((row.split, value))
        for shingle in shingles(value):
            if len(shingle) < 4:
                continue
            for old_split, old_value in index.get(shingle, ()):
                if old_split == row.split:
                    continue
                pair = tuple(sorted((value, old_value)))
                if pair not in checked:
                    checked.add(pair)
                    if SequenceMatcher(None, value, old_value).ratio() >= near_threshold:
                        raise ValueError(f"Near-duplicate cross-split text: {value[:90]}")
            index.setdefault(shingle, []).append((row.split, value))
    return {"rows": len(frame), "split_counts": frame.split.value_counts().to_dict(),
            "models": frame.groupby(["source", "model_id"]).size().to_dict(),
            "near_duplicate_threshold": near_threshold}


def load_controls(test_families):
    parts = []
    q = DATA / "PromptDiversityV2" / "data" / "promptLanguageEvaluation" / "evaluation.parquet"
    if q.exists():
        d = pd.read_parquet(q); d["source"] = "Qwen"; parts.append(d)
    for source, folder in SOURCE_DIRS.items():
        p = DATA / folder / "PromptDiversityV2" / "languageEvaluationData" / "splits" / "test.jsonl"
        if p.exists():
            d = pd.read_json(p, lines=True); d["source"] = source; parts.append(d)
    if parts:
        controls = pd.concat(parts, ignore_index=True)
        controls["text"] = controls["text"].fillna(controls.get("tweet_text")) if "text" in controls else controls.tweet_text
        controls = controls[controls.task_family_id.isin(test_families) &
                            controls.prompt_language.isin(("Spanish", "Ukrainian", "Chinese"))].copy()
    else:
        controls = pd.DataFrame()
    authentic = ROOT / "Tool - English" / "AuthenticTweets" / "election2020_sample_5000.jsonl"
    if authentic.exists():
        human = pd.read_json(authentic, lines=True)
        if "text" not in human and "tweet_text" in human:
            human["text"] = human.tweet_text
    else:
        human = pd.DataFrame()
    return controls, human


def fingerprint(frame):
    digest = hashlib.sha256()
    for row in frame.sort_values("tweet_id").itertuples():
        digest.update(json.dumps((row.tweet_id, row.text, row.label, row.split), ensure_ascii=False).encode())
    return digest.hexdigest()


def source_signature():
    paths = [DATA / "PromptDiversityV2" / "data" / "primaryEnglish" / "splits" / f"{s}.parquet" for s in SPLITS]
    paths += [DATA / folder / "PromptDiversityV2" / "data" / name / "tweets.jsonl"
              for folder in SOURCE_DIRS.values() for name in CLASSES]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(DATA)).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
