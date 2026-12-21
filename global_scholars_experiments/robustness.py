"""Predeclared generator, topic, prompt-family, and text-perturbation checks."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

from .metrics import summary


def fit_linear(train, validation, test, seed=42):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 7), max_features=100000,
                                 min_df=2, sublinear_tf=True)
    x = vectorizer.fit_transform(train.text)
    groups = train.task_family_id
    if groups.nunique() < 3: raise ValueError("Three training prompt families required")
    cv = list(GroupKFold(3).split(x, train.label, groups))
    classifier = CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=seed), cv=cv)
    classifier.fit(x, train.label)
    return classifier, vectorizer, classifier.predict_proba(vectorizer.transform(test.text))


def transformations(text):
    return {
        "punctuation_removed": re.sub(r"[^\w\s#@]", "", text),
        "hashtags_removed": re.sub(r"#\w+", "", text),
        "formatting_normalized": " ".join(text.split()),
        "length_first_half": text[:max(1, len(text)//2)],
        "topic_words_masked": re.sub(r"\b[A-Za-z]{5,}\b", "CONTENT", text),
        "generation_artifacts_removed": re.sub(r"(?:as an ai|here(?:'s| is) a tweet|tweet:)", "", text, flags=re.I),
    }


def run(frame, output, seed=42, smoke=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    results = {"leave_one_generator_out": {}, "held_out_topic": {}, "held_out_prompt_family": {},
               "text_sensitivity": {}, "limitations": []}
    work = frame if not smoke else frame.groupby(["split", "model_id", "label", "task_family_id"],
                                                group_keys=False).head(1)
    for generator in sorted(work.model_id.unique()):
        test = work[work.model_id == generator]
        train = work[(work.model_id != generator) & (work.split == "train") &
                     ~work.task_family_id.isin(test.task_family_id)]
        if len(test) == 0 or train.label.nunique() < 4: continue
        start = time.perf_counter()
        _, _, p = fit_linear(train, None, test, seed)
        results["leave_one_generator_out"][generator] = {"metrics": summary(test.label, p, test.task_family_id,
            bootstrap=20 if smoke else 200), "train_and_inference_seconds": time.perf_counter()-start,
            "protocol": "Training rows exclude held-out generator; test includes all its available families"}
    if "topic_category" in work and work.topic_category.notna().any():
        for topic in sorted(work.topic_category.dropna().unique()):
            train = work[(work.topic_category != topic) & (work.split == "train")]
            test = work[(work.topic_category == topic) & (work.split == "test")]
            if len(test) < 4 or train.label.nunique() < 4: continue
            _, _, p = fit_linear(train, None, test, seed)
            results["held_out_topic"][topic] = summary(test.label, p, test.task_family_id,
                                                          bootstrap=20 if smoke else 200)
    # Existing held-out family test is already the prompt-family evaluation.
    train = work[work.split.eq("train")]
    test = work[work.split.eq("test")]
    classifier, vectorizer, p = fit_linear(train, None, test, seed)
    results["held_out_prompt_family"] = summary(test.label, p, test.task_family_id,
                                                   bootstrap=20 if smoke else 200)
    for kind in transformations("example"):
        changed = test.copy()
        changed["text"] = changed.text.map(lambda text: transformations(text)[kind])
        changed_p = classifier.predict_proba(vectorizer.transform(changed.text))
        results["text_sensitivity"][kind] = summary(test.label, changed_p, test.task_family_id,
                                                     bootstrap=20 if smoke else 200)
    results["limitations"].append("Temporal evaluation reserved for future timestamped data; no historical analysis run")
    if not smoke: (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
