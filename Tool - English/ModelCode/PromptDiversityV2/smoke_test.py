"""Small functional checks for V2 inference and pooling; no full evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "evaluationCode"))
sys.path.insert(0, str(HERE / "poolingCode"))
import evaluate
import evaluate_pools
sys.path.insert(0, str(HERE.parent.parent / "QWENDataGeneration" / "PromptDiversityV2" / "generationCode"))
import run as generation
import instructions


def main():
    assert generation.english_tweet("I tried borscht at Мария's cafe today, and the soup was fantastic.")
    assert not generation.english_tweet("Это полностью русский текст без английского предложения.")
    assert generation.parse_response('{"tweets":["one"]}', 1) == ["one"]
    for bad in ('{"tweets":[]}', '{"tweets":"one"}', 'not json'):
        try:
            generation.parse_response(bad, 1)
        except (ValueError, __import__("json").JSONDecodeError):
            pass
        else:
            raise AssertionError("Malformed generator output was accepted")
    near = instructions.qwen.NearIndex()
    near.add({"text": "The old cafe near the river reopened after months of repairs", "split": "train"})
    assert near.near_matches("The old cafe near the river reopened after months of repairs!")
    smoke_root = HERE.parent.parent / "QWENDataGeneration" / "PromptDiversityV2" / "smokeTestsCanonical"
    source = sorted(smoke_root.glob("promptLanguageEvaluation/*/*/tweets.jsonl"))
    if len(source) != 13:
        raise RuntimeError("Generate the 13 Qwen smoke tweets first")
    frame = pd.concat((pd.read_json(path, lines=True) for path in source), ignore_index=True)
    assert len(frame) == 13 and set(frame.output_language) == {"English"}
    frame["text"] = frame.tweet_text
    labels = frame.is_russian_prompt.to_numpy(dtype=int)
    for model in ("BERTweet", "DeBERTa"):
        checkpoint = HERE / "trainingOutput" / "smoke" / model / "best_auroc"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        scores = evaluate.base.infer(checkpoint, frame, 4)
        thresholds = evaluate.validation_thresholds(labels, scores)
        result = evaluate.metrics_at_threshold(frame, scores, "is_russian_prompt", .5)
        breakdown = evaluate.group_rates(frame, scores, ("prompt_language", "four_class_label"), .5)
        assert len(scores) == 13 and np.isfinite(scores).all()
        assert "macro_f1" in thresholds and "auroc" in result
        assert len(breakdown["prompt_language"]) == 5
        print(f"{model}: inferred 13 real Qwen smoke tweets; metric and breakdown functions passed")

    # Construct a full-size synthetic fixture solely to exercise all pool-size cells.
    rows = []
    for language in ("English", "Russian", "Spanish", "Ukrainian", "Chinese"):
        count = 250 if language == "English" else 750
        for number in range(count):
            rows.append({"tweet_id": f"POOL-SMOKE-{language}-{number}",
                         "prompt_id": f"P-{number}", "task_family_id": f"TF-{26 + number % 25:03d}",
                         "prompt_language": language, "is_russian_prompt": int(language == "Russian"),
                         "probability_russian_prompt": .9 if language == "Russian" else .1})
    membership = evaluate_pools.construct(pd.DataFrame(rows), seed=42, max_pools=20)
    assert set(membership.pool_size) == set(evaluate_pools.SIZES)
    assert membership.groupby("pool_id").tweet_id.nunique().eq(
        membership.groupby("pool_id").size()).all()
    scores = membership.groupby("pool_id").probability.mean()
    y = membership.groupby("pool_id").is_russian_prompt.sum().gt(0).astype(int)
    result = evaluate_pools.metrics(y.to_numpy(), scores.to_numpy())
    assert "auroc" in result and "recall_at_5_percent_fpr" in result
    print(f"Pooling: constructed {len(scores)} synthetic-fixture pools across all six sizes")


if __name__ == "__main__":
    main()
