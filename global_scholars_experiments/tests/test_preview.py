import pandas as pd
import numpy as np

from global_scholars_experiments.preview import paired_comparison, partition


def test_preview_keeps_assessment_families_separate():
    rows = []
    for number in list(range(1, 5)) + list(range(26, 30)):
        family = f"TF-{number:03d}"
        for label in range(4):
            for index in range(3):
                rows.append({"tweet_id": f"{family}-{label}-{index}", "text": f"text {family} {label} {index}",
                             "label": label, "model_id": "model-a", "task_family_id": family,
                             "split": "validation"})
    for number in (5, 30):
        family = f"TF-{number:03d}"
        for label in range(4):
            rows.append({"tweet_id": f"{family}-{label}", "text": f"train {family} {label}",
                         "label": label, "model_id": "model-a", "task_family_id": family, "split": "train"})
    data = pd.DataFrame(rows)
    train, fit, assess, fit_families, assess_families = partition(data, 42)
    assert set(fit_families).isdisjoint(assess_families)
    assert set(train.task_family_id).isdisjoint(set(fit.task_family_id) | set(assess.task_family_id))
    assert set(fit.split) == set(assess.split) == {"validation"}


def test_paired_comparison_uses_matching_rows():
    frame = pd.DataFrame({"label": [0, 1, 2, 3] * 2,
                          "task_family_id": ["A"] * 4 + ["B"] * 4})
    correct = np.eye(4)[frame.label.to_numpy()] * .9 + .025
    correct /= correct.sum(1, keepdims=True)
    baseline = np.full_like(correct, .25)
    changes = paired_comparison(frame, correct, baseline, replicates=20)
    assert changes["four_class_accuracy"]["difference"] > 0
    assert changes["four_class_macro_f1"]["difference"] > 0
