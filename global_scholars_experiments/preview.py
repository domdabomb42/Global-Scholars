"""Small, validation-only ensemble preview including four-class mBERT."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import LinearSVC

from . import CLASSES
from .data import ROOT, fingerprint
from .ensemble import calibrate, fit_temperature, fit_weights
from .metrics import by_generator, summary


def model_paths():
    base = ROOT / "Tool - English" / "ModelCode" / "PromptDiversityV2"
    combined = base / "fourClassCombined" / "run"
    completed = [p for p in combined.glob("*") if all((p / name / "model" / "model.safetensors").exists()
                 for name in ("BERTweet", "DeBERTa"))]
    multilingual = base / "fourClassMBERT" / "run"
    mbert = [p for p in multilingual.glob("*") if (p / "mBERT" / "model" / "model.safetensors").exists()]
    if not completed or not mbert:
        raise FileNotFoundError("Preview needs saved four-class BERTweet, DeBERTa, and mBERT checkpoints")
    chosen = max(completed, key=lambda p: p.stat().st_mtime)
    return {"BERTweet": chosen / "BERTweet" / "model",
            "DeBERTa": chosen / "DeBERTa" / "model",
            "mBERT": max(mbert, key=lambda p: p.stat().st_mtime) / "mBERT" / "model"}


def sample(frame, limit, seed):
    return (frame.sample(frac=1, random_state=seed)
            .groupby(["model_id", "task_family_id", "label"], sort=False)
            .head(limit).sort_values("tweet_id").reset_index(drop=True))


def partition(data, seed):
    validation = data[data.split.eq("validation")]
    families = sorted(validation.task_family_id.unique())
    low = [f for f in families if int(f.split("-")[1]) <= 25]
    high = [f for f in families if int(f.split("-")[1]) > 25]
    if len(low) != 4 or len(high) != 4:
        raise ValueError("Expected four validation families from each prompt bank")
    rng = np.random.default_rng(seed)
    rng.shuffle(low); rng.shuffle(high)
    fit_families = set(low[:2] + high[:2])
    assess_families = set(low[2:] + high[2:])
    train = sample(data[data.split.eq("train")], 5, seed)
    fit = sample(validation[validation.task_family_id.isin(fit_families)], 24, seed)
    assess = sample(validation[validation.task_family_id.isin(assess_families)], 24, seed)
    for frame in (train, fit, assess):
        if set(frame.label) != set(range(4)):
            raise ValueError("Preview subset lacks a class")
    if set(train.task_family_id) & (fit_families | assess_families) or fit_families & assess_families:
        raise ValueError("Preview prompt-family leakage")
    return train, fit, assess, sorted(fit_families), sorted(assess_families)


def transformer_probabilities(name, path, frame, device, batch_size):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    if model.config.num_labels != 4 or tuple(model.config.id2label[i] for i in range(4)) != CLASSES:
        raise ValueError(f"Incompatible {name} checkpoint labels: {path}")
    model.to(device).eval()
    output = []
    start = time.perf_counter()
    for offset in range(0, len(frame), batch_size):
        batch = tokenizer(frame.text.iloc[offset:offset+batch_size].tolist(),
                          padding=True, truncation=True, max_length=128,
                          return_tensors="pt").to(device)
        with torch.inference_mode():
            output.append(model(**batch).logits.float().softmax(-1).cpu().numpy())
    elapsed = time.perf_counter() - start
    del model
    if device == "cuda": torch.cuda.empty_cache()
    return np.concatenate(output), elapsed


def choose_device(preference):
    import torch
    if preference == "cpu": return "cpu"
    if preference == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable")
        return "cuda"
    if not torch.cuda.is_available(): return "cpu"
    free, _ = torch.cuda.mem_get_info()
    return "cuda" if free >= 2 * 1024**3 else "cpu"


def paired_comparison(frame, ensemble, single, seed=42, replicates=500):
    """Resample prompt families together so both models see the same tweets."""
    y = frame.label.to_numpy()
    groups = frame.task_family_id.to_numpy()
    families = np.unique(groups)
    members = [np.flatnonzero(groups == family) for family in families]

    def score(indices, prob):
        labels = y[indices]
        return np.array((accuracy_score(labels, prob[indices].argmax(1)),
                         f1_score(labels, prob[indices].argmax(1), labels=[0, 1, 2, 3],
                                  average="macro", zero_division=0),
                         roc_auc_score((labels != 0).astype(int), 1 - prob[indices, 0])))

    point = score(np.arange(len(frame)), ensemble) - score(np.arange(len(frame)), single)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        indices = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        draws.append(score(indices, ensemble) - score(indices, single))
    distribution = np.asarray(draws)
    names = ("four_class_accuracy", "four_class_macro_f1", "binary_auroc")
    return {name: {"difference": float(point[i]),
                   "cluster_bootstrap_95_ci": np.quantile(distribution[:, i], [.025, .975]).tolist()}
            for i, name in enumerate(names)}


def run(data, output, seed=42, device="auto"):
    """Fit preview components on train/calibration families; assess on other validation families."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train, fit, assess, fit_families, assess_families = partition(data, seed)
    signature = fingerprint(train) + fingerprint(fit) + fingerprint(assess)
    manifest_path = output / "manifest.json"
    prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if prior and prior.get("signature") != signature:
        raise RuntimeError("Preview sample changed; choose a fresh --output directory")
    manifest = {"signature": signature, "seed": seed, "training_rows": len(train),
                "calibration_rows": len(fit), "assessment_rows": len(assess),
                "calibration_families": fit_families, "assessment_families": assess_families,
                "protocol": "No final test rows used; assessment families withheld from ensemble fitting"}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    use_device = choose_device(device)
    print(f"Preview: {len(train)} training, {len(fit)} calibration, {len(assess)} assessment rows; device={use_device}", flush=True)
    predictions = {}
    runtimes = {}
    for name, path in model_paths().items():
        cache = output / f"{name}.npz"
        if cache.exists():
            saved = np.load(cache)
            probabilities = saved["probabilities"]
            elapsed = float(saved["seconds"])
        else:
            print(f"Inferring {name}", flush=True)
            probabilities, elapsed = transformer_probabilities(name, path, pd.concat((fit, assess), ignore_index=True),
                                                                use_device, 8 if use_device == "cuda" else 16)
            np.savez_compressed(cache, probabilities=probabilities, seconds=elapsed)
        if len(probabilities) != len(fit) + len(assess):
            raise ValueError(f"Stale preview predictions: {name}")
        predictions[name] = (probabilities[:len(fit)], probabilities[len(fit):])
        runtimes[name] = {"train_seconds": 0, "inference_seconds": elapsed, "checkpoint": str(path)}
    traditional_cache = output / "char_svm.npz"
    if traditional_cache.exists():
        saved = np.load(traditional_cache)
        probabilities = saved["probabilities"]
        train_seconds = float(saved["train_seconds"])
        inference_seconds = float(saved["inference_seconds"])
    else:
        print("Training small character n-gram SVM", flush=True)
        start = time.perf_counter()
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=30000,
                                     min_df=2, sublinear_tf=True)
        x = vectorizer.fit_transform(train.text)
        folds = list(GroupKFold(3).split(x, train.label, train.task_family_id))
        model = CalibratedClassifierCV(LinearSVC(C=1, class_weight="balanced", random_state=seed,
                                                 max_iter=3000), method="sigmoid", cv=folds)
        model.fit(x, train.label)
        train_seconds = time.perf_counter() - start
        start = time.perf_counter()
        probabilities = model.predict_proba(vectorizer.transform(pd.concat((fit, assess), ignore_index=True).text))
        inference_seconds = time.perf_counter() - start
        np.savez_compressed(traditional_cache, probabilities=probabilities, train_seconds=train_seconds,
                            inference_seconds=inference_seconds)
    predictions["char_svm"] = (probabilities[:len(fit)], probabilities[len(fit):])
    runtimes["char_svm"] = {"train_seconds": train_seconds, "inference_seconds": inference_seconds}
    candidates = {}
    details = {}
    for name in ("BERTweet", "DeBERTa", "mBERT"):
        cp, ap = predictions[name]
        temperature = fit_temperature(cp, fit.label.to_numpy())
        candidates[name] = (calibrate(cp, temperature), calibrate(ap, temperature))
        details[name] = {"temperature": temperature}
    members = ("BERTweet", "DeBERTa", "mBERT", "char_svm")
    calibration = [predictions[m][0] for m in members]
    assessment = [predictions[m][1] for m in members]
    weights = fit_weights(calibration, fit.label.to_numpy())
    cp = np.average(calibration, axis=0, weights=weights)
    ap = np.average(assessment, axis=0, weights=weights)
    temperature = fit_temperature(cp, fit.label.to_numpy())
    candidates["full_ensemble"] = (calibrate(cp, temperature), calibrate(ap, temperature))
    details["full_ensemble"] = {"members": members, "weights": weights.tolist(),
                                "temperature": temperature}
    rows = []
    reports = {}
    for name, (calibration, assessment) in candidates.items():
        metrics = summary(assess.label, assessment, assess.task_family_id, bootstrap=200)
        reports[name] = {"assessment": metrics, "by_generator": by_generator(assess, assessment),
                         "calibration": summary(fit.label, calibration, bootstrap=0),
                         "configuration": details.get(name, {}), "runtime": runtimes.get(name, {})}
        rows.append({"model": name, "four_class_accuracy": metrics["four_class_accuracy"],
                     "four_class_macro_f1": metrics["four_class_macro_f1"],
                     "binary_accuracy": metrics["binary_accuracy"], "binary_f1": metrics["binary_f1"],
                     "binary_auroc": metrics["binary_auroc"]})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    comparisons = {name: paired_comparison(assess, candidates["full_ensemble"][1], candidates[name][1], seed)
                   for name in ("BERTweet", "DeBERTa", "mBERT")}
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("baseline", "accuracy_change_pp", "macro_f1_change_pp",
                                                    "binary_auroc_change_pp"))
        writer.writeheader()
        for name, changes in comparisons.items():
            writer.writerow({"baseline": name,
                             "accuracy_change_pp": 100 * changes["four_class_accuracy"]["difference"],
                             "macro_f1_change_pp": 100 * changes["four_class_macro_f1"]["difference"],
                             "binary_auroc_change_pp": 100 * changes["binary_auroc"]["difference"]})
    (output / "results.json").write_text(json.dumps({"manifest": manifest, "models": reports,
                                                       "ensemble_vs_original_models": comparisons}, indent=2), encoding="utf-8")
    lines = ["# Small ensemble preview", "", "Assessment uses held-out validation prompt families. No final test rows were used for fitting or assessment.",
             "", f"Training rows: {len(train)}; calibration rows: {len(fit)}; assessment rows: {len(assess)}.",
             "", "| Model | Four-class accuracy | Macro F1 | Binary AUROC |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['four_class_accuracy']:.3f} | {row['four_class_macro_f1']:.3f} | {row['binary_auroc']:.3f} |")
    lines += ["", "## Full ensemble versus each original model", "",
              "Changes are percentage points; positive means the ensemble did better.", "",
              "| Original model | Accuracy change | Macro F1 change | Binary AUROC change | 95% CI for macro F1 change |",
              "|---|---:|---:|---:|---:|"]
    for name, changes in comparisons.items():
        interval = changes["four_class_macro_f1"]["cluster_bootstrap_95_ci"]
        lines.append(f"| {name} | {100 * changes['four_class_accuracy']['difference']:+.1f} | "
                     f"{100 * changes['four_class_macro_f1']['difference']:+.1f} | "
                     f"{100 * changes['binary_auroc']['difference']:+.1f} | "
                     f"[{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}] |")
    lines += ["", "The assessment contains only four prompt-family clusters, so intervals are wide. This preview is for direction, not final model selection.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Preview report: {output / 'report.md'}", flush=True)
    return reports
