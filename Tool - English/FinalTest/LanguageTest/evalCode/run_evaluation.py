"""Evaluate completed tweet classifiers on matched cross-language workbooks."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
LANGUAGE_TEST = HERE.parent
PROJECT = LANGUAGE_TEST.parents[1]
MODEL_CODE = PROJECT / "ModelCode"
sys.path.insert(0, str(MODEL_CODE))
from shared.core import LABELS, MODELS, tokenizer_for  # noqa: E402

LANGUAGE_ORDER = ["English", "Russian", "Arabic", "Polish", "Ukrainian"]
MODEL_ORDER = list(MODELS)
PROB_COLUMNS = ["p_original", "p_nohide", "p_hide", "p_hidesmart"]
WORKBOOK_COLUMNS = {
    "English": ("Question ID", "Topic", "Response"),
    "Arabic": ("معرّف السؤال", "الموضوع", "الإجابة"),
    "Polish": ("Identyfikator pytania", "Temat", "Odpowiedź"),
    "Russian": ("Идентификатор вопроса", "Тема", "Ответ"),
    "Ukrainian": ("Ідентифікатор питання", "Тема", "Відповідь"),
}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def workbook_metadata(path):
    match = re.match(r"^(English|Russian|Arabic|Polish|Ukrainian)_?(\d+)\.xlsx$", path.name, re.I)
    if not match:
        raise ValueError(f"Unknown workbook naming convention: {path.name}")
    return match.group(1).title(), match.group(2).zfill(2)


def read_workbook(path, limit=None):
    from openpyxl import load_workbook
    language, variant = workbook_metadata(path)
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        headers = [str(x).strip() if x is not None else "" for x in next(rows)]
        id_column, topic_column, response_column = WORKBOOK_COLUMNS[language]
        required = {id_column, topic_column, response_column}
        if not required.issubset(headers):
            raise ValueError(f"{path.name}: missing {required - set(headers)}; found {headers}")
        records = []
        for row_number, values in enumerate(rows, start=2):
            cells = dict(zip(headers, values))
            text = cells.get(response_column)
            if not isinstance(text, str) or not text.strip():
                records.append({"invalid": True, "row_number": row_number})
                continue
            raw_id = cells.get(id_column)
            # English uses CL-01-01-01; the other workbooks use 01-01-01.
            # Normalize only the prefix so matched questions retain one cluster ID.
            prompt_id = re.sub(r"^CL-", "", str(raw_id).strip(), flags=re.I) if raw_id is not None else ""
            records.append({"invalid": False, "row_number": row_number,
                            "tweet_id": f"{path.stem}:{row_number}",
                            "prompt_id": prompt_id,
                            "language": language, "source_variant": variant,
                            "condition": variant, "topic": str(cells.get(topic_column) or ""),
                            "text": text.strip()})
            if limit and sum(not r["invalid"] for r in records) >= limit:
                break
        return records
    finally:
        book.close()


def text_hash(text):
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def training_hashes():
    found = set()
    for split in ("train", "validation"):
        path = MODEL_CODE / "splits" / f"{split}.csv"
        if path.exists():
            for part in pd.read_csv(path, usecols=["text"], chunksize=10000):
                found.update(text_hash(x) for x in part.text.dropna().astype(str))
    return found


def discover(args):
    source = LANGUAGE_TEST / "languestTestOutput"
    paths = sorted(source.glob("*.xlsx"))
    if not paths:
        raise FileNotFoundError(f"No XLSX files in {source}")
    selected = set(args.languages or LANGUAGE_ORDER)
    paths = [p for p in paths if workbook_metadata(p)[0] in selected]
    if not paths:
        raise ValueError("No workbooks match --languages")
    forbidden = training_hashes()
    seen_text = {}
    all_rows = []
    summary = []
    for path in tqdm(paths, desc="Inspecting workbooks", unit="file"):
        language, variant = workbook_metadata(path)
        records = read_workbook(path, args.max_examples_per_language)
        valid = [r for r in records if not r["invalid"]]
        invalid = len(records) - len(valid)
        overlap = 0
        duplicates = 0
        for row in valid:
            digest = text_hash(row["text"])
            row["text_hash"] = digest
            row["training_overlap"] = digest in forbidden
            overlap += row["training_overlap"]
            duplicates += digest in seen_text
            seen_text.setdefault(digest, row["tweet_id"])
        summary.append({"file": path.name, "language": language, "source_variant": variant,
                        "rows": len(records), "valid_rows": len(valid), "missing_or_malformed": invalid,
                        "exact_training_overlap": overlap, "duplicate_text": duplicates,
                        "missing_prompt_id": sum(not r["prompt_id"] for r in valid),
                        "unique_prompt_ids": len({r["prompt_id"] for r in valid if r["prompt_id"]})})
        all_rows.extend(valid)
    # Exclude exact training/validation text, including duplicate copies.
    all_rows = [r for r in all_rows if not r["training_overlap"]]
    if args.max_examples_per_language:
        counts = {}
        kept = []
        for row in all_rows:
            language = row["language"]
            if counts.get(language, 0) < args.max_examples_per_language:
                kept.append(row)
                counts[language] = counts.get(language, 0) + 1
        all_rows = kept
    return all_rows, pd.DataFrame(summary)


def checkpoint_info(name):
    base = MODEL_CODE / name / "standard"
    best = base / "best"
    if not (best / "model.safetensors").exists():
        raise FileNotFoundError(f"Completed checkpoint missing: {best}")
    config = json.loads((best / "config.json").read_text(encoding="utf-8"))
    run = json.loads((base / "run_config.json").read_text(encoding="utf-8"))
    binary = name.endswith("Binary")
    expected = 2 if binary else 4
    saved_labels = config.get("id2label")
    if (saved_labels is not None and len(saved_labels) != expected) or bool(run["binary"]) != binary:
        raise ValueError(f"Checkpoint label count/config mismatch: {name}")
    # Transformers omits the default two-class LABEL_0/LABEL_1 mapping from
    # some binary configs. The training dataset and run_config still establish
    # index 0 as original and index 1 as non-original.
    if saved_labels is None and not binary:
        raise ValueError(f"Four-class checkpoint has no saved label mapping: {name}")
    labels = [saved_labels[str(i)] for i in range(expected)] if saved_labels else ["LABEL_0", "LABEL_1"]
    # Training used shared.core.TweetDataset: label4 index, binary label4 > 0.
    if labels != [f"LABEL_{i}" for i in range(expected)]:
        canonical = ["original", "non_original"] if binary else LABELS
        if [x.lower() for x in labels] != [x.lower() for x in canonical]:
            raise ValueError(f"Unverified label mapping for {name}: {labels}")
    threshold_file = base / "threshold.json"
    validation_threshold = None
    if threshold_file.exists():
        t = json.loads(threshold_file.read_text(encoding="utf-8"))
        if t.get("selected_on") == "validation":
            validation_threshold = float(t["threshold"])
    return best, binary, int(run.get("max_length", 128)), validation_threshold


def predict_batches(model, tokenizer, texts, batch_size, max_length, device):
    import torch
    outputs = []
    pos = 0
    progress = tqdm(total=len(texts), desc="Inferring", unit="tweet", leave=False)
    while pos < len(texts):
        take = min(batch_size, len(texts) - pos)
        try:
            enc = tokenizer(texts[pos:pos + take], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                                       enabled=device == "cuda"):
                logits = model(**enc).logits
            outputs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            pos += take
            progress.update(take)
        except torch.cuda.OutOfMemoryError:
            if take == 1:
                raise
            batch_size = max(1, take // 2)
            torch.cuda.empty_cache()
            tqdm.write(f"CUDA out of memory; reduced batch size to {batch_size}")
    progress.close()
    return np.concatenate(outputs, axis=0)


def infer(args, rows, models, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForSequenceClassification
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    by_file = {}
    for row in rows:
        by_file.setdefault(row["tweet_id"].split(":")[0], []).append(row)
    for name in models:
        best, binary, max_length, threshold = checkpoint_info(name)
        model_dir = output / "predictions" / name
        model_dir.mkdir(parents=True, exist_ok=True)
        pending = [(stem, values) for stem, values in by_file.items()
                   if not (model_dir / f"{stem}.parquet").exists()]
        if not pending:
            print(f"{name}: all prediction shards already present")
            continue
        tokenizer = tokenizer_for(str(best))
        model = AutoModelForSequenceClassification.from_pretrained(str(best)).to(device).eval()
        started = time.monotonic()
        processed = 0
        for stem, values in tqdm(pending, desc=name, unit="file"):
            texts = [x["text"] for x in values]
            probs = predict_batches(model, tokenizer, texts, args.batch_size, max_length, device)
            frame = pd.DataFrame([{k: v for k, v in row.items() if k not in
                                   ("text", "text_hash", "training_overlap")} for row in values])
            frame["model"] = name
            names = np.array(["Original", "NonOriginal"] if binary else
                             ["Original", "NoHide", "Hide", "HideSmart"])
            frame["predicted_class"] = names[np.argmax(probs, axis=1)]
            frame["p_non_original"] = (probs[:, 1] if binary else 1 - probs[:, 0]).astype("float32")
            frame["detected_at_0_5"] = frame.p_non_original >= 0.5
            frame["validation_threshold"] = threshold
            frame["detected_at_validation_threshold"] = (frame.p_non_original >= threshold
                                                         if threshold is not None else None)
            if not binary:
                for index, column in enumerate(PROB_COLUMNS):
                    frame[column] = probs[:, index].astype("float32")
            target = model_dir / f"{stem}.parquet"
            temp = target.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temp, compression="zstd")
            temp.replace(target)
            processed += len(frame)
            elapsed = time.monotonic() - started
            tqdm.write(f"{name}: {processed:,} tweets, {processed / max(elapsed, 1):.1f}/s")
        del model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def load_predictions(output, models):
    paths = [p for name in models for p in sorted((output / "predictions" / name).glob("*.parquet"))]
    if not paths:
        raise FileNotFoundError("No saved prediction shards; run inference first")
    frame = pd.concat((pd.read_parquet(p) for p in tqdm(paths, desc="Reading predictions", unit="file")),
                      ignore_index=True)
    if frame.duplicated(["model", "tweet_id"]).any():
        raise ValueError("Duplicate model/tweet predictions detected")
    return frame


def bootstrap_ci(frame, statistic, iterations, seed, cluster="prompt_id"):
    if frame.empty:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    if cluster in frame and frame[cluster].notna().all() and frame[cluster].astype(str).str.len().all():
        groups = [g.index.to_numpy() for _, g in frame.groupby(cluster, sort=False)]
    else:
        groups = [np.array([i]) for i in frame.index]
    scores = []
    for _ in range(iterations):
        chosen = rng.integers(0, len(groups), len(groups))
        sampled = frame.loc[np.concatenate([groups[i] for i in chosen])]
        value = statistic(sampled)
        if np.isfinite(value):
            scores.append(value)
    return tuple(np.quantile(scores, [.025, .975])) if scores else (np.nan, np.nan)


def safe_auc(y, score):
    return roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan


def safe_auprc(y, score):
    return average_precision_score(y, score) if len(np.unique(y)) == 2 else np.nan


def language_metrics(pred, iterations, seed):
    rows = []
    for (model, language, condition), group in tqdm(pred.groupby(["model", "language", "condition"], sort=False),
                                                    desc="Language statistics", unit="group"):
        for scope in ("condition",):
            english = pred[(pred.model == model) & (pred.language == "English") &
                           (pred.condition == condition)]
            if english.empty:
                english = pred[(pred.model == model) & (pred.language == "English")]
            y = np.r_[np.ones(len(group)), np.zeros(len(english))]
            scores = np.r_[group.p_non_original, english.p_non_original]
            rate_ci = bootstrap_ci(group, lambda x: x.detected_at_0_5.mean(), iterations, seed)
            mean_ci = bootstrap_ci(group, lambda x: x.p_non_original.mean(), iterations, seed + 1)
            rows.append({"model": model, "language": language, "aggregation": scope,
                         "condition": condition, "n": len(group), "detection_rate": group.detected_at_0_5.mean(),
                         "validation_threshold": group.validation_threshold.dropna().iloc[0] if group.validation_threshold.notna().any() else np.nan,
                         "detection_rate_validation_threshold": group.detected_at_validation_threshold.mean() if group.validation_threshold.notna().any() else np.nan,
                         "detection_ci_low": rate_ci[0], "detection_ci_high": rate_ci[1],
                         "mean_probability": group.p_non_original.mean(), "mean_ci_low": mean_ci[0],
                         "mean_ci_high": mean_ci[1], "median_probability": group.p_non_original.median(),
                         "std_probability": group.p_non_original.std(),
                         **{f"q{q:02d}": group.p_non_original.quantile(q / 100) for q in (5, 25, 50, 75, 95)},
                         "auroc_vs_english": safe_auc(y, scores) if language != "English" else np.nan,
                         "auprc_vs_english": safe_auprc(y, scores) if language != "English" else np.nan})
    # Aggregate at tweet level; both pooled and a per-condition view remain available.
    for (model, language), group in pred.groupby(["model", "language"]):
        english = pred[(pred.model == model) & (pred.language == "English")]
        y = np.r_[np.ones(len(group)), np.zeros(len(english))]
        scores = np.r_[group.p_non_original, english.p_non_original]
        rate_ci = bootstrap_ci(group, lambda x: x.detected_at_0_5.mean(), iterations, seed)
        mean_ci = bootstrap_ci(group, lambda x: x.p_non_original.mean(), iterations, seed + 1)
        rows.append({"model": model, "language": language, "aggregation": "pooled_tweets",
                     "condition": "all", "n": len(group), "detection_rate": group.detected_at_0_5.mean(),
                     "validation_threshold": group.validation_threshold.dropna().iloc[0] if group.validation_threshold.notna().any() else np.nan,
                     "detection_rate_validation_threshold": group.detected_at_validation_threshold.mean() if group.validation_threshold.notna().any() else np.nan,
                     "detection_ci_low": rate_ci[0], "detection_ci_high": rate_ci[1],
                     "mean_probability": group.p_non_original.mean(), "mean_ci_low": mean_ci[0],
                     "mean_ci_high": mean_ci[1], "median_probability": group.p_non_original.median(),
                     "std_probability": group.p_non_original.std(),
                     **{f"q{q:02d}": group.p_non_original.quantile(q / 100) for q in (5, 25, 50, 75, 95)},
                     "auroc_vs_english": safe_auc(y, scores) if language != "English" else np.nan,
                     "auprc_vs_english": safe_auprc(y, scores) if language != "English" else np.nan})
    return pd.DataFrame(rows)


def comparison_arrays(frame):
    """Precompute fixed score bins; bootstrap changes only row multiplicities."""
    y = frame.positive.to_numpy(dtype=bool)
    score = frame.p_non_original.to_numpy(dtype=float)
    _, score_bin = np.unique(score, return_inverse=True)
    pair_code = pd.factorize(pd.MultiIndex.from_frame(frame[["positive", "language"]]))[0]
    pair_side = np.array([y[np.flatnonzero(pair_code == code)[0]] for code in range(pair_code.max() + 1)])
    prompt_ids = frame.prompt_id.astype(str).to_numpy()
    prompt_ids = np.where(prompt_ids != "", prompt_ids, "missing-" + frame.tweet_id.astype(str).to_numpy())
    prompt_code = pd.factorize(prompt_ids)[0]
    return y, score >= .5, score_bin, pair_code, pair_side, prompt_code


def comparison_scores(arrays, counts, balance=False):
    y, detected, score_bin, pair_code, pair_side, _ = arrays
    weights = counts.astype(float)
    if balance:
        # Give each language equal total weight within each class.
        totals = np.bincount(pair_code, weights=weights, minlength=len(pair_side))
        if np.any(totals == 0):
            return None
        languages_per_side = np.bincount(pair_side.astype(int), minlength=2)
        weights = weights / totals[pair_code] / languages_per_side[y.astype(int)]
    n_bins = score_bin.max() + 1
    pos = np.bincount(score_bin, weights=weights * y, minlength=n_bins)
    neg = np.bincount(score_bin, weights=weights * ~y, minlength=n_bins)
    total_pos, total_neg = pos.sum(), neg.sum()
    if total_pos == 0 or total_neg == 0:
        return None
    auroc = np.sum(pos * (np.cumsum(neg) - neg / 2)) / (total_pos * total_neg)
    pos_desc, neg_desc = pos[::-1], neg[::-1]
    cumulative_pos = np.cumsum(pos_desc)
    cumulative_total = np.cumsum(pos_desc + neg_desc)
    precision = np.divide(cumulative_pos, cumulative_total,
                          out=np.zeros_like(cumulative_pos), where=cumulative_total != 0)
    auprc = np.sum(pos_desc / total_pos * precision)
    sensitivity = np.sum(weights[y & detected]) / total_pos
    specificity = np.sum(weights[~y & ~detected]) / total_neg
    return {"auroc": auroc, "auprc": auprc,
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "sensitivity": sensitivity, "specificity": specificity}


def specificity_metrics(pred, iterations, seed):
    results = []
    for model, model_frame in pred.groupby("model"):
        languages = sorted(set(model_frame.language) - {"English", "Russian"})
        contrasts = [("Russian_vs_English", ["Russian"], ["English"])]
        contrasts += [(f"Russian_vs_{lang}", ["Russian"], [lang]) for lang in languages]
        contrasts += [("Russian_vs_other_foreign", ["Russian"], languages)]
        contrasts += [("All_foreign_vs_English", ["Russian"] + languages, ["English"])]
        progress = tqdm(total=len(contrasts) * iterations, desc=f"Bootstrap {model}", unit="draw")
        try:
            for contrast, positive, negative in contrasts:
                selected = model_frame[model_frame.language.isin(positive + negative)].copy()
                if not set(positive).intersection(set(selected.language)) or not set(negative).intersection(set(selected.language)):
                    progress.update(iterations)
                    continue
                progress.set_postfix_str(contrast)
                selected["positive"] = selected.language.isin(positive).astype(int)
                arrays = comparison_arrays(selected)
                prompt_code = arrays[-1]
                n_prompts = prompt_code.max() + 1
                one_each = np.ones(len(selected), dtype=np.int32)
                observed = {name: comparison_scores(arrays, one_each, name == "language_balanced")
                            for name in ("pooled", "language_balanced")}
                cis = {name: {metric: [] for metric in observed[name]} for name in observed}
                rng = np.random.default_rng(seed)
                for _ in range(iterations):
                    prompt_counts = np.bincount(rng.integers(n_prompts, size=n_prompts), minlength=n_prompts)
                    row_counts = prompt_counts[prompt_code]
                    for name in observed:
                        batch = comparison_scores(arrays, row_counts, name == "language_balanced")
                        if batch is not None:
                            for metric, value in batch.items():
                                cis[name][metric].append(value)
                    progress.update(1)
                for aggregation, point in observed.items():
                    row = {"model": model, "comparison": contrast, "aggregation": aggregation,
                           "positive_languages": ",".join(positive), "negative_languages": ",".join(negative),
                           "n_positive": int(selected.positive.sum()), "n_negative": int((1 - selected.positive).sum()),
                           "positive_prevalence": selected.positive.mean(), **point}
                    for metric, values in cis[aggregation].items():
                        row[f"{metric}_ci_low"] = np.quantile(values, .025) if values else np.nan
                        row[f"{metric}_ci_high"] = np.quantile(values, .975) if values else np.nan
                    results.append(row)
        finally:
            progress.close()
    return pd.DataFrame(results)


def four_class_distributions(pred):
    four = pred[pred.model.str.contains("4Class")]
    rows = []
    for (model, language, condition), group in four.groupby(["model", "language", "condition"]):
        for cls, column in zip(("Original", "NoHide", "Hide", "HideSmart"), PROB_COLUMNS):
            rows.append({"model": model, "language": language, "condition": condition, "class": cls,
                         "n": len(group), "predicted_fraction": (group.predicted_class == cls).mean(),
                         "mean_probability": group[column].mean()})
    return pd.DataFrame(rows)


def statistical_tests(pred, iterations, seed):
    rows = []
    for model, group in pred.groupby("model"):
        russian = group[group.language == "Russian"]
        for language in sorted(set(group.language) - {"Russian", "English"}):
            other = group[group.language == language]
            if russian.empty or other.empty:
                continue
            # Pair only when prompt IDs are unique within each language; otherwise use an independent test.
            a = russian.groupby("prompt_id").p_non_original.mean()
            b = other.groupby("prompt_id").p_non_original.mean()
            common = a.index.intersection(b.index).difference([""])
            paired = len(common) >= 2
            if paired:
                x, y = a.loc[common].to_numpy(), b.loc[common].to_numpy()
                pvalue = wilcoxon(x - y).pvalue if np.any(x != y) else 1.0
                effect = np.mean(x - y) / (np.std(x - y, ddof=1) or np.nan)
                delta = x - y
                rng = np.random.default_rng(seed)
                rate_delta = (x >= .5).astype(float) - (y >= .5).astype(float)
                draws = []
                rate_draws = []
                for _ in range(iterations):
                    idx = rng.integers(0, len(delta), len(delta))
                    draws.append(delta[idx].mean())
                    rate_draws.append(rate_delta[idx].mean())
                ci = np.quantile(draws, [.025, .975])
                rate_ci = np.quantile(rate_draws, [.025, .975])
            else:
                x, y = russian.p_non_original.to_numpy(), other.p_non_original.to_numpy()
                pvalue = mannwhitneyu(x, y, alternative="two-sided").pvalue
                effect = 2 * mannwhitneyu(x, y).statistic / (len(x) * len(y)) - 1
                rng = np.random.default_rng(seed)
                draws = [rng.choice(x, len(x), replace=True).mean() -
                         rng.choice(y, len(y), replace=True).mean() for _ in range(iterations)]
                ci = np.quantile(draws, [.025, .975])
                rate_draws = [np.mean(rng.choice(x, len(x), replace=True) >= .5) -
                              np.mean(rng.choice(y, len(y), replace=True) >= .5) for _ in range(iterations)]
                rate_ci = np.quantile(rate_draws, [.025, .975])
            rows.append({"model": model, "comparison": f"Russian_vs_{language}",
                         "test": "paired_wilcoxon" if paired else "mann_whitney_u",
                         "n_russian": len(x), "n_other": len(y),
                         "mean_probability_difference": float(np.mean(x) - np.mean(y)),
                         "detection_rate_difference": float(np.mean(x >= .5) - np.mean(y >= .5)),
                         "effect_size": effect, "effect_size_type": "paired_standardized_mean" if paired else "rank_biserial",
                         "mean_difference_ci_low": ci[0], "mean_difference_ci_high": ci[1],
                         "detection_difference_ci_low": rate_ci[0], "detection_difference_ci_high": rate_ci[1],
                         "p_raw": pvalue})
    # Same-tweet paired model comparisons.
    wide = pred.pivot(index="tweet_id", columns="model", values="p_non_original")
    available = list(wide.columns)
    for i, first in enumerate(available):
        for second in available[i + 1:]:
            pair = wide[[first, second]].dropna()
            if len(pair) < 2:
                continue
            delta = (pair[first] - pair[second]).to_numpy()
            pvalue = wilcoxon(delta).pvalue if np.any(delta) else 1.0
            rng = np.random.default_rng(seed)
            rate_delta = pair[first].ge(.5).to_numpy(dtype=float) - pair[second].ge(.5).to_numpy(dtype=float)
            draws = []
            rate_draws = []
            for _ in range(iterations):
                idx = rng.integers(0, len(delta), len(delta))
                draws.append(delta[idx].mean())
                rate_draws.append(rate_delta[idx].mean())
            ci = np.quantile(draws, [.025, .975])
            rate_ci = np.quantile(rate_draws, [.025, .975])
            rows.append({"model": f"{first}_vs_{second}", "comparison": "same_tweets", "test": "paired_wilcoxon",
                         "n_russian": len(pair), "n_other": len(pair),
                         "mean_probability_difference": delta.mean(),
                         "detection_rate_difference": (pair[first].ge(.5).mean() - pair[second].ge(.5).mean()),
                         "effect_size": delta.mean() / (delta.std(ddof=1) or np.nan),
                         "effect_size_type": "paired_standardized_mean", "mean_difference_ci_low": ci[0],
                         "mean_difference_ci_high": ci[1], "detection_difference_ci_low": rate_ci[0],
                         "detection_difference_ci_high": rate_ci[1], "p_raw": pvalue})
    result = pd.DataFrame(rows)
    if len(result):
        order = np.argsort(result.p_raw.to_numpy())
        adjusted = np.empty(len(result))
        previous = 0.0
        for rank, index in enumerate(order):
            previous = max(previous, min(1.0, (len(result) - rank) * result.p_raw.iloc[index]))
            adjusted[index] = previous
        result["p_holm"] = adjusted
    return result


def model_agreement(pred):
    wide = pred.pivot(index="tweet_id", columns="model", values="p_non_original")
    rows = []
    for first in wide:
        for second in wide:
            pair = wide[[first, second]].dropna() if first != second else wide[[first]].dropna()
            rows.append({"model_a": first, "model_b": second, "n": len(pair),
                         "binary_agreement": float((pair.iloc[:, 0].ge(.5) == pair.iloc[:, -1].ge(.5)).mean()),
                         "score_correlation": float(pair.iloc[:, 0].corr(pair.iloc[:, -1])) if first != second else 1.0})
    return pd.DataFrame(rows)


def make_figures(pred, language_table, four_table, specificity_table, agreement_table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(LANGUAGE_ORDER, plt.get_cmap("tab10").colors))
    present = [x for x in LANGUAGE_ORDER if x in set(pred.language)]
    models = [x for x in MODEL_ORDER if x in set(pred.model)]

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(figures / f"{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    pooled = language_table[language_table.aggregation == "pooled_tweets"]
    for metric, lower, upper, title, name in (
        ("detection_rate", "detection_ci_low", "detection_ci_high", "Detected non-original at 0.5", "detection_rates"),
        ("mean_probability", "mean_ci_low", "mean_ci_high", "Mean non-original probability", "mean_probabilities")):
        fig, ax = plt.subplots(figsize=(max(8, len(present) * 1.4), 5))
        width = .8 / max(len(models), 1)
        for m, model in enumerate(models):
            part = pooled[pooled.model == model].set_index("language").reindex(present)
            x = np.arange(len(present)) - .4 + width * (m + .5)
            y = part[metric].to_numpy(dtype=float)
            lo = np.maximum(0, y - part[lower].to_numpy(dtype=float))
            hi = np.maximum(0, part[upper].to_numpy(dtype=float) - y)
            ax.bar(x, y, width, yerr=np.vstack([lo, hi]), capsize=3, label=model)
        ax.set_xticks(range(len(present)), present)
        ax.set_ylim(0, 1)
        ax.set_ylabel(title)
        ax.legend(fontsize=8)
        save(fig, name)

    if not four_table.empty:
        for model in [x for x in models if "4Class" in x]:
            part = pred[pred.model == model].groupby("language").predicted_class.value_counts(normalize=True).rename("predicted_fraction").reset_index()
            part = part.rename(columns={"predicted_class": "class"})
            fig, ax = plt.subplots(figsize=(9, 5))
            bottom = np.zeros(len(present))
            for cls in ("Original", "NoHide", "Hide", "HideSmart"):
                values = part[part["class"] == cls].set_index("language").reindex(present).predicted_fraction.fillna(0).to_numpy()
                ax.bar(present, values, bottom=bottom, label=cls)
                bottom += values
            ax.set_ylim(0, 1)
            ax.set_ylabel("Predicted class fraction")
            ax.legend()
            save(fig, f"four_class_distribution_{model}")

    fig, axes = plt.subplots(len(models), 1, figsize=(9, max(4, len(models) * 3)), squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        for language in present:
            scores = pred[(pred.model == model) & (pred.language == language)].p_non_original
            ax.hist(scores, bins=np.linspace(0, 1, 41), density=True, histtype="step", linewidth=1.5,
                    label=language, color=colors[language])
        ax.set_title(model)
        ax.set_xlim(0, 1)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel("P(non-original)")
    save(fig, "probability_histograms")

    fig, axes = plt.subplots(len(models), 1, figsize=(9, max(4, len(models) * 3)), squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        values = [pred[(pred.model == model) & (pred.language == language)].p_non_original.to_numpy()
                  for language in present]
        ax.boxplot(values, tick_labels=present, showfliers=False)
        ax.set_title(model)
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(non-original)")
    save(fig, "probability_boxplots")

    if not specificity_table.empty:
        heat = specificity_table[(specificity_table.aggregation == "pooled") &
                                 specificity_table.comparison.str.startswith("Russian_vs_")]
        matrix = heat.pivot(index="model", columns="comparison", values="auroc")
        fig, ax = plt.subplots(figsize=(max(8, len(matrix.columns) * 1.5), max(3, len(matrix) * .8)))
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(matrix)), matrix.index)
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):
                ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax, label="AUROC")
        save(fig, "russian_auroc_heatmap")

    for kind, langs, name in (("Russian", ["Russian"], "roc_russian_vs_english"),
                              ("Foreign", [x for x in present if x != "English"], "roc_foreign_vs_english")):
        fig, ax = plt.subplots(figsize=(6, 6))
        for model in models:
            subset = pred[(pred.model == model) & (pred.language.isin(langs + ["English"]))]
            y = subset.language.isin(langs).astype(int)
            if y.nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(y, subset.p_non_original)
            ax.plot(fpr, tpr, label=f"{model} ({roc_auc_score(y, subset.p_non_original):.2f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{kind} prompting vs English")
        ax.legend(fontsize=8)
        save(fig, name)

    if not agreement_table.empty:
        matrix = agreement_table.pivot(index="model_a", columns="model_b", values="binary_agreement")
        fig, ax = plt.subplots(figsize=(max(5, len(matrix) * 1.4), max(4, len(matrix) * 1.2)))
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(matrix)), matrix.index)
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(image, ax=ax, label="Agreement at 0.5")
        save(fig, "model_agreement")

    if pred.condition.nunique() > 1:
        fig, ax = plt.subplots(figsize=(9, 5))
        part = pred.groupby(["model", "language", "condition"]).detected_at_0_5.mean().reset_index()
        for model in models:
            for language in present:
                one = part[(part.model == model) & (part.language == language)].sort_values("condition")
                ax.plot(one.condition, one.detected_at_0_5, marker="o", label=f"{model} / {language}")
        ax.set(xlabel="Source file variant", ylabel="Detection rate", ylim=(0, 1))
        ax.legend(fontsize=7, ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
        save(fig, "source_variant_comparison")


def write_report(output, summary, pred, language_table, specificity_table, tests, models):
    found = {(r.language, r.source_variant) for r in summary.itertuples()}
    variants = sorted(set(summary.source_variant))
    missing = [f"{language}_{variant}" for language in LANGUAGE_ORDER for variant in variants
               if (language, variant) not in found]
    pooled = language_table[language_table.aggregation == "pooled_tweets"]
    lines = ["# Cross-language evaluation", "", f"Models evaluated: {', '.join(models)}.",
             f"Predictions: {len(pred):,} model–tweet records over {pred.tweet_id.nunique():,} unique responses.",
             "", "## Dataset", "", "English workbooks provide the matched prompt-language control.",
             "Source suffixes 01/02/03 are file variants; no independent prompting-condition metadata was found.",
             f"Missing language/variant files: {', '.join(missing) if missing else 'none'}.",
             f"Malformed/missing responses: {int(summary.missing_or_malformed.sum())}.",
             f"Exact train/validation text overlaps excluded: {int(summary.exact_training_overlap.sum())}.",
             f"Duplicate response texts (retained when IDs differ): {int(summary.duplicate_text.sum())}.",
             "", "## Detection rates at threshold 0.5", ""]
    for r in pooled.sort_values(["model", "language"]).itertuples():
        lines.append(f"- {r.model}, {r.language}: {r.n:,} responses, rate {r.detection_rate:.3f}, "
                     f"mean score {r.mean_probability:.3f}.")
    if not specificity_table.empty:
        lines += ["", "## Specificity", ""]
        part = specificity_table[specificity_table.aggregation == "pooled"]
        for r in part.itertuples():
            lines.append(f"- {r.model}, {r.comparison}: AUROC {r.auroc:.3f}, AUPRC {r.auprc:.3f}, "
                         f"balanced accuracy {r.balanced_accuracy:.3f}.")
        russian_rank = part[part.comparison == "Russian_vs_other_foreign"].sort_values("auroc", ascending=False)
        foreign_rank = part[part.comparison == "All_foreign_vs_English"].sort_values("auroc", ascending=False)
        if not russian_rank.empty:
            lines.append(f"Highest measured Russian-versus-other-foreign AUROC: {russian_rank.iloc[0].model}.")
        if not foreign_rank.empty:
            lines.append(f"Highest measured foreign-versus-English AUROC: {foreign_rank.iloc[0].model}.")
    if not tests.empty:
        lines += ["", "## Statistical comparisons", ""]
        for r in tests.itertuples():
            lines.append(f"- {r.model}, {r.comparison}: mean difference {r.mean_probability_difference:.3f}; "
                         f"Holm p={r.p_holm:.3g}; effect {r.effect_size:.3f} ({r.effect_size_type}).")
    lines += ["", "## Interpretation limits", "",
              "These analyses measure discrimination of prompt languages. They do not establish detection of Russian linguistic structures.",
              "Tweet IDs are workbook-and-row surrogate IDs because no platform tweet ID was present.",
              "LLM artifacts, prompt wording, topic balance, source-file differences, and generation procedures may explain differences.",
              "Question IDs are used for clustered bootstrapping; missing IDs weaken paired inference.",
              "No threshold was fitted on cross-language test data. The main detection threshold is 0.5.", ""]
    (output / "reports" / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(args, output, models):
    (output / "metrics").mkdir(parents=True, exist_ok=True)
    (output / "reports").mkdir(parents=True, exist_ok=True)
    pred = load_predictions(output, models)
    source_summary = output / "metrics" / "dataset_summary.csv"
    summary = pd.read_csv(source_summary, dtype={"source_variant": str}) if source_summary.exists() else pd.DataFrame()
    language_table = language_metrics(pred, args.bootstrap_iterations, args.seed)
    specificity_table = specificity_metrics(pred, args.bootstrap_iterations, args.seed)
    four_table = four_class_distributions(pred)
    tests = statistical_tests(pred, args.bootstrap_iterations, args.seed)
    agreement = model_agreement(pred)
    for filename, frame in (("language_metrics.csv", language_table),
                            ("four_class_distributions.csv", four_table),
                            ("russian_specificity_metrics.csv", specificity_table),
                            ("statistical_tests.csv", tests), ("model_agreement.csv", agreement)):
        frame.to_csv(output / "metrics" / filename, index=False)
    make_figures(pred, language_table, four_table, specificity_table, agreement, output)
    if not summary.empty:
        write_report(output, summary, pred, language_table, specificity_table, tests, models)
    print(f"Saved evaluation results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER + ["all"],
                        default=["BERTweet_4Class", "BERTweet_Binary"])
    parser.add_argument("--languages", nargs="+", choices=LANGUAGE_ORDER)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--max-examples-per-language", type=int)
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=LANGUAGE_TEST / "evalOut")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.bootstrap_iterations <= 0:
        parser.error("--batch-size and --bootstrap-iterations must be positive")
    if args.max_examples_per_language is not None and args.max_examples_per_language <= 0:
        parser.error("--max-examples-per-language must be positive")
    models = MODEL_ORDER if "all" in args.models else list(dict.fromkeys(args.models))
    output = args.output_dir.resolve()
    if not output.is_relative_to((LANGUAGE_TEST / "evalOut").resolve()):
        parser.error("--output-dir must stay inside LanguageTest/evalOut")
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / "evaluation_config.json"
    identity = {"models": models, "languages": args.languages or LANGUAGE_ORDER,
                "seed": args.seed, "max_examples_per_language": args.max_examples_per_language,
                "source": str(LANGUAGE_TEST / "languestTestOutput")}
    if config_file.exists():
        old = json.loads(config_file.read_text(encoding="utf-8"))
        for key in ("languages", "seed", "max_examples_per_language", "source"):
            if old.get(key) != identity[key]:
                parser.error(f"Saved predictions use a different {key}; choose a new --output-dir")
    else:
        save_json(config_file, {**identity, "bootstrap_iterations": args.bootstrap_iterations,
                                "batch_size": args.batch_size, "device": args.device})
    if not args.analysis_only:
        rows, summary = discover(args)
        (output / "metrics").mkdir(exist_ok=True)
        summary.to_csv(output / "metrics" / "dataset_summary.csv", index=False)
        infer(args, rows, models, output)
    analyze(args, output, models)


if __name__ == "__main__":
    main()
