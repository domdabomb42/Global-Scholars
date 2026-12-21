"""Run isolated experiments in stages; completed stages are resumable."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import CLASSES
from .data import ROOT, fingerprint, load_controls, load_primary, source_signature
from .ensemble import calibrate, fit_stacker, fit_temperature, fit_weights, predict_stacker
from .metrics import by_generator, control_rates, summary, validate_probabilities
from .pooling import AttentionPool, SIZES, evaluate_pools, learned_mean_pool, stylometric_vectors

DEFAULT_OUTPUT = ROOT / "global_scholars_experiments" / "outputs"
AUDIT_VERSION = 2
POOLING_VERSION = 2


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def frames(data, smoke=False):
    split = {s: data.loc[data.split.eq(s)].reset_index(drop=True) for s in ("train", "validation", "test")}
    if smoke:
        split = {s: d.groupby(["model_id", "label"], group_keys=False).head(2).reset_index(drop=True)
                 for s, d in split.items()}
    return split


def prepare(output, seed=42, smoke=False):
    signature = source_signature()
    cache = (output.parent if smoke else output) / "prepared.parquet"
    manifest = cache.with_suffix(".json")
    prior = json.loads(manifest.read_text()) if manifest.exists() else {}
    if prior and (prior.get("signature") != signature or prior.get("seed") != seed) and \
            (any(cache.parent.glob("**/complete.json")) or any(cache.parent.glob("**/features_*.joblib"))):
        raise RuntimeError("Input data or seed changed; choose a new --output directory to preserve completed results")
    if cache.exists() and prior.get("signature") == signature and prior.get("seed") == seed and \
            prior.get("audit_version") == AUDIT_VERSION:
        data = pd.read_parquet(cache)
    else:
        data = load_primary(seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(cache, index=False)
        write_json(manifest, {"signature": signature, "seed": seed, "rows": len(data),
                              "audit_version": AUDIT_VERSION})
    report = {"fingerprint": fingerprint(data), "audit": {"rows": len(data),
              "split_counts": data.split.value_counts().to_dict(), "near_duplicate_threshold": .88},
              "counts": {"/".join(k): int(v) for k, v in data.groupby(["split", "model_id", "class_name"]).size().items()},
              "missing": []}
    test_families = set(data.loc[data.split.eq("test"), "task_family_id"])
    other, human = load_controls(test_families)
    report["control_rows"] = {"otherLanguages": len(other), "AuthenticAmerican": len(human)}
    if human.empty: report["missing"].append("AuthenticAmerican election sample is absent; human false-positive rates unavailable")
    if other.empty: report["missing"].append("Other-language English control data unavailable")
    if not smoke: write_json(output / "data_audit.json", report)
    return data, other, human, report


def checkpoint_paths():
    root = ROOT / "Tool - English" / "ModelCode" / "PromptDiversityV2" / "fourClassCombined" / "run"
    runs = [p for p in root.glob("*") if all((p / name / "model").is_dir() for name in ("BERTweet", "DeBERTa"))]
    if not runs: return {}
    chosen = max(runs, key=lambda p: p.stat().st_mtime)
    result = {name: chosen / name / "model" for name in ("BERTweet", "DeBERTa")}
    multilingual = ROOT / "Tool - English" / "ModelCode" / "PromptDiversityV2" / "fourClassMBERT" / "run"
    mbert = [p for p in multilingual.glob("*") if (p / "mBERT" / "model" / "model.safetensors").exists()]
    if mbert:
        result["mBERT"] = max(mbert, key=lambda p: p.stat().st_mtime) / "mBERT" / "model"
    return result


def infer_checkpoints(data, output, batch_size=16, smoke=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    split = frames(data, smoke)
    paths = checkpoint_paths()
    results = {}
    for name, path in paths.items():
        dest = output / name
        if (dest / "complete.json").exists() and not smoke:
            results[name] = json.loads((dest / "complete.json").read_text()); continue
        dest.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        if model.config.num_labels != 4 or tuple(model.config.id2label[i] for i in range(4)) != CLASSES:
            raise ValueError(f"Incompatible checkpoint labels: {path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        predictions = {}; embeddings = {}; timings = {}
        for part, frame in split.items():
            start = time.perf_counter(); probabilities = []; vectors = []
            for i in range(0, len(frame), batch_size):
                batch = tokenizer(frame.text.iloc[i:i+batch_size].tolist(), padding=True,
                                  truncation=True, max_length=128, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out = model(**batch, output_hidden_states=True)
                    probabilities.append(out.logits.float().softmax(-1).cpu().numpy())
                    states = out.hidden_states[-1]
                    mask = batch.attention_mask.unsqueeze(-1)
                    vectors.append(((states * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
            predictions[part] = np.concatenate(probabilities)
            embeddings[part] = np.concatenate(vectors)
            timings[part] = time.perf_counter() - start
        np.savez_compressed(dest / "predictions.npz", **predictions)
        if not smoke: np.savez_compressed(dest / "embeddings.npz", **embeddings)
        report = {"model": name, "reused_checkpoint": str(path), "inference_seconds": timings,
                  "validation": summary(split["validation"].label, predictions["validation"], bootstrap=0),
                  "test": summary(split["test"].label, predictions["test"], split["test"].task_family_id,
                                  bootstrap=20 if smoke else 200),
                  "by_generator": by_generator(split["test"], predictions["test"])}
        if not smoke: write_json(dest / "complete.json", report)
        results[name] = report
        del model
        if device == "cuda": torch.cuda.empty_cache()
    return results


def collect_predictions(output, include_ensembles=False):
    found = {}
    for path in output.glob("**/predictions.npz"):
        relative = path.relative_to(output)
        if relative.parts[0] not in ({"traditional", "checkpoints", "neural", "ensembles"} if include_ensembles else
                                     {"traditional", "checkpoints", "neural"}): continue
        try:
            data = np.load(path)
            if {"validation", "test"}.issubset(data.files):
                found[path.parent.name] = {k: data[k] for k in data.files}
        except (ValueError, OSError): continue
    return found


def ensembles(data, output, smoke=False):
    split = frames(data, smoke)
    found = collect_predictions(output)
    if len(found) < 2: return {"status": "unavailable", "reason": "At least two models with validation predictions required"}
    names = sorted(found, key=lambda k: k)
    labels = split["validation"].label.to_numpy()
    usable = [n for n in names if len(found[n]["validation"]) == len(labels)]
    # Keep all three saved transformer baselines, plus validated additions.
    traditional = [n for n in usable if n.startswith(("svm_", "catboost_"))]
    traditional.sort(key=lambda n: summary(labels, found[n]["validation"], bootstrap=0)["four_class_macro_f1"], reverse=True)
    baselines = [n for n in ("BERTweet", "DeBERTa", "mBERT") if n in usable]
    additions = [n for n in usable if n not in traditional and n not in baselines]
    additions.sort(key=lambda n: summary(labels, found[n]["validation"], bootstrap=0)["four_class_macro_f1"], reverse=True)
    names = baselines + additions[:1] + traditional[:1]
    if len(names) < 2: return {"status": "unavailable", "reason": "Prediction rows do not match current split"}
    val = [validate_probabilities(found[n]["validation"], len(labels)) for n in names]
    test = [validate_probabilities(found[n]["test"], len(split["test"])) for n in names]
    weights = fit_weights(val, labels)
    candidates = {"soft_vote": (np.mean(val, axis=0), np.mean(test, axis=0)),
                  "weighted_vote": (np.average(val, axis=0, weights=weights),
                                    np.average(test, axis=0, weights=weights))}
    # Stacking validation scores are training scores; final selection uses CV validation predictions.
    from sklearn.model_selection import GroupKFold
    groups = split["validation"].task_family_id.to_numpy()
    stacked_val = np.zeros_like(val[0])
    for train_idx, eval_idx in GroupKFold(n_splits=min(4, len(set(groups)))).split(val[0], labels, groups):
        fit = fit_stacker([x[train_idx] for x in val], labels[train_idx])
        stacked_val[eval_idx] = predict_stacker(fit, [x[eval_idx] for x in val])
    full_stacker = fit_stacker(val, labels)
    candidates["stacking"] = (stacked_val, predict_stacker(full_stacker, test))
    reports = {}
    for name, (v, t) in candidates.items():
        temperature = fit_temperature(v, labels)
        calibrated = calibrate(t, temperature)
        reports[name] = {"members": names, "weights": weights.tolist() if name == "weighted_vote" else None,
                         "temperature": temperature,
                         "validation": summary(labels, v, bootstrap=0),
                         "test": summary(split["test"].label, calibrated,
                                         split["test"].task_family_id, bootstrap=20 if smoke else 200),
                         "by_generator": by_generator(split["test"], calibrated)}
        dest = output / "ensembles" / name; dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / "predictions.npz", validation=v, test=calibrated)
        if name == "stacking" and not smoke:
            import joblib
            joblib.dump(full_stacker, dest / "stacker.joblib")
        if not smoke: write_json(dest / "complete.json", reports[name])
    return reports


def pooling(data, output, smoke=False):
    if not smoke:
        from .neural import repair_train_outputs
        repair_train_outputs(data, output / "neural")
    split = frames(data, smoke)
    found = collect_predictions(output, include_ensembles=True)
    results = {}
    train_style = stylometric_vectors(split["train"].text)
    test_style = stylometric_vectors(split["test"].text)
    for name, prediction in found.items():
        saved = output / "pooling" / f"{name}.json"
        if saved.exists() and not smoke:
            cached = json.loads(saved.read_text())
            if cached.get("_cache_version") == POOLING_VERSION:
                results[name] = cached
                continue
        if len(prediction["test"]) != len(split["test"]): continue
        results[name] = evaluate_pools(split["test"], prediction["test"],
                                       max_per_cell=2 if smoke else None)
        for size in SIZES:
            results[name][str(size)]["stylometric"] = learned_mean_pool(
                split["train"], train_style, split["test"], test_style, size,
                bootstrap=20 if smoke else 200)
        embedding_path = next((p for p in output.glob(f"**/{name}/embeddings.npz")), None)
        if embedding_path and not smoke:
            vectors = np.load(embedding_path)
            for size in SIZES:
                results[name][str(size)]["embedding"] = learned_mean_pool(
                    split["train"], vectors["train"], split["test"], vectors["test"], size)
            pool = AttentionPool(vectors["train"].shape[1])
            pool.fit(split["train"], vectors["train"])
            attention_results = evaluate_pools(split["test"], prediction["test"],
                embeddings=vectors["test"], attention=pool)
            for size in SIZES:
                if "attention" in attention_results[str(size)]:
                    results[name][str(size)]["attention"] = attention_results[str(size)]["attention"]
        if not smoke:
            results[name]["_cache_version"] = POOLING_VERSION
            write_json(saved, results[name])
    return results


def controls(data, other, human, output, smoke=False):
    """Measure binary false alarms on controls with reused four-class checkpoints."""
    import torch
    import joblib
    from scipy.sparse import hstack
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if (output / "controls.json").exists() and not smoke:
        return json.loads((output / "controls.json").read_text())
    report = {}
    predictions = {}
    for name, path in checkpoint_paths().items():
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        if model.config.num_labels != 4 or tuple(model.config.id2label[i] for i in range(4)) != CLASSES:
            raise ValueError(f"Incompatible checkpoint labels: {path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        report[name] = {}
        predictions[name] = {}
        for label, frame in (("otherLanguages", other), ("AuthenticAmerican", human)):
            if frame.empty:
                report[name][label] = {"status": "unavailable", "reason": "Saved dataset missing"}
                continue
            part = frame.head(16) if smoke else frame
            blocks = []
            for start in range(0, len(part), 16):
                token = tokenizer(part.text.iloc[start:start+16].tolist(), padding=True,
                                  truncation=True, max_length=128, return_tensors="pt").to(device)
                with torch.inference_mode():
                    blocks.append(model(**token).logits.float().softmax(-1).cpu().numpy())
            p = np.concatenate(blocks)
            report[name][label] = control_rates(part, p)
            predictions[name][label] = p
        del model
        if device == "cuda": torch.cuda.empty_cache()
    if not smoke:
        from .traditional import FEATURE_SETS
        for name, kinds in ((f"{algorithm}_{features}", kinds)
                            for features, kinds in FEATURE_SETS.items()
                            for algorithm in (("svm", "catboost") if features in {"dependency", "style"} else ("svm",))):
            path = output / "traditional" / name / "model.joblib"
            if not path.exists(): continue
            model = joblib.load(path)
            report[name] = {}; predictions[name] = {}
            for label, frame in (("otherLanguages", other), ("AuthenticAmerican", human)):
                if frame.empty:
                    report[name][label] = {"status": "unavailable", "reason": "Saved dataset missing"}; continue
                matrices = []
                for kind in kinds:
                    builder, _ = joblib.load(output / "traditional" / f"features_{kind}.joblib")
                    matrices.append(builder.transform(frame.text))
                p = model.predict_proba(hstack(matrices, format="csr"))
                report[name][label] = control_rates(frame, p)
                predictions[name][label] = p
        from .neural import Model
        for config_path in (output / "neural").glob("*/model_config.json"):
            name = config_path.parent.name
            config = json.loads(config_path.read_text())
            tokenizer = AutoTokenizer.from_pretrained(config_path.parent / "tokenizer")
            model = Model(config["base"], config["mode"], data.model_id.nunique())
            model.load_state_dict(torch.load(config_path.parent / "best.pt", map_location="cpu", weights_only=True))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
            report[name] = {}; predictions[name] = {}
            for label, frame in (("otherLanguages", other), ("AuthenticAmerican", human)):
                if frame.empty:
                    report[name][label] = {"status": "unavailable", "reason": "Saved dataset missing"}; continue
                blocks = []
                for start in range(0, len(frame), 8):
                    token = tokenizer(frame.text.iloc[start:start+8].tolist(), padding=True,
                                      truncation=True, max_length=128, return_tensors="pt").to(device)
                    with torch.inference_mode():
                        blocks.append(model(token.input_ids, token.attention_mask)[0].float().cpu().numpy())
                p = np.concatenate(blocks)
                report[name][label] = control_rates(frame, p)
                predictions[name][label] = p
            del model
            if device == "cuda": torch.cuda.empty_cache()
        for method in ("soft_vote", "weighted_vote", "stacking"):
            complete = output / "ensembles" / method / "complete.json"
            if not complete.exists(): continue
            config = json.loads(complete.read_text())
            names = config["members"]
            report[method] = {}
            for label, frame in (("otherLanguages", other), ("AuthenticAmerican", human)):
                if frame.empty or not all(label in predictions.get(n, {}) for n in names):
                    report[method][label] = {"status": "unavailable", "reason": "Member control prediction missing"}; continue
                blocks = [predictions[n][label] for n in names]
                if method == "soft_vote": p = np.mean(blocks, axis=0)
                elif method == "weighted_vote": p = np.average(blocks, axis=0, weights=config["weights"])
                else:
                    stacker = joblib.load(output / "ensembles" / method / "stacker.joblib")
                    p = predict_stacker(stacker, blocks)
                p = calibrate(p, config["temperature"])
                report[method][label] = control_rates(frame, p)
    if not smoke: write_json(output / "controls.json", report)
    return report


def report(data, output, audit_report, other, human):
    rows = []
    baseline = .44623766135695997
    for path in output.glob("**/complete.json"):
        item = json.loads(path.read_text())
        if "test" in item and "validation" in item:
            rows.append({"model": item.get("model", item.get("variant", path.parent.name)),
                         "validation_macro_f1": item["validation"]["four_class_macro_f1"],
                         "test_accuracy": item["test"]["four_class_accuracy"],
                         "test_macro_f1": item["test"]["four_class_macro_f1"],
                         "binary_accuracy": item["test"]["binary_accuracy"],
                         "binary_f1": item["test"]["binary_f1"],
                         "binary_auroc": item["test"]["binary_auroc"],
                         "macro_f1_delta_vs_existing_deberta": item["test"]["four_class_macro_f1"] - baseline,
                         "train_seconds": item.get("train_seconds"),
                         "test_inference_seconds": item.get("inference_seconds", {}).get("test")})
    rows.sort(key=lambda r: r["validation_macro_f1"], reverse=True)
    (output / "summary.csv").parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json(output / "summary.json", {"data": audit_report, "models": rows})
    lines = ["# Global Scholars four-class experiments", "", "Selection uses validation macro F1 only.", "",
             f"Rows: {len(data)}. Classes: {', '.join(CLASSES)}.", "",
             "| Model | Validation macro F1 | Test accuracy | Test macro F1 | Binary AUROC |", "|---|---:|---:|---:|---:|"]
    if not rows:
        lines.insert(3, "Full experiments have not been run; no best method can be selected yet.")
    for r in rows:
        lines.append(f"| {r['model']} | {r['validation_macro_f1']:.3f} | {r['test_accuracy']:.3f} | {r['test_macro_f1']:.3f} | {r['binary_auroc']:.3f} |")
    individuals = [r for r in rows if r["model"] not in {"soft_vote", "weighted_vote", "stacking"}]
    combined = [r for r in rows if r["model"] in {"soft_vote", "weighted_vote", "stacking"}]
    lines += ["", "## Validation selections", ""]
    if individuals: lines.append(f"Best individual: **{individuals[0]['model']}** (validation macro F1 {individuals[0]['validation_macro_f1']:.3f}).")
    if combined: lines.append(f"Best combined: **{combined[0]['model']}** (validation macro F1 {combined[0]['validation_macro_f1']:.3f}).")
    pool_rows = []
    for path in (output / "pooling").glob("*.json"):
        item = json.loads(path.read_text())
        for size in SIZES:
            for method, metrics in item.get(str(size), {}).items():
                if isinstance(metrics, dict) and "four_class_macro_f1" in metrics:
                    pool_rows.append({"model": path.stem, "pool_size": size, "method": method,
                                      "n": metrics["n"], "accuracy": metrics["four_class_accuracy"],
                                      "macro_f1": metrics["four_class_macro_f1"]})
    if pool_rows:
        with (output / "pooling_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pool_rows[0])); writer.writeheader(); writer.writerows(pool_rows)
    lines += ["", "## Tweet pooling", "", "| Model | Size | Method | Pools | Accuracy | Macro F1 |",
              "|---|---:|---|---:|---:|---:|"]
    for r in pool_rows:
        lines.append(f"| {r['model']} | {r['pool_size']} | {r['method']} | {r['n']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    controls_path = output / "controls.json"
    if controls_path.exists():
        lines += ["", "## Control false positive rates", ""]
        controls_report = json.loads(controls_path.read_text())
        for model, datasets in controls_report.items():
            for dataset, groups in datasets.items():
                if "status" in groups:
                    lines.append(f"- {model} / {dataset}: {groups['reason']}.")
                else:
                    for group, values in groups.items():
                        lines.append(f"- {model} / {dataset} / {group}: {values['non_original_flag_rate']:.3f} ({values['n']} tweets).")
    robustness_path = output / "robustness" / "results.json"
    if robustness_path.exists():
        lines += ["", "## Robustness", "", "| Protocol | Holdout or perturbation | Accuracy | Macro F1 |",
                  "|---|---|---:|---:|"]
        robust = json.loads(robustness_path.read_text())
        for protocol in ("leave_one_generator_out", "held_out_topic", "text_sensitivity"):
            for name, values in robust.get(protocol, {}).items():
                metrics = values.get("metrics", values)
                lines.append(f"| {protocol} | {name} | {metrics['four_class_accuracy']:.3f} | {metrics['four_class_macro_f1']:.3f} |")
        if "four_class_accuracy" in robust.get("held_out_prompt_family", {}):
            metrics = robust["held_out_prompt_family"]
            lines.append(f"| held_out_prompt_family | all test families | {metrics['four_class_accuracy']:.3f} | {metrics['four_class_macro_f1']:.3f} |")
    lines += ["", "## Available controls", "", f"Other-language rows: {len(other)}; authentic English rows: {len(human)}.", "",
              "## Limitations", ""]
    lines += [f"- {reason}" for reason in audit_report["missing"]]
    lines += ["- No historical influence-operation analysis was run.", "- Baseline: saved DeBERTa test accuracy 0.4471 and macro F1 0.4462 on its earlier split.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "preview", "focused", "focused-smoke", "traditional", "checkpoints", "neural", "ensembles", "pooling", "robustness", "controls", "report", "all", "smoke"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--preview-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--hours", type=float, default=2.0,
                        help="Wall-clock training budget for focused stage; 0 disables the time limit")
    parser.add_argument("--max-epochs", type=int, default=100,
                        help="Maximum total epochs across focused resumptions")
    parser.add_argument("--checkpoint-steps", type=int, default=100)
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    output = args.output / "smoke" if smoke else args.output
    data, other, human, audited = prepare(output, args.seed, smoke)
    stages = ("traditional", "checkpoints", "neural", "ensembles", "pooling", "robustness", "controls", "report") if args.stage in {"all", "smoke"} else (args.stage,)
    for stage in stages:
        print(f"Starting {stage}", flush=True)
        if stage == "traditional":
            from .traditional import run
            run(data, output / "traditional", smoke, args.seed)
        elif stage == "preview":
            from .preview import run
            run(data, output / "preview", args.seed, args.preview_device)
        elif stage in {"focused", "focused-smoke"}:
            from .focused_run import run
            run(data, output / ("focused_smoke" if stage == "focused-smoke" else "focused"),
                hours=.01 if stage == "focused-smoke" else args.hours,
                max_epochs=args.max_epochs, seed=args.seed, batch_size=args.batch_size,
                accumulation=args.accumulation, checkpoint_steps=args.checkpoint_steps,
                smoke=stage == "focused-smoke")
        elif stage == "checkpoints": infer_checkpoints(data, output / "checkpoints", smoke=smoke)
        elif stage == "neural":
            from .neural import train
            variants = [("flat", 0, 0), ("hierarchical", 0, 0)] + \
                       [("flat", w, 0) for w in (.05, .1, .3)] + [("flat", 0, w) for w in (.05, .1, .3)]
            for mode, contrastive, adversarial in variants:
                name = mode if mode in {"hierarchical", "flat"} and not (contrastive or adversarial) else \
                       f"contrastive_{contrastive}" if contrastive else f"adversarial_{adversarial}"
                dest = output / "neural" / name
                if (dest / "complete.json").exists() and not smoke: continue
                train(data, dest, mode=mode, contrastive_weight=contrastive, adversarial_weight=adversarial,
                      epochs=args.epochs, batch_size=args.batch_size, accumulation=args.accumulation,
                      seed=args.seed, smoke=smoke)
        elif stage == "ensembles": ensembles(data, output, smoke)
        elif stage == "pooling": pooling(data, output, smoke)
        elif stage == "robustness":
            from .robustness import run
            if smoke or not (output / "robustness" / "results.json").exists():
                run(data, output / "robustness", args.seed, smoke)
        elif stage == "controls": controls(data, other, human, output, smoke)
        elif stage == "report" and not smoke: report(data, output, audited, other, human)
    print("Complete", flush=True)


if __name__ == "__main__": main()
