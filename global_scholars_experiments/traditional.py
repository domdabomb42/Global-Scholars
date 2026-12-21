"""Independent linear SVM and CatBoost feature experiments."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from . import CLASSES
from .features import FeatureBuilder, load_spacy
from .metrics import by_generator, summary

FEATURE_SETS = {"char": ("char",), "word": ("word",), "pos": ("pos",),
                "function": ("function",), "dependency": ("dependency",),
                "style": ("pos", "function", "dependency"),
                "all": ("char", "word", "pos", "function", "dependency"),
                "masked": ("masked",), "masked_style": ("masked", "pos", "function")}


def dense_float32(matrix):
    """Pass a bounded feature matrix to CatBoost without a large float64 copy."""
    return matrix.toarray().astype(np.float32, copy=False)


def run(frame, output, smoke=False, seed=42):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    splits = {s: frame.loc[frame.split.eq(s)].reset_index(drop=True) for s in ("train", "validation", "test")}
    if smoke:
        splits = {s: d.groupby(["model_id", "label"], group_keys=False).head(3).reset_index(drop=True)
                  for s, d in splits.items()}
    nlp = load_spacy()
    matrices = {}
    builders = {}
    for kind in sorted({k for parts in FEATURE_SETS.values() for k in parts}):
        cache = output / f"features_{kind}.joblib"
        if cache.exists() and not smoke:
            print(f"Loading cached {kind} features", flush=True)
            builders[kind], matrices[kind] = joblib.load(cache)
            continue
        print(f"Extracting {kind} features", flush=True)
        builder = FeatureBuilder(kind, nlp if kind in {"pos", "function", "dependency", "masked"} else None)
        matrices[kind] = {"train": builder.fit_transform(splits["train"].text)}
        for split in ("validation", "test"):
            matrices[kind][split] = builder.transform(splits[split].text)
        builders[kind] = builder
        if not smoke: joblib.dump((builder, matrices[kind]), cache)
        print(f"Finished {kind} features", flush=True)
    results = {}
    for name, kinds in FEATURE_SETS.items():
        x = {s: hstack([matrices[k][s] for k in kinds], format="csr") for s in splits}
        for algorithm in (("svm", "catboost") if name in {"dependency", "style"} else ("svm",)):
            tag = f"{algorithm}_{name}"
            destination = output / tag
            if (destination / "complete.json").exists() and not smoke:
                results[tag] = json.loads((destination / "complete.json").read_text()); continue
            destination.mkdir(exist_ok=True)
            print(f"Training {tag} ({len(splits['train'])} rows)", flush=True)
            start = time.perf_counter()
            if algorithm == "svm":
                base = LinearSVC(C=1, class_weight="balanced", random_state=seed, max_iter=3000)
                groups = splits["train"].task_family_id
                cv = list(GroupKFold(n_splits=3).split(x["train"], splits["train"].label, groups))
                model = CalibratedClassifierCV(base, method="sigmoid", cv=cv)
                model.fit(x["train"], splits["train"].label)
            else:
                from catboost import CatBoostClassifier
                # CatBoost can exhaust Windows commit memory while quantizing the
                # full sparse style matrix. Select features on training rows only,
                # then use a small dense float32 matrix for both fitting and reuse.
                selector = SelectKBest(chi2, k=min(256, x["train"].shape[1]))
                selected_train = dense_float32(selector.fit_transform(x["train"], splits["train"].label))
                selected_validation = dense_float32(selector.transform(x["validation"]))
                catboost = CatBoostClassifier(iterations=50 if smoke else 400, depth=6, learning_rate=.05,
                                              loss_function="MultiClass", random_seed=seed, verbose=False,
                                              thread_count=2, allow_writing_files=False)
                catboost.fit(selected_train, splits["train"].label,
                             eval_set=(selected_validation, splits["validation"].label),
                             early_stopping_rounds=40)
                model = Pipeline([("select", selector),
                                  ("dense", FunctionTransformer(dense_float32)),
                                  ("catboost", catboost)])
            train_seconds = time.perf_counter() - start
            predictions = {}
            inference_seconds = {}
            for split in ("validation", "test"):
                start = time.perf_counter()
                predictions[split] = model.predict_proba(x[split])
                inference_seconds[split] = time.perf_counter() - start
            if not smoke: joblib.dump(model, destination / "model.joblib")
            np.savez_compressed(destination / "predictions.npz", **predictions)
            result = {"model": tag, "features": kinds, "train_seconds": train_seconds,
                      "inference_seconds": inference_seconds,
                      "validation": summary(splits["validation"].label, predictions["validation"],
                                            splits["validation"].task_family_id, bootstrap=0),
                      "test": summary(splits["test"].label, predictions["test"], splits["test"].task_family_id,
                                      bootstrap=20 if smoke else 200),
                      "by_generator": by_generator(splits["test"], predictions["test"])}
            if algorithm == "svm":
                # CalibratedClassifierCV's fitted SVMs each expose linear coefficients.
                feature_names = np.concatenate([builders[k].vectorizer.get_feature_names_out() for k in kinds])
                coefs = np.mean([m.estimator.coef_ for m in model.calibrated_classifiers_], axis=0)
                result["top_features"] = {CLASSES[i]: [(str(feature_names[j]), float(coefs[i, j]))
                                                   for j in np.argsort(-coefs[i])[:20]] for i in range(4)}
            if not smoke: (destination / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            results[tag] = result
    return results
