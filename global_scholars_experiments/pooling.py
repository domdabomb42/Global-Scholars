"""Disjoint held-out tweet pools and train-only attention pooling."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import summary, validate_probabilities

SIZES = (1, 5, 10, 20, 50)


def make_pools(frame, size, seed=42, max_per_cell=None):
    """Each tweet appears in at most one pool at a given size."""
    rows = []
    for (model, family, label), group in frame.groupby(["model_id", "task_family_id", "label"], sort=True):
        key = hashlib.sha256(f"{seed}:{size}:{model}:{family}:{label}".encode()).digest()
        order = np.random.default_rng(int.from_bytes(key[:8], "big")).permutation(group.index.to_numpy())
        count = len(order) // size
        if max_per_cell is not None:
            count = min(count, max_per_cell)
        for number in range(count):
            indices = order[number * size:(number + 1) * size]
            rows.append({"pool_id": f"{model}:{family}:{label}:{size}:{number}", "model_id": model,
                         "task_family_id": family, "label": int(label), "indices": indices.tolist(), "size": size})
    return rows


def pooled_probabilities(pools, prob, method="mean", embeddings=None, attention=None):
    p = validate_probabilities(prob)
    outputs = []
    for pool in pools:
        items = p[pool["indices"]]
        if method == "mean": out = items.mean(0)
        elif method == "majority":
            votes = np.bincount(items.argmax(1), minlength=4)
            out = votes / len(items)
        elif method == "logit":
            z = np.log(np.clip(items, 1e-7, 1)).mean(0)
            out = np.exp(z - z.max()); out /= out.sum()
        elif method in {"embedding", "stylometric", "attention"}:
            if embeddings is None or attention is None:
                raise ValueError(f"{method} requires learned pooling head and embeddings")
            out = attention.predict(embeddings[pool["indices"]])
        else: raise ValueError(method)
        outputs.append(out)
    return np.asarray(outputs)


def evaluate_pools(frame, prob, groups=None, embeddings=None, attention=None, seed=42, max_per_cell=None):
    results = {}
    for size in SIZES:
        pools = make_pools(frame, size, seed, max_per_cell)
        if not pools:
            results[str(size)] = {"status": "unavailable", "reason": "No complete disjoint pools"}
            continue
        y = np.asarray([x["label"] for x in pools])
        methods = ["majority", "mean", "logit"]
        if embeddings is not None and attention is not None:
            methods.append("attention")
        results[str(size)] = {}
        for method in methods:
            pp = pooled_probabilities(pools, prob, method, embeddings, attention)
            cluster = [f"{x['model_id']}:{x['task_family_id']}" for x in pools]
            results[str(size)][method] = summary(y, pp, cluster,
                                                  bootstrap=20 if max_per_cell is not None else 200)
        results[str(size)]["membership"] = [{k: v for k, v in pool.items() if k != "indices"}
                                               for pool in pools]
    return results


class AttentionPool:
    """Small train-only attention and class head over frozen tweet embeddings."""
    def __init__(self, input_dim, seed=42):
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.net = torch.nn.ModuleDict({"score": torch.nn.Linear(input_dim, 1),
                                        "head": torch.nn.Linear(input_dim, 4)})

    def fit(self, frame, embeddings, epochs=12, seed=42):
        torch = self.torch
        self.net.train()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=1e-3)
        pools = [p for size in (5, 10, 20) for p in make_pools(frame, size, seed)]
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            rng.shuffle(pools)
            for start in range(0, len(pools), 64):
                batch = pools[start:start + 64]
                length = max(len(p["indices"]) for p in batch)
                x = np.zeros((len(batch), length, embeddings.shape[1]), dtype=np.float32)
                valid = np.zeros((len(batch), length), dtype=bool)
                for i, pool in enumerate(batch):
                    count = len(pool["indices"])
                    x[i, :count] = embeddings[pool["indices"]]
                    valid[i, :count] = True
                features = torch.from_numpy(x)
                mask = torch.from_numpy(valid)
                scores = self.net["score"](features).squeeze(-1).masked_fill(~mask, -1e9)
                weights = torch.softmax(scores, dim=1)
                logits = self.net["head"]((weights[..., None] * features).sum(1))
                labels = torch.tensor([p["label"] for p in batch])
                loss = torch.nn.functional.cross_entropy(logits, labels)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        return self

    def predict(self, embeddings):
        torch = self.torch
        self.net.eval()
        with torch.inference_mode():
            x = torch.tensor(embeddings, dtype=torch.float32)
            weights = torch.softmax(self.net["score"](x).squeeze(-1), dim=0)
            return torch.softmax(self.net["head"]((weights[:, None] * x).sum(0)), dim=-1).numpy()


def stylometric_vectors(texts):
    """Length, punctuation, casing, hashtags, and function-word frequencies."""
    import re
    from .features import FUNCTION_WORDS
    rows = []
    for text in texts:
        words = re.findall(r"[A-Za-z']+", text)
        lower = [w.lower() for w in words]
        denominator = max(len(words), 1)
        rows.append([len(text), len(words), np.mean([len(w) for w in words]) if words else 0,
                     sum(w.isupper() for w in words) / denominator,
                     *[text.count(c) / max(len(text), 1) for c in "!?.,#@\n"],
                     *[lower.count(w) / denominator for w in sorted(FUNCTION_WORDS)]])
    return np.asarray(rows, dtype=np.float32)


def learned_mean_pool(frame_train, train_vectors, frame_test, test_vectors, size, seed=42, bootstrap=200):
    """Fit a head on training pools; inference uses disjoint held-out pools."""
    train_pools = make_pools(frame_train, size, seed)
    test_pools = make_pools(frame_test, size, seed)
    if not train_pools or not test_pools:
        return {"status": "unavailable", "reason": "No complete pools"}
    x_train = np.asarray([train_vectors[p["indices"]].mean(0) for p in train_pools])
    x_test = np.asarray([test_vectors[p["indices"]].mean(0) for p in test_pools])
    y_train = np.asarray([p["label"] for p in train_pools])
    y_test = np.asarray([p["label"] for p in test_pools])
    if len(set(y_train)) != 4:
        return {"status": "unavailable", "reason": "Training pools lack a class"}
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(x_train, y_train)
    return summary(y_test, model.predict_proba(x_test),
                   [p["task_family_id"] for p in test_pools], bootstrap=bootstrap)
