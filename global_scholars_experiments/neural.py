"""Flat, hierarchical, contrastive, and generator-adversarial transformer training."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from .metrics import by_generator, summary

BASES = {"BERTweet": "vinai/bertweet-base", "DeBERTa": "microsoft/deberta-v3-base"}


def local_base(name):
    root = Path(__file__).resolve().parents[1] / "Tool - English" / "ModelCode" / "PromptDiversityV2" / "fourClassCombined" / "run"
    candidates = [p / name / "model" for p in root.glob("*") if (p / name / "model" / "config.json").exists()]
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    return BASES[name]


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.weight * gradient, None


class Model(nn.Module):
    def __init__(self, base, mode="flat", generator_count=4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        hidden = self.encoder.config.hidden_size
        self.mode = mode
        self.four = nn.Linear(hidden, 4)
        self.binary = nn.Linear(hidden, 2)
        self.russian = nn.Linear(hidden, 3)
        self.generator = nn.Linear(hidden, generator_count)

    def forward(self, input_ids, attention_mask, adversarial_weight=0):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        embedding = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
        if self.mode == "hierarchical":
            b = self.binary(embedding).softmax(-1)
            r = self.russian(embedding).softmax(-1)
            prob = torch.cat((b[:, :1], b[:, 1:] * r), dim=1)
        else:
            prob = self.four(embedding).softmax(-1)
        generator_logits = self.generator(Reverse.apply(embedding, adversarial_weight))
        return prob, embedding, generator_logits


def contrastive_loss(embedding, label, generator, topic, temperature=.1):
    z = F.normalize(embedding.float(), dim=1)
    sim = (z @ z.T).float() / temperature
    same_label = label[:, None] == label[None, :]
    same_generator = generator[:, None] == generator[None, :]
    same_topic = topic[:, None] == topic[None, :]
    diagonal = torch.eye(len(label), dtype=torch.bool, device=label.device)
    positive = same_label & ~same_generator & ~same_topic & ~diagonal
    hard_negative = ~same_label & same_generator & same_topic
    allowed = (positive | hard_negative) & ~diagonal
    valid = positive.any(1) & hard_negative.any(1)
    if not valid.any():
        return embedding.sum() * 0
    denominator = torch.logsumexp(sim.masked_fill(~allowed, -1e9), dim=1)
    log_prob = sim - denominator[:, None]
    per_row = -(log_prob * positive).sum(1) / positive.sum(1).clamp(min=1)
    return per_row[valid].mean()


class Tokens(Dataset):
    def __init__(self, frame, tokenizer, cache, model_ids, topic_ids, max_length=128):
        cache = Path(cache) if cache is not None else None
        if cache is not None and cache.exists():
            self.encodings = torch.load(cache, weights_only=True)
        else:
            self.encodings = dict(tokenizer(frame.text.tolist(), truncation=True, max_length=max_length,
                                            padding=False))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.encodings, cache)
        self.labels = frame.label.to_numpy()
        self.generators = frame.model_id.map(model_ids).to_numpy()
        self.topics = frame.task_family_id.map(topic_ids).to_numpy()

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        return {k: self.encodings[k][i] for k in ("input_ids", "attention_mask")} | {
            "labels": int(self.labels[i]), "generators": int(self.generators[i]), "topics": int(self.topics[i])}


class ContrastiveBatches:
    """Each quartet includes a cross-model/topic positive and matched hard negative."""
    def __init__(self, frame, batch_size, seed):
        if batch_size < 4: raise ValueError("Contrastive batch size must be at least 4")
        self.frame = frame.reset_index(drop=True)
        self.batch_size = batch_size
        self.seed = seed
        self.indices = np.arange(len(frame))
        self.by_model_topic = {k: g.index.to_numpy() for k, g in self.frame.groupby(["model_id", "task_family_id"])}
        self.by_label = {k: g.index.to_numpy() for k, g in self.frame.groupby("label")}
        self.candidates = {}
        for (model, topic, label), group in self.frame.groupby(["model_id", "task_family_id", "label"]):
            matched = self.by_model_topic[(model, topic)]
            negative = matched[self.frame.label.to_numpy()[matched] != label]
            same = self.by_label[label]
            positive = same[(self.frame.model_id.to_numpy()[same] != model) &
                            (self.frame.task_family_id.to_numpy()[same] != topic)]
            self.candidates[(model, topic, label)] = (negative, positive)

    def __len__(self): return max(1, len(self.frame) // self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(len(self)):
            batch = []
            while len(batch) + 3 <= self.batch_size:
                anchor = int(rng.choice(self.indices))
                row = self.frame.iloc[anchor]
                negative, positive = self.candidates[(row.model_id, row.task_family_id, row.label)]
                if len(negative) == 0 or len(positive) == 0: continue
                batch.extend((anchor, int(rng.choice(negative)), int(rng.choice(positive))))
            while len(batch) < self.batch_size:
                batch.append(int(rng.choice(self.indices)))
            yield batch


def pd_codes(series):
    import pandas as pd
    return pd.Categorical(series).codes


def collator(tokenizer):
    pad = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    def batch(rows):
        metadata = {k: torch.tensor([r[k] for r in rows]) for k in ("labels", "generators", "topics")}
        inputs = pad([{k: r[k] for k in ("input_ids", "attention_mask")} for r in rows])
        return inputs | metadata
    return batch


def infer(model, loader, device):
    model.eval(); probs = []; embeds = []
    with torch.inference_mode():
        for batch in loader:
            p, e, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            probs.append(p.float().cpu().numpy()); embeds.append(e.float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(embeds)


def train(frame, output, base="BERTweet", mode="flat", contrastive_weight=0., adversarial_weight=0.,
          epochs=3, batch_size=8, accumulation=4, seed=42, smoke=False):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    split = {s: frame.loc[frame.split.eq(s)].reset_index(drop=True) for s in ("train", "validation", "test")}
    if smoke:
        split = {s: d.groupby(["model_id", "label"], group_keys=False).head(2).reset_index(drop=True)
                 for s, d in split.items()}
    base_path = local_base(base)
    tokenizer = AutoTokenizer.from_pretrained(base_path, use_fast=True)
    model_ids = {v: i for i, v in enumerate(sorted(frame.model_id.unique()))}
    topic_ids = {v: i for i, v in enumerate(sorted(frame.task_family_id.unique()))}
    datasets = {s: Tokens(d, tokenizer, None if smoke else output / f"tokenized_{s}.pt",
                          model_ids, topic_ids) for s, d in split.items()}
    loaders = {}
    for s in split:
        if s == "train" and contrastive_weight:
            loaders[s] = DataLoader(datasets[s], batch_sampler=ContrastiveBatches(split[s], batch_size, seed),
                                    collate_fn=collator(tokenizer))
        else:
            loaders[s] = DataLoader(datasets[s], batch_size=batch_size, shuffle=(s == "train"),
                                    collate_fn=collator(tokenizer))
    train_inference_loader = DataLoader(datasets["train"], batch_size=batch_size,
                                        shuffle=False, collate_fn=collator(tokenizer))
    device = "cpu" if smoke else "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(base_path, mode, frame.model_id.nunique()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    state_path = output / "resume.pt"
    first = 0; best = -1
    best_state = None
    if state_path.exists() and not smoke:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        first = state["epoch"] + 1; best = state["best"]
    start = time.perf_counter()
    for epoch in range(first, 1 if smoke else epochs):
        model.train(); optimizer.zero_grad()
        for step, batch in enumerate(loaders["train"]):
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                p, embedding, generator_logits = model(batch["input_ids"].to(device),
                    batch["attention_mask"].to(device), adversarial_weight)
                y = batch["labels"].to(device)
                loss = F.nll_loss(torch.log(p.clamp(min=1e-8)), y)
                if mode == "hierarchical":
                    # The second head is trained only on Russian-prompted rows through the joint likelihood.
                    pass
                if contrastive_weight:
                    loss = loss + contrastive_weight * contrastive_loss(embedding, y,
                        batch["generators"].to(device), batch["topics"].to(device))
                if adversarial_weight:
                    loss = loss + F.cross_entropy(generator_logits, batch["generators"].to(device))
                loss = loss / accumulation
            scaler.scale(loss).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(loaders["train"]):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            if smoke: break
        val, _ = infer(model, loaders["validation"], device)
        score = summary(split["validation"].label, val, bootstrap=0)["four_class_macro_f1"]
        if score > best:
            best = score
            if smoke:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                temporary = output / "best.pt.tmp"
                torch.save(model.state_dict(), temporary)
                temporary.replace(output / "best.pt")
        if not smoke:
            temporary = output / "resume.pt.tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "best": best}, temporary)
            temporary.replace(state_path)
        elapsed = time.perf_counter() - start
        remaining = (epochs - epoch - 1) * elapsed / (epoch - first + 1)
        print(json.dumps({"variant": output.name, "epoch": epoch + 1,
                          "validation_macro_f1": score, "elapsed_seconds": round(elapsed, 1),
                          "estimated_remaining_seconds": round(max(0, remaining), 1)}), flush=True)
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state if smoke else torch.load(output / "best.pt", map_location=device, weights_only=True))
    predictions = {}; embeddings = {}; inference_seconds = {}
    for name in ("train", "validation", "test"):
        start = time.perf_counter()
        predictions[name], embeddings[name] = infer(
            model, train_inference_loader if name == "train" else loaders[name], device)
        inference_seconds[name] = time.perf_counter() - start
    np.savez_compressed(output / "predictions.npz", **predictions,
                        **{f"{name}_binary": 1 - p[:, 0] for name, p in predictions.items()})
    if not smoke:
        np.savez_compressed(output / "embeddings.npz", **embeddings)
        tokenizer.save_pretrained(output / "tokenizer")
        (output / "model_config.json").write_text(json.dumps({"base": base_path, "mode": mode,
            "classes": ["Original", "NoHide", "Hide", "HideSmart"], "seed": seed}), encoding="utf-8")
    result = {"variant": output.name, "base": base, "mode": mode,
              "contrastive_weight": contrastive_weight, "adversarial_weight": adversarial_weight,
              "train_predictions_aligned": True,
              "train_seconds": train_seconds, "inference_seconds": inference_seconds,
              "validation": summary(split["validation"].label, predictions["validation"], bootstrap=0),
              "test": summary(split["test"].label, predictions["test"], split["test"].task_family_id,
                              bootstrap=20 if smoke else 200),
              "by_generator": by_generator(split["test"], predictions["test"])}
    if not smoke:
        (output / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        # Optimizer state is only needed while a variant is incomplete.
        if state_path.exists(): state_path.unlink()
    return result


def repair_train_outputs(frame, output, batch_size=8):
    """Regenerate ordered train arrays from completed models without retraining."""
    output = Path(output)
    train = frame.loc[frame.split.eq("train")].reset_index(drop=True)
    model_ids = {v: i for i, v in enumerate(sorted(frame.model_id.unique()))}
    topic_ids = {v: i for i, v in enumerate(sorted(frame.task_family_id.unique()))}
    for config_path in sorted(output.glob("*/model_config.json")):
        dest = config_path.parent
        report_path = dest / "complete.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("train_predictions_aligned"):
            continue
        print(f"Repairing ordered train predictions and embeddings for {dest.name}", flush=True)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(dest / "tokenizer", local_files_only=True)
        dataset = Tokens(train, tokenizer, dest / "tokenized_train.pt", model_ids, topic_ids)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collator(tokenizer))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = Model(config["base"], config["mode"], len(model_ids))
        model.load_state_dict(torch.load(dest / "best.pt", map_location="cpu", weights_only=True))
        model.to(device)
        started = time.perf_counter()
        probabilities, vectors = infer(model, loader, device)
        if len(probabilities) != len(train) or len(vectors) != len(train):
            raise RuntimeError(f"Ordered train inference has wrong length for {dest.name}")
        for filename, replacements in (
                ("predictions.npz", {"train": probabilities, "train_binary": 1 - probabilities[:, 0]}),
                ("embeddings.npz", {"train": vectors})):
            target = dest / filename
            with np.load(target) as saved:
                values = {key: saved[key] for key in saved.files}
            values.update(replacements)
            temporary = dest / f"{target.stem}.tmp.npz"
            np.savez_compressed(temporary, **values)
            temporary.replace(target)
        report["train_predictions_aligned"] = True
        report.setdefault("inference_seconds", {})["train_repair"] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        del model
        if device == "cuda": torch.cuda.empty_cache()
