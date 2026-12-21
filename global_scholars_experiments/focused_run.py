"""Time-boxed, step-resumable checkpoint fine-tuning and ensemble assessment."""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import fingerprint
from .ensemble import calibrate, fit_temperature, fit_weights
from .metrics import summary
from .neural import ContrastiveBatches, Tokens, collator, contrastive_loss, infer
from .preview import model_paths, paired_comparison, partition, run as run_preview

MEMBERS = ("BERTweet", "DeBERTa", "mBERT", "char_svm", "contrastive")


class CheckpointContrastive(torch.nn.Module):
    """Continue the saved four-class classifier while regularizing its encoder."""
    def __init__(self, checkpoint):
        super().__init__()
        self.classifier = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True)
        if self.classifier.config.num_labels != 4 or tuple(
                self.classifier.config.id2label[i] for i in range(4)) != (
                    "Original", "NoHide", "Hide", "HideSmart"):
            raise ValueError(f"Incompatible four-class BERTweet checkpoint: {checkpoint}")

    def forward(self, input_ids, attention_mask, adversarial_weight=0):
        output = self.classifier(input_ids=input_ids, attention_mask=attention_mask,
                                 output_hidden_states=True)
        states = output.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1)
        embedding = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
        return output.logits.softmax(-1), embedding, None


def atomic_torch_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def save_resume(path, model, optimizer, scaler, epoch, next_batch, step, best_score):
    atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scaler": scaler.state_dict(), "epoch": epoch, "next_batch": next_batch,
                       "step": step, "best_score": best_score, "torch_rng": torch.get_rng_state(),
                       "cuda_rng": torch.cuda.get_rng_state_all(), "numpy_rng": np.random.get_state(),
                       "python_rng": random.getstate()}, path)


def resume_state(path, model, optimizer, scaler):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    return state["epoch"], state["next_batch"], state["step"], state["best_score"]


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def run(data, output, hours=2.0, max_epochs=100, seed=42, batch_size=8,
        accumulation=4, checkpoint_steps=100, smoke=False, base_name="BERTweet",
        train_only=False):
    if hours < 0 or max_epochs < 1 or batch_size < 4 or accumulation < 1:
        raise ValueError("Hours must be nonnegative; epochs, batch size, and accumulation must be positive")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    preview_root = output.parent / "preview"
    if not all((preview_root / f"{name}.npz").exists() for name in MEMBERS[:-1]):
        print("Preparing saved-model preview predictions", flush=True)
        run_preview(data, preview_root, seed)
    train = data[data.split.eq("train")].reset_index(drop=True)
    _, fit, assess, fit_families, assess_families = partition(data, seed)
    if smoke:
        train = (train.sample(frac=1, random_state=seed)
                 .groupby(["model_id", "task_family_id", "label"]).head(1).reset_index(drop=True))
        fit = fit.groupby(["model_id", "task_family_id", "label"]).head(2).reset_index(drop=True)
        assess = assess.groupby(["model_id", "task_family_id", "label"]).head(2).reset_index(drop=True)
    if base_name not in ("BERTweet", "DeBERTa", "mBERT"):
        raise ValueError(f"Unknown four-class checkpoint: {base_name}")
    base_path = str(model_paths()[base_name])
    config = {"train_fingerprint": fingerprint(train), "fit_fingerprint": fingerprint(fit),
              "assess_fingerprint": fingerprint(assess), "seed": seed, "base": base_path,
              "batch_size": batch_size, "accumulation": accumulation, "contrastive_weight": .1,
              "class_order": ["Original", "NoHide", "Hide", "HideSmart"],
              "initialization": "complete_four_class_checkpoint", "base_name": base_name}
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config and not smoke:
        raise RuntimeError("Training data or fixed settings changed; choose a new --output directory")
    write_json(config_path, config)
    if not torch.cuda.is_available() and not smoke:
        raise RuntimeError("Focused training requires CUDA; use the existing GPU-enabled virtual environment")
    if torch.cuda.is_available() and not smoke and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise RuntimeError("Less than 2 GB GPU memory is free; close other GPU workloads before training")
    device = ("cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3 * 1024**3
              else "cpu") if smoke else "cuda"
    effective_accumulation = 1 if smoke else accumulation
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    model_ids = {v: i for i, v in enumerate(sorted(data.model_id.unique()))}
    topic_ids = {v: i for i, v in enumerate(sorted(data.task_family_id.unique()))}
    datasets = {"train": Tokens(train, tokenizer, None if smoke else output / "train_tokens.pt", model_ids, topic_ids),
                "fit": Tokens(fit, tokenizer, None if smoke else output / "fit_tokens.pt", model_ids, topic_ids),
                "assess": Tokens(assess, tokenizer, None if smoke else output / "assess_tokens.pt", model_ids, topic_ids)}
    loaders = {name: DataLoader(datasets[name], batch_size=8 if smoke else 16,
                                collate_fn=collator(tokenizer)) for name in ("fit", "assess")}
    model = CheckpointContrastive(base_path)
    model.classifier.gradient_checkpointing_enable()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    state_path = output / "resume.pt"
    epoch = 0; next_batch = 0; step = 0; best_score = -1.0
    if state_path.exists() and not smoke:
        epoch, next_batch, step, best_score = resume_state(state_path, model, optimizer, scaler)
        print(f"Resumed epoch {epoch + 1}, batch {next_batch}, optimizer step {step}", flush=True)
    started = time.monotonic()
    train_deadline = None if hours == 0 else started + hours * 3600 - (
        0 if smoke else min(300, hours * 3600 * .1))
    last_epoch = epoch
    stopped_for_time = False
    while epoch < max_epochs:
        sampler = ContrastiveBatches(train, batch_size, seed + epoch)
        loader = DataLoader(datasets["train"], batch_sampler=sampler, collate_fn=collator(tokenizer))
        model.train(); optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            if batch_index < next_batch: continue
            if (train_deadline is not None and batch_index == next_batch
                    and time.monotonic() >= train_deadline and step > 0):
                stopped_for_time = True
                break
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                p, embedding, _ = model(batch["input_ids"].to(device),
                                        batch["attention_mask"].to(device))
                labels = batch["labels"].to(device)
                loss = F.nll_loss(torch.log(p.clamp(min=1e-8)), labels)
                loss = loss + .1 * contrastive_loss(embedding, labels,
                    batch["generators"].to(device), batch["topics"].to(device))
                loss = loss / effective_accumulation
            scaler.scale(loss).backward()
            if (batch_index + 1) % effective_accumulation == 0 or batch_index + 1 == len(loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                step += 1
                next_batch = batch_index + 1
                if not smoke and step % checkpoint_steps == 0:
                    save_resume(state_path, model, optimizer, scaler, epoch, next_batch, step, best_score)
                    elapsed = time.monotonic() - started
                    update = {"epoch": epoch + 1, "batch": next_batch,
                              "optimizer_step": step, "elapsed_hours": round(elapsed / 3600, 2)}
                    if train_deadline is not None:
                        update["remaining_hours"] = round(max(0, train_deadline - time.monotonic()) / 3600, 2)
                    print(json.dumps(update), flush=True)
            if smoke: stopped_for_time = True; break
        if stopped_for_time:
            break
        # Select the best model using calibration families only.
        fit_prob, _ = infer(model, loaders["fit"], device)
        score = summary(fit.label, fit_prob, bootstrap=0)["four_class_macro_f1"]
        if score > best_score:
            best_score = score
            if not smoke: atomic_torch_save(model.state_dict(), output / "best.pt")
        epoch += 1; last_epoch = epoch; next_batch = 0
        if not smoke:
            save_resume(state_path, model, optimizer, scaler, epoch, 0, step, best_score)
        print(json.dumps({"completed_epochs": epoch, "calibration_macro_f1": score,
                          "optimizer_step": step}), flush=True)
    if not smoke:
        save_resume(state_path, model, optimizer, scaler, epoch, next_batch, step, best_score)
    # A timed stop can occur midway through an epoch. Assess the latest trained weights.
    model.eval()
    fit_prob, _ = infer(model, loaders["fit"], device)
    assess_prob, _ = infer(model, loaders["assess"], device)
    current_score = summary(fit.label, fit_prob, bootstrap=0)["four_class_macro_f1"]
    if current_score > best_score:
        best_score = current_score
        if not smoke:
            atomic_torch_save(model.state_dict(), output / "best.pt")
            save_resume(state_path, model, optimizer, scaler, epoch, next_batch, step, best_score)
    if not smoke:
        # Reporting uses the best calibration checkpoint; resume.pt keeps the latest optimizer state.
        model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
        fit_prob, _ = infer(model, loaders["fit"], device)
        assess_prob, _ = infer(model, loaders["assess"], device)
        np.savez_compressed(output / "selected_predictions.npz", fit=fit_prob, assess=assess_prob)
    if train_only and not smoke:
        progress = {"model": base_name, "epoch": epoch, "next_batch": next_batch,
                    "optimizer_steps": step, "max_epochs": max_epochs,
                    "best_calibration_macro_f1": best_score,
                    "latest_calibration_macro_f1": current_score,
                    "stopped_for_time": stopped_for_time,
                    "elapsed_hours": (time.monotonic() - started) / 3600,
                    "fit_families": fit_families, "assessment_families": assess_families}
        write_json(output / "progress.json", progress)
        print(f"{base_name}: saved step {step}; completed epochs {epoch}", flush=True)
        return progress
    original = {}
    for name in MEMBERS[:-1]:
        p = np.load(preview_root / f"{name}.npz")["probabilities"]
        if len(p) != 1440 or smoke:
            if smoke: continue
            raise ValueError(f"Preview prediction cache has incompatible rows for {name}")
        original[name] = (p[:len(fit)], p[len(fit):])
    if smoke:
        print("Focused training smoke passed; no large checkpoint was written", flush=True)
        return {"steps": step, "calibration_macro_f1": current_score}
    original["contrastive"] = (fit_prob, assess_prob)
    blocks_fit = [original[name][0] for name in MEMBERS]
    blocks_assess = [original[name][1] for name in MEMBERS]
    weights = fit_weights(blocks_fit, fit.label.to_numpy())
    combined_fit = np.average(blocks_fit, axis=0, weights=weights)
    combined_assess = np.average(blocks_assess, axis=0, weights=weights)
    temperature = fit_temperature(combined_fit, fit.label.to_numpy())
    ensemble = calibrate(combined_assess, temperature)
    reports = {}; calibrated = {}
    for name in ("BERTweet", "DeBERTa", "mBERT"):
        individual_temp = fit_temperature(original[name][0], fit.label.to_numpy())
        calibrated[name] = calibrate(original[name][1], individual_temp)
        reports[name] = summary(assess.label, calibrated[name], assess.task_family_id)
    reports["focused_ensemble"] = summary(assess.label, ensemble, assess.task_family_id)
    reports["contrastive"] = summary(assess.label, assess_prob, assess.task_family_id)
    changes = {name: paired_comparison(assess, ensemble, calibrated[name], seed, replicates=200)
               for name in ("BERTweet", "DeBERTa", "mBERT")}
    progress = {"epoch": epoch, "next_batch": next_batch, "optimizer_steps": step,
                "max_epochs": max_epochs, "best_calibration_macro_f1": best_score,
                "latest_calibration_macro_f1": current_score,
                "stopped_for_time": stopped_for_time, "elapsed_hours": (time.monotonic() - started) / 3600,
                "fit_families": fit_families, "assessment_families": assess_families,
                "ensemble_weights": dict(zip(MEMBERS, weights.tolist()))}
    write_json(output / "progress.json", progress)
    write_json(output / "results.json", {"progress": progress, "models": reports,
                                         "ensemble_vs_original_models": changes})
    rows = [{"model": name, "accuracy": values["four_class_accuracy"],
             "macro_f1": values["four_class_macro_f1"], "binary_auroc": values["binary_auroc"]}
            for name, values in reports.items()]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# Focused ensemble run", "",
             "The saved four-class BERTweet classifier was fine-tuned with contrastive loss. DeBERTa and mBERT stayed frozen; the character SVM was reused. Ensemble weights use calibration families only; assessment families and final test were withheld from fitting.",
             "", f"Optimizer steps: {step}; completed epochs: {epoch}; next batch: {next_batch}.",
             f"Elapsed: {progress['elapsed_hours']:.2f} hours. Results use the best calibration checkpoint; repeating the same command resumes training from the latest optimizer state.", "",
             "| Model | Accuracy | Macro F1 | Binary AUROC |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | {row['binary_auroc']:.3f} |")
    lines += ["", "## Ensemble change versus original checkpoints", "",
              "Changes are percentage points; positive means the ensemble did better.", "",
              "| Original model | Accuracy change | Macro F1 change | Binary AUROC change |",
              "|---|---:|---:|---:|"]
    for name, values in changes.items():
        lines.append(f"| {name} | {100 * values['four_class_accuracy']['difference']:+.1f} | "
                     f"{100 * values['four_class_macro_f1']['difference']:+.1f} | "
                     f"{100 * values['binary_auroc']['difference']:+.1f} |")
    lines += ["", "Only four assessment prompt families are available; see results.json for clustered intervals and per-class metrics. Repeatedly inspecting this assessment set can bias later choices. No final test predictions were used.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Focused report: {output / 'report.md'}", flush=True)
    return progress
