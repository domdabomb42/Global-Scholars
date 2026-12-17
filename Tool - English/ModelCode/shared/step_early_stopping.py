"""Model-only, optimizer-step checkpointing with validation-loss early stopping."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import TrainerCallback


class StepEarlyStopping(TrainerCallback):
    def __init__(self, output: Path, tokenizer, patience=3, min_delta=.001,
                 checkpoint_steps=100):
        self.output = Path(output)
        self.tokenizer = tokenizer
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_steps = checkpoint_steps
        self.best_loss = math.inf
        self.best_step = None
        self.best_metrics = None
        self.patience_counter = 0
        self.latest_train_loss = None
        self.started = time.monotonic()
        self.checkpoint_root = self.output / "step_checkpoints"
        self.history_path = self.output / "training_history.jsonl"

    @property
    def best_dir(self):
        return self.checkpoint_root / "best"

    def _record(self, row):
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False, default=float) + "\n")

    def _save_model(self, model, destination, step):
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".writing-", dir=self.checkpoint_root))
        try:
            model.save_pretrained(staging, safe_serialization=True)
            self.tokenizer.save_pretrained(staging)
            (staging / "checkpoint_info.json").write_text(json.dumps({
                "optimizer_step": step, "model_only": True, "resume_supported": False},
                indent=2), encoding="utf-8")
            if destination.exists():
                shutil.rmtree(destination)
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step > 0 and state.global_step % self.checkpoint_steps == 0:
            if model is None:
                raise RuntimeError("Training model is unavailable for a step checkpoint")
            self._save_model(model, self.checkpoint_root / "latest", state.global_step)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.latest_train_loss = float(logs["loss"])
            self._record({"event": "train", "step": state.global_step, "epoch": state.epoch,
                          "training_loss": self.latest_train_loss,
                          "patience_counter": self.patience_counter,
                          "best_validation_loss": None if not math.isfinite(self.best_loss) else self.best_loss,
                          "best_checkpoint_step": self.best_step})
        return control

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if metrics is None or "eval_loss" not in metrics:
            raise RuntimeError("Validation loss is required for early stopping")
        loss = float(metrics["eval_loss"])
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss at step {state.global_step}")
        improved = self.best_step is None or self.best_loss - loss >= self.min_delta
        if improved:
            if model is None:
                raise RuntimeError("Training model is unavailable for a best checkpoint")
            self._save_model(model, self.best_dir, state.global_step)
            self.best_loss = loss
            self.best_step = state.global_step
            self.best_metrics = dict(metrics)
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        row = {"event": "validation", "step": state.global_step, "epoch": state.epoch,
               "training_loss": self.latest_train_loss, "validation_loss": loss,
               "macro_f1": metrics.get("eval_macro_f1"),
               "accuracy": metrics.get("eval_accuracy"), "auroc": metrics.get("eval_auroc"),
               "patience_counter": self.patience_counter,
               "best_validation_loss": self.best_loss,
               "best_checkpoint_step": self.best_step,
               "improved_by_min_delta": improved}
        self._record(row)
        print(f"validation step={state.global_step} loss={loss:.4f} "
              f"best={self.best_loss:.4f}@{self.best_step} "
              f"patience={self.patience_counter}/{self.patience}", flush=True)
        if self.patience_counter >= self.patience:
            control.should_training_stop = True
        return control

    def restore_best(self, model):
        if self.best_step is None or not (self.best_dir / "model.safetensors").exists():
            raise RuntimeError("No model-only best validation checkpoint was saved")
        weights = load_file(str(self.best_dir / "model.safetensors"), device="cpu")
        model.load_state_dict(weights, strict=True)
        del weights
        return self.best_dir

    def finish(self, destination: Path):
        if self.best_step is None:
            raise RuntimeError("Cannot finish training without validation")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        self.best_dir.rename(destination)
        shutil.rmtree(self.checkpoint_root, ignore_errors=True)
        return destination
