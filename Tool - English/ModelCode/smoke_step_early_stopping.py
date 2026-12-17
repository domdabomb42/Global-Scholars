"""Controlled validation sequence proving optimizer-step stopping within an epoch."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from shared.step_early_stopping import StepEarlyStopping


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.0]))

    def save_pretrained(self, directory, safe_serialization=True):
        path = Path(directory)
        save_file({"weight": self.weight.detach().cpu().clone()}, str(path / "model.safetensors"))
        (path / "config.json").write_text("{}", encoding="utf-8")


class TinyTokenizer:
    def save_pretrained(self, directory):
        (Path(directory) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def main():
    with tempfile.TemporaryDirectory(prefix="step-stop-smoke-") as folder:
        output = Path(folder)
        callback = StepEarlyStopping(output, TinyTokenizer(), patience=3,
                                     min_delta=.001, checkpoint_steps=100)
        model = TinyModel()
        control = SimpleNamespace(should_training_stop=False)
        losses = (1.0, .9995, .9994, .9993)
        for step, loss in zip((100, 200, 300, 400), losses):
            state = SimpleNamespace(global_step=step, epoch=step / 500)
            with torch.no_grad():
                model.weight.fill_(step / 1000)
            callback.on_log(None, state, control, logs={"loss": loss + .2})
            callback.on_step_end(None, state, control, model=model)
            callback.on_evaluate(None, state, control,
                                 metrics={"eval_loss": loss, "eval_macro_f1": .5,
                                          "eval_accuracy": .6, "eval_auroc": .7}, model=model)
            if step < 400:
                assert not control.should_training_stop
        assert control.should_training_stop and state.epoch == .8
        assert callback.best_step == 100 and callback.patience_counter == 3
        assert {p.name for p in callback.checkpoint_root.iterdir() if p.is_dir()} == {"best", "latest"}
        callback.restore_best(model)
        assert torch.allclose(model.weight, torch.tensor([.1]))
        history = [json.loads(line) for line in callback.history_path.read_text(encoding="utf-8").splitlines()]
        assert [row["patience_counter"] for row in history if row["event"] == "validation"] == [0, 1, 2, 3]
        assert all("validation_loss" in row and "macro_f1" in row and "accuracy" in row and "auroc" in row
                   for row in history if row["event"] == "validation")
        callback.finish(output / "best_loss")
        assert (output / "best_loss" / "model.safetensors").exists()
        assert not callback.checkpoint_root.exists()
        print("PASS: stopped at optimizer step 400 (epoch 0.8), restored step 100, kept model-only checkpoints")


if __name__ == "__main__":
    main()
