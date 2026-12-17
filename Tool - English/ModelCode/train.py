"""Fresh fine-tuning with one best, model-only checkpoint per classifier."""
from __future__ import annotations

import argparse
import gc
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (DataCollatorWithPadding, Trainer,
                          TrainerCallback, TrainingArguments)

from shared.core import (MODELS, ROOT, TweetDataset, load_split, model_for,
                         save_json, seed_all, tokenizer_for)
from shared.step_early_stopping import StepEarlyStopping


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        # Our loss is a per-batch mean, independent of num_items_in_batch.
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        weights = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss

class ConsoleProgress(TrainerCallback):
    def __init__(self):
        self.started = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or 'loss' not in logs:
            return
        elapsed = time.monotonic() - self.started
        eta = elapsed * (state.max_steps - state.global_step) / max(state.global_step, 1)
        memory = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        norm = logs.get('grad_norm')
        norm_text = f'{norm:.3g}' if isinstance(norm, (int, float)) else 'n/a'
        print(f"step={state.global_step}/{state.max_steps} loss={logs['loss']:.4f} "
              f"grad_norm={norm_text} lr={logs.get('learning_rate', 0):.2e} "
              f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m gpu_peak={memory:.2f}GiB", flush=True)
        if isinstance(norm, (int, float)) and not math.isfinite(norm):
            raise FloatingPointError('Non-finite gradient norm; training stopped before saving another model. '
                                     'Inspect the last loss and try --precision fp32 or a lower learning rate.')


def validation_metrics(prediction):
    logits = np.asarray(prediction.predictions)
    labels = np.asarray(prediction.label_ids)
    predicted = logits.argmax(axis=-1)
    probabilities = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1).numpy()
    result = {'macro_f1': f1_score(labels, predicted, average='macro', zero_division=0),
              'accuracy': accuracy_score(labels, predicted)}
    if len(np.unique(labels)) == probabilities.shape[1]:
        result['auroc'] = (roc_auc_score(labels, probabilities[:, 1])
                           if probabilities.shape[1] == 2 else
                           roc_auc_score(labels, probabilities, multi_class='ovr'))
    return result


def precision_flags(choice):
    available = torch.cuda.is_available()
    bf16_supported = available and torch.cuda.is_bf16_supported()
    if choice == 'bf16' and not bf16_supported:
        raise RuntimeError('BF16 was requested but this GPU does not support it')
    if choice == 'fp16' and not available:
        raise RuntimeError('FP16 training requires CUDA')
    bf16 = bf16_supported if choice == 'auto' else choice == 'bf16'
    fp16 = (available and not bf16_supported) if choice == 'auto' else choice == 'fp16'
    return bf16, fp16


def train(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch or explicitly pass --allow-cpu.')
    seed_all(args.seed)
    checkpoint, n_labels, default_batch, default_accumulation = MODELS[args.model]
    binary = n_labels == 2
    if args.robustness and not binary:
        raise ValueError('Robustness training applies only to binary classifiers')
    train_df, val_df = load_split('train'), load_split('validation')
    if args.robustness:
        train_df = train_df.loc[train_df.label4.isin([0, 1])]
        val_df = val_df.loc[val_df.label4.isin([0, 1])]
    tokenizer = tokenizer_for(checkpoint)
    # Trainer initializes gradient checkpointing once, with non-reentrant autograd.
    model = model_for(checkpoint, n_labels)
    counts = np.bincount((train_df.label4 > 0).to_numpy(dtype=int), minlength=2) if binary else None
    weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float) if binary else None
    batch_size = args.batch_size or max(1, default_batch // 2)
    accumulation = args.gradient_accumulation or default_accumulation * 2
    bf16, fp16 = precision_flags(args.precision)
    output = ROOT / args.model / ('robustness' if args.robustness else 'standard')
    output.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(output / 'step_checkpoints', ignore_errors=True)
    (output / 'training_history.jsonl').unlink(missing_ok=True)
    settings = {'model': args.model, 'checkpoint': checkpoint, 'binary': binary,
                'robustness': args.robustness, 'max_length': args.max_length,
                'train_rows': len(train_df), 'validation_rows': len(val_df),
                'class_weights': weights.tolist() if weights is not None else None,
                'batch_size': batch_size, 'gradient_accumulation': accumulation,
                'effective_batch_size': batch_size * accumulation,
                'precision': 'bf16' if bf16 else 'fp16' if fp16 else 'fp32',
                'eval_steps': args.eval_steps, 'max_epochs': args.epochs,
                'early_stopping_patience': args.patience,
                'early_stopping_threshold': args.early_stopping_threshold,
                'gradient_checkpointing': args.gradient_checkpointing,
                'checkpoint_steps': args.checkpoint_steps,
                'seed': args.seed}
    save_json(output / 'run_config.json', settings)
    started = time.monotonic()
    trainer = None
    try:
        with tempfile.TemporaryDirectory(prefix='fresh-', dir=output) as work:
            early_stop = StepEarlyStopping(output, tokenizer, patience=args.patience,
                                           min_delta=args.early_stopping_threshold,
                                           checkpoint_steps=args.checkpoint_steps)
            training_args = TrainingArguments(
                output_dir=work, num_train_epochs=args.epochs, learning_rate=args.learning_rate,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=args.eval_batch_size or batch_size,
                gradient_accumulation_steps=accumulation, weight_decay=args.weight_decay,
                warmup_ratio=args.warmup_ratio, bf16=bf16, fp16=fp16,
                seed=args.seed, data_seed=args.seed, optim='adamw_torch',
                gradient_checkpointing=args.gradient_checkpointing,
                gradient_checkpointing_kwargs={'use_reentrant': False} if args.gradient_checkpointing else None,
                eval_strategy='steps', eval_steps=args.eval_steps,
                save_strategy='no', save_only_model=True,
                save_safetensors=True, load_best_model_at_end=False,
                eval_accumulation_steps=8, logging_steps=args.log_steps,
                report_to='none', dataloader_num_workers=0)
            trainer = WeightedTrainer(
                model=model, args=training_args,
                train_dataset=TweetDataset(train_df, tokenizer, binary, args.max_length),
                eval_dataset=TweetDataset(val_df, tokenizer, binary, args.max_length),
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=validation_metrics,
                callbacks=[ConsoleProgress(), early_stop],
                class_weights=weights)
            trainer.train()  # Always starts from the original pretrained checkpoint.
            if early_stop.best_step is None:
                trainer.evaluate()
            early_stop.restore_best(trainer.model)
            best_path = early_stop.finish(output / 'best')
            save_json(best_path / 'validation_metrics.json', early_stop.best_metrics)
            save_json(output / 'training_summary.json', {
                'seconds': time.monotonic() - started,
                'best_validation_loss': early_stop.best_loss,
                'best_checkpoint_step': early_stop.best_step,
                'patience_counter': early_stop.patience_counter,
                'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0,
                'precision': settings['precision'], 'effective_batch_size': settings['effective_batch_size']})
            print(f"Saved best model to {output / 'best'}", flush=True)
    finally:
        del trainer, model, tokenizer, train_df, val_df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--robustness', action='store_true')
    p.add_argument('--epochs', type=float, default=5)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--eval-batch-size', type=int)
    p.add_argument('--gradient-accumulation', type=int)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--warmup-ratio', type=float, default=.06)
    p.add_argument('--eval-steps', type=int, default=100)
    p.add_argument('--checkpoint-steps', type=int, default=100,
                   help='Save a model-only snapshot every N optimizer steps')
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--early-stopping-threshold', type=float, default=.001)
    p.add_argument('--log-steps', type=int, default=20)
    p.add_argument('--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-cpu', action='store_true')
    args = p.parse_args()
    if args.checkpoint_steps <= 0 or args.eval_steps <= 0 or args.patience <= 0:
        p.error('--checkpoint-steps, --eval-steps and --patience must be positive')
    if args.early_stopping_threshold < 0 or args.epochs <= 0 or args.epochs > 5:
        p.error('--early-stopping-threshold must be nonnegative and --epochs must be in (0, 5]')
    train(args)
