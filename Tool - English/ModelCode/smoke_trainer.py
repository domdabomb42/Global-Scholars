"""One optimizer-step integration check for shared step stopping."""
import gc
import tempfile
from pathlib import Path

import pandas as pd
import torch
from transformers import DataCollatorWithPadding, TrainingArguments

from shared.core import MODELS, ROOT, TweetDataset, model_for, tokenizer_for
from shared.step_early_stopping import StepEarlyStopping
from train import WeightedTrainer, validation_metrics


def main():
    for name in ('BERTweet_Binary', 'DeBERTa_4Class'):
        checkpoint, n_labels, _, _ = MODELS[name]
        data = pd.DataFrame({'text': ['A short English test tweet about weather.',
                                      'A different short tweet about local news.',
                                      'A third sample about an election.',
                                      'A final sample about a community event.'],
                             'label4': [0, 1, 2, 3]})
        tokenizer = tokenizer_for(checkpoint)
        model = model_for(checkpoint, n_labels)
        with tempfile.TemporaryDirectory(prefix='smoke-', dir=ROOT) as work:
            args = TrainingArguments(
                output_dir=work, max_steps=1, learning_rate=2e-5,
                per_device_train_batch_size=2, per_device_eval_batch_size=2,
                bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={'use_reentrant': False},
                eval_strategy='steps', eval_steps=1, save_strategy='no',
                save_only_model=True, save_safetensors=True,
                load_best_model_at_end=False,
                report_to='none', logging_steps=1)
            callback = StepEarlyStopping(Path(work), tokenizer, patience=3,
                                         min_delta=.001, checkpoint_steps=1)
            trainer = WeightedTrainer(
                model=model, args=args,
                train_dataset=TweetDataset(data, tokenizer, n_labels == 2, 128),
                eval_dataset=TweetDataset(data, tokenizer, n_labels == 2, 128),
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=validation_metrics,
                callbacks=[callback],
                class_weights=torch.tensor([2/3, 2.0]) if n_labels == 2 else None)
            trainer.train()
            callback.restore_best(trainer.model)
            best = callback.best_dir
            assert best.exists() and (best / 'model.safetensors').exists()
            assert not (best / 'optimizer.pt').exists()
            assert not (best / 'scheduler.pt').exists()
            assert not list(best.glob('rng_state*'))
            periodic = callback.checkpoint_root / 'latest'
            assert (periodic / 'model.safetensors').exists()
            assert not (periodic / 'optimizer.pt').exists()
            assert not (periodic / 'scheduler.pt').exists()
            print(f'{name}: one-step Trainer, validation, best safetensors, and restore passed', flush=True)
            del trainer
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == '__main__': main()
