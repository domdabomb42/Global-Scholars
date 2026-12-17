"""Tiny forward/backward checks for all four configurations; no optimizer step."""
import gc

import torch
from transformers import DataCollatorWithPadding, TrainingArguments

from shared.core import MODELS, model_for, tokenizer_for
from train import precision_flags


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the RTX 3060 smoke test')
    bf16, fp16 = precision_flags('auto')
    assert bf16 and not fp16, 'This RTX 3060 test expects BF16 support'
    args = TrainingArguments(
        output_dir='.', bf16=bf16, fp16=fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='steps', eval_steps=300, save_strategy='best',
        save_total_limit=1, save_only_model=True, save_safetensors=True,
        load_best_model_at_end=True, metric_for_best_model='macro_f1',
        report_to='none')
    assert args.gradient_checkpointing_kwargs == {'use_reentrant': False}
    for name, (checkpoint, n_labels, _, _) in MODELS.items():
        tokenizer = tokenizer_for(checkpoint)
        model = model_for(checkpoint, n_labels).to('cuda').train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        batch = DataCollatorWithPadding(tokenizer)([
            tokenizer('A short tweet about a local election.', truncation=True, max_length=128),
            tokenizer('This is another short test tweet.', truncation=True, max_length=128)])
        batch = {key: value.to('cuda') for key, value in batch.items()}
        labels = torch.tensor([0, 1], device='cuda')
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(**batch).logits
            weights = torch.tensor([2., 2.], device='cuda') if n_labels == 2 else None
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and torch.isfinite(loss).item()
        assert all(torch.isfinite(grad).all().item() for grad in gradients), name
        print(f'{name}: BF16 loss={loss.item():.4f}, gradients finite, '
              f'peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB', flush=True)
        del model, tokenizer, batch, logits, loss, gradients
        gc.collect()
        torch.cuda.empty_cache()
    print('All four backward checks passed; no optimizer step or full training ran.')


if __name__ == '__main__':
    main()
