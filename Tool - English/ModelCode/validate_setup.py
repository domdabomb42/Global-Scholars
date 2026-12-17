"""Check split integrity, tokenizers and model architectures without training."""
import gc

from transformers import AutoConfig, AutoModelForSequenceClassification

from shared.core import MODELS, load_split, tokenizer_for


def main():
    splits = {s: load_split(s) for s in ('train', 'validation', 'test')}
    assert sum(map(len, splits.values())) == 88000
    sets = [set(df.base_subtopic) for df in splits.values()]
    assert all(not sets[i].intersection(sets[j]) for i in range(3) for j in range(i + 1, 3))
    for name, (checkpoint, count, _, _) in MODELS.items():
        config = AutoConfig.from_pretrained(checkpoint, num_labels=count)
        tokenizer = tokenizer_for(checkpoint)
        model = AutoModelForSequenceClassification.from_config(config)
        encoded = tokenizer('A short test tweet.', truncation=True, max_length=128)
        assert encoded['input_ids'] and model.config.num_labels == count
        print(f'{name}: {config.model_type}, {tokenizer.__class__.__name__}, {model.__class__.__name__}')
        del model, tokenizer
        gc.collect()
    print('Split and architecture checks passed; no training performed.')


if __name__ == '__main__': main()
