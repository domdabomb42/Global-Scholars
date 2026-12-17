import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared.core import LABELS, MODELS, ROOT, load_split


def comparison(args):
    truth = load_split('test')[['sample_id', 'label4', 'base_subtopic', 'category']].rename(columns={'label4': 'true_label4'})
    truth['key'] = truth.sample_id + ':' + truth.true_label4.astype(str)
    rng = np.random.default_rng(args.seed)
    groups = truth.base_subtopic.unique()
    rows = []
    category_rows = []
    condition_rows = []
    for name in MODELS:
        base = ROOT / name / 'standard'
        path = base / 'test_predictions.csv'
        if not path.exists(): raise FileNotFoundError(f'{path}; run evaluate.py for every model first')
        pred = pd.read_csv(path)
        pred['key'] = pred.sample_id + ':' + pred.label4.astype(str)
        merged = truth.merge(pred[['key', 'predicted_label', 'predicted_binary']], on='key', validate='one_to_one')
        if len(merged) != len(truth): raise ValueError(f'{name}: missing test predictions')
        variants = [(name, merged.predicted_binary.to_numpy() == (merged.true_label4.to_numpy() > 0))]
        if name.endswith('4Class'):
            variants.insert(0, (name + '_four_class', merged.predicted_label.to_numpy() == merged.true_label4.to_numpy()))
            variants[1] = (name + '_derived_binary', variants[1][1])
        summary = json.loads((base / 'training_summary.json').read_text(encoding='utf-8'))
        metrics = json.loads((base / 'test_metrics.json').read_text(encoding='utf-8'))
        for variant, correct in variants:
            group_correct = {g: correct[merged.base_subtopic.to_numpy() == g] for g in groups}
            boot = np.array([np.concatenate([group_correct[g] for g in rng.choice(groups, len(groups), replace=True)]).mean() for _ in range(args.bootstrap)])
            rows.append({'model': variant, 'accuracy': correct.mean(), 'ci_low': np.quantile(boot, .025), 'ci_high': np.quantile(boot, .975),
                         'training_seconds': summary['seconds'], 'tweets_per_second': metrics['inference']['tweets_per_second'],
                         'peak_training_gpu_gib': summary['peak_gpu_gib'], 'peak_inference_gpu_gib': metrics['inference']['peak_gpu_gib']})
            for cat, idx in merged.groupby('category').indices.items():
                category_rows.append({'model': variant, 'category': cat, 'accuracy': correct[idx].mean(), 'n': len(idx)})
            for condition, idx in merged.groupby('true_label4').indices.items():
                condition_rows.append({'model': variant, 'condition': LABELS[condition], 'accuracy': correct[idx].mean(), 'n': len(idx)})
    out = ROOT / 'comparison'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
    pd.DataFrame(category_rows).to_csv(out / 'by_category.csv', index=False)
    pd.DataFrame(condition_rows).to_csv(out / 'by_condition.csv', index=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    table = pd.DataFrame(rows)
    ax.bar(table.model, table.accuracy, yerr=[table.accuracy - table.ci_low, table.ci_high - table.accuracy], capsize=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Test accuracy (95% grouped bootstrap CI)')
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    fig.savefig(out / 'accuracy.png', dpi=180)
    plt.close(fig)
    pivot = pd.DataFrame(category_rows).pivot(index='category', columns='model', values='accuracy')
    fig, ax = plt.subplots(figsize=(12, 8))
    image = ax.imshow(pivot.values, vmin=0, vmax=1, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    fig.colorbar(image, ax=ax, label='Accuracy')
    fig.tight_layout()
    fig.savefig(out / 'category_accuracy.png', dpi=180)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    comparison(p.parse_args())
