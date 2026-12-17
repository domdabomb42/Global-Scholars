import time
SCRIPT_STARTED = time.perf_counter()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.core import LABELS, MODELS, ROOT, best_threshold, load_split, reports, save_json
from shared.predict import predict


def condition_summaries(frame, probs, binary, threshold):
    """Condition slices contain only one true class, so report defined rates."""
    true = frame.label4.to_numpy(dtype=int)
    score = probs[:, 1] if binary else probs[:, 1:].sum(axis=1)
    pred_binary = score >= threshold
    pred_four = None if binary else probs.argmax(axis=1)
    output = {}
    for i, name in enumerate(LABELS):
        mask = true == i
        if not mask.any():
            continue
        binary_accuracy = float(np.mean(pred_binary[mask] == (i > 0)))
        entry = {'n': int(mask.sum()), 'binary_accuracy': binary_accuracy}
        if binary:
            entry['accuracy'] = binary_accuracy
        else:
            entry['four_class_accuracy'] = float(np.mean(pred_four[mask] == i))
            entry['accuracy'] = entry['four_class_accuracy']
        if i == 0:
            entry['false_positive_rate'] = 1 - binary_accuracy
        else:
            entry['detection_recall'] = binary_accuracy
        output[name] = entry
    return output


def parse_labels(values):
    lookup = {name.casefold(): i for i, name in enumerate(LABELS)}
    lookup.update({str(i): i for i in range(4)})
    labels = values.map(lambda value: lookup.get(str(value).strip().casefold()) if pd.notna(value) else None)
    if labels.isna().any():
        bad = values[labels.isna()].astype(str).unique().tolist()
        raise ValueError(f'Unknown condition labels {bad}; use original, nohide, hide, or HideSmart (or 0-3)')
    return labels.astype(int)


def evaluate_input(args):
    started = time.perf_counter()
    path = Path(args.input)
    if path.suffix.lower() not in ('.csv', '.xlsx'):
        raise ValueError('Custom input must be a CSV or XLSX file')
    frame = pd.read_excel(path) if path.suffix.lower() == '.xlsx' else pd.read_csv(path, encoding='utf-8-sig')
    if args.text_column not in frame:
        raise ValueError(f'Missing text column {args.text_column!r}; found {list(frame.columns)}')
    if frame.empty:
        raise ValueError('Input file has no tweets')
    if not frame[args.text_column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError('Input contains missing or invalid tweet text; no rows were discarded')
    if args.label_column and args.label_column not in frame:
        raise ValueError(f'Missing label column {args.label_column!r}; found {list(frame.columns)}')
    binary = MODELS[args.model][1] == 2
    base = ROOT / args.model / ('robustness' if args.robustness else 'standard')
    model_path = base / 'best'
    if not model_path.is_dir():
        raise FileNotFoundError(f'{model_path} missing; train this model first')
    threshold_path = base / 'threshold.json'
    threshold = json.loads(threshold_path.read_text(encoding='utf-8'))['threshold'] if threshold_path.exists() else .5
    inputs = pd.DataFrame({'text': frame[args.text_column], 'label4': np.zeros(len(frame), dtype=int)})
    probs, inference = predict(inputs, model_path, binary, max_length=args.max_length,
                               batch_size=args.batch_size, device=args.device)
    score = probs[:, 1] if binary else probs[:, 1:].sum(axis=1)
    pred_binary = (score >= threshold).astype(int)
    pred_class = pred_binary if binary else probs.argmax(axis=1)
    mean_probs = probs.mean(axis=0)
    mean_russian = float(mean_probs[1] if binary else mean_probs[1:].sum())
    group_binary = int(mean_russian >= threshold)
    group_class = group_binary if binary else int(mean_probs.argmax())
    result = frame.copy()
    if 'row_id' not in result:
        result.insert(0, 'row_id', np.arange(1, len(result) + 1))
    result['predicted_label'] = [LABELS[i] if not binary else ('Russian-prompted' if i else 'original') for i in pred_class]
    result['predicted_binary'] = np.where(pred_binary == 1, 'Russian-prompted', 'original')
    result['prob_russian_prompted'] = score
    for i in range(probs.shape[1]):
        name = ('original' if i == 0 else 'Russian-prompted') if binary else LABELS[i]
        result[f'prob_{name}'] = probs[:, i]
    summary = {'model': args.model, 'count': len(frame), 'threshold': threshold,
               'threshold_source': 'validation' if threshold_path.exists() else 'default_0.5',
               'aggregate_method': 'mean of per-tweet class probabilities',
               'group_assumption': 'All input tweets share one generation condition',
               'group_predicted_label': LABELS[group_class] if not binary else ('Russian-prompted' if group_class else 'original'),
               'group_predicted_binary': 'Russian-prompted' if group_binary else 'original',
               'group_prob_russian_prompted': mean_russian,
               'group_mean_class_probabilities': {
                   (LABELS[i] if not binary else ('original' if i == 0 else 'Russian-prompted')): float(value)
                   for i, value in enumerate(mean_probs)},
               'predicted_counts': result.predicted_label.value_counts().to_dict(),
               'inference_seconds': inference['seconds'], 'inference_tweets_per_second': inference['tweets_per_second'],
               'peak_gpu_gib': inference['peak_gpu_gib']}
    if args.label_column:
        y4 = parse_labels(frame[args.label_column])
        result['true_label4'] = y4
        true_target = (y4 > 0).to_numpy(dtype=int) if binary else y4.to_numpy(dtype=int)
        correct = pred_class == true_target
        result['correct'] = correct
        summary['accuracy'] = float(correct.mean())
        summary['correct_count'] = int(correct.sum())
        summary['true_condition_counts'] = y4.map(dict(enumerate(LABELS))).value_counts().to_dict()
        if y4.nunique() > 1:
            summary['group_note'] = 'Known labels are mixed; the pooled group prediction assumes one shared condition and should not be interpreted.'
        if y4.nunique() == 1:
            true_group = int(y4.iloc[0])
            summary['group_correct'] = bool(group_class == (int(true_group > 0) if binary else true_group))
        if len(set((y4 > 0).astype(int))) == 2:
            from shared.core import reports
            summary['metrics'] = reports(pd.DataFrame({'label4': y4}), probs, binary, threshold)
        else:
            summary['auc_note'] = 'AUROC/AUPRC require both original and Russian-prompted examples; not defined for this sample.'
    destination = Path(args.output) if args.output else base / 'custom_evaluations' / f'{path.stem}_predictions.csv'
    if destination.suffix.lower() not in ('.csv', '.xlsx'):
        raise ValueError('Output must end in .csv or .xlsx')
    if destination.resolve() == path.resolve():
        raise ValueError('Output must differ from input; the input file is preserved')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == '.xlsx':
        result.to_excel(destination, index=False)
    else:
        result.to_csv(destination, index=False, encoding='utf-8-sig')
    summary['pipeline_seconds'] = time.perf_counter() - started
    summary['total_seconds'] = time.perf_counter() - SCRIPT_STARTED
    metrics_path = destination.with_suffix('.metrics.json')
    save_json(metrics_path, summary)
    shown = ['row_id', args.text_column, 'predicted_label', 'predicted_binary', 'prob_russian_prompted']
    if args.label_column:
        shown += [args.label_column, 'correct']
    print(f"Group prediction (mean of {len(frame)} tweets): {summary['group_predicted_label']}; "
          f"binary={summary['group_predicted_binary']} "
          f"[Russian-prompted probability {mean_russian:.4f}]")
    if 'group_note' in summary:
        print(summary['group_note'])
    print(result[list(dict.fromkeys(shown))].to_string(index=False, max_colwidth=70, float_format=lambda x: f'{x:.4f}'))
    print(f"\n{len(frame)} tweets: predictions={destination}; summary={metrics_path}; "
          f"total={summary['total_seconds']:.2f}s; inference={inference['seconds']:.2f}s")
    if args.label_column:
        print(f"Accuracy: {summary['correct_count']}/{len(frame)} ({summary['accuracy']:.1%})")
    return summary


def evaluate(args):
    if args.input:
        return evaluate_input(args)
    binary = MODELS[args.model][1] == 2
    output = ROOT / args.model / ('robustness' if args.robustness else 'standard')
    model_path = output / 'best'
    validation = load_split('validation')
    if args.robustness: validation = validation[validation.label4.isin([0, 1])].copy()
    vp, _ = predict(validation, model_path, binary, batch_size=args.batch_size, device=args.device)
    threshold = best_threshold((validation.label4 > 0).astype(int), vp[:, 1] if binary else vp[:, 1:].sum(axis=1))
    save_json(output / 'threshold.json', {'threshold': threshold, 'selected_on': 'validation', 'method': 'macro_f1_grid'})
    test = load_split('test')
    probs, speed = predict(test, model_path, binary, batch_size=args.batch_size, device=args.device)
    result = reports(test, probs, binary, threshold)
    result['by_category'] = {cat: reports(test.iloc[idx], probs[idx], binary, threshold)
                             for cat, idx in test.groupby('category').indices.items()}
    result['by_condition'] = condition_summaries(test, probs, binary, threshold)
    result['inference'] = speed
    save_json(output / 'test_metrics.json', result)
    pred = test.drop(columns='text').copy()
    pred['true_binary'] = (test.label4 > 0).astype(int)
    pred['predicted_label'] = probs.argmax(axis=1)
    pred['predicted_binary'] = ((probs[:, 1] if binary else probs[:, 1:].sum(axis=1)) >= threshold).astype(int)
    for i in range(probs.shape[1]): pred[f'prob_{i}'] = probs[:, i]
    pred.to_csv(output / 'test_predictions.csv', index=False, encoding='utf-8-sig')
    print(f'Test metrics and predictions saved under {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--robustness', action='store_true')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--input', help='CSV or XLSX of new tweets; skips the full test split')
    p.add_argument('--text-column', default='text')
    p.add_argument('--label-column', help='Optional known condition: original, nohide, hide, or HideSmart')
    p.add_argument('--output', help='Custom prediction CSV or XLSX path')
    p.add_argument('--max-length', type=int, default=128)
    evaluate(p.parse_args())
