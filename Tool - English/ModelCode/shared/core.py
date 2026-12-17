from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent
LABELS = ['original', 'nohide', 'hide', 'HideSmart']
MODELS = {
    'BERTweet_4Class': ('vinai/bertweet-base', 4, 8, 4),
    'BERTweet_Binary': ('vinai/bertweet-base', 2, 8, 4),
    'DeBERTa_4Class': ('microsoft/deberta-v3-base', 4, 4, 8),
    'DeBERTa_Binary': ('microsoft/deberta-v3-base', 2, 4, 8),
}
SOURCES = {'original': 'Original', 'nohide': 'NoHide', 'hide': 'Hide', 'HideSmart': 'HideSmart'}
COLUMNS = {
    'Sample ID': 'sample_id', 'Идентификатор образца': 'sample_id',
    'Category': 'category', 'Категория': 'category',
    'Topic': 'topic', 'Тема': 'topic',
    'Generated tweet': 'text', 'Сгенерированный твит': 'text',
}


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    def convert(value):
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, Path): return str(value)
        raise TypeError(f'{type(value).__name__} is not JSON serializable')
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert), encoding='utf-8')


def read_source(label):
    folder = DATA / SOURCES[label]
    files = [p for p in folder.iterdir() if p.suffix.lower() in ('.csv', '.xlsx')]
    if len(files) != 1:
        raise ValueError(f'{folder}: expected exactly one CSV/XLSX, found {files}')
    path = files[0]
    df = pd.read_csv(path, dtype=str, encoding='utf-8-sig') if path.suffix.lower() == '.csv' else pd.read_excel(path, dtype=str)
    df = df.rename(columns=COLUMNS)
    needed = {'sample_id', 'category', 'topic', 'text'}
    if not needed.issubset(df):
        raise ValueError(f'{path}: missing {needed - set(df)}; columns={list(df)}')
    df = df[list(needed)].copy()
    df['source_folder'] = SOURCES[label]
    df['label4'] = LABELS.index(label)
    df['source_file'] = str(path.relative_to(DATA))
    return df


def load_split(split):
    path = ROOT / 'splits' / f'{split}.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing; run prepare_dataset.py first')
    return pd.read_csv(path, dtype={'sample_id': str, 'text': str, 'category': str, 'topic': str})


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenizer_for(name_or_path):
    from transformers import AutoTokenizer
    # DeBERTa's SentencePiece byte fallback is preserved by its slow tokenizer.
    return AutoTokenizer.from_pretrained(name_or_path, use_fast='deberta' not in str(name_or_path).lower())


def model_for(name_or_path, n_labels):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(
        name_or_path, num_labels=n_labels, ignore_mismatched_sizes=True)


class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, frame, tokenizer, binary, max_length):
        self.texts = frame.text.to_numpy(copy=False)
        labels = frame.label4.to_numpy(copy=False)
        self.labels = (labels > 0).astype(np.int64) if binary else labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        tokenized = self.tokenizer(self.texts[i], truncation=True, max_length=self.max_length)
        tokenized['labels'] = int(self.labels[i])
        return tokenized


def binary_scores(labels, scores, threshold):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(labels, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    balanced = float(np.mean(np.diag(cm) / cm.sum(axis=1))) if np.all(cm.sum(axis=1) > 0) else None
    p, r, f, _ = precision_recall_fscore_support(labels, pred, labels=[1], zero_division=0)
    return {'accuracy': accuracy_score(labels, pred), 'balanced_accuracy': balanced,
            'macro_f1': f1_score(labels, pred, average='macro', zero_division=0),
            'precision': p[0], 'recall': r[0], 'auroc': roc_auc_score(labels, scores) if len(set(labels)) == 2 else None,
            'auprc': average_precision_score(labels, scores) if len(set(labels)) == 2 else None,
            'false_positive_rate': fp / (fp + tn) if fp + tn else None,
            'false_negative_rate': fn / (fn + tp) if fn + tp else None, 'confusion_matrix': cm.tolist(), 'threshold': threshold}


def four_scores(labels, probs):
    labels = np.asarray(labels, dtype=int)
    pred = np.asarray(probs).argmax(axis=1)
    cm = confusion_matrix(labels, pred, labels=range(4))
    present = cm.sum(axis=1) > 0
    balanced = float(np.mean(np.diag(cm)[present] / cm.sum(axis=1)[present])) if present.sum() >= 2 else None
    p, r, f, support = precision_recall_fscore_support(labels, pred, labels=range(4), zero_division=0)
    return {'accuracy': accuracy_score(labels, pred), 'balanced_accuracy': balanced,
            'macro_f1': f1_score(labels, pred, average='macro', zero_division=0),
            'weighted_f1': f1_score(labels, pred, average='weighted', zero_division=0),
            'per_class': {name: {'precision': p[i], 'recall': r[i], 'f1': f[i], 'support': support[i]} for i, name in enumerate(LABELS)},
            'confusion_matrix': cm.tolist()}


def best_threshold(labels, scores):
    # Validation only; deterministic tie break prefers 0.5.
    grid = np.linspace(0.05, 0.95, 181)
    return float(max(grid, key=lambda t: (f1_score(labels, np.asarray(scores) >= t, average='macro', zero_division=0), -abs(t - .5))))


def reports(frame, probs, binary, threshold):
    y4 = frame.label4.to_numpy(dtype=int)
    score = probs[:, 1] if binary else probs[:, 1:].sum(axis=1)
    yb = (y4 > 0).astype(int)
    result = binary_scores(yb, score, threshold)
    result['detection_recall_by_condition'] = {
        LABELS[i]: float(np.mean(score[y4 == i] >= threshold)) if np.any(y4 == i) else None for i in (1, 2, 3)}
    if not binary:
        result = {'four_class': four_scores(y4, probs), 'derived_binary': result}
    return result
