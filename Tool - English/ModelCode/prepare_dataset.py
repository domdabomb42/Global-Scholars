"""Audit source data and persist a shared leakage-aware split. No training."""
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from shared.core import LABELS, ROOT, read_source, save_json


def prepare(seed=42):
    frames = [read_source(name) for name in LABELS]
    issues = []
    for name, df in zip(LABELS, frames):
        ids = df.sample_id.astype(str)
        invalid_ids = ids[~ids.str.fullmatch(r'EN-\d{5}')]
        duplicate_ids = ids[ids.duplicated(keep=False)]
        bad_text = df.text.isna() | df.text.map(lambda x: not isinstance(x, str) or not x.strip())
        missing_meta = df[['sample_id', 'category', 'topic']].isna().any(axis=1)
        if len(invalid_ids): issues.append(f'{name}: {len(invalid_ids)} invalid sample IDs')
        if len(duplicate_ids): issues.append(f'{name}: {len(duplicate_ids)} repeated sample IDs')
        if bad_text.sum(): issues.append(f'{name}: {bad_text.sum()} missing/invalid tweets')
        if missing_meta.sum(): issues.append(f'{name}: {missing_meta.sum()} missing metadata rows')
    id_sets = [set(df.sample_id) for df in frames]
    if any(s != id_sets[0] for s in id_sets[1:]):
        issues.append('sample IDs differ across the four conditions')
    if any(len(df) != 22000 for df in frames):
        issues.append('expected 22,000 rows per condition')
    all_df = pd.concat(frames, ignore_index=True)
    original = frames[0].set_index('sample_id')
    all_df['category'] = all_df.sample_id.map(original.category)
    all_df['base_subtopic'] = all_df.sample_id.map(
        lambda x: f'base-{(int(x[3:]) - 1) // 50:03d}' if isinstance(x, str) and x.startswith('EN-') and x[3:].isdigit() else '')
    group_sizes = all_df.groupby('base_subtopic').sample_id.nunique()
    if len(group_sizes) != 440 or (group_sizes != 50).any():
        issues.append('sample IDs do not form 440 contiguous groups of 50')
    if original.category.nunique() != 22:
        issues.append(f'expected 22 English reference categories; found {original.category.nunique()}')
    category_groups = all_df.groupby('base_subtopic').category.nunique()
    if (category_groups != 1).any():
        issues.append('base-subtopic groups span multiple categories')
    normalized = all_df.text.fillna('').str.strip()
    dup_mask = normalized.duplicated(keep=False)
    duplicate_rows = all_df.loc[dup_mask, ['sample_id', 'label4', 'base_subtopic']].copy()
    duplicate_rows['text'] = normalized[dup_mask]
    conflicting = duplicate_rows.groupby('text').label4.nunique()
    conflict_texts = set(conflicting[conflicting > 1].index)
    audit = {
        'source_rows': {LABELS[i]: len(df) for i, df in enumerate(frames)},
        'unique_ids': len(set(all_df.sample_id)), 'base_subtopics': len(group_sizes),
        'categories': int(original.category.nunique()), 'issues': issues,
        'exact_duplicate_rows': int(dup_mask.sum()),
        'exact_duplicate_texts': int(duplicate_rows.text.nunique()),
        'contradictory_label_texts': len(conflict_texts),
        'contradictory_label_rows': int(duplicate_rows.text.isin(conflict_texts).sum()),
        'duplicates_by_condition': all_df.loc[dup_mask].groupby('label4').size().rename(index=dict(enumerate(LABELS))).to_dict(),
    }
    save_json(ROOT / 'splits' / 'audit.json', audit)
    if issues:
        raise ValueError('Source audit failed; see splits/audit.json: ' + '; '.join(issues))

    # Union subtopics connected by identical tweets. This keeps every exact duplicate in one split.
    parent = {g: g for g in group_sizes.index}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a, b)] = min(a, b)
    for _, rows in duplicate_rows.groupby('text'):
        groups = rows.base_subtopic.unique()
        for group in groups[1:]: union(groups[0], group)
    components = defaultdict(list)
    for group in group_sizes.index: components[find(group)].append(group)
    rng = np.random.default_rng(seed)
    component_list = list(components.values())
    rng.shuffle(component_list)
    component_list.sort(key=len, reverse=True)
    targets = {'train': 308, 'validation': 66, 'test': 66}
    assigned = {x: [] for x in targets}
    for component in component_list:
        split = min(targets, key=lambda s: ((len(assigned[s]) + len(component) - targets[s]) ** 2 - (len(assigned[s]) - targets[s]) ** 2, len(assigned[s])))
        assigned[split].extend(component)
    membership = {g: split for split, groups in assigned.items() for g in groups}
    all_df['split'] = all_df.base_subtopic.map(membership)
    cols = ['sample_id', 'base_subtopic', 'category', 'topic', 'source_folder', 'source_file', 'label4', 'text']
    for split in targets:
        part = all_df.loc[all_df.split == split, cols].sort_values(['sample_id', 'label4'])
        part.to_csv(ROOT / 'splits' / f'{split}.csv', index=False, encoding='utf-8-sig')
    audit['split_base_subtopics'] = {s: len(groups) for s, groups in assigned.items()}
    audit['split_rows'] = all_df.groupby('split').size().to_dict()
    audit['split_class_counts'] = {s: all_df.loc[all_df.split == s].groupby('label4').size().rename(index=dict(enumerate(LABELS))).to_dict() for s in targets}
    audit['split_category_counts'] = {s: all_df.loc[all_df.split == s].groupby('category').size().to_dict() for s in targets}
    audit['largest_duplicate_connected_component'] = max(map(len, components.values()))
    audit['seed'] = seed
    save_json(ROOT / 'splits' / 'audit.json', audit)
    print(f"Prepared {len(all_df)} tweets: {audit['split_rows']}; audit: {ROOT / 'splits' / 'audit.json'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    prepare(**vars(parser.parse_args()))
