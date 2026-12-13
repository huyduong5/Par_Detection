"""Validation subset and metrics for a short clean-benchmark smoke run."""
import numpy as np

from .metrics import scores


def validation_candidates(rows):
    excluded_hashes = {row['sha256'] for row in rows if row['split'] != 'val'}
    return [row for row in rows if row['split'] == 'val' and row['sha256'] not in excluded_hashes]


def validation_subset(rows, seed, count):
    if not 0 < count <= len(rows):
        raise ValueError('Validation sample exceeds the manifest split')
    labels = np.asarray([row['label'] for row in rows], dtype=bool)
    valid = np.asarray([row['valid'] for row in rows], dtype=bool)
    coverage = np.concatenate((valid & labels, valid & ~labels), axis=1)
    order = np.random.default_rng(seed).permutation(len(rows))
    coverage = coverage[order]
    weights = 1. / np.maximum(coverage.sum(axis=0), 1)
    selected = []
    available = np.ones(len(rows), dtype=bool)
    for _ in range(count):
        gains = (coverage * weights).sum(axis=1)
        gains[~available] = -1.
        index = int(gains.argmax())
        selected.append(rows[order[index]])
        available[index] = False
        weights[coverage[index]] = 0.
    return selected


def smoke_scores(arrays):
    stats = scores(arrays['clean'], arrays['labels'], arrays['valid'])
    eligible = (np.asarray(stats['positive_support']) > 0) & (np.asarray(stats['negative_support']) > 0)
    stats['ma_supported_attributes'] = int(eligible.sum())
    stats['ma_total_attributes'] = int(eligible.size)
    stats['mA'] = float(np.asarray(stats['per_attribute_mA'])[eligible].mean()) if eligible.any() else None
    return stats
