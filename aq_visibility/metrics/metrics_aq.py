"""Standard PAR metrics; legacy definitions are explicitly named. Undefined = None."""
import numpy as np


def per_attr_label_accuracy(predictions, labels, threshold=0.5):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    binary = predictions > threshold
    pos, neg = labels == 1, labels == 0
    p, n = pos.sum(0), neg.sum(0)
    result = np.full(labels.shape[1], np.nan)
    valid = (p > 0) & (n > 0)
    result[valid] = .5 * (((binary & pos).sum(0)[valid] / p[valid]) +
                        ((~binary & neg).sum(0)[valid] / n[valid]))
    return result


def per_attr_ma_dict(predictions, labels, attributes, threshold=0.5):
    return {str(a): float(v) if np.isfinite(v) else None for a, v in
            zip(attributes, per_attr_label_accuracy(predictions, labels, threshold))}


def compute_metrics(predictions, labels, threshold=0.5):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    if predictions.shape != labels.shape or labels.ndim != 2:
        raise ValueError('Predictions and labels must have equal NxA shape')
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(predictions).all():
        raise ValueError('MSP metrics require binary labels and finite probabilities')
    keys = ('mA', 'accuracy', 'precision', 'recall', 'f1', 'legacy_element_accuracy',
            'legacy_harmonic_mean_f1')
    if not labels.size:
        return dict.fromkeys(keys) | {'support': len(labels), 'valid_attributes': 0}
    binary = predictions > threshold
    positive = labels == 1
    tp = (binary & positive).sum(1)
    fp = (binary & ~positive).sum(1)
    fn = (~binary & positive).sum(1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    ma = per_attr_label_accuracy(predictions, labels, threshold)
    p, r = precision.mean(), recall.mean()
    return dict(mA=float(np.nanmean(ma)) if np.isfinite(ma).any() else None,
                accuracy=float((tp / np.maximum(tp + fp + fn, 1)).mean()),
                precision=float(p), recall=float(r),
                f1=float((2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean()),
                legacy_element_accuracy=float((binary == positive).mean()),
                legacy_harmonic_mean_f1=float(2 * p * r / max(p + r, 1e-12)),
                support=len(labels), valid_attributes=int(np.isfinite(ma).sum()))


def visibility_metrics(vis_pred, vis_target, vis_valid, threshold=0.5):
    mask = np.asarray(vis_valid).astype(bool)
    vp, vt = np.asarray(vis_pred)[mask], np.asarray(vis_target)[mask]
    # Partial soft targets have no unambiguous binary visibility label.
    binary = (vt == 0) | (vt == 1)
    p, y = vp[binary], vt[binary]
    auc = None
    if (y == 0).any() and (y == 1).any():
        # Rank-sum AUC with average tie ranks; O(n log n), no sklearn dependency.
        order = np.argsort(p, kind='stable')
        sorted_p = p[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
        ends = np.r_[starts[1:], len(p)]
        ranks = np.empty(len(p), float)
        for start, end in zip(starts, ends):
            ranks[order[start:end]] = (start + 1 + end) / 2
        npos, nneg = int((y == 1).sum()), int((y == 0).sum())
        auc = float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return dict(vis_mae=float(np.abs(vp-vt).mean()) if len(vp) else None,
                vis_acc=float(((p > threshold) == y).mean()) if len(p) else None,
                vis_auc=auc, vis_support=len(vp), vis_binary_support=len(p),
                vis_partial_support=int(((vt > 0) & (vt < 1)).sum()))


def consistency_gap(p_clean, p_occ, consist_mask):
    mask = np.asarray(consist_mask).astype(bool)
    return dict(consistency_gap=float(np.abs(p_clean-p_occ)[mask].mean()) if mask.any() else None,
                consistency_support=int(mask.sum()), consistency_coverage=float(mask.mean()) if mask.size else 0.)


def per_region_attr_metrics(predictions, labels, attributes, region_map, region_name, threshold=0.5):
    idx = [i for i, a in enumerate(attributes) if region_map.get(a) == region_name]
    return compute_metrics(predictions[:, idx], labels[:, idx], threshold)
