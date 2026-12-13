"""Evidence targets require reviewed geometry AND reviewed attribute observability."""
import numpy as np

REGIONS = ('head', 'upper', 'lower', 'shoes')
SCHEMA = 'aq.reviewed_pairs.v1'


def checked_box(box, width, height):
    if len(box) != 4 or any(int(v) != v for v in box):
        raise ValueError('Box must contain four integer pixel coordinates')
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Box outside image or empty')
    return x0, y0, x1, y1


def supervision(attributes, region_map, review, occlusion_mask):
    """Soft visibility is a geometric proxy only for explicitly fully-visible evidence.

    review.regions[r] = {box, geometry: valid|invalid|uncertain,
                         attributes: {attribute: visible|partial|occluded|uncertain}}.
    Geometry alone never grants supervision. Unknown/partial sources are excluded.
    """
    mask = np.asarray(occlusion_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Occlusion mask must be HxW')
    height, width = mask.shape
    target = np.zeros(len(attributes), np.float32)
    valid = np.zeros_like(target)
    intact = np.zeros_like(target)
    if not review.get('reviewer') or review.get('state') != 'reviewed':
        return target, valid, intact
    for i, attr in enumerate(attributes):
        region = region_map.get(attr)
        item = review.get('regions', {}).get(region, {})
        if region not in REGIONS or item.get('geometry') != 'valid':
            continue
        if item.get('attributes', {}).get(attr) != 'visible':
            continue
        x0, y0, x1, y1 = checked_box(item['box'], width, height)
        overlap = mask[y0:y1, x0:x1]
        target[i] = 1. - overlap.mean()
        valid[i] = 1.
        intact[i] = float(not overlap.any())
    return target, valid, intact


def validate_pair_record(record, source_id, split, nattrs):
    if record.get('source_id') != source_id or record.get('partition') != split:
        raise ValueError('Pair source/partition mismatch')
    if not record.get('review_sha256') or not record.get('source_sha256') or not record.get('mask_rel_path'):
        raise ValueError('Pair missing review/source/mask provenance')
    for field in ('vis_target', 'vis_valid', 'consist_mask'):
        value = np.asarray(record[field], dtype=float)
        if value.shape != (nattrs,) or not np.isfinite(value).all() or ((value < 0) | (value > 1)).any():
            raise ValueError(f'Invalid {field}')
        if field != 'vis_target' and not np.isin(value, (0, 1)).all():
            raise ValueError(f'{field} must be binary')
    if np.any(np.asarray(record['consist_mask']) > np.asarray(record['vis_valid'])):
        raise ValueError('Intact evidence requires valid source visibility')
