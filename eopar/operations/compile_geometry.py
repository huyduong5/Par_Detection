"""Validate two independent reviews and explicit adjudications before export."""
import argparse
import json
from pathlib import Path
from eopar.datasets.geometry import REGIONS, sha, unique_records, require_coverage, bands_for
from eopar.train.runtime import write_json

STATES = {'valid', 'invalid', 'uncertain'}


def agreement(left, right):
    if not left or len(left) != len(right):
        raise ValueError('Agreement requires nonempty paired answers')
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    expected = sum(left.count(s) * right.count(s) for s in STATES) / n ** 2
    return dict(n=n, agreement=observed, cohens_kappa=(observed - expected) / (1 - expected)
                if expected < 1 else None, degenerate_marginals=expected == 1,
                confusion_counts={a+'|'+b:sum(x==a and y==b for x,y in zip(left,right))
                                  for a in sorted(STATES) for b in sorted(STATES)})


def review(path, manifest_path, expected, images):
    doc = json.loads(Path(path).read_text())
    if (doc.get('schema') != 'eopar.geometry_review.v1' or
            doc.get('manifest_sha256') != sha(manifest_path) or
            doc.get('does_not_authorize_training') is not True):
        raise ValueError('Review is not bound to this UI manifest')
    rows = unique_records(doc['records'])
    if set(rows) != set(expected):
        raise ValueError('Review missing required records or contains unassigned images')
    for name, r in rows.items():
        original = images[name]
        for key in ('split', 'source_sha256', 'preview_sha256', 'bands'):
            if r.get(key) != original[key]:
                raise ValueError(f'Review metadata changed: {name}/{key}')
        if (not str(r.get('reviewer', '')).strip() or not r.get('reviewed_at') or
                set(r.get('answers', {})) != set(REGIONS) or set(r['answers'].values()) - STATES):
            raise ValueError(f'Incomplete review: {name}')
    return rows


def compile_geometry(manifest_path, first_path, second_path, adjudication_path=None, enforce_coverage=True):
    m = json.loads(Path(manifest_path).read_text())
    images = unique_records(m['images'])
    cross = m['cross_review_ids']
    # 25% independently reviewed in each partition; no geometry model confidence shortcut.
    if len(set(cross)) != len(cross) or set(cross) - set(images):
        raise ValueError('Invalid cross-review assignment')
    for split in ('train', 'val'):
        n = sum(r['split'] == split for r in images.values())
        count = sum(images[k]['split'] == split for k in cross)
        if count < (n + 3) // 4:
            raise ValueError('Insufficient independent cross-review assignment')
    a = review(first_path, manifest_path, images, images)
    b = review(second_path, manifest_path, cross, images)
    decisions = unique_records(json.loads(Path(adjudication_path).read_text())['records']) if adjudication_path else {}
    conflicts = {name: [g for g in REGIONS if a[name]['answers'][g] != b[name]['answers'][g]] for name in cross}
    conflicts = {k: v for k, v in conflicts.items() if v}
    if set(decisions) != set(conflicts):
        raise ValueError('Every disagreement needs explicit adjudication; no unrelated decisions allowed')
    records = []
    for name, original in images.items():
        if original['split'] not in ('train', 'val') or original['bands'] != bands_for(original['width'], original['height']):
            raise ValueError('Wrong split or fixed-band coordinates')
        answers = dict(a[name]['answers'])
        if name in b and a[name]['reviewer'].strip() == b[name]['reviewer'].strip():
            raise ValueError('Independent reviewers must have different IDs')
        if name in conflicts:
            d = decisions[name]
            if (not d.get('reviewer') or not d.get('notes') or not d.get('reviewed_at') or
                    set(d.get('answers', {})) != set(conflicts[name]) or set(d['answers'].values()) - STATES):
                raise ValueError('Incomplete adjudication')
            answers.update(d['answers'])
        records.append({**{k: original[k] for k in ('image_id', 'split', 'source_sha256', 'width', 'height', 'bands')},
                        'reviewer': a[name]['reviewer'], 'cross_reviewer': b[name]['reviewer'] if name in b else None,
                        'answers': answers, 'valid_regions': [g for g in REGIONS if answers[g] == 'valid']})
    stats = {g: agreement([a[n]['answers'][g] for n in cross], [b[n]['answers'][g] for n in cross]) for g in REGIONS}
    by_name = unique_records(records)
    from eopar.datasets.geometry import coverage
    density = require_coverage(by_name) if enforce_coverage else {s:coverage(by_name,s) for s in ('train','val')}
    evidence = {str(Path(p).resolve()): sha(p) for p in (manifest_path, first_path, second_path, adjudication_path) if p}
    return dict(schema='eopar.geometry.runtime.v1', state='HUMAN_REVIEWED',
                split_sha256=m['pkl_sha256'], records=records, coverage=density,
                agreement=stats, disagreements_before_adjudication=len(conflicts), review_evidence=evidence,
                note='Geometry validity only; not natural observability labels and not pilot authorization')


def compile_batches(batches):
    results=[compile_geometry(b['manifest'],b['primary'],b['secondary'],b.get('adjudication'),enforce_coverage=False) for b in batches]
    if not results or len({r['split_sha256'] for r in results})!=1:
        raise ValueError('Cohorts must share one source split')
    records=[row for r in results for row in r['records']]
    by_name=unique_records(records)
    result=dict(results[0],records=records,coverage=require_coverage(by_name),
                disagreements_before_adjudication=sum(r['disagreements_before_adjudication'] for r in results),
                review_evidence={k:v for r in results for k,v in r['review_evidence'].items()})
    for g in REGIONS:
        left,right=[],[]
        for r in results:
            for pair,n in r['agreement'][g]['confusion_counts'].items():
                a,b=pair.split('|');left.extend([a]*n);right.extend([b]*n)
        result['agreement'][g]=agreement(left,right)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    for key in ('manifest', 'primary', 'secondary'):
        p.add_argument('--' + key)
    p.add_argument('--output',required=True)
    p.add_argument('--batches',type=Path,help='JSON list of cohort/review input paths, relative to this file')
    p.add_argument('--adjudication')
    a = p.parse_args()
    if a.batches:
        if any((a.manifest,a.primary,a.secondary,a.adjudication)):p.error('Use --batches or individual inputs')
        batches=json.loads(a.batches.read_text())
        batches=[{k:str((a.batches.parent/Path(v)).resolve()) for k,v in row.items() if v} for row in batches]
        result=compile_batches(batches)
        result['review_evidence'][str(a.batches.resolve())]=sha(a.batches)
    else:
        if not all((a.manifest,a.primary,a.secondary)):p.error('Require manifest, primary and secondary')
        result = compile_geometry(a.manifest, a.primary, a.secondary, a.adjudication)
    if Path(a.output).exists():
        raise FileExistsError('Refusing to overwrite compiled geometry')
    write_json(a.output, result)
