"""Audit original splits, prepare human sheets, and build reviewed occlusion pairs."""
import argparse
import csv
import json
import pickle
import random
from pathlib import Path
import numpy as np
from PIL import Image
from aq_visibility.workflow.protocol import sha, dump
from aq_visibility.workflow.evidence import REGIONS, SCHEMA, checked_box, supervision


def load_split(path):
    with open(path, 'rb') as f:
        info = pickle.load(f)
    attrs = list(next(getattr(info, k) for k in ('attributes', 'attr_name', 'attr_words') if hasattr(info, k)))
    parts = {}
    for split in ('train', 'val', 'test'):
        idx = info.partition[split]
        if isinstance(idx, list) and len(idx) and not np.isscalar(idx[0]):
            idx = idx[0]
        parts[split] = [str(info.image_name[int(i)]) for i in idx]
    return info, attrs, parts


def image_path(root, name):
    root = Path(root).resolve()
    p = (root / name).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Unsafe image ID: {name}')
    return p


def audit(pkl, images):
    info, attrs, parts = load_split(pkl)
    overlaps, seen_id, seen_pixel, duplicates, missing = [], {}, {}, [], []
    for split, names in parts.items():
        for name in names:
            if name in seen_id:
                overlaps.append([name, seen_id[name], split])
            seen_id[name] = split
            path = image_path(images, name)
            if not path.is_file():
                missing.append(name)
                continue
            with Image.open(path) as im:
                im = im.convert('RGB')
                import hashlib
                digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            if digest in seen_pixel and seen_pixel[digest][0] != split:
                duplicates.append([*seen_pixel[digest], split, name])
            seen_pixel[digest] = (split, name)
    labels_ok = bool(np.isin(info.label, (0, 1)).all())
    return dict(split_sha256=sha(pkl), images_root=str(Path(images).resolve()),
                counts={s: len(n) for s, n in parts.items()}, attributes=attrs,
                label_shape=list(info.label.shape), labels_binary=labels_ok,
                id_overlap=overlaps, cross_split_pixel_duplicates=duplicates,
                missing_images=missing, passed=not(overlaps or duplicates or missing) and labels_ok and len(attrs)==57)


def templates(pkl, region_map, output, per_split=100, images=None):
    _, attrs, parts = load_split(pkl)
    mapping = json.loads(Path(region_map).read_text())
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    # Candidate slots only: people must identify natural occlusion and confirm strata.
    fields = ['source_id','partition','target_region','severity','natural_occlusion_confirmed',
              'attribute','visibility','visible_fraction','reviewer','notes']
    rng = random.Random(42)
    candidates = []
    for split in ('val', 'test'):
        names = rng.sample(parts[split], min(per_split, len(parts[split])))
        for i, name in enumerate(names):
            region = REGIONS[i % 4]
            for attr in attrs:
                if mapping.get(attr) == region:
                    candidates.append(dict(source_id=name, partition=split, target_region=region,
                                           attribute=attr))
    for reviewer in ('a', 'b', 'adjudicated'):
        for split in ('val','test'):
            with (out / f'annotator_{reviewer}_{split}.csv').open('w') as f:
                w = csv.DictWriter(f, fields); w.writeheader()
                w.writerows(row for row in candidates if row['partition']==split)
    dump(out/'status.json', dict(state='awaiting_human_labels', candidate_images=min(per_split,len(parts['val']))+min(per_split,len(parts['test'])),
         split_sha256=sha(pkl), note='Candidates are NOT confirmed natural occlusions. Replace within same partition to balance 25 images/region/split; confirm severity manually.'))
    # Editable per-image geometry/attribute form, intentionally no inferred labels.
    dump(out/'review_template.json', dict(schema='aq.evidence_review.v1', split_sha256=sha(pkl), records=[
        dict(source_id=name, partition=split, source_sha256=sha(image_path(images,name)) if images else '', state='pending', reviewer='',
             regions={r: dict(box=None, geometry='uncertain', attributes={a:'uncertain' for a in attrs if mapping.get(a)==r}) for r in REGIONS})
        for split in ('train','val','test') for name in parts[split][:min(100,len(parts[split]))]]))


def build(pkl, images, region_map, reviews_path, output, seed=42):
    _, attrs, parts = load_split(pkl)
    reviews = json.loads(Path(reviews_path).read_text())
    if reviews.get('schema') != 'aq.evidence_review.v1' or reviews.get('split_sha256') != sha(pkl):
        raise ValueError('Review schema/split mismatch')
    mapping = json.loads(Path(region_map).read_text())
    if set(attrs) != set(mapping):
        raise ValueError('Attribute map must match split attributes exactly')
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a fresh versioned output directory')
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'body_region_map.json', mapping)
    results = {s: dict(schema=SCHEMA, partition=s, split_sha256=sha(pkl),
                      review_sha256=sha(reviews_path), by_imgname={}) for s in parts}
    rng = random.Random(seed)
    seen = set()
    for row in reviews['records']:
        name, split = row['source_id'], row['partition']
        if name in seen or split not in parts or name not in parts[split]:
            raise ValueError('Duplicate review or partition mismatch')
        seen.add(name)
        if row.get('state') != 'reviewed' or not row.get('reviewer'):
            continue
        path = image_path(images, name)
        if sha(path) != row.get('source_sha256'):
            raise ValueError(f'Review source changed: {name}')
        with Image.open(path) as im:
            clean = im.convert('RGB')
        eligible = [r for r in REGIONS if row.get('regions',{}).get(r,{}).get('geometry')=='valid'
                    and 'visible' in row['regions'][r].get('attributes',{}).values()]
        if not eligible:
            continue
        region = rng.choice(eligible)
        x0,y0,x1,y1 = checked_box(row['regions'][region]['box'], *clean.size)
        severity, fraction = rng.choice((('light',.25), ('medium',.5), ('heavy',.75)))
        mask = np.zeros((clean.height,clean.width), np.uint8)
        # Horizontal occluder covers the chosen fraction of the reviewed region.
        ch = max(1, round((y1-y0)*fraction)); top = rng.randint(y0,y1-ch)
        mask[top:top+ch,x0:x1] = 255
        pixels = np.array(clean); pixels[mask > 0] = 0
        token = __import__('hashlib').sha256(name.encode()).hexdigest()[:24]
        rel = f'{split}/{token}.png'; mask_rel = f'{split}/{token}_mask.png'
        root = out/'occlusion_images'; (root/split).mkdir(parents=True,exist_ok=True)
        Image.fromarray(pixels).save(root/rel); Image.fromarray(mask).save(root/mask_rel)
        target, valid, intact = supervision(attrs,mapping,row,mask)
        results[split]['by_imgname'][name] = dict(source_id=name,partition=split,pair_id=f'{split}:{token}',
            region=region,region_id=REGIONS.index(region),severity=severity,occ_rel_path=rel,
            mask_rel_path=mask_rel,source_sha256=sha(path),review_sha256=sha(reviews_path),
            occ_sha256=sha(root/rel),mask_sha256=sha(root/mask_rel),
            vis_target=target.tolist(),vis_valid=valid.tolist(),consist_mask=intact.tolist())
    for split, manifest in results.items():
        with (out/f'occlusion_pairs_{split}.pkl').open('wb') as f: pickle.dump(manifest,f)
    dump(out/'coverage.json',{s: dict(pairs=len(m['by_imgname']),
         visibility_decisions=sum(sum(r['vis_valid']) for r in m['by_imgname'].values()),
         intact_decisions=sum(sum(r['consist_mask']) for r in m['by_imgname'].values())) for s,m in results.items()})


def repair(pkl, audit_path, output):
    """Keep test, then val, then train for duplicate pixels; never move test into train."""
    report=json.loads(Path(audit_path).read_text())
    if report.get('split_sha256')!=sha(pkl) or report.get('missing_images'):
        raise ValueError('Repair requires complete image audit for original split')
    info,_,parts=load_split(pkl)
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x: parent[x]=find(parent[x])
        return parent[x]
    for s,a,t,b in report['cross_split_pixel_duplicates']:
        parent[find(a)]=find(b)
    owner={}; removed={}; counts={}
    for split in ('test','val','train'):
        ids=info.partition[split]
        wrapped=isinstance(ids,list) and len(ids)>0 and not np.isscalar(ids[0])
        if wrapped: ids=ids[0]
        keep=[]; dropped=[]; kept_names=set()
        for idx,name in zip(ids,parts[split]):
            group=find(name)
            if group in owner and owner[group]!=split:
                dropped.append(name)
            elif name in kept_names:
                dropped.append(name)
            else:
                owner[group]=split; keep.append(idx); kept_names.add(name)
        arr=np.asarray(keep,dtype=np.int64)
        info.partition[split]=[arr] if wrapped else arr
        removed[split]=dropped;counts[split]=len(keep)
    output=Path(output)
    if output.exists(): raise ValueError('Corrected split already exists')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as f: pickle.dump(info,f)
    dump(output.with_suffix('.provenance.json'),dict(original_sha256=sha(pkl),audit_sha256=sha(audit_path),
        corrected_sha256=sha(output),policy='remove_cross_split_pixel_duplicates_test_then_val_then_train',
        removed=removed,counts=counts,note='New benchmark; historical scores not directly comparable. Reaudit before use.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('audit','templates','build','repair'))
    p.add_argument('--pkl',required=True); p.add_argument('--images',required=True)
    p.add_argument('--region-map',default='data/occlusion/body_region_map.json')
    p.add_argument('--audit'); p.add_argument('--reviews'); p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.action=='audit':
        report=audit(a.pkl,a.images); dump(a.output,report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('attributes','missing_images')},indent=2))
        if not report['passed']: raise SystemExit(2)
    elif a.action=='repair':
        if not a.audit: p.error('--audit is required for repair')
        repair(a.pkl,a.audit,a.output)
    elif a.action=='templates': templates(a.pkl,a.region_map,a.output,images=a.images)
    else:
        if not a.reviews: p.error('--reviews is required for build')
        build(a.pkl,a.images,a.region_map,a.reviews,a.output)

if __name__=='__main__': main()
