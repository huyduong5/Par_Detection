"""Deterministic size-stratified, unlabeled train/validation review cohort."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from eopar.datasets.geometry import bands_for, sha


def prepare(project, output, train=800, val=200, exclude_manifest=None):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite an annotation cohort')
    output.mkdir(parents=True)
    (output / 'images').mkdir()
    pkl = project / 'MSP60k/SUBMIT/dataset_random.pkl'
    with pkl.open('rb') as f:
        data = pickle.load(f)
    rng = np.random.default_rng(42)
    records, cross, strata = [], [], {}
    excluded = set()
    if exclude_manifest:
        for manifest in exclude_manifest:
            excluded.update(r['image_id'] for r in json.loads(Path(manifest).read_text())['images'])
    for split, count in (('train', train), ('val', val)):
        indices = data.partition[split]
        if isinstance(indices, list): indices = indices[0]
        buckets = [[] for _ in range(5)]
        for idx in sorted(np.asarray(indices).ravel()):
            name = str(data.image_name[idx])
            if name in excluded: continue
            path = project / 'MSP60k/SUBMIT/images' / name
            with Image.open(path) as im:
                w, h = im.size
            if h < 8:
                raise ValueError(f'Image too small: {name}')
            bucket = int(np.searchsorted([16, 32, 64, 128], min(w, h), side='right'))
            buckets[bucket].append((name, w, h, path))
        if sum(map(len, buckets)) < count:
            raise ValueError('Insufficient split images')
        raw = np.array([len(b) for b in buckets]) * count / sum(map(len, buckets))
        quotas = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - quotas), kind='stable')[:count - quotas.sum()]: quotas[i] += 1
        selected = []
        for bucket, quota in zip(buckets, quotas):
            order = rng.permutation(len(bucket))[:quota]
            selected.extend(bucket[i] for i in order)
        rng.shuffle(selected)
        ids = []
        for name, w, h, path in selected:
            preview = f'images/{len(records):04d}.png'
            with Image.open(path) as im:
                im.convert('RGB').save(output / preview, compress_level=6)
            records.append(dict(image_id=name, split=split, width=w, height=h,
                                source_sha256=sha(path), source_path=str(path),
                                preview_path=preview, preview_sha256=sha(output / preview), bands=bands_for(w, h)))
            ids.append(name)
        cross.extend(ids[i] for i in rng.permutation(len(ids))[:(len(ids) + 3) // 4])
        strata[split] = dict(population=list(map(len, buckets)), selected=quotas.tolist(),
                             short_side_boundaries=[16, 32, 64, 128])
    payload = dict(schema='eopar.geometry.cohort.v1', state='UNREVIEWED_NOT_FOR_TRAINING',
                   seed=42, pkl_sha256=sha(pkl), images=records, cross_review_ids=cross,
                   stratification=strata, note='No test images. No inferred geometry or observability labels.')
    payload['excluded_cohort_hashes'] = {str(Path(p).resolve()): sha(p) for p in (exclude_manifest or [])}
    (output / 'viewer_manifest.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    (output / 'README.md').write_text(
        '# Duyệt hình học EOPAR\n\n'
        f'{train} train + {val} validation; seed 42, phân tầng theo cạnh ngắn ảnh gốc. '
        f'{len(cross)} ảnh được chọn trước cho người thứ hai, độc lập 25% mỗi split.\n\n'
        '1. Người thứ nhất mở review.html, dùng mã reviewer riêng và duyệt toàn bộ ảnh.\n'
        '2. Người thứ hai mở review_secondary.html trên hồ sơ trình duyệt hoặc máy riêng; không xem nhãn người thứ nhất.\n'
        '3. Xuất JSON của từng người, giữ nguyên file. Chưa rõ không phải Hợp lệ.\n'
        '4. Mọi bất đồng phải được phân xử có ghi chú. Bộ biên dịch nhãn kiểm coverage và provenance trước khi xuất runtime manifest.\n\n'
        'Chỉ đánh giá đúng dải tọa độ đang hiển thị. Pose là gợi ý có thể sai; không dùng confidence làm ground truth. '
        'Ảnh crop/ngồi/thiếu bộ phận cần đánh giá riêng từng vùng. Đây không phải nhãn observability tự nhiên. '
        'Không có nhãn Hợp lệ mặc định và bộ này chưa cho phép train.\n')
    print('UNREVIEWED', len(records), 'cross-review', len(cross), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--project', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--extension-of', action='append', default=[], help='Previous cohort manifest; repeat for all prior batches')
    a = p.parse_args()
    prepare(a.project, a.output, train=200 if a.extension_of else 800,
            val=50 if a.extension_of else 200, exclude_manifest=a.extension_of)
