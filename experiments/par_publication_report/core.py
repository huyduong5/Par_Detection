import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from eopar.eval.metrics import par_metrics
from experiments.par_resolution.core import atomic_json, sha

FAMILIES = {
    'resolution': ('clean', 'x2', 'x4', 'x8'),
    'blur': ('clean', 'blur_r1', 'blur_r2', 'blur_r4'),
    'noise': ('clean', 'noise_s8', 'noise_s16', 'noise_s32'),
}
CONDITIONS = tuple(dict.fromkeys(tag for tags in FAMILIES.values() for tag in tags))
MODES = ('clean', 'mixed')


def load_json(path):
    return json.loads(Path(path).read_text())


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def records(index_path, split):
    index = load_json(index_path)
    root = index_path.parent.parent
    entry = index['splits'][split]
    path = root / entry['path']
    if (index['state'] != 'complete' or sha(root / 'protocol.json') != index['protocol_sha256']
            or sha(path) != entry['sha256']):
        raise ValueError('Invalid benchmark manifest')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    names = {row['image_id'] for row in rows}
    if len(rows) != {'val': 6002, 'test': 23822}[split] or len(names) != len(rows):
        raise ValueError('Missing or duplicate benchmark IDs')
    return root, index['attributes'], rows


def image_bytes(root, row, tag):
    scale = {'clean': '1', 'x2': '2', 'x4': '4', 'x8': '8'}.get(tag)
    if scale:
        version = row['versions'][scale]
        path = root / version['path']
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe image path')
        raw = path.read_bytes()
        if digest_bytes(raw) != version['sha256']:
            raise ValueError(f'Changed benchmark PNG: {path}')
        return raw
    source = Path(row['source_path']).read_bytes()
    if digest_bytes(source) != row['source_sha256']:
        raise ValueError('Changed source image')
    with Image.open(io.BytesIO(source)) as image:
        rgb = image.convert('RGB')
    if tag.startswith('blur_r'):
        rgb = rgb.filter(ImageFilter.GaussianBlur(int(tag.removeprefix('blur_r'))))
    elif tag.startswith('noise_s'):
        sigma = int(tag.removeprefix('noise_s'))
        seed = int.from_bytes(hashlib.sha256(f"42:{row['image_id']}".encode()).digest()[:16], 'big')
        pixels = np.asarray(rgb, dtype=np.float64)
        noise = np.random.Generator(np.random.PCG64(seed)).standard_normal(pixels.shape)
        rgb = Image.fromarray(np.rint(pixels + sigma * noise).clip(0, 255).astype(np.uint8))
    else:
        raise ValueError(tag)
    stream = io.BytesIO()
    rgb.save(stream, format='PNG')
    return stream.getvalue()


def read_prediction(path):
    meta = load_json(path.with_suffix('.json'))
    if sha(path) != meta['predictions_sha256']:
        raise ValueError(f'Prediction hash mismatch: {path}')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if par_metrics(arrays['clean'], arrays['labels']) != meta['par']:
        raise ValueError(f'Prediction metrics differ: {path}')
    return arrays, meta


def paired(left, right):
    for key in ('names', 'labels', 'attributes'):
        if not np.array_equal(left[key], right[key]):
            raise ValueError(f'Unpaired predictions: {key}')
