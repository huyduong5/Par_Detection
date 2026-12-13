import argparse
import io
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from eopar.datasets.interventions import encode
from eopar.eval.artifacts import save_predictions
from eopar.eval.metrics import par_metrics
from experiments.par_quality_final_eval.evaluate import load_model, require_paired_predictions

from .core import CONDITIONS, atomic_json, digest_bytes, image_bytes, load_json, paired, read_prediction, records, sha


class Images(Dataset):
    def __init__(self, root, rows, tag, cache, original=False):
        self.root, self.rows, self.tag, self.cache, self.original = root, rows, tag, cache, original

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.original:
            raw = Path(row['source_path']).read_bytes()
            if digest_bytes(raw) != row['source_sha256']:
                raise ValueError('Original image changed')
        else:
            raw = image_bytes(self.root, row, self.tag)
            if self.tag.startswith(('blur_', 'noise_')):
                path = self.cache / self.tag / (digest_bytes(row['image_id'].encode()) + '.png')
                if path.exists():
                    if digest_bytes(raw) != sha(path):
                        raise ValueError('Cached corruption differs')
                else:
                    temporary = path.with_suffix('.tmp')
                    temporary.write_bytes(raw)
                    temporary.replace(path)
        with Image.open(io.BytesIO(raw)) as img:
            if img.size != (row['width'], row['height']):
                raise ValueError('Image dimensions changed')
            x = encode(img.convert('RGB'), 448)
        return x, digest_bytes(raw)


def predict(model, attrs, dataset, batch):
    scores, hashes = [], []
    forward_ms = []
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.no_grad():
        for idx, (images, digests) in enumerate(DataLoader(dataset, batch_size=batch, num_workers=4, pin_memory=True)):
            x = images.cuda(non_blocking=True)
            domain = torch.zeros((len(x), 32, 768), device='cuda')
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            with torch.amp.autocast('cuda'):
                logits = model(x, domain, attrs)['attr_logits']
            end.record()
            scores.append(logits.float().sigmoid().cpu().numpy())
            if idx >= 2 and len(x) == batch:
                forward_ms.append(begin.elapsed_time(end))
            hashes.extend(digests)
    return np.concatenate(scores), hashes, dict(
        images_per_second_including_io=len(dataset)/(time.monotonic()-start),
        forward_batch_ms_median=float(np.median(forward_ms)) if forward_ms else None,
        forward_batch_ms_p95=float(np.percentile(forward_ms, 95)) if forward_ms else None,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
    )


def run(args):
    out = args.output
    lock = load_json(out/'manifests/checkpoint_manifest.json')
    if sha(args.index) != lock['benchmark_index_sha256']:
        raise ValueError('Benchmark index changed')
    root, attrs, rows = records(args.index, 'val' if args.stage == 'smoke' else 'test')
    model, cfg, checkpoint, checkpoint_sha, attributes, epoch, _ = load_model(args.train, args.mode, out/'model')
    if checkpoint_sha != lock['checkpoints'][args.mode]['sha256'] or attrs != attributes:
        raise ValueError('Checkpoint or attributes changed')
    with open(cfg['pkl_path'], 'rb') as handle:
        official = pickle.load(handle)
    split = 'val' if args.stage == 'smoke' else 'test'
    indices = official.partition[split]
    if isinstance(indices, list):
        indices = indices[0]
    expected = {str(official.image_name[i]): np.asarray(official.label[i]).tolist() for i in np.asarray(indices).ravel()}
    if len(expected) != len(rows) or any(expected.get(r['image_id']) != r['labels'] for r in rows):
        raise ValueError('Official split mismatch')
    if args.stage == 'smoke':
        ids = load_json(root/'manifests/val_smoke128_ids.json')
        if not isinstance(ids, list):
            ids = ids['ids']
        chosen = set(ids)
        rows = [row for row in rows if row['image_id'] in chosen]
        if len(rows) != 128:
            raise ValueError('Smoke selection differs')
    else:
        for mode in ('clean', 'mixed'):
            proof = load_json(out/f'metrics/smoke/{mode}/complete.json')
            if proof['lock_sha256'] != sha(out/'manifests/checkpoint_manifest.json'):
                raise ValueError('Smoke gate mismatch')
            for tag, value in proof['metrics'].items():
                if sha(out/f'predictions/smoke/{mode}/{tag}.json') != value:
                    raise ValueError('Smoke evidence changed')
    destination = out/f'predictions/{args.stage}/{args.mode}'
    destination.mkdir(parents=True, exist_ok=True)
    complete = out/f'metrics/{args.stage}/{args.mode}/complete.json'
    complete.parent.mkdir(parents=True, exist_ok=True)
    cache = out/f'corrupted_images/{args.stage}'
    model.cuda()
    batch = 16
    reference = None
    if args.stage == 'smoke':
        reference, _, _ = predict(model, attrs, Images(root, rows, 'clean', cache, original=True), batch)
    metadata = dict(lock_sha256=sha(out/'manifests/checkpoint_manifest.json'), split=split, stage=args.stage,
                    checkpoint_sha256=checkpoint_sha, epoch=epoch, mode=args.mode, batch=batch,
                    precision='CUDA autocast FP16', gpu=torch.cuda.get_device_name(), seed=42,
                    params_total=sum(p.numel() for p in model.parameters()),
                    params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    base = dict(names=np.array([r['image_id'] for r in rows]), attributes=np.array(attrs),
                labels=np.array([r['labels'] for r in rows], dtype=np.uint8))
    for tag in CONDITIONS:
        path = destination/f'{tag}.npz'
        if path.with_suffix('.json').exists():
            arrays, old = read_prediction(path)
            paired(base, arrays)
            if old['evidence'] != metadata:
                raise ValueError('Existing result provenance mismatch')
            continue
        (cache/tag).mkdir(parents=True, exist_ok=True)
        probability, hashes, perf = predict(model, attrs, Images(root, rows, tag, cache), batch)
        parity = require_paired_predictions(reference, probability) if tag == 'clean' and reference is not None else None
        arrays = dict(base, clean=probability, image_sha256=np.array(hashes))
        save_predictions(path, arrays)
        result = dict(evidence=metadata, condition=tag, par=par_metrics(probability, base['labels']),
                      predictions_sha256=sha(path), performance=perf, parity=parity)
        atomic_json(path.with_suffix('.json'), result)
        print(args.stage, args.mode, tag, result['par']['mA'], perf, flush=True)
    if sha(checkpoint) != checkpoint_sha:
        raise ValueError('Checkpoint changed during evaluation')
    atomic_json(complete, dict(state='COMPLETE', lock_sha256=metadata['lock_sha256'],
                               metrics={tag: sha(destination/f'{tag}.json') for tag in CONDITIONS}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('index', 'train', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--stage', choices=('smoke', 'test'), required=True)
    parser.add_argument('--mode', choices=('clean', 'mixed'), required=True)
    run(parser.parse_args())
