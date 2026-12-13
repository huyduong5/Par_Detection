"""Evaluate a clean-selected checkpoint; held-out/test access requires a frozen lock."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .backbones import sha
from .data import EvidenceDataset, audit_manifest
from .runtime import source_identity, write_json
from .study import HELD_OUT
from .train import build, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True); parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--tags', nargs='+', default=['clean', 'x2', 'x4', 'x8'])
    parser.add_argument('--lock'); parser.add_argument('--device', default='cuda')
    parser.add_argument('--dedup', action='store_true')
    parser.add_argument('--intervention', choices=('normal', 'average', 'shuffle', 'coarse', 'detail'), default='normal')
    args = parser.parse_args()
    run = Path(args.run).resolve(); out = Path(args.output)
    if out.exists():
        raise FileExistsError('Evaluation output must be new')
    metadata = json.loads((run/'manifest.json').read_text())
    status = json.loads((run/'status.json').read_text())
    config = metadata['config']; torch.set_num_threads(config['cpu_threads'])
    if metadata['manifest_sha256'] != sha(args.manifest) or metadata['source'] != source_identity():
        raise ValueError('Dataset or evaluator source differs from training')
    if not set(args.tags) <= {'clean', 'x2', 'x4', 'x8', *HELD_OUT}:
        raise ValueError('Unknown corruption')
    needs_lock = args.split == 'test' or bool(set(args.tags)&set(HELD_OUT))
    if needs_lock:
        if not args.lock or config['diagnostic'] or status['state'] != 'TRAIN_COMPLETE':
            raise ValueError('Held-out evaluation requires completed research and frozen lock')
        lock = json.loads(Path(args.lock).read_text())
        entry = lock['runs'].get(str(run), {})
        if (entry.get('checkpoint') != sha(run/'best.pth') or entry.get('manifest') != sha(run/'manifest.json')
            or lock['source'] != source_identity() or lock['protocol_sha256'] != sha(lock['protocol'])):
            raise ValueError('Frozen evaluation lock mismatch')
    manifest = json.loads(Path(args.manifest).read_text()); audit_manifest(manifest)
    device = torch.device(args.device)
    if device.type == 'cuda': torch.cuda.set_per_process_memory_fraction(.30)
    model = build(config, manifest['attributes'], device)
    if model.encoder.pretrained_files != metadata['pretrained']:
        raise ValueError('Pretrained artifacts changed')
    checkpoint = torch.load(run/'best.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True); model.epoch = checkpoint['model_epoch']
    out.mkdir(parents=True)
    results = {}
    for tag in args.tags:
        ds = EvidenceDataset(manifest, args.split, config, tag, allow_test=needs_lock, dedup=args.dedup)
        loader = DataLoader(ds, batch_size=config['batch_size'], num_workers=config['workers'])
        start = time.monotonic()
        results[tag], arrays = predict(model, loader, device, args.intervention,
                                       limit=config['max_val_batches'] if config['diagnostic'] else 0)
        np.savez_compressed(out/f'{tag}.npz', **arrays)
        results[tag]['prediction_sha256'] = sha(out/f'{tag}.npz')
        results[tag]['seconds_shared_device'] = time.monotonic()-start
    if set(HELD_OUT) <= set(results):
        results['held_out_family_mean_mA'] = float(np.mean([
            np.mean([results[t]['mA'] for t in HELD_OUT if t.startswith(family)])
            for family in ('area', 'motion')]))
    write_json(out/'results.json', {'metrics': results, 'split': args.split,
               'subset': 'dedup' if args.dedup else 'official', 'intervention': args.intervention,
               'diagnostic': config['diagnostic'], 'checkpoint_sha256': sha(run/'best.pth'),
               'manifest_sha256': sha(args.manifest), 'attributes': manifest['attributes']})


if __name__ == '__main__': main()
