"""Artifact provenance and epoch-boundary reproducibility."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np
import torch

from .backbones import sha


def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
        json.dump(payload, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n'); name = out.name
    os.replace(name, path)


def atomic_save(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        name = out.name
    try:
        torch.save(payload, name); os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def source_identity():
    root = Path(__file__).resolve().parents[2]
    files = list(Path(__file__).parent.glob('*.py'))
    files += [root/'experiments/par_clean_benchmark/metrics.py',
              root/'experiments/par_robustness_paper/protocol.py']
    return {str(p.relative_to(root)): sha(p) for p in sorted(files)}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng(generator):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'loader': generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, generator):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); generator.set_state(state['loader'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def identity(config, manifest_path, encoder):
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL,
                                           text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = None
    return {'version': 'par-evidence-v1', 'config': config, 'manifest_sha256': sha(manifest_path),
            'source': source_identity(), 'pretrained': encoder.pretrained_files,
            'git_revision': revision, 'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}


DEFAULTS = dict(variant='B4', backbone='vmamba_small', policy='partial', seed=42,
                width=256, heads=4, fine_grid=[16, 8], image_size=[448, 448],
                epochs=30, warmup=5, batch_size=8, accumulation=8, workers=4,
                lr=5e-5, backbone_lr=5e-6, weight_decay=.01, loss='weighted_bce_asl',
                temperature=1., routing_weight=.1, kd_weight=0., teacher=None,
                pretrained='', vmamba_source='', diagnostic=False, max_batches=0,
                max_val_batches=0, cpu_threads=4)


def load_config(path):
    raw = json.loads(Path(path).read_text())
    unknown = set(raw)-set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown config keys: {unknown}')
    cfg = {**DEFAULTS, **raw}
    from .model import VARIANTS
    if cfg['variant'] not in VARIANTS or cfg['policy'] not in ('frozen', 'partial', 'full'):
        raise ValueError('Unknown model policy or variant')
    for key in ('epochs', 'batch_size', 'accumulation', 'width', 'heads', 'cpu_threads'):
        if cfg[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if cfg['width'] % cfg['heads'] or cfg['temperature'] <= 0:
        raise ValueError('Invalid attention/temperature configuration')
    if cfg['warmup'] < 0 or cfg['routing_weight'] < 0 or cfg['kd_weight'] < 0:
        raise ValueError('Invalid loss configuration')
    if (cfg['max_batches'] or cfg['max_val_batches']) and not cfg['diagnostic']:
        raise ValueError('Truncated runs must be explicitly diagnostic')
    if bool(cfg['teacher']) != (cfg['kd_weight'] > 0):
        raise ValueError('Teacher and positive KD weight must be specified together')
    if cfg['backbone'] == 'clip_b16' and any(v % 16 for v in cfg['image_size']):
        raise ValueError('CLIP dimensions must be multiples of 16')
    return cfg
