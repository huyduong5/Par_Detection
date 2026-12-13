"""Versioned experiment definitions and provenance, without GPU imports."""
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from aq_visibility.config import get_aq_config_variant

VERSION = 'aq-reviewed-v1'
MAIN = ('C0', 'C1', 'C2', 'C2-Aug', 'C3', 'C4-L1', 'C4b-KL')
ALIASES = {'M3': 'C3', 'M3MS': 'C3_MS', 'M4': 'C4-L1', 'C4': 'C4-L1', 'C4b': 'C4b-KL'}


def resolve(variant, seed=42, **overrides):
    variant = ALIASES.get(variant, variant)
    preset = {'C2-Aug': 'C2', 'C4-L1': 'C4', 'C4b-KL': 'C4b', 'C4-L1_MS': 'C4'}.get(variant, variant)
    if variant not in (*MAIN, 'C3_MS', 'C4b_MS', 'C4-L1_MS'):
        raise ValueError(f'Unknown study variant: {variant}')
    cfg = get_aq_config_variant(preset)
    locked = dict(seed=seed, img_height=448, img_width=448, epochs=30,
                  batch_size=8, grad_accum_steps=8, lr=5e-5, weight_decay=.05,
                  warmup_epochs=2, use_ddp=False, unfreeze_vision=False,
                  unfreeze_vision_after_epoch=0, mamba_freeze=True,
                  loss_type='weighted_bce_asl', use_fixed_pos_weight=False,
                  use_domain_tokens=False, global_contrastive_weight=0.,
                  finegrained_contrastive_weight=0., lambda_kd=0., use_clip_vision=False,
                  use_background=False, use_occ_aug=variant in ('C1', 'C2-Aug'),
                  occ_aug_prob=.5, variant_id=variant)
    if variant=='C4-L1_MS': locked['use_multiscale']=True
    locked.update(overrides)
    for key, value in locked.items():
        if not hasattr(cfg, key):
            raise ValueError(f'Unknown config field: {key}')
        setattr(cfg, key, value)
    if cfg.unfreeze_vision or not cfg.mamba_freeze or cfg.use_ddp:
        raise ValueError('This matched runner requires frozen backbones and single GPU')
    return cfg


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def source_hashes(root):
    result = {str(p.relative_to(root)): sha(p) for folder in ('aq_visibility', '_my_model_8', 'VMamba', 'mamba')
            for p in sorted((Path(root) / folder).rglob('*.py')) if '__pycache__' not in p.parts}
    if not any(k.startswith('aq_visibility/') for k in result):
        raise ValueError('Source root does not contain aq_visibility Python files')
    return result


def matrix():
    return [dict(variant=v, seed=s, classification_input='mixed' if v in ('C1', 'C2-Aug') else 'clean',
                 config=asdict(resolve(v, s))) for v in MAIN for s in (42, 43, 44)]
