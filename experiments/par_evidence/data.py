"""Manifest-only data; train/validation code never loads test rows into a dataset."""
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

from .model import PAIRED


def seed_for(seed, family, epoch, name):
    return int.from_bytes(hashlib.sha256(f'{seed}:{family}:{epoch}:{name}'.encode()).digest()[:8], 'big')


def audit_manifest(manifest):
    attrs, rows = manifest['attributes'], manifest['rows']
    if not attrs or len(set(attrs)) != len(attrs):
        raise ValueError('Empty or duplicate attribute names')
    ids, hashes, persons, counts = set(), defaultdict(set), defaultdict(set), Counter()
    positive = np.zeros(len(attrs), dtype=np.int64)
    negative = positive.copy()
    for row in rows:
        if row['id'] in ids or row['split'] not in ('train', 'val', 'test'):
            raise ValueError('Duplicate ID or invalid split')
        ids.add(row['id']); counts[row['split']] += 1
        y, valid = np.asarray(row['label']), np.asarray(row['valid'])
        if y.shape != (len(attrs),) or valid.shape != y.shape or not np.isin(valid, [0, 1]).all():
            raise ValueError('Invalid labels/mask shape')
        if not np.isin(y[valid.astype(bool)], [0, 1]).all():
            raise ValueError('Non-binary known labels')
        if len(row['sha256']) != 64:
            raise ValueError('Missing image SHA-256')
        hashes[row['sha256']].add(row['split'])
        if row.get('person_id') is not None:
            persons[str(row['person_id'])].add(row['split'])
        if row['split'] == 'train':
            positive += (y == 1) & valid.astype(bool)
            negative += (y == 0) & valid.astype(bool)
    if dict(counts) != manifest['counts'] or not counts['train'] or not counts['val']:
        raise ValueError('Invalid split counts')
    overlap = [key for key, parts in hashes.items() if len(parts) > 1]
    identity_overlap = [key for key, parts in persons.items() if len(parts) > 1]
    if manifest.get('identity_disjoint') and (not persons or identity_overlap):
        raise ValueError('Identity-disjoint manifest is missing IDs or has overlap')
    return {'counts': dict(counts), 'attributes': attrs,
            'cross_split_duplicate_hashes': overlap, 'identity_overlap': identity_overlap,
            'identity_metadata_available': bool(persons),
            'positive_support_train': positive.tolist(), 'negative_support_train': negative.tolist(),
            'pos_weight': (np.maximum(negative, 1)/np.maximum(positive, 1)).tolist()}


def corrupt(image, tag, image_id):
    if tag == 'clean':
        return image
    if tag in ('x2', 'x4', 'x8'):
        scale = int(tag[1:]); w, h = image.size
        return image.resize((max(1, w//scale), max(1, h//scale)), Image.Resampling.BICUBIC).resize(
            (w, h), Image.Resampling.BICUBIC)
    # Existing, previously locked held-out operators, without importing GPU code.
    from experiments.par_robustness_paper.protocol import perturb
    return perturb(image, tag, image_id)


class EvidenceDataset(Dataset):
    def __init__(self, manifest, split, config, tag='clean', allow_test=False, dedup=False):
        if split not in ('train', 'val') and not (split == 'test' and allow_test):
            raise ValueError('Test requires an explicit frozen evaluation lock')
        if split == 'train' and tag != 'clean':
            raise ValueError('Training policy generates its own deterministic pairs')
        self.root = Path(manifest['image_root']).resolve()
        self.attributes = manifest['attributes']
        excluded = {r['sha256'] for r in manifest['rows'] if r['split'] != split}
        self.rows = [r for r in manifest['rows'] if r['split'] == split and
                     not (dedup and r['sha256'] in excluded)]
        if not self.rows:
            raise ValueError('Empty dataset')
        self.split, self.config, self.tag, self.epoch = split, config, tag, 0

    def __len__(self):
        return len(self.rows)

    def encode(self, image):
        h, w = self.config['image_size']
        pixels = np.asarray(image.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)/255
        x = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
        if self.config['backbone'] == 'clip_b16':
            mean, std = (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)
        else:
            mean, std = (.485, .456, .406), (.229, .224, .225)
        return (x-torch.tensor(mean)[:, None, None])/torch.tensor(std)[:, None, None]

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root/row['path']).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Image outside manifest root')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError(f"Image changed: {row['id']}")
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert('RGB')
        variant, seed = self.config['variant'], self.config['seed']
        second = None
        if self.split == 'train':
            rng = random.Random(seed_for(seed, 'common', self.epoch, row['id']))
            if rng.random() < .5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(.8, 1.2))
            rng = random.Random(seed_for(seed, 'resolution', self.epoch, row['id']))
            if variant in PAIRED:
                second = corrupt(image, rng.choice(('x2', 'x4', 'x8')), row['id'])
            elif variant == 'B2':
                image = corrupt(image, rng.choice(('clean', 'x2', 'x4', 'x8')), row['id'])
        image = corrupt(image, self.tag, row['id'])
        valid = torch.tensor(row['valid'], dtype=torch.bool)
        y = torch.where(valid, torch.tensor(row['label'], dtype=torch.float32), 0.)
        out = {'image': self.encode(image), 'labels': y, 'valid': valid, 'id': row['id']}
        if second is not None:
            out['second'] = self.encode(second)
        return out
