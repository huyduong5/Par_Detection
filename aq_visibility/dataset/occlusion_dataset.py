import os
import pickle
from typing import Optional

import numpy as np
import torch
from PIL import Image

from .clip_dataset import PARDataset
from .region_utils import load_body_region_map
from aq_visibility.workflow.evidence import SCHEMA, validate_pair_record


class OcclusionPairDataset(PARDataset):
    """
    MSP60k split + synthetic occlusion pairs (clean / occluded).
    Mỗi sample: clean image; optional occ image + visibility / consistency masks.
    """

    def __init__(
        self,
        pkl_path,
        occlusion_pkl_path,
        img_dir=None,
        occ_img_dir=None,
        split='train',
        transform=None,
        domain_tokens_path=None,
        return_occ=True,
    ):
        super().__init__(
            pkl_path=pkl_path,
            img_dir=img_dir,
            split=split,
            transform=transform,
            domain_tokens_path=domain_tokens_path,
        )
        assert os.path.exists(occlusion_pkl_path), occlusion_pkl_path
        with open(occlusion_pkl_path, 'rb') as f:
            occ_data = pickle.load(f)

        self.partition = split
        self.reviewed = occ_data.get('schema') == SCHEMA
        self.occ_by_img = occ_data.get('by_imgname', {})
        if self.reviewed:
            if occ_data.get('partition') != split:
                raise ValueError('Pair manifest partition mismatch')
            if set(self.occ_by_img) - set(self.img_ids):
                raise ValueError('Pair manifest includes sources outside partition')
            for name, record in self.occ_by_img.items():
                validate_pair_record(record, name, split, self.attr_num)
        # Allow occ images on test when pairs exist (needed for occ/consist metrics).
        self.return_occ = bool(return_occ)
        map_path = os.path.join(
            os.path.dirname(os.path.abspath(occlusion_pkl_path)),
            'body_region_map.json',
        )
        self.region_map = load_body_region_map(map_path) if os.path.isfile(map_path) else None
        # occ_rel_path in pkl is relative to this dir (e.g. train/xxx.jpg)
        if occ_img_dir:
            self.occ_img_dir = occ_img_dir
        else:
            self.occ_img_dir = os.path.join(
                os.path.dirname(os.path.abspath(occlusion_pkl_path)),
                'occlusion_images',
            )

    def _load_rgb(self, path_or_name, root=None):
        if os.path.isabs(path_or_name) and os.path.exists(path_or_name):
            return Image.open(path_or_name).convert('RGB')
        search_root = root if root is not None else self.root_path
        imgpath = os.path.join(search_root, path_or_name)
        if os.path.exists(imgpath):
            return Image.open(imgpath).convert('RGB')
        if os.path.exists(path_or_name):
            return Image.open(path_or_name).convert('RGB')
        raise FileNotFoundError(
            f'Image not found: {path_or_name} (tried {imgpath})'
        )

    def __getitem__(self, index):
        imgname = self.img_ids[index]
        gt_label = self.labels[index].astype(np.float32)
        img_pil = self._load_rgb(imgname)

        img_clean = img_pil
        occ_pil = img_pil

        domain_token = torch.zeros(32, 768)
        if self.domain_tokens is not None:
            domain_name = imgname.split('/')[0] if '/' in imgname else ''
            if domain_name in self.domain_tokens:
                domain_token = self.domain_tokens[domain_name]['mean']

        n_attr = self.attr_num
        vis_target = np.full(n_attr, 0.5, dtype=np.float32)
        vis_valid = np.zeros(n_attr, dtype=np.float32)
        # Unpaired: no evidence that anything is intact under occlusion.
        consist_mask = np.zeros(n_attr, dtype=np.float32)
        region_id = -1
        pair_id = imgname
        img_occ = img_clean

        rec = self.occ_by_img.get(imgname)

        if rec is not None:
            pair_id = rec.get('pair_id', pair_id)
            region_id = int(rec.get('region_id', -1))
            # Legacy heuristic records may supply evaluation images, never supervision.
            if self.reviewed and self.return_occ and rec.get('occ_rel_path') and not rec.get('uncertain', False):
                vis_target = np.asarray(rec['vis_target'], dtype=np.float32)
                vis_valid = np.asarray(rec['vis_valid'], dtype=np.float32)
                consist_mask = np.asarray(rec['consist_mask'], dtype=np.float32)

            if self.return_occ and rec.get('occ_rel_path'):
                occ_pil = self._load_rgb(rec['occ_rel_path'], root=self.occ_img_dir)
        if self.transform is not None:
            if hasattr(self.transform, 'pair'):
                img_clean, img_occ = self.transform.pair(img_pil, occ_pil)
            else:
                # Replay RNG for legacy transforms. Reviewed pairs require the crop-free policy.
                if self.reviewed:
                    raise ValueError('Reviewed pairs require StudyTransform.pair')
                import random
                state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
                img_clean = self.transform(img_pil.copy())
                after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
                random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
                try:
                    img_occ = self.transform(occ_pil.copy())
                finally:
                    random.setstate(after[0]); np.random.set_state(after[1]); torch.set_rng_state(after[2])
        else:
            img_clean, img_occ = img_pil, occ_pil

        return {
            'img_clean': img_clean,
            'img_occ': img_occ,
            'labels': torch.from_numpy(gt_label),
            'domain_token': domain_token,
            'imgname': imgname,
            'source_id': imgname,
            'partition': self.partition,
            'paired': torch.tensor(bool(rec and rec.get('occ_rel_path') and self.return_occ)),
            'severity': str(rec.get('severity', 'none')) if rec else 'none',
            'vis_target': torch.from_numpy(vis_target),
            'vis_valid': torch.from_numpy(vis_valid),
            'consist_mask': torch.from_numpy(consist_mask),
            'region_id': region_id,
            'pair_id': pair_id,
        }


def collate_occlusion_batch(batch):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if k in ('imgname', 'pair_id', 'source_id', 'partition', 'severity'):
            out[k] = [b[k] for b in batch]
        elif k == 'region_id':
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
