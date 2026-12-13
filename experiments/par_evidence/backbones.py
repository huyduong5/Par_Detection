"""Offline pretrained feature adapters. Toy encoder is restricted to diagnostics."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def pool_map(x, grid):
    return F.adaptive_avg_pool2d(x, grid).flatten(2).transpose(1, 2)


class FeatureEncoder(nn.Module):
    def train(self, mode=True):
        super().train(mode)
        # Frozen blocks must not inject stochastic noise into evidence pairs.
        if hasattr(self, 'backbone'):
            if not any(p.requires_grad for p in self.backbone.parameters()):
                self.backbone.eval()
            elif getattr(self, 'policy', None) == 'partial':
                self.backbone.eval()
                self.last_block.train(mode)
        return self

    def configure(self, policy, last_block):
        if policy not in ('frozen', 'partial', 'full'):
            raise ValueError(policy)
        self.policy = policy
        # Avoid registering last_block a second time in the module state dict.
        object.__setattr__(self, 'last_block', last_block)
        for p in self.backbone.parameters():
            p.requires_grad_(policy == 'full')
        if policy == 'partial':
            for p in last_block.parameters():
                p.requires_grad_(True)
        self.train(self.training)


class ToyEncoder(FeatureEncoder):
    channels = (16, 8)

    def __init__(self, fine_grid=(16, 8)):
        super().__init__()
        self.first = nn.Conv2d(3, 8, 3, padding=1)
        self.last = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.fine_grid = fine_grid
        self.pretrained_files = {}

    def forward(self, x):
        d = F.gelu(self.first(x))
        c = F.gelu(self.last(d))
        return pool_map(c, (8, 4)), pool_map(d, self.fine_grid)


class CLIPEncoder(FeatureEncoder):
    def __init__(self, path, policy='partial', fine_grid=(16, 8)):
        super().__init__()
        from transformers import CLIPVisionModel
        path = Path(path).resolve()
        if not path.is_dir():
            raise FileNotFoundError('CLIP must be a local pinned pretrained directory')
        self.backbone, loading = CLIPVisionModel.from_pretrained(
            str(path), local_files_only=True, output_loading_info=True)
        if loading['missing_keys'] or loading.get('mismatched_keys') or loading.get('error_msgs'):
            raise ValueError(f'Incomplete CLIP vision weights: {loading}')
        cfg = self.backbone.config
        if cfg.patch_size != 16 or cfg.num_hidden_layers != 12:
            raise ValueError('This adapter requires CLIP ViT-B/16: 12 blocks, patch 16')
        self.channels = (cfg.hidden_size, cfg.hidden_size)
        self.fine_grid = fine_grid
        self.pretrained_files = {str(p): sha(p) for p in sorted(path.rglob('*'))
                                 if p.is_file() and p.suffix in ('.json', '.bin', '.safetensors')}
        self.configure(policy, self.backbone.vision_model.encoder.layers[-1])
        # CLS post-layernorm/pooler is not used in patch-token outputs.
        for p in self.backbone.vision_model.post_layernorm.parameters():
            p.requires_grad_(False)

    def forward(self, images):
        result = self.backbone(pixel_values=images, output_hidden_states=True,
                               interpolate_pos_encoding=True)
        h, w = images.shape[-2]//16, images.shape[-1]//16
        maps = [result.hidden_states[k][:, 1:].transpose(1, 2).reshape(len(images), -1, h, w)
                for k in (12, 6)]
        return pool_map(maps[0], (8, 4)), pool_map(maps[1], self.fine_grid)


class VMambaEncoder(FeatureEncoder):
    channels = (768, 384)

    def __init__(self, module_path, checkpoint, policy='partial', fine_grid=(16, 8)):
        super().__init__()
        module_path, checkpoint = Path(module_path).resolve(), Path(checkpoint).resolve()
        if not module_path.is_file() or not checkpoint.is_file():
            raise FileNotFoundError('Pinned VMamba source and checkpoint are required')
        sys.path.insert(0, str(module_path.parent))
        spec = importlib.util.spec_from_file_location('par_evidence_vmamba', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.backbone = module.VSSM(depths=[2, 2, 27, 2], dims=96, drop_path_rate=.3,
                                    patch_size=4, in_chans=3, num_classes=1000,
                                    ssm_d_state=16, ssm_ratio=2., ssm_dt_rank='auto',
                                    ssm_act_layer='silu', ssm_conv=3, ssm_conv_bias=True,
                                    ssm_drop_rate=0., ssm_init='v0', forward_type='v0',
                                    mlp_ratio=0., mlp_act_layer='gelu', mlp_drop_rate=0.,
                                    gmlp=False, patch_norm=True, norm_layer='ln',
                                    downsample_version='v1', patchembed_version='v1',
                                    use_checkpoint=True, posembed=False, imgsize=224)
        # VSSM's own strict load performs its documented legacy key migration.
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.backbone.load_state_dict(payload.get('model', payload), strict=True)
        self.pretrained_files = {str(module_path): sha(module_path), str(checkpoint): sha(checkpoint)}
        self.fine_grid = fine_grid
        self.configure(policy, self.backbone.layers[-1])
        for p in self.backbone.classifier.parameters():
            p.requires_grad_(False)

    def forward(self, images):
        x = self.backbone.patch_embed(images)
        detail = None
        for i, layer in enumerate(self.backbone.layers):
            x = layer(x)
            if i == 1:
                detail = x if self.backbone.channel_first else x.permute(0, 3, 1, 2)
        coarse = x if self.backbone.channel_first else x.permute(0, 3, 1, 2)
        return pool_map(coarse, (8, 4)), pool_map(detail, self.fine_grid)


def build_encoder(config):
    grid = tuple(config['fine_grid'])
    if config['backbone'] == 'toy':
        if not config.get('diagnostic'):
            raise ValueError('Toy encoder cannot be used for research results')
        return ToyEncoder(grid)
    if config['backbone'] == 'clip_b16':
        return CLIPEncoder(config['pretrained'], config['policy'], grid)
    if config['backbone'] == 'vmamba_small':
        return VMambaEncoder(config['vmamba_source'], config['pretrained'], config['policy'], grid)
    raise ValueError('Unknown backbone')
