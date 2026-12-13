"""Deterministic held-out perturbations defined before pilot/test inference."""
import hashlib

import numpy as np
from PIL import Image


def perturb(image, tag, image_id):
    if tag.startswith('area'):
        scale = int(tag.removeprefix('area'))
        if scale not in (2, 4, 8):
            raise ValueError(tag)
        w, h = image.size
        def area_weights(source, target):
            edges = np.linspace(0, source, target+1)
            pixels = np.arange(source)
            overlap = np.minimum(edges[1:, None], pixels+1)-np.maximum(edges[:-1, None], pixels)
            return overlap.clip(0)/(source/target)
        x = np.asarray(image.convert('RGB'), dtype=np.float64)
        vertical = area_weights(h, max(1, h//scale))
        horizontal = area_weights(w, max(1, w//scale))
        down = np.stack([vertical @ x[..., channel] @ horizontal.T for channel in range(3)], axis=-1)
        return Image.fromarray(np.rint(down).clip(0,255).astype(np.uint8)).resize(
            (w,h), Image.Resampling.BILINEAR)
    if tag.startswith('motion'):
        length = int(tag.removeprefix('motion'))
        if length not in (5, 9, 15):
            raise ValueError(tag)
        pixels = np.asarray(image.convert('RGB'), dtype=np.uint16)
        h, w = pixels.shape[:2]
        direction = hashlib.sha256(image_id.encode()).digest()[0] % 4
        dy, dx = ((0, 1), (1, 0), (1, 1), (1, -1))[direction]
        half = length//2
        padded = np.pad(pixels, ((half, half), (half, half), (0, 0)), mode='edge')
        total = np.zeros_like(pixels)
        for i in range(-half, half+1):
            y, x = half+i*dy, half+i*dx
            total += padded[y:y+h, x:x+w]
        return Image.fromarray(((total+half)//length).astype(np.uint8))
    raise ValueError(tag)


HELD_OUT = ('area2', 'area4', 'area8', 'motion5', 'motion9', 'motion15')
