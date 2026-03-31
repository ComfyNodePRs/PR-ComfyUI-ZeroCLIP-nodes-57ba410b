"""Coherent noise for anchor weight generation. Used by ZeroCLIP-A and D."""

import struct
import numpy as np

from .hash import fnv64, hash_to_float, MASK64


def _grid_hash(ix: int, iy: int, seed: int) -> float:
    raw = fnv64(struct.pack('<qqQ', ix, iy, seed & MASK64))
    return hash_to_float(raw) * 2.0 - 1.0


def _smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def coherent_value(x: float, y: float, seed: int, octaves: int = 4) -> float:
    value, amp, freq, max_amp = 0.0, 1.0, 1.0, 0.0
    for i in range(octaves):
        fx, fy = x * freq, y * freq
        ix = int(fx) if fx >= 0 else int(fx) - 1
        iy = int(fy) if fy >= 0 else int(fy) - 1
        sx, sy = _smoothstep(fx - ix), _smoothstep(fy - iy)
        s = seed + i
        n00 = _grid_hash(ix, iy, s)
        n10 = _grid_hash(ix + 1, iy, s)
        n01 = _grid_hash(ix, iy + 1, s)
        n11 = _grid_hash(ix + 1, iy + 1, s)
        nx0 = n00 * (1 - sx) + n10 * sx
        nx1 = n01 * (1 - sx) + n11 * sx
        value += amp * (nx0 * (1 - sy) + nx1 * sy)
        max_amp += amp
        amp *= 0.5
        freq *= 2.0
    return value / max_amp


def anchor_weights(concept_id: int, style_id: int,
                   n_anchors: int, world_seed: int) -> np.ndarray:
    cx = concept_id / 65535.0
    cy = style_id / 65535.0
    raw = np.array([
        coherent_value(cx, cy, seed=world_seed + i * 1000, octaves=4)
        for i in range(n_anchors)
    ], dtype=np.float32)
    raw -= raw.max()
    exp = np.exp(raw)
    return exp / exp.sum()
