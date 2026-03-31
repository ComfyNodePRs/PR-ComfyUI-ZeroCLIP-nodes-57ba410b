"""ZeroCLIP-D conditioner: weighted sum over self-bootstrapped anchors.

Same algorithm as ZeroCLIP-A, but anchors were discovered by the diffusion
model itself via coherence probing + gradient refinement + clustering.
"""

import numpy as np
from .hash import fnv64, pack_seed, child_hash
from .noise import anchor_weights


class ZeroCLIPDConditioner:
    def __init__(self, anchors_path: str):
        self.anchors = np.load(anchors_path).astype(np.float32)
        N = self.anchors.shape[0]
        if N < 10:
            raise ValueError(f"Anchor library too small: {N} anchors (minimum 10)")
        norms = np.linalg.norm(self.anchors, axis=1, keepdims=True)
        self.anchors = self.anchors / np.clip(norms, 1e-8, None)
        self.n_anchors = N
        self.dim = self.anchors.shape[1]

    def get_conditioning(self, concept_id, style_id, mood_salt, world_seed):
        h = fnv64(pack_seed(concept_id, style_id, mood_salt, world_seed))
        ws = child_hash(h, mood_salt)
        w = anchor_weights(concept_id, style_id, self.n_anchors, ws)
        vec = w @ self.anchors
        norm = np.linalg.norm(vec)
        return (vec / norm).astype(np.float32)
