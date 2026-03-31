"""ZeroCLIP-C entropy sampling and conditioner."""

import math
import numpy as np
from .hash import fnv64, pack_seed_c, child_hash, hash_to_normal


def sample_unit_sphere(seed: int, D: int) -> np.ndarray:
    base = fnv64(pack_seed_c(seed))
    raw = np.array([
        hash_to_normal(child_hash(base, i), salt=i)
        for i in range(D)
    ], dtype=np.float32)
    norm = np.linalg.norm(raw)
    return raw / max(norm, 1e-8)


def guided_entropy_sample(seed, components, mean):
    D = components.shape[1]
    raw = sample_unit_sphere(seed, D)
    pca_coords = components @ raw
    projected = mean + components.T @ pca_coords
    norm = np.linalg.norm(projected)
    return (projected / max(norm, 1e-8)).astype(np.float32)


def slerp(v0, v1, t):
    dot = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
    omega = math.acos(dot)
    if abs(omega) < 1e-8:
        return (v0 * (1 - t) + v1 * t).astype(np.float32)
    s = math.sin(omega)
    return ((math.sin((1 - t) * omega) / s) * v0 +
            (math.sin(t * omega) / s) * v1).astype(np.float32)


class EntropyConditioner:
    def __init__(self, mode="guided", projection_path=None, D=768):
        self.mode = mode
        self.D = D
        self.components = None
        self.mean = None
        if mode == "guided" and projection_path is not None:
            data = np.load(projection_path)
            self.components = data["components"].astype(np.float32)
            self.mean = data["mean"].astype(np.float32)
            self.D = int(data["D"])

    def get_conditioning(self, seed):
        if self.mode == "pure":
            return sample_unit_sphere(seed, self.D)
        elif self.mode == "guided":
            if self.components is None:
                raise ValueError("Guided mode requires projection data")
            return guided_entropy_sample(seed, self.components, self.mean)
        raise ValueError(f"Unknown mode: {self.mode}")

    def get_walk(self, seed_a, seed_b, steps):
        v0 = self.get_conditioning(seed_a)
        v1 = self.get_conditioning(seed_b)
        ts = np.linspace(0, 1, steps)
        return np.stack([slerp(v0, v1, float(t)) for t in ts])

    def get_conditioning_batch(self, seeds):
        return np.stack([self.get_conditioning(s) for s in seeds])
