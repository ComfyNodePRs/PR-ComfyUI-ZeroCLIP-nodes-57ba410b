"""ZeroCLIP-C ComfyUI nodes: Pure Entropy Conditioning."""

import os
import numpy as np
import folder_paths

from .utils import (
    ZEROCLIP_C_PROJECTION_TYPE,
    numpy_vec_to_conditioning,
    numpy_vec_to_sdxl_conditioning,
)
from .core.sampler_c import EntropyConditioner, sample_unit_sphere
from .core.coherent_entropy_c import coherent_entropy


def _build_conditioner(mode, dimension, projection=None):
    """Helper to construct an EntropyConditioner from node inputs."""
    if mode == "guided":
        if projection is None:
            raise ValueError(
                "Guided mode requires a projection input. "
                "Connect a ZeroClipC_LoadProjection node or switch to 'pure' mode.")
        conditioner = EntropyConditioner(mode="guided", projection_path=None, D=dimension)
        conditioner.components = projection["components"].astype(np.float32)
        conditioner.mean = projection["mean"].astype(np.float32)
        conditioner.D = int(projection["D"])
    else:
        conditioner = EntropyConditioner(mode="pure", D=dimension)
    return conditioner


class ZeroClipC_LoadProjection:
    """Load a PCA projection matrix (.npz file) for guided entropy mode."""

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("zeroclip")
        npz_files = [f for f in files if f.endswith(".npz")]
        return {
            "required": {
                "projection_file": (npz_files if npz_files else ["projection.npz"], {
                    "tooltip": "Select projection matrix from models/zeroclip/"
                }),
            }
        }

    RETURN_TYPES = (ZEROCLIP_C_PROJECTION_TYPE,)
    RETURN_NAMES = ("projection",)
    FUNCTION = "load"
    CATEGORY = "ZeroClip/C - Pure Entropy"

    @classmethod
    def IS_CHANGED(cls, projection_file):
        path = folder_paths.get_full_path("zeroclip", projection_file)
        if path and os.path.exists(path):
            return os.path.getmtime(path)
        return float("nan")

    def load(self, projection_file):
        path = folder_paths.get_full_path("zeroclip", projection_file)
        data = np.load(path)
        return (data,)


class ZeroClipC_Conditioning:
    """Generate CLIP conditioning via entropy sampling from a single seed.

    Pure mode: samples uniformly from S^(D-1). No offline artifacts needed.
    Guided mode: PCA-projects the sample near the CLIP manifold.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed_int": ("INT", {
                    "default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "step": 1, "tooltip": "Entropy seed (u64)"
                }),
                "mode": (["pure", "guided"],),
                "dimension": ("INT", {
                    "default": 768, "min": 64, "max": 4096, "step": 1,
                    "tooltip": "Embedding dimension (768/1024/2048). Required for pure mode."
                }),
            },
            "optional": {
                "projection": (ZEROCLIP_C_PROJECTION_TYPE,
                               {"tooltip": "Required for guided mode, ignored for pure"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/C - Pure Entropy"

    def generate(self, seed_int, mode, dimension, projection=None):
        conditioner = _build_conditioner(mode, dimension, projection)
        vec = conditioner.get_conditioning(seed_int)
        return (numpy_vec_to_conditioning(vec),)


class ZeroClipC_CoherentEntropy:
    """Generate regionally coherent entropy conditioning.

    Blends a local entropy sample with a regional anchor via slerp.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed_int": ("INT", {
                    "default": 1, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "step": 1, "tooltip": "Local seed for per-entity variation"
                }),
                "region_seed": ("INT", {
                    "default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "step": 1, "tooltip": "Region seed (shared across region)"
                }),
                "blend": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "0=pure local, 1=pure region. 0.3=mild coherence, 0.7=strong"
                }),
                "mode": (["pure", "guided"],),
                "dimension": ("INT", {
                    "default": 768, "min": 64, "max": 4096, "step": 1,
                }),
            },
            "optional": {
                "projection": (ZEROCLIP_C_PROJECTION_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/C - Pure Entropy"

    def generate(self, seed_int, region_seed, blend, mode, dimension,
                 projection=None):
        conditioner = _build_conditioner(mode, dimension, projection)
        vec = coherent_entropy(seed_int, region_seed, conditioner, blend)
        return (numpy_vec_to_conditioning(vec),)


class ZeroClipC_ConditioningSDXL:
    """Generate SDXL conditioning via entropy sampling with separate dimensions.

    Uses two independent entropy samples: one for sequence (D=2048)
    and one for pooled (D=1280), derived from the same seed with different salts.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed_int": ("INT", {
                    "default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "step": 1,
                }),
                "mode": (["pure", "guided"],),
                "seq_dimension": ("INT", {"default": 2048, "min": 64, "max": 4096}),
                "pooled_dimension": ("INT", {"default": 1280, "min": 64, "max": 4096}),
            },
            "optional": {
                "projection_seq": (ZEROCLIP_C_PROJECTION_TYPE,
                                   {"tooltip": "Projection for sequence (guided mode)"}),
                "projection_pooled": (ZEROCLIP_C_PROJECTION_TYPE,
                                      {"tooltip": "Projection for pooled (guided mode)"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/C - Pure Entropy"

    def generate(self, seed_int, mode, seq_dimension, pooled_dimension,
                 projection_seq=None, projection_pooled=None):
        from .core.hash import child_hash, fnv64
        import struct

        # Derive two independent seeds from the input seed
        base = fnv64(struct.pack('<Q', seed_int & 0xFFFFFFFFFFFFFFFF))
        seq_seed = child_hash(base, 0xA001)
        pooled_seed = child_hash(base, 0xB002)

        cond_seq = _build_conditioner(mode, seq_dimension, projection_seq)
        cond_pooled = _build_conditioner(mode, pooled_dimension, projection_pooled)

        seq_vec = cond_seq.get_conditioning(seq_seed)
        pooled_vec = cond_pooled.get_conditioning(pooled_seed)

        return (numpy_vec_to_sdxl_conditioning(seq_vec, pooled_vec),)
