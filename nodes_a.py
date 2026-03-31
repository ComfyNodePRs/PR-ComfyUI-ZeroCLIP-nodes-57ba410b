"""ZeroCLIP-A ComfyUI nodes: Basis Decomposition CLIP Conditioning."""

import os
import numpy as np
import folder_paths

from .utils import (
    ZEROCLIP_SEED_TYPE,
    ZEROCLIP_A_ANCHORS_TYPE,
    numpy_vec_to_conditioning,
    numpy_vec_to_sdxl_conditioning,
    numpy_batch_to_conditioning,
)
from .core.conditioning_a import ZeroCLIPConditioner


class ZeroClipA_LoadAnchors:
    """Load a pre-built anchor library (.npy file) for ZeroCLIP-A."""

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("zeroclip")
        npy_files = [f for f in files if f.endswith(".npy")]
        return {
            "required": {
                "anchors_file": (npy_files if npy_files else ["anchors.npy"], {
                    "tooltip": "Select anchor library from models/zeroclip/"
                }),
            }
        }

    RETURN_TYPES = (ZEROCLIP_A_ANCHORS_TYPE,)
    RETURN_NAMES = ("anchors",)
    FUNCTION = "load"
    CATEGORY = "ZeroClip/A - Basis Decomposition"

    @classmethod
    def IS_CHANGED(cls, anchors_file):
        path = folder_paths.get_full_path("zeroclip", anchors_file)
        if path and os.path.exists(path):
            return os.path.getmtime(path)
        return float("nan")

    def load(self, anchors_file):
        path = folder_paths.get_full_path("zeroclip", anchors_file)
        conditioner = ZeroCLIPConditioner(path)
        return (conditioner,)


class ZeroClipA_Conditioning:
    """Generate CLIP conditioning via anchor-weighted-sum from a seed tuple."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors": (ZEROCLIP_A_ANCHORS_TYPE,),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/A - Basis Decomposition"

    def generate(self, anchors, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        vec = anchors.get_conditioning(concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_conditioning(vec),)


class ZeroClipA_ConditioningSDXL:
    """Generate SDXL conditioning from two anchor libraries (sequence + pooled)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors_seq": (ZEROCLIP_A_ANCHORS_TYPE,
                                {"tooltip": "Sequence anchor library (D=2048)"}),
                "anchors_pooled": (ZEROCLIP_A_ANCHORS_TYPE,
                                   {"tooltip": "Pooled anchor library (D=1280)"}),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/A - Basis Decomposition"

    def generate(self, anchors_seq, anchors_pooled, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        seq_vec = anchors_seq.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        pooled_vec = anchors_pooled.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_sdxl_conditioning(seq_vec, pooled_vec),)


class ZeroClipA_BatchConditioning:
    """Generate a batch of conditioning vectors sweeping concept_id."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors": (ZEROCLIP_A_ANCHORS_TYPE,),
                "concept_start": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "concept_end": ("INT", {"default": 65535, "min": 0, "max": 65535}),
                "batch_size": ("INT", {"default": 8, "min": 1, "max": 256}),
                "style_id": ("INT", {"default": 500, "min": 0, "max": 65535}),
                "mood_salt": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "world_seed": ("INT", {"default": 42, "min": 0,
                                       "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/A - Basis Decomposition"

    def generate(self, anchors, concept_start, concept_end, batch_size,
                 style_id, mood_salt, world_seed):
        concepts = np.linspace(concept_start, concept_end, batch_size, dtype=int)
        vecs = np.stack([
            anchors.get_conditioning(int(c), style_id, mood_salt, world_seed)
            for c in concepts
        ])
        return (numpy_batch_to_conditioning(vecs),)
