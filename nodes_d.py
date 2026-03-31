"""ZeroCLIP-D ComfyUI nodes: Self-Bootstrapped Prior Anchors."""

import os
import numpy as np
import folder_paths

from .utils import (
    ZEROCLIP_SEED_TYPE,
    ZEROCLIP_D_ANCHORS_TYPE,
    numpy_vec_to_conditioning,
    numpy_vec_to_sdxl_conditioning,
    numpy_batch_to_conditioning,
)
from .core.conditioning_d import ZeroCLIPDConditioner


class ZeroClipD_LoadAnchors:
    """Load a self-bootstrapped anchor library (.npy file) for ZeroCLIP-D."""

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("zeroclip")
        npy_files = [f for f in files if f.endswith(".npy")]
        return {
            "required": {
                "anchors_file": (npy_files if npy_files else ["anchors_bootstrap.npy"], {
                    "tooltip": "Select bootstrap anchors from models/zeroclip/"
                }),
            }
        }

    RETURN_TYPES = (ZEROCLIP_D_ANCHORS_TYPE,)
    RETURN_NAMES = ("anchors",)
    FUNCTION = "load"
    CATEGORY = "ZeroClip/D - Self-Bootstrapped"

    @classmethod
    def IS_CHANGED(cls, anchors_file):
        path = folder_paths.get_full_path("zeroclip", anchors_file)
        if path and os.path.exists(path):
            return os.path.getmtime(path)
        return float("nan")

    def load(self, anchors_file):
        path = folder_paths.get_full_path("zeroclip", anchors_file)
        conditioner = ZeroCLIPDConditioner(path)
        return (conditioner,)


class ZeroClipD_Conditioning:
    """Generate CLIP conditioning via self-bootstrapped anchor weighted-sum."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors": (ZEROCLIP_D_ANCHORS_TYPE,),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/D - Self-Bootstrapped"

    def generate(self, anchors, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        vec = anchors.get_conditioning(concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_conditioning(vec),)


class ZeroClipD_ConditioningSDXL:
    """Generate SDXL conditioning from two bootstrap anchor libraries."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors_seq": (ZEROCLIP_D_ANCHORS_TYPE,
                                {"tooltip": "Sequence anchor library (D=2048)"}),
                "anchors_pooled": (ZEROCLIP_D_ANCHORS_TYPE,
                                   {"tooltip": "Pooled anchor library (D=1280)"}),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/D - Self-Bootstrapped"

    def generate(self, anchors_seq, anchors_pooled, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        seq_vec = anchors_seq.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        pooled_vec = anchors_pooled.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_sdxl_conditioning(seq_vec, pooled_vec),)


class ZeroClipD_BatchConditioning:
    """Generate a batch of conditioning vectors sweeping concept_id."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anchors": (ZEROCLIP_D_ANCHORS_TYPE,),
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
    CATEGORY = "ZeroClip/D - Self-Bootstrapped"

    def generate(self, anchors, concept_start, concept_end, batch_size,
                 style_id, mood_salt, world_seed):
        concepts = np.linspace(concept_start, concept_end, batch_size, dtype=int)
        vecs = np.stack([
            anchors.get_conditioning(int(c), style_id, mood_salt, world_seed)
            for c in concepts
        ])
        return (numpy_batch_to_conditioning(vecs),)
