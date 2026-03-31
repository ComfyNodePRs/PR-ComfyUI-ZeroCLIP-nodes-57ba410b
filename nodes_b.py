"""ZeroCLIP-B ComfyUI nodes: Latent Coordinate MLP Conditioning."""

import os
import folder_paths

from .utils import (
    ZEROCLIP_SEED_TYPE,
    ZEROCLIP_B_MODEL_TYPE,
    numpy_vec_to_conditioning,
    numpy_vec_to_sdxl_conditioning,
)
from .core.conditioning_b import ZeroCLIPBConditioner


class ZeroClipB_LoadModel:
    """Load a trained ZeroCLIP-B MLP checkpoint (.pt file)."""

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("zeroclip")
        pt_files = [f for f in files if f.endswith(".pt")]
        return {
            "required": {
                "model_file": (pt_files if pt_files else ["zerocliP_b.pt"], {
                    "tooltip": "Select MLP checkpoint from models/zeroclip/"
                }),
            }
        }

    RETURN_TYPES = (ZEROCLIP_B_MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "ZeroClip/B - Latent MLP"

    @classmethod
    def IS_CHANGED(cls, model_file):
        path = folder_paths.get_full_path("zeroclip", model_file)
        if path and os.path.exists(path):
            return os.path.getmtime(path)
        return float("nan")

    def load(self, model_file):
        path = folder_paths.get_full_path("zeroclip", model_file)
        conditioner = ZeroCLIPBConditioner(path, device="cpu")
        return (conditioner,)


class ZeroClipB_Conditioning:
    """Generate CLIP conditioning via MLP forward pass from a seed tuple."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (ZEROCLIP_B_MODEL_TYPE,),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/B - Latent MLP"

    def generate(self, model, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        vec = model.get_conditioning(concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_conditioning(vec),)


class ZeroClipB_ConditioningSDXL:
    """Generate SDXL conditioning from two MLP models (sequence + pooled)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_seq": (ZEROCLIP_B_MODEL_TYPE,
                              {"tooltip": "MLP for sequence embeddings (D=2048)"}),
                "model_pooled": (ZEROCLIP_B_MODEL_TYPE,
                                 {"tooltip": "MLP for pooled embeddings (D=1280)"}),
                "seed": (ZEROCLIP_SEED_TYPE,),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "generate"
    CATEGORY = "ZeroClip/B - Latent MLP"

    def generate(self, model_seq, model_pooled, seed):
        concept_id, style_id, mood_salt, world_seed = seed
        seq_vec = model_seq.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        pooled_vec = model_pooled.get_conditioning(
            concept_id, style_id, mood_salt, world_seed)
        return (numpy_vec_to_sdxl_conditioning(seq_vec, pooled_vec),)
