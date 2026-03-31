"""ZeroCLIP-C coherent entropy blending."""

import numpy as np
from .sampler_c import slerp


def coherent_entropy(seed, region_seed, conditioner, blend=0.5):
    region_vec = conditioner.get_conditioning(region_seed)
    local_vec = conditioner.get_conditioning(seed)
    return slerp(local_vec, region_vec, blend)
