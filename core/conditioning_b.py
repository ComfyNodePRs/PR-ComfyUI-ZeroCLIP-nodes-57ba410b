"""ZeroCLIP-B conditioner: MLP forward pass."""

import numpy as np
import torch
from .encode_b import seed_to_coords
from .model_b import ZeroCLIPMLP


class ZeroCLIPBConditioner:
    def __init__(self, model_path: str, device: str = "cpu"):
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        D = checkpoint["D"]
        hidden = checkpoint.get("hidden", 256)
        self.model = ZeroCLIPMLP(D=D, hidden=hidden)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(device)
        self.model.eval()
        self.dim = D
        self.device = device

    def get_conditioning(self, concept_id, style_id, mood_salt, world_seed):
        cx, cy, cz = seed_to_coords(concept_id, style_id, mood_salt, world_seed)
        coords = torch.tensor([[cx, cy, cz]], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            vec = self.model(coords)[0]
        return vec.cpu().numpy().astype(np.float32)
