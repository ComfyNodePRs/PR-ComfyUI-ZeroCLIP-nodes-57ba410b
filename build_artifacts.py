"""Build offline artifacts for ZeroClip-nodes.

Usage (SD 1.5):
    python build_artifacts.py --variant A --vocab vocabs/default_vocab_1024.txt \
        --out ../../../models/zeroclip/anchors.npy
    python build_artifacts.py --variant B --vocab vocabs/default_vocab_2048.txt \
        --out ../../../models/zeroclip/zerocliP_b.pt
    python build_artifacts.py --variant C --vocab vocabs/default_vocab_2048.txt \
        --out ../../../models/zeroclip/projection.npz
    python build_artifacts.py --variant D --sd-model runwayml/stable-diffusion-v1-5 \
        --out ../../../models/zeroclip/anchors_bootstrap.npy --device cuda

Usage (SDXL):
    python build_artifacts.py --variant A --sdxl \
        --sdxl-checkpoint path/to/sd_xl_base_1.0.safetensors \
        --out ../../../models/zeroclip/SDXL_anchors_seq.npy --device cuda
    python build_artifacts.py --variant B --sdxl \
        --sdxl-checkpoint path/to/sd_xl_base_1.0.safetensors \
        --out ../../../models/zeroclip/SDXL_zerocliP_b_seq.pt --device cuda
    python build_artifacts.py --variant C --sdxl \
        --sdxl-checkpoint path/to/sd_xl_base_1.0.safetensors \
        --out ../../../models/zeroclip/SDXL_projection_seq.npz --device cuda

Requires: pip install transformers torch numpy
Variant D also requires: pip install diffusers accelerate
SDXL mode also requires: pip install diffusers
"""

import argparse
import sys
import os


# ---------------------------------------------------------------------------
# SDXL dual-encoder helpers
# ---------------------------------------------------------------------------

def load_sdxl_encoders(checkpoint_path, device):
    """Extract both text encoders from an SDXL checkpoint.

    Returns (tokenizer_l, model_l, tokenizer_g, model_g).
    """
    import torch
    from diffusers import StableDiffusionXLPipeline

    print(f"Loading SDXL pipeline to extract text encoders from {checkpoint_path}")
    pipe = StableDiffusionXLPipeline.from_single_file(
        checkpoint_path, torch_dtype=torch.float32
    )
    tokenizer_l = pipe.tokenizer
    model_l = pipe.text_encoder.to(device).eval()
    tokenizer_g = pipe.tokenizer_2
    model_g = pipe.text_encoder_2.to(device).eval()
    # Free UNet/VAE memory
    del pipe.unet, pipe.vae
    import gc; gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"  ViT-L/14: D={model_l.config.hidden_size}")
    print(f"  ViT-bigG/14: D={model_g.config.hidden_size}")
    return tokenizer_l, model_l, tokenizer_g, model_g


def encode_sdxl_concept(concept, tokenizer_l, model_l, tokenizer_g, model_g, device):
    """Encode one concept through both SDXL CLIP encoders.

    Returns:
        seq_vec: L2-normalized float32 [D_seq] (concatenated hidden states)
        pooled_vec: L2-normalized float32 [D_pooled] (ViT-bigG pooler output)
    """
    import torch
    import numpy as np

    with torch.no_grad():
        tok_l = tokenizer_l(concept, return_tensors="pt",
                            truncation=True, max_length=77).to(device)
        out_l = model_l(**tok_l)
        # ViT-L: pooler_output is the discriminative [768] vector
        pooled_l = out_l.pooler_output[0].cpu().float().numpy()

        tok_g = tokenizer_g(concept, return_tensors="pt",
                            truncation=True, max_length=77).to(device)
        out_g = model_g(**tok_g)
        # ViT-bigG (CLIPTextModelWithProjection): text_embeds is the [1280] vector
        pooled_g = out_g.text_embeds[0].cpu().float().numpy()

    # Concatenate for sequence conditioning: [768 + 1280] = [2048]
    seq_vec = np.concatenate([pooled_l, pooled_g])
    seq_vec /= np.linalg.norm(seq_vec) + 1e-8
    pooled_g = pooled_g / (np.linalg.norm(pooled_g) + 1e-8)
    return seq_vec.astype(np.float32), pooled_g.astype(np.float32)


# ---------------------------------------------------------------------------
# SD 1.x single-encoder helpers
# ---------------------------------------------------------------------------

def load_sd1_encoder(clip_model, device):
    """Load single CLIP encoder for SD 1.x."""
    from transformers import CLIPTextModel, CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(clip_model)
    model = CLIPTextModel.from_pretrained(clip_model).to(device).eval()
    return tokenizer, model


def encode_sd1_concept(concept, tokenizer, model, device):
    """Encode one concept through SD 1.x CLIP. Returns L2-normalized [D] vector."""
    import torch
    import numpy as np
    with torch.no_grad():
        tokens = tokenizer(concept, return_tensors="pt",
                           truncation=True, max_length=77).to(device)
        emb = model(**tokens).pooler_output[0].cpu().float().numpy()
    emb /= np.linalg.norm(emb) + 1e-8
    return emb.astype(np.float32)


# ---------------------------------------------------------------------------
# Variant A: Anchor library
# ---------------------------------------------------------------------------

def build_a(args):
    """Build anchor library for ZeroCLIP-A."""
    import torch
    import numpy as np

    print(f"Building ZeroCLIP-A anchors from {args.vocab}")

    with open(args.vocab) as f:
        concepts = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(concepts)} concepts")

    if args.sdxl:
        tokenizer_l, model_l, tokenizer_g, model_g = load_sdxl_encoders(
            args.sdxl_checkpoint, args.device)

        seq_embs, pooled_embs, kept = [], [], []
        for i, concept in enumerate(concepts):
            seq, pooled = encode_sdxl_concept(
                concept, tokenizer_l, model_l, tokenizer_g, model_g, args.device)
            if seq_embs:
                sims = np.array(seq_embs) @ seq
                if sims.max() >= 0.98:
                    continue
            seq_embs.append(seq)
            pooled_embs.append(pooled)
            kept.append(concept)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(concepts)} ({len(kept)} kept)")

        seq_arr = np.stack(seq_embs).astype(np.float32)
        pooled_arr = np.stack(pooled_embs).astype(np.float32)

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.save(args.out, seq_arr)
        pooled_out = args.out.replace("_seq.npy", "_pooled.npy")
        np.save(pooled_out, pooled_arr)
        vocab_out = args.out.replace("_seq.npy", "_vocab.txt")
        with open(vocab_out, "w") as f:
            f.write("\n".join(kept))
        print(f"Saved {len(kept)} seq anchors (D={seq_arr.shape[1]}) to {args.out}")
        print(f"Saved {len(kept)} pooled anchors (D={pooled_arr.shape[1]}) to {pooled_out}")
    else:
        tokenizer, model = load_sd1_encoder(args.clip_model, args.device)
        embeddings, kept = [], []
        for i, concept in enumerate(concepts):
            emb = encode_sd1_concept(concept, tokenizer, model, args.device)
            if embeddings:
                sims = np.array(embeddings) @ emb
                if sims.max() >= 0.98:
                    continue
            embeddings.append(emb)
            kept.append(concept)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(concepts)} ({len(kept)} kept)")

        arr = np.stack(embeddings).astype(np.float32)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.save(args.out, arr)
        vocab_out = args.out.replace(".npy", "_vocab.txt")
        with open(vocab_out, "w") as f:
            f.write("\n".join(kept))
        print(f"Saved {len(kept)} anchors (D={arr.shape[1]}) to {args.out}")


# ---------------------------------------------------------------------------
# Variant B: Dataset + MLP training
# ---------------------------------------------------------------------------

def _train_mlp(dataset_path, out_path, clip_model_name=""):
    """Train a single MLP on a dataset. Shared by SD1.x and SDXL paths."""
    import torch
    import torch.nn.functional as F
    import numpy as np
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    data = np.load(dataset_path, allow_pickle=True)
    coords_t = torch.from_numpy(data["coords"]).float()
    targets_t = torch.from_numpy(data["embeddings"]).float()
    D = int(data["D"]) if "D" in data else targets_t.shape[1]
    N = len(coords_t)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from core.model_b import ZeroCLIPMLP
    mlp = ZeroCLIPMLP(D=D, hidden=256)
    print(f"  Model: {mlp.param_count()} parameters, D={D}")

    rng = torch.Generator().manual_seed(42)
    idx = torch.randperm(N, generator=rng)
    t_end, v_end = int(N * 0.8), int(N * 0.9)
    tr_i, va_i = idx[:t_end], idx[t_end:v_end]

    opt = AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=500, eta_min=1e-5)
    best_val, wait = float("inf"), 0

    for ep in range(500):
        mlp.train()
        perm = tr_i[torch.randperm(len(tr_i))]
        tr_loss = 0.0
        for start in range(0, len(perm), 256):
            bi = perm[start:start + 256]
            pred = mlp(coords_t[bi])
            loss = (1.0 - F.cosine_similarity(pred, targets_t[bi], dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(bi)
        tr_loss /= len(tr_i)

        mlp.eval()
        with torch.no_grad():
            val_loss = (1.0 - F.cosine_similarity(
                mlp(coords_t[va_i]), targets_t[va_i], dim=-1)).mean().item()
        sched.step()

        if val_loss < best_val:
            best_val, wait = val_loss, 0
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            torch.save({
                "model_state_dict": mlp.state_dict(), "D": D,
                "hidden": 256, "val_loss": val_loss,
                "train_vocab_size": N, "clip_model": clip_model_name,
            }, out_path)
        else:
            wait += 1
            if wait >= 20:
                print(f"  Early stop at epoch {ep}, best val={best_val:.5f}")
                break
        if ep % 20 == 0:
            print(f"  ep {ep:4d}  tr={tr_loss:.5f}  val={val_loss:.5f}  best={best_val:.5f}")

    print(f"  Saved MLP to {out_path} (val loss: {best_val:.5f})")
    return best_val


def build_b(args):
    """Build dataset + train MLP for ZeroCLIP-B."""
    import json
    import torch
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from core.hash import fnv64

    with open(args.vocab) as f:
        concepts = [line.strip() for line in f if line.strip()]

    if args.sdxl:
        # SDXL: two datasets + two MLPs
        seq_dataset = args.out.replace(".pt", "_dataset.npz")
        pooled_dataset = args.out.replace("_seq.pt", "_pooled_dataset.npz")

        if not os.path.exists(seq_dataset):
            tokenizer_l, model_l, tokenizer_g, model_g = load_sdxl_encoders(
                args.sdxl_checkpoint, args.device)

            print(f"Step 1: Encoding SDXL vocabulary from {args.vocab}")
            coords_list, seq_list, pooled_list = [], [], []
            for i, concept in enumerate(concepts):
                h = fnv64(concept.encode("utf-8"))
                coords_list.append([
                    (h & 0xFFFF) / 65535.0,
                    ((h >> 16) & 0xFFFF) / 65535.0,
                    ((h >> 32) & 0xFFFF) / 65535.0,
                ])
                seq, pooled = encode_sdxl_concept(
                    concept, tokenizer_l, model_l, tokenizer_g, model_g, args.device)
                seq_list.append(seq)
                pooled_list.append(pooled)
                if (i + 1) % 100 == 0:
                    print(f"  Encoded {i + 1}/{len(concepts)}")

            coords = np.array(coords_list, dtype=np.float32)
            seq_embs = np.stack(seq_list).astype(np.float32)
            pooled_embs = np.stack(pooled_list).astype(np.float32)

            # Slerp augmentation
            print("Augmenting with slerp interpolation...")
            aug_c, aug_s, aug_p = [], [], []
            for i in range(len(coords) - 1):
                for k in range(1, 5):
                    t = k / 5
                    aug_c.append(coords[i] * (1 - t) + coords[i + 1] * t)
                    # Slerp for seq
                    dot_s = np.clip(np.dot(seq_embs[i], seq_embs[i + 1]), -1, 1)
                    omega_s = np.arccos(dot_s)
                    if abs(omega_s) < 1e-8:
                        aug_s.append(seq_embs[i] * (1 - t) + seq_embs[i + 1] * t)
                    else:
                        aug_s.append(
                            (np.sin((1 - t) * omega_s) * seq_embs[i] +
                             np.sin(t * omega_s) * seq_embs[i + 1]) / np.sin(omega_s))
                    # Slerp for pooled
                    dot_p = np.clip(np.dot(pooled_embs[i], pooled_embs[i + 1]), -1, 1)
                    omega_p = np.arccos(dot_p)
                    if abs(omega_p) < 1e-8:
                        aug_p.append(pooled_embs[i] * (1 - t) + pooled_embs[i + 1] * t)
                    else:
                        aug_p.append(
                            (np.sin((1 - t) * omega_p) * pooled_embs[i] +
                             np.sin(t * omega_p) * pooled_embs[i + 1]) / np.sin(omega_p))

            coords = np.vstack([coords, np.array(aug_c)])
            seq_embs = np.vstack([seq_embs, np.array(aug_s)])
            pooled_embs = np.vstack([pooled_embs, np.array(aug_p)])

            os.makedirs(os.path.dirname(os.path.abspath(seq_dataset)), exist_ok=True)
            np.savez(seq_dataset, coords=coords, embeddings=seq_embs,
                     vocab=json.dumps(concepts).encode("utf-8"),
                     clip_model="sdxl_seq", D=seq_embs.shape[1])
            np.savez(pooled_dataset, coords=coords, embeddings=pooled_embs,
                     vocab=json.dumps(concepts).encode("utf-8"),
                     clip_model="sdxl_pooled", D=pooled_embs.shape[1])
            print(f"Seq dataset: {len(coords)} samples, D={seq_embs.shape[1]}")
            print(f"Pooled dataset: {len(coords)} samples, D={pooled_embs.shape[1]}")
        else:
            print(f"Step 1: Datasets already exist")

        print("Step 2: Training seq MLP...")
        _train_mlp(seq_dataset, args.out, "sdxl_seq")

        pooled_out = args.out.replace("_seq.pt", "_pooled.pt")
        print("Step 3: Training pooled MLP...")
        _train_mlp(pooled_dataset, pooled_out, "sdxl_pooled")

    else:
        # SD 1.x: single dataset + single MLP
        dataset_path = args.out.replace(".pt", "_dataset.npz")
        if not os.path.exists(dataset_path):
            print(f"Step 1: Encoding vocabulary from {args.vocab}")
            tokenizer, model = load_sd1_encoder(args.clip_model, args.device)

            coords_list, emb_list = [], []
            with torch.no_grad():
                for i, concept in enumerate(concepts):
                    h = fnv64(concept.encode("utf-8"))
                    coords_list.append([
                        (h & 0xFFFF) / 65535.0,
                        ((h >> 16) & 0xFFFF) / 65535.0,
                        ((h >> 32) & 0xFFFF) / 65535.0,
                    ])
                    emb = encode_sd1_concept(concept, tokenizer, model, args.device)
                    emb_list.append(emb)
                    if (i + 1) % 100 == 0:
                        print(f"  Encoded {i + 1}/{len(concepts)}")

            coords = np.array(coords_list, dtype=np.float32)
            embeddings = np.stack(emb_list).astype(np.float32)
            D = embeddings.shape[1]

            # Slerp augmentation
            print("Augmenting with slerp interpolation...")
            aug_c, aug_e = [], []
            for i in range(len(coords) - 1):
                for k in range(1, 5):
                    t = k / 5
                    aug_c.append(coords[i] * (1 - t) + coords[i + 1] * t)
                    dot = np.clip(np.dot(embeddings[i], embeddings[i + 1]), -1, 1)
                    omega = np.arccos(dot)
                    if abs(omega) < 1e-8:
                        aug_e.append(embeddings[i] * (1 - t) + embeddings[i + 1] * t)
                    else:
                        aug_e.append(
                            (np.sin((1 - t) * omega) * embeddings[i] +
                             np.sin(t * omega) * embeddings[i + 1]) / np.sin(omega))
            coords = np.vstack([coords, np.array(aug_c)])
            embeddings = np.vstack([embeddings, np.array(aug_e)])

            os.makedirs(os.path.dirname(os.path.abspath(dataset_path)), exist_ok=True)
            np.savez(dataset_path, coords=coords, embeddings=embeddings,
                     vocab=json.dumps(concepts).encode("utf-8"),
                     clip_model=args.clip_model, D=embeddings.shape[1])
            print(f"Dataset: {len(coords)} samples, D={embeddings.shape[1]} -> {dataset_path}")
        else:
            print(f"Step 1: Dataset already exists at {dataset_path}")

        print("Step 2: Training MLP...")
        _train_mlp(dataset_path, args.out, args.clip_model)


# ---------------------------------------------------------------------------
# Variant C: PCA projection
# ---------------------------------------------------------------------------

def _build_projection(embeddings, out_path, K, clip_model_name=""):
    """Build PCA projection from an embedding matrix. Shared helper."""
    import numpy as np

    D = embeddings.shape[1]
    mean = embeddings.mean(axis=0)
    centered = embeddings - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    components = Vt[:K].astype(np.float32)
    explained = (S[:K] ** 2) / (len(centered) - 1)
    ratio = explained.sum() / ((S ** 2).sum() / (len(centered) - 1))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, components=components, mean=mean.astype(np.float32),
             explained_variance=explained, D=D, K=K, clip_model=clip_model_name)
    ref_path = out_path.replace(".npz", "_reference.npy")
    np.save(ref_path, embeddings)
    print(f"  Saved projection (K={K}, D={D}, variance={ratio:.1%}) to {out_path}")
    return ratio


def build_c(args):
    """Build PCA projection for ZeroCLIP-C."""
    import torch
    import numpy as np

    print(f"Building ZeroCLIP-C projection from {args.vocab}")

    with open(args.vocab) as f:
        concepts = [line.strip() for line in f if line.strip()]

    if args.sdxl:
        tokenizer_l, model_l, tokenizer_g, model_g = load_sdxl_encoders(
            args.sdxl_checkpoint, args.device)

        seq_embs, pooled_embs = [], []
        for i, concept in enumerate(concepts):
            seq, pooled = encode_sdxl_concept(
                concept, tokenizer_l, model_l, tokenizer_g, model_g, args.device)
            seq_embs.append(seq)
            pooled_embs.append(pooled)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(concepts)}")

        seq_matrix = np.stack(seq_embs).astype(np.float32)
        pooled_matrix = np.stack(pooled_embs).astype(np.float32)

        print("Building seq projection...")
        _build_projection(seq_matrix, args.out, args.K, "sdxl_seq")

        pooled_out = args.out.replace("_seq.npz", "_pooled.npz")
        pooled_K = min(args.K, 64)  # pooled space is smaller (1280)
        print("Building pooled projection...")
        _build_projection(pooled_matrix, pooled_out, pooled_K, "sdxl_pooled")

    else:
        tokenizer, model = load_sd1_encoder(args.clip_model, args.device)
        embeddings = []
        with torch.no_grad():
            for i, concept in enumerate(concepts):
                emb = encode_sd1_concept(concept, tokenizer, model, args.device)
                embeddings.append(emb)
                if (i + 1) % 200 == 0:
                    print(f"  {i + 1}/{len(concepts)}")

        emb_matrix = np.stack(embeddings).astype(np.float32)
        _build_projection(emb_matrix, args.out, args.K, args.clip_model)


# ---------------------------------------------------------------------------
# Variant D: Bootstrap (prints instructions)
# ---------------------------------------------------------------------------

def build_d(args):
    """Build self-bootstrapped anchors for ZeroCLIP-D."""
    if args.sdxl:
        print("ZeroCLIP-D SDXL bootstrap requires GPU and ~3-6 hours.")
        print("Run from D-plan/:")
        print(f"  python -u -m bootstrap.run_bootstrap \\")
        print(f"      --model \"{args.sd_model}\" \\")
        print(f"      --n-probe 4096 --k-probe 256 --n-anchors 256 \\")
        print(f"      --out {args.out} --device {args.device}")
    else:
        print("ZeroCLIP-D bootstrap requires GPU and ~5 hours.")
        print("Run from D-plan/:")
        print(f"  python -u -m bootstrap.run_bootstrap \\")
        print(f"      --model \"{args.sd_model}\" \\")
        print(f"      --n-probe 4096 --k-probe 256 --n-anchors 256 \\")
        print(f"      --out {args.out} --device {args.device}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build offline artifacts for ZeroClip-nodes")
    parser.add_argument("--variant", required=True,
                        choices=["A", "B", "C", "D"])
    parser.add_argument("--vocab", default=None,
                        help="Path to vocabulary file")
    parser.add_argument("--out", required=True,
                        help="Output file path")
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--sd-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--sdxl", action="store_true",
                        help="Build SDXL artifacts (dual encoder, D=2048+1280)")
    parser.add_argument("--sdxl-checkpoint", default=None,
                        help="Path to SDXL .safetensors checkpoint")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--K", type=int, default=64,
                        help="PCA components for variant C")
    args = parser.parse_args()

    if args.sdxl and args.sdxl_checkpoint is None and args.variant != "D":
        parser.error("--sdxl requires --sdxl-checkpoint for variants A, B, C")

    # Default vocab paths
    if args.vocab is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if args.variant == "A":
            args.vocab = os.path.join(script_dir, "vocabs", "default_vocab_1024.txt")
        else:
            args.vocab = os.path.join(script_dir, "vocabs", "default_vocab_2048.txt")

    builders = {"A": build_a, "B": build_b, "C": build_c, "D": build_d}
    builders[args.variant](args)


if __name__ == "__main__":
    main()
