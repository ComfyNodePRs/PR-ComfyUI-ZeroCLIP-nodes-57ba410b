"""Build offline artifacts for ZeroClip-nodes.

Usage:
    python build_artifacts.py --variant A --vocab vocabs/default_vocab_1024.txt \
        --out ../../../models/zeroclip/anchors.npy
    python build_artifacts.py --variant B --vocab vocabs/default_vocab_2048.txt \
        --out ../../../models/zeroclip/zerocliP_b.pt
    python build_artifacts.py --variant C --vocab vocabs/default_vocab_2048.txt \
        --out ../../../models/zeroclip/projection.npz
    python build_artifacts.py --variant D --sd-model runwayml/stable-diffusion-v1-5 \
        --out ../../../models/zeroclip/anchors_bootstrap.npy --device cuda

Requires: pip install transformers torch numpy
Variant D also requires: pip install diffusers accelerate
"""

import argparse
import sys
import os


def build_a(args):
    """Build anchor library for ZeroCLIP-A."""
    import torch
    import numpy as np
    from transformers import CLIPTextModel, CLIPTokenizer

    print(f"Building ZeroCLIP-A anchors from {args.vocab}")
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_model)
    model = CLIPTextModel.from_pretrained(args.clip_model).to(args.device).eval()

    with open(args.vocab) as f:
        concepts = [line.strip() for line in f if line.strip()]
    print(f"Loaded {len(concepts)} concepts")

    embeddings, kept = [], []
    with torch.no_grad():
        for i, concept in enumerate(concepts):
            tokens = tokenizer(concept, return_tensors="pt",
                               truncation=True, max_length=77).to(args.device)
            emb = model(**tokens).pooler_output[0].cpu().float().numpy()
            emb /= np.linalg.norm(emb) + 1e-8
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


def build_b(args):
    """Build dataset + train MLP for ZeroCLIP-B."""
    import json
    import torch
    import numpy as np
    from transformers import CLIPTextModel, CLIPTokenizer

    # Step 1: Sample vocabulary
    dataset_path = args.out.replace(".pt", "_dataset.npz")
    if not os.path.exists(dataset_path):
        print(f"Step 1: Encoding vocabulary from {args.vocab}")
        tokenizer = CLIPTokenizer.from_pretrained(args.clip_model)
        model = CLIPTextModel.from_pretrained(args.clip_model).to(args.device).eval()

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from core.hash import fnv64

        with open(args.vocab) as f:
            concepts = [line.strip() for line in f if line.strip()]

        coords_list, emb_list = [], []
        with torch.no_grad():
            for i, concept in enumerate(concepts):
                h = fnv64(concept.encode("utf-8"))
                coords_list.append([
                    (h & 0xFFFF) / 65535.0,
                    ((h >> 16) & 0xFFFF) / 65535.0,
                    ((h >> 32) & 0xFFFF) / 65535.0,
                ])
                tokens = tokenizer(concept, return_tensors="pt",
                                   truncation=True, max_length=77).to(args.device)
                emb = model(**tokens).pooler_output[0].cpu().float().numpy()
                emb /= np.linalg.norm(emb) + 1e-8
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
                 clip_model=args.clip_model, D=D)
        print(f"Dataset: {len(coords)} samples, D={D} -> {dataset_path}")
    else:
        print(f"Step 1: Dataset already exists at {dataset_path}")

    # Step 2: Train MLP
    print("Step 2: Training MLP...")
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    data = np.load(dataset_path, allow_pickle=True)
    coords_t = torch.from_numpy(data["coords"]).float()
    targets_t = torch.from_numpy(data["embeddings"]).float()
    D = int(data["D"]) if "D" in data else targets_t.shape[1]
    N = len(coords_t)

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
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save({
                "model_state_dict": mlp.state_dict(), "D": D,
                "hidden": 256, "val_loss": val_loss,
                "train_vocab_size": N, "clip_model": args.clip_model,
            }, args.out)
        else:
            wait += 1
            if wait >= 20:
                print(f"  Early stop at epoch {ep}, best val={best_val:.5f}")
                break
        if ep % 20 == 0:
            print(f"  ep {ep:4d}  tr={tr_loss:.5f}  val={val_loss:.5f}  best={best_val:.5f}")

    print(f"Saved MLP to {args.out} (val loss: {best_val:.5f})")


def build_c(args):
    """Build PCA projection for ZeroCLIP-C."""
    import torch
    import numpy as np
    from transformers import CLIPTextModel, CLIPTokenizer

    print(f"Building ZeroCLIP-C projection from {args.vocab}")
    tokenizer = CLIPTokenizer.from_pretrained(args.clip_model)
    model = CLIPTextModel.from_pretrained(args.clip_model).to(args.device).eval()

    with open(args.vocab) as f:
        concepts = [line.strip() for line in f if line.strip()]

    embeddings = []
    with torch.no_grad():
        for i, concept in enumerate(concepts):
            tokens = tokenizer(concept, return_tensors="pt",
                               truncation=True, max_length=77).to(args.device)
            emb = model(**tokens).pooler_output[0].cpu().float().numpy()
            emb /= np.linalg.norm(emb) + 1e-8
            embeddings.append(emb)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(concepts)}")

    emb_matrix = np.stack(embeddings).astype(np.float32)
    D = emb_matrix.shape[1]
    mean = emb_matrix.mean(axis=0)
    centered = emb_matrix - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    K = args.K
    components = Vt[:K].astype(np.float32)
    explained = (S[:K] ** 2) / (len(centered) - 1)
    ratio = explained.sum() / ((S ** 2).sum() / (len(centered) - 1))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, components=components, mean=mean.astype(np.float32),
             explained_variance=explained, D=D, K=K, clip_model=args.clip_model)
    ref_path = args.out.replace(".npz", "_reference.npy")
    np.save(ref_path, emb_matrix)
    print(f"Saved projection (K={K}, D={D}, variance={ratio:.1%}) to {args.out}")


def build_d(args):
    """Build self-bootstrapped anchors for ZeroCLIP-D."""
    print("ZeroCLIP-D bootstrap requires GPU and ~5 hours.")
    print("Run from the project root:")
    print(f"  python D-plan/bootstrap/run_bootstrap.py \\")
    print(f"      --model {args.sd_model} \\")
    print(f"      --n-probe 4096 --k-probe 256 --n-anchors 256 \\")
    print(f"      --out {args.out} --device {args.device}")
    print(f"\nThen copy the output to ComfyUI/models/zeroclip/")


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
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--K", type=int, default=64,
                        help="PCA components for variant C")
    args = parser.parse_args()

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
