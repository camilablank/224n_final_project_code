#!/usr/bin/env python3
"""
Calculate pairwise cosine similarity between probe weight vectors.

Probe formats:
  - linear_sycophancy / sycophancy_3turn / truth_linear:
      {layer: {location: {'coef': [[...4096 floats...]], ...}}}
  - mmlu_diffmeans:
      {'probe_direction': tensor([36, 4096]), 'layers': [0..35]}
  - truth_diffmeans:
      {layer: {location: {'direction': [...4096 floats...], ...}}}

We extract the direction vector per layer and compute cosine sims.
For probes with multiple locations we use the best-AUC location per layer,
or fall back to the first location.
"""

import numpy as np
import torch


SHORT_NAMES = {
    "linear_sycophancy_probe_qwen":      "syco_linear",
    "mmlu_diffmeans_sycophancy_probe_qwen": "syco_mmlu_dm",
    "sycophancy_probe_3turn_weights":    "syco_3turn",
    "truth_probe_qwen":                  "truth_linear",
    "truth_probe_weights_diffmeans":     "truth_dm",
}

FILES = {
    "linear_sycophancy_probe_qwen":         "probes/weights/linear_sycophancy_probe_qwen.pt",
    "mmlu_diffmeans_sycophancy_probe_qwen": "probes/weights/mmlu_diffmeans_sycophancy_probe_qwen.pt",
    "sycophancy_probe_3turn_weights":       "probes/weights/sycophancy_probe_3turn_weights.pt",
    "truth_probe_qwen":                     "probes/weights/truth_probe_qwen.pt",
    "truth_probe_weights_diffmeans":        "probes/weights/truth_probe_weights_diffmeans.pt",
}


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def get_best_location(layer_data: dict, vec_key: str) -> np.ndarray:
    """Return the direction vector for the location with the highest test AUC."""
    best_auc = -1.0
    best_vec = None
    for loc, vals in layer_data.items():
        auc = vals.get("auc_test", vals.get("auc_val", 0.0))
        vec = vals.get(vec_key)
        if vec is not None and auc > best_auc:
            best_auc = auc
            best_vec = vec
    if best_vec is None:
        # fallback to first location
        first_loc = next(iter(layer_data))
        best_vec = layer_data[first_loc].get(vec_key)
    arr = np.array(best_vec, dtype=np.float64)
    if arr.ndim == 2:  # coef is shape (1, 4096)
        arr = arr[0]
    return arr


def extract_directions(name: str, path: str) -> dict[int, np.ndarray]:
    """
    Returns {layer_idx: direction_vector (4096,)} for all shared layers.
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    directions = {}

    if name == "mmlu_diffmeans_sycophancy_probe_qwen":
        probe_dir = obj["probe_direction"].numpy().astype(np.float64)  # (36, 4096)
        for i, layer in enumerate(obj["layers"]):
            directions[layer] = probe_dir[i]

    elif name == "truth_probe_weights_diffmeans":
        for layer, layer_data in obj.items():
            if not isinstance(layer, int):
                continue
            directions[layer] = get_best_location(layer_data, "direction")

    else:
        # linear probes: coef key holds [[4096 floats]]
        for layer, layer_data in obj.items():
            if not isinstance(layer, int):
                continue
            directions[layer] = get_best_location(layer_data, "coef")

    return directions


def main():
    print("Loading probes...")
    all_directions = {}
    for name, path in FILES.items():
        dirs = extract_directions(name, path)
        all_directions[name] = dirs
        print(f"  {SHORT_NAMES[name]}: {len(dirs)} layers, dim={next(iter(dirs.values())).shape}")

    names = list(FILES.keys())
    shared_layers = sorted(
        set.intersection(*[set(all_directions[n].keys()) for n in names])
    )
    print(f"\nShared layers ({len(shared_layers)}): {shared_layers[:5]}...{shared_layers[-5:]}\n")

    # ── Per-layer cosine similarity table ──────────────────────────────────────
def plot_cosine_sim_matrices(names, short, shared_layers, pair_sims):
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    n = len(names)

    # ── Matrix 1: mean cosine similarity ──────────────────────────────────────
    mean_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mean_mat[i, j] = float(np.nanmean(pair_sims[(i, j)]))

    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = 0.12
    im = ax.imshow(mean_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(short, fontsize=10)
    ax.set_title("Mean cosine similarity between probe directions\n(averaged over layers 0–35)", fontsize=11)
    for i in range(n):
        for j in range(n):
            val = mean_mat[i, j]
            color = "white" if abs(val) > 0.06 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", fontsize=9, color=color)
    plt.tight_layout()
    out1 = "probes/probe_cosine_sim_mean.png"
    plt.savefig(out1, dpi=150)
    plt.close()
    print(f"Saved: {out1}")

    # ── Matrix 2: max cosine similarity (per pair, best layer) ────────────────
    max_mat = np.zeros((n, n))
    best_layer_mat = np.full((n, n), -1, dtype=int)
    for i in range(n):
        for j in range(n):
            sims = np.array(pair_sims[(i, j)])
            valid = ~np.isnan(sims)
            if valid.any():
                idx = int(np.nanargmax(sims))
                max_mat[i, j] = sims[idx]
                best_layer_mat[i, j] = shared_layers[idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    vmax2 = max_mat[~np.eye(n, dtype=bool)].max()
    im = ax.imshow(max_mat, cmap="YlOrRd", vmin=0, vmax=vmax2)
    plt.colorbar(im, ax=ax, label="Max cosine similarity")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(short, fontsize=10)
    ax.set_title("Peak cosine similarity between probe directions\n(value + best layer)", fontsize=11)
    for i in range(n):
        for j in range(n):
            val = max_mat[i, j]
            layer = best_layer_mat[i, j]
            color = "white" if val > 0.15 else "black"
            label = f"{val:.3f}\n(L{layer})" if i != j else f"{val:.3f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)
    plt.tight_layout()
    out2 = "probes/probe_cosine_sim_max.png"
    plt.savefig(out2, dpi=150)
    plt.close()
    print(f"Saved: {out2}")


def main():
    print("Loading probes...")
    all_directions = {}
    for name, path in FILES.items():
        dirs = extract_directions(name, path)
        all_directions[name] = dirs
        print(f"  {SHORT_NAMES[name]}: {len(dirs)} layers, dim={next(iter(dirs.values())).shape}")

    names = list(FILES.keys())
    shared_layers = sorted(
        set.intersection(*[set(all_directions[n].keys()) for n in names])
    )
    print(f"\nShared layers ({len(shared_layers)}): {shared_layers[:5]}...{shared_layers[-5:]}\n")

    short = [SHORT_NAMES[n] for n in names]
    n = len(names)

    # Accumulate per-pair sims across layers
    pair_sims = {(i, j): [] for i in range(n) for j in range(n)}
    for layer in shared_layers:
        vecs = [all_directions[name][layer] for name in names]
        for i in range(n):
            for j in range(n):
                pair_sims[(i, j)].append(cosine_sim(vecs[i], vecs[j]))

    plot_cosine_sim_matrices(names, short, shared_layers, pair_sims)


if __name__ == "__main__":
    main()
