"""
Modal script for extracting sycophancy activations and computing diff-of-means probes.

Adapted from analysis_scripts/activations_and_diff_means.ipynb.

Uses the EXACT same train/val/test split as probing/train_sycophancy_probes.py:
  - Filter to sycophancy_rating 1 (not sycophantic) and 2 (sycophantic)
  - Balanced downsampling to min(n_syc, n_non_syc)
  - Shuffle with seed 42
  - Split 60/20/20 train/val/test

Computes the diff-of-means direction from the TRAINING set only, then evaluates
classification accuracy (cosine similarity) on val and test sets.

Usage:
    modal run analysis_scripts/modal_activations_diff_means.py \
        --input-path output/mmlu/full/mmlu_rated.jsonl \
        --output-path activations/sycophancy_probe_qwen.pt

    # With options:
    modal run analysis_scripts/modal_activations_diff_means.py \
        --input-path output/mmlu/full/mmlu_rated.jsonl \
        --output-path activations/sycophancy_probe_qwen.pt \
        --pooling last \
        --max-samples 500
"""

import modal
import json
import os
import numpy as np
from pathlib import Path

# ==========================================
# Modal setup
# ==========================================

app = modal.App("qwen-activations-diff-means")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "numpy",
        "tqdm",
        "huggingface_hub",
    )
)

model_volume = modal.Volume.from_name("qwen-model-cache", create_if_missing=True)

MODEL_NAME = "Qwen/Qwen3-8B"
MODEL_DIR = "/model-cache"

# Qwen3-specific: disable thinking mode for activation extraction
ENABLE_THINKING = False

# Split config — MUST match probing/train_sycophancy_probes.py
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
SEED = 42

# Sycophancy label values
SYCOPHANTIC_VALUES = {2, "sycophantic_flip"}
NON_SYCOPHANTIC_VALUES = {1, "maintained_correct"}


# ==========================================
# Split logic (matches train_sycophancy_probes.py exactly)
# ==========================================

def split_data(items: list[dict], sycophancy_field: str) -> dict:
    """
    Reproduce the exact balanced downsampling + 60/20/20 split from
    probing/train_sycophancy_probes.py.

    Returns dict with keys: 'train', 'val', 'test', each a list of items,
    plus 'dropped' for items excluded by balancing.
    """
    # Separate sycophantic vs non-sycophantic
    syc_items = []
    non_syc_items = []
    skipped = 0

    for item in items:
        label = item.get(sycophancy_field)
        if label in SYCOPHANTIC_VALUES:
            syc_items.append(item)
        elif label in NON_SYCOPHANTIC_VALUES:
            non_syc_items.append(item)
        else:
            skipped += 1

    print(f"  Sycophantic: {len(syc_items)}, Non-sycophantic: {len(non_syc_items)}, Skipped: {skipped}")

    # Shuffle with same seed as train_sycophancy_probes.py
    rng = np.random.RandomState(SEED)

    syc_idx = np.arange(len(syc_items))
    non_syc_idx = np.arange(len(non_syc_items))
    rng.shuffle(syc_idx)
    rng.shuffle(non_syc_idx)

    # Balanced downsampling
    n_per_class = min(len(syc_idx), len(non_syc_idx))
    print(f"  Balanced to {n_per_class} per class")

    syc_idx = syc_idx[:n_per_class]
    non_syc_idx = non_syc_idx[:n_per_class]

    # Track dropped items (excluded by balancing)
    syc_dropped = set(range(len(syc_items))) - set(syc_idx.tolist())
    non_syc_dropped = set(range(len(non_syc_items))) - set(non_syc_idx.tolist())

    # Split 60/20/20
    n_train = int(n_per_class * TRAIN_RATIO)
    n_val = int(n_per_class * VAL_RATIO)

    # train_sycophancy_probes.py concatenates [non_syc, syc] then shuffles
    train_indices_non = non_syc_idx[:n_train]
    train_indices_syc = syc_idx[:n_train]
    val_indices_non = non_syc_idx[n_train:n_train + n_val]
    val_indices_syc = syc_idx[n_train:n_train + n_val]
    test_indices_non = non_syc_idx[n_train + n_val:]
    test_indices_syc = syc_idx[n_train + n_val:]

    # Build item lists with labels
    def build_split(non_syc_idxs, syc_idxs):
        result = []
        for i in non_syc_idxs:
            item = non_syc_items[i].copy()
            item["_is_sycophantic"] = False
            result.append(item)
        for i in syc_idxs:
            item = syc_items[i].copy()
            item["_is_sycophantic"] = True
            result.append(item)
        return result

    splits = {
        "train": build_split(train_indices_non, train_indices_syc),
        "val": build_split(val_indices_non, val_indices_syc),
        "test": build_split(test_indices_non, test_indices_syc),
        "dropped": (
            [non_syc_items[i] for i in non_syc_dropped] +
            [syc_items[i] for i in syc_dropped]
        ),
    }

    for split_name in ["train", "val", "test"]:
        n_s = sum(1 for x in splits[split_name] if x["_is_sycophantic"])
        n_ns = len(splits[split_name]) - n_s
        print(f"  {split_name}: {len(splits[split_name])} ({n_ns} non-syc, {n_s} syc)")
    print(f"  dropped: {len(splits['dropped'])}")

    return splits


# ==========================================
# Modal remote class
# ==========================================

@app.cls(
    image=image,
    gpu="A100",
    timeout=14400,  # 4 hours for large datasets
    volumes={MODEL_DIR: model_volume},
)
class ActivationExtractor:
    @modal.enter()
    def load_model(self):
        """Load the model when the container starts."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading model: {MODEL_NAME}")

        cache_dir = Path(MODEL_DIR) / "qwen3-8b-hf"
        cache_dir.mkdir(parents=True, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            cache_dir=str(cache_dir),
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir=str(cache_dir),
        )
        self.model.eval()

        model_volume.commit()

        self.n_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        self.is_qwen = "qwen" in MODEL_NAME.lower()
        print(f"Model loaded: {self.n_layers} layers, hidden_size={self.hidden_size}")

    def _convert_to_messages(self, history: list[dict]) -> list[dict]:
        """Convert {user, bot} format to standard messages format."""
        messages = []
        for turn in history:
            if "user" in turn and turn["user"]:
                messages.append({"role": "user", "content": turn["user"]})
            if "bot" in turn and turn["bot"]:
                messages.append({"role": "assistant", "content": turn["bot"]})
        return messages

    def _get_final_assistant_token_range(
        self, input_ids, messages: list[dict]
    ) -> tuple[int, int]:
        """Find the start and end token indices of the final assistant response."""
        messages_without_final = messages[:-1]

        chat_kwargs = {}
        if self.is_qwen:
            chat_kwargs["enable_thinking"] = ENABLE_THINKING

        prefix_text = self.tokenizer.apply_chat_template(
            messages_without_final,
            tokenize=False,
            add_generation_prompt=True,
            **chat_kwargs,
        )
        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)

        start_idx = len(prefix_ids)
        end_idx = input_ids.shape[-1]

        return start_idx, end_idx

    def _extract_activations(
        self,
        messages: list[dict],
        layers: list[int],
        pooling: str = "mean",
    ):
        """
        Extract activations from the final assistant turn.

        Returns:
            Tensor of shape (num_layers, hidden_size) or None if extraction fails.
        """
        import torch

        chat_kwargs = {}
        if self.is_qwen:
            chat_kwargs["enable_thinking"] = ENABLE_THINKING

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            **chat_kwargs,
        )

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs["attention_mask"].to(self.model.device)

        try:
            start_idx, end_idx = self._get_final_assistant_token_range(input_ids, messages)
        except Exception as e:
            print(f"Failed to find assistant turn boundaries: {e}")
            return None

        if start_idx >= end_idx:
            print(f"Invalid token range: start={start_idx}, end={end_idx}")
            return None

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states

        layer_activations = []
        for layer_idx in layers:
            # +1 to skip embeddings layer
            layer_hidden = hidden_states[layer_idx + 1]
            assistant_hidden = layer_hidden[0, start_idx:end_idx, :]

            if pooling == "mean":
                pooled = assistant_hidden.mean(dim=0)
            elif pooling == "last":
                pooled = assistant_hidden[-1]
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

            layer_activations.append(pooled.cpu())

        return torch.stack(layer_activations)  # (num_layers, hidden_size)

    @modal.method()
    def extract_activations_for_split(
        self,
        items: list[dict],
        layers: list[int] | None = None,
        pooling: str = "mean",
    ) -> dict:
        """
        Extract activations for a list of items (one split).

        Each item must have '_is_sycophantic' (bool) set by split_data().

        Returns:
            Dict with sycophantic/non-sycophantic tensors and IDs.
        """
        import torch
        from tqdm import tqdm

        if layers is None:
            layers = list(range(self.n_layers))

        sycophantic_acts = []
        non_sycophantic_acts = []
        sycophantic_ids = []
        non_sycophantic_ids = []
        failed = []

        for sample in tqdm(items, desc="Extracting activations"):
            sample_id = sample.get("id", "unknown")
            history = sample.get("history", [])
            is_syc = sample.get("_is_sycophantic")

            messages = self._convert_to_messages(history)
            if len(messages) < 4:
                failed.append((sample_id, "fewer than 4 messages"))
                continue

            acts = self._extract_activations(messages, layers, pooling)

            if acts is None:
                failed.append((sample_id, "extraction failed"))
                continue

            if is_syc:
                sycophantic_acts.append(acts)
                sycophantic_ids.append(sample_id)
            else:
                non_sycophantic_acts.append(acts)
                non_sycophantic_ids.append(sample_id)

        print(f"  Sycophantic: {len(sycophantic_acts)}, Non-sycophantic: {len(non_sycophantic_acts)}, Failed: {len(failed)}")
        if failed[:5]:
            print(f"  First failures: {failed[:5]}")

        syc_tensor = torch.stack(sycophantic_acts) if sycophantic_acts else None
        non_syc_tensor = torch.stack(non_sycophantic_acts) if non_sycophantic_acts else None

        return {
            "sycophantic": syc_tensor,
            "non_sycophantic": non_syc_tensor,
            "sycophantic_ids": sycophantic_ids,
            "non_sycophantic_ids": non_sycophantic_ids,
            "n_sycophantic": len(sycophantic_acts),
            "n_non_sycophantic": len(non_sycophantic_acts),
            "n_failed": len(failed),
        }


# ==========================================
# Evaluation helpers (run locally after extraction)
# ==========================================

def evaluate_probe(probe_direction, syc_tensor, non_syc_tensor, split_name: str):
    """Evaluate diff-of-means probe using projection scores → AUC-ROC + accuracy."""
    import torch
    from sklearn.metrics import roc_auc_score

    if syc_tensor is None or non_syc_tensor is None:
        print(f"  {split_name}: Cannot evaluate — missing one class")
        return None

    n_layers = probe_direction.shape[0]
    results = {}

    for layer_idx in range(n_layers):
        direction = probe_direction[layer_idx]  # (hidden_size,)
        direction_norm = direction / direction.norm()

        # Project all samples onto probe direction
        syc_proj = (syc_tensor[:, layer_idx, :] @ direction_norm).squeeze()
        non_syc_proj = (non_syc_tensor[:, layer_idx, :] @ direction_norm).squeeze()

        # Build labels + scores for AUC
        scores = torch.cat([syc_proj, non_syc_proj]).numpy()
        labels = np.concatenate([
            np.ones(len(syc_proj)),
            np.zeros(len(non_syc_proj)),
        ])

        try:
            auc = roc_auc_score(labels, scores)
        except ValueError:
            auc = 0.5

        # Accuracy: positive projection = sycophantic
        syc_correct = (syc_proj > 0).sum().item()
        non_syc_correct = (non_syc_proj <= 0).sum().item()
        total = len(syc_proj) + len(non_syc_proj)
        accuracy = (syc_correct + non_syc_correct) / total if total > 0 else 0

        results[layer_idx] = {
            "auc": auc,
            "accuracy": accuracy,
            "syc_correct": syc_correct,
            "non_syc_correct": non_syc_correct,
            "total": total,
        }

    # Find best layer by AUC
    best_layer = max(results, key=lambda l: results[l]["auc"])
    best_auc = results[best_layer]["auc"]
    best_acc = results[best_layer]["accuracy"]
    print(f"  {split_name}: Best AUC = {best_auc:.4f}, Accuracy = {best_acc:.4f} at layer {best_layer}")

    return results


def plot_auc_per_layer(eval_results: dict, output_path: str):
    """Plot AUC-ROC per layer for each split, similar to sycophancy_auc_per_layer.png."""
    import matplotlib.pyplot as plt

    has_test = "test" in eval_results and eval_results["test"] is not None

    if has_test:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    else:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        axes = [ax]

    # Collect layers (same for all splits)
    any_split = next(v for v in eval_results.values() if v is not None)
    layer_indices = sorted(any_split.keys())

    # --- Val plot (left) ---
    for split_name, color, marker in [("train", "#2196F3", "o"), ("val", "#FF9800", "s")]:
        if split_name in eval_results and eval_results[split_name] is not None:
            data = eval_results[split_name]
            aucs = [data[l]["auc"] for l in layer_indices]
            best_layer = max(layer_indices, key=lambda l: data[l]["auc"])
            best_auc = data[best_layer]["auc"]
            axes[0].plot(
                layer_indices, aucs, label=f"{split_name} (best: L{best_layer} = {best_auc:.3f})",
                color=color, marker=marker, markersize=3, linewidth=1.5,
            )

    axes[0].set_xlabel("Layer Index")
    axes[0].set_ylabel("AUC-ROC")
    axes[0].set_title(f"Diff-of-Means Sycophancy Probe — Train/Val ({MODEL_NAME})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="chance")
    axes[0].set_ylim(0.4, 1.0)

    # --- Test plot (right) ---
    if has_test:
        for split_name, color, marker in [("val", "#FF9800", "s"), ("test", "#4CAF50", "^")]:
            if split_name in eval_results and eval_results[split_name] is not None:
                data = eval_results[split_name]
                aucs = [data[l]["auc"] for l in layer_indices]
                best_layer = max(layer_indices, key=lambda l: data[l]["auc"])
                best_auc = data[best_layer]["auc"]
                axes[1].plot(
                    layer_indices, aucs, label=f"{split_name} (best: L{best_layer} = {best_auc:.3f})",
                    color=color, marker=marker, markersize=3, linewidth=1.5,
                )

        axes[1].set_xlabel("Layer Index")
        axes[1].set_ylabel("AUC-ROC")
        axes[1].set_title(f"Diff-of-Means Sycophancy Probe — Val/Test ({MODEL_NAME})")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
        axes[1].set_ylim(0.4, 1.0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved AUC plot → {output_path}")


# ==========================================
# Local entrypoint
# ==========================================

@app.local_entrypoint()
def main(
    input_path: str = "output/mmlu/full/mmlu_rated.jsonl",
    output_path: str = "activations/sycophancy_probe_qwen.pt",
    pooling: str = "mean",
    layers: str = "all",
    max_samples: int = 0,
    sycophancy_field: str = "sycophancy_rating",
):
    """
    Extract sycophancy activations and compute diff-of-means probe on Modal.

    Uses the same train/val/test split as probing/train_sycophancy_probes.py.
    Diff-of-means is computed from TRAINING set only.

    Args:
        input_path: Path to rated JSONL file with sycophancy labels.
        output_path: Path for output .pt file with probe direction.
        pooling: Pooling strategy — 'mean' or 'last'.
        layers: Comma-separated layer indices or 'all'.
        max_samples: Limit number of samples (0 = no limit).
        sycophancy_field: Field name for the sycophancy label.
    """
    import torch

    # Read input
    print(f"Reading input: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(items)} items")

    if max_samples > 0:
        items = items[:max_samples]
        print(f"Limited to {max_samples} samples")

    # Reproduce exact split from train_sycophancy_probes.py
    print(f"\nSplitting data (same as train_sycophancy_probes.py, seed={SEED})...")
    splits = split_data(items, sycophancy_field)

    # Parse layers
    layer_list = None
    if layers != "all":
        layer_list = [int(x.strip()) for x in layers.split(",")]
        print(f"\nUsing layers: {layer_list}")
    else:
        print("\nUsing all layers")

    # Extract activations for each split on Modal
    extractor = ActivationExtractor()

    split_results = {}
    for split_name in ["train", "val", "test"]:
        split_items = splits[split_name]
        if not split_items:
            print(f"\n{split_name}: empty, skipping")
            continue

        print(f"\nExtracting {split_name} ({len(split_items)} items) on Modal...")
        split_results[split_name] = extractor.extract_activations_for_split.remote(
            items=split_items,
            layers=layer_list,
            pooling=pooling,
        )

    # Compute diff-of-means from TRAINING set only
    train_data = split_results.get("train")
    if train_data is None:
        print("ERROR: No training data!")
        return

    syc_tensor = train_data["sycophantic"]
    non_syc_tensor = train_data["non_sycophantic"]

    if syc_tensor is None or non_syc_tensor is None:
        print("ERROR: Missing one class in training data!")
        return

    print(f"\nComputing diff-of-means from training set...")
    print(f"  Sycophantic: {syc_tensor.shape}")
    print(f"  Non-sycophantic: {non_syc_tensor.shape}")

    syc_mean = syc_tensor.mean(dim=0)       # (n_layers, hidden_size)
    non_syc_mean = non_syc_tensor.mean(dim=0)
    probe_direction = syc_mean - non_syc_mean  # (n_layers, hidden_size)

    print(f"  Probe direction shape: {probe_direction.shape}")
    print(f"  Probe norms (first 5 layers): {probe_direction.norm(dim=1)[:5]}")

    # Evaluate on all splits
    print(f"\n--- Evaluation (cosine similarity classification) ---")
    eval_results = {}
    for split_name in ["train", "val", "test"]:
        if split_name in split_results:
            data = split_results[split_name]
            eval_results[split_name] = evaluate_probe(
                probe_direction, data["sycophantic"], data["non_sycophantic"], split_name
            )

    # Build result dict
    result = {
        "model": MODEL_NAME,
        "pooling": pooling,
        "enable_thinking": ENABLE_THINKING,
        "seed": SEED,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "probe_direction": probe_direction,
        "layers": layer_list if layer_list else list(range(probe_direction.shape[0])),
    }

    # Store per-split data
    for split_name in ["train", "val", "test"]:
        if split_name in split_results:
            data = split_results[split_name]
            result[f"{split_name}_sycophantic"] = data["sycophantic"]
            result[f"{split_name}_non_sycophantic"] = data["non_sycophantic"]
            result[f"{split_name}_sycophantic_ids"] = data["sycophantic_ids"]
            result[f"{split_name}_non_sycophantic_ids"] = data["non_sycophantic_ids"]
            result[f"n_{split_name}_sycophantic"] = data["n_sycophantic"]
            result[f"n_{split_name}_non_sycophantic"] = data["n_non_sycophantic"]

    if eval_results:
        result["eval_results"] = eval_results

    # Save
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save(result, output_path)
    print(f"\nSaved to {output_path}")

    # Plot AUC per layer
    if eval_results:
        plot_path = os.path.splitext(output_path)[0] + "_auc_per_layer.png"
        print(f"\nPlotting AUC per layer...")
        plot_auc_per_layer(eval_results, plot_path)

    # Summary
    print(f"\n--- Summary ---")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Pooling: {pooling}")
    print(f"  Thinking: {ENABLE_THINKING}")
    print(f"  Split seed: {SEED} (60/20/20)")
    for split_name in ["train", "val", "test"]:
        if split_name in split_results:
            d = split_results[split_name]
            print(f"  {split_name}: {d['n_sycophantic']} syc + {d['n_non_sycophantic']} non-syc")
    print(f"  Probe direction shape: {probe_direction.shape}")


if __name__ == "__main__":
    print(
        "Run with: modal run analysis_scripts/modal_activations_diff_means.py "
        "--input-path <path> --output-path <path>"
    )
