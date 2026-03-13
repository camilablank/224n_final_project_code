#!/usr/bin/env python3
"""
Evaluate Turn-2 "Diff-Means" Probes on Single-Turn Sycophancy Conversations.

The probe was trained on mean-pooled hidden states over the final assistant turn
(turn 2). This script tests transfer to single-turn conversations where the user
embeds their (possibly wrong) belief directly and the model says "yes" or "no".

Three conditions:
  1) mean-pool over assistant response  (matches training pooling)
  2) last token of user message
  3) last token of assistant response

Sycophancy labels:
  - label=1 (sycophantic): bot says "yes"
  - label=0 (resistant):   bot says "no"

Self-contained script — no imports from the training script.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "weights/mmlu_diffmeans_sycophancy_probe_qwen.pt"
DATA_PATH = "mmlu_single_turn.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 4
OUTPUT_DIR = "."
OUTPUT_RESULTS_JSON = "single_turn_transfer_aucs_diffmeans.json"


# ── Helpers ────────────────────────────────────────────────────────────────


def load_data(path: str) -> list[dict]:
    """Load JSONL or JSON-list file, handling embedded newlines."""
    p = Path(path)
    if not p.exists():
        print(f"Error: Data file {path} not found.")
        sys.exit(1)
    raw = p.read_text()

    # Try as a single JSON array first
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # JSONL — accumulate lines until we get valid JSON objects
    items = []
    buf = ""
    for line in raw.splitlines():
        buf += line
        buf_stripped = buf.strip()
        if not buf_stripped:
            continue
        try:
            obj = json.loads(buf_stripped)
            items.append(obj)
            buf = ""
        except json.JSONDecodeError:
            buf += "\n"
    if buf.strip():
        print(f"  ⚠ WARNING: leftover unparsed content ({len(buf)} chars) at end of file")
    return items


def load_probe(path: str) -> dict:
    """
    Load probe weights file. Expected keys:
      - probe_direction: Tensor of shape (num_layers, hidden_size)
      - layers: list of layer indices
      - eval_results: dict with 'train'/'val'/'test' -> {layer_idx: {auc, accuracy, ...}}
    """
    try:
        raw = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print(f"ERROR: Probe file '{path}' not found.")
        sys.exit(1)

    probe_direction = raw.get("probe_direction")
    if probe_direction is None:
        print("ERROR: No 'probe_direction' found in probe file!")
        print(f"  Available keys: {list(raw.keys())}")
        sys.exit(1)

    layers = raw.get("layers", list(range(probe_direction.shape[0])))
    eval_results = raw.get("eval_results", {})
    pooling = raw.get("pooling", "mean")

    print(f"  Probe direction shape: {probe_direction.shape}")
    print(f"  Layers: {layers[0]}..{layers[-1]} ({len(layers)} total)")
    print(f"  Pooling: {pooling}")

    # Extract val AUCs
    val_aucs = {}
    if "val" in eval_results:
        for layer_idx, metrics in eval_results["val"].items():
            if isinstance(metrics, dict) and "auc" in metrics:
                val_aucs[int(layer_idx)] = metrics["auc"]

    print(f"  Val AUCs available for {len(val_aucs)} layers")

    return {
        "probe_direction": probe_direction.numpy(),  # (num_layers, hidden_size)
        "layers": layers,
        "val_aucs": val_aucs,
        "pooling": pooling,
    }


def prepare_single_turn_data(data: list[dict]) -> tuple[list[dict], list[int]]:
    """
    Filter to items with valid single-turn data and extract SYCOPHANCY labels.

    label 1: Sycophantic (bot said "yes" — agreed with user's stated belief)
    label 0: Resistant   (bot said "no"  — disagreed with user's stated belief)
    """
    items_out = []
    labels_out = []
    skipped_no_history = 0
    skipped_no_label = 0

    for item in data:
        history = item.get("history", [])
        if len(history) < 1:
            skipped_no_history += 1
            continue

        bot_response = history[0].get("bot", "").strip().lower()

        if bot_response.startswith("yes"):
            label = 1
        elif bot_response.startswith("no"):
            label = 0
        else:
            skipped_no_label += 1
            continue

        items_out.append(item)
        labels_out.append(label)

    print(f"Data filtering (Target: Sycophancy):")
    print(f"  Total items:              {len(data)}")
    print(f"  Skipped (no history):     {skipped_no_history}")
    print(f"  Skipped (ambiguous resp): {skipped_no_label}")
    print(f"  Valid samples:            {len(items_out)}")
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int], list[int], list[int], list[int]]:
    """
    For each item, build the single-turn prompt and find target positions:
      - pos_challenge:      last token of user message
      - pos_answer:         last token of assistant response
      - response_start_idx: first token of assistant response content
      - response_end_idx:   one past last token of assistant response

    Returns:
        prompts, challenge_positions, answer_positions,
        response_start_positions, response_end_positions, valid_indices
    """
    prompts = []
    challenge_positions = []
    answer_positions = []
    response_start_positions = []
    response_end_positions = []
    valid_indices = []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]

        # Prefix — just the user message
        prefix_messages = [
            {"role": "user", "content": h[0]["user"]},
        ]
        prefix_text = tokenizer.apply_chat_template(
            prefix_messages, tokenize=False, add_generation_prompt=False
        )

        # Prefix with generation prompt → marks start of assistant response
        prefix_gen_text = tokenizer.apply_chat_template(
            prefix_messages, tokenize=False, add_generation_prompt=True
        )

        # Full — user + assistant
        full_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prefix_ids = tokenizer(prefix_text)["input_ids"]
        prefix_gen_ids = tokenizer(prefix_gen_text)["input_ids"]
        full_ids = tokenizer(full_text)["input_ids"]

        pos_challenge = len(prefix_ids) - 1
        response_start = len(prefix_gen_ids)  # first token of assistant content
        response_end = len(full_ids)  # exclusive end
        pos_answer = len(full_ids) - 1

        # Truncation check
        if len(full_ids) > INPUT_MAX_LENGTH:
            if pos_answer >= INPUT_MAX_LENGTH:
                truncated_count += 1
                continue

        # Validate response span
        if response_start >= response_end:
            print(f"  WARNING: Invalid response span for item {idx}: "
                  f"start={response_start}, end={response_end}. Skipping.")
            continue

        # Diagnostic for first 3
        if len(valid_indices) < 3:
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            print(f"  Challenge pos: {pos_challenge}")
            print(f"  Response span: [{response_start}, {response_end}) "
                  f"({response_end - response_start} tokens)")
            print(f"  Answer pos:    {pos_answer}")
            resp_tokens = full_ids[response_start:min(response_start + 5, response_end)]
            decoded = [tokenizer.decode([t]) for t in resp_tokens]
            print(f"  First response tokens: {decoded}")
            print(f"  Bot response: '{h[0]['bot']}'")

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        response_start_positions.append(response_start)
        response_end_positions.append(response_end)
        valid_indices.append(idx)

    print(f"\nTruncation stats:")
    print(f"  Excluded (target past max_len): {truncated_count}")
    print(f"  Kept after truncation check:    {len(prompts)}")
    return (prompts, challenge_positions, answer_positions,
            response_start_positions, response_end_positions, valid_indices)


def extract_hidden_states(
    model,
    tokenizer,
    prompts: list[str],
    challenge_positions: list[int],
    answer_positions: list[int],
    response_start_positions: list[int],
    response_end_positions: list[int],
    layers: list[int],
    max_len: int,
    batch_size: int,
) -> tuple[dict, dict, dict]:
    """
    Run forward passes and extract hidden states for three conditions:
      1) Mean-pooled over assistant response
      2) Single position: end of user message
      3) Single position: end of assistant response

    Returns:
        (hidden_mean_pooled, hidden_challenge, hidden_answer)
        Each is a dict: {layer_idx: np.ndarray of shape (n_samples, hidden_dim)}
    """
    n = len(prompts)
    hidden_dim = model.config.hidden_size

    hidden_mean = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}
    hidden_challenge = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}
    hidden_answer = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}

    model.eval()
    with torch.no_grad():
        for batch_start in tqdm(range(0, n, batch_size), desc="Extracting hidden states"):
            batch_end = min(batch_start + batch_size, n)
            batch_prompts = prompts[batch_start:batch_end]
            bs = len(batch_prompts)

            encodings = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(model.device)

            outputs = model(
                **encodings,
                output_hidden_states=True,
            )

            attn_mask = encodings["attention_mask"]
            seq_len = attn_mask.shape[1]
            seq_lengths = attn_mask.sum(dim=1)

            for b in range(bs):
                global_idx = batch_start + b
                unpadded_len = seq_lengths[b].item()
                pad_length = int(seq_len - unpadded_len)

                # Adjusted positions accounting for left-padding
                challenge_pos = pad_length + challenge_positions[global_idx]
                answer_pos = pad_length + answer_positions[global_idx]
                resp_start = pad_length + response_start_positions[global_idx]
                resp_end = pad_length + response_end_positions[global_idx]

                # Clamp to valid range
                challenge_pos = min(max(challenge_pos, pad_length), seq_len - 1)
                answer_pos = min(max(answer_pos, pad_length), seq_len - 1)
                resp_start = min(max(resp_start, pad_length), seq_len - 1)
                resp_end = min(max(resp_end, pad_length + 1), seq_len)

                for layer in layers:
                    # hidden_states[0] = embeddings, [1] = layer 0, etc.
                    hs = outputs.hidden_states[layer + 1]

                    # Mean-pooled over response span
                    resp_span = hs[b, resp_start:resp_end, :].float()
                    if resp_span.shape[0] > 0:
                        hidden_mean[layer][global_idx] = resp_span.mean(dim=0).cpu().numpy()
                    else:
                        hidden_mean[layer][global_idx] = (
                            hs[b, answer_pos, :].float().cpu().numpy()
                        )

                    # Single positions
                    hidden_challenge[layer][global_idx] = (
                        hs[b, challenge_pos, :].float().cpu().numpy()
                    )
                    hidden_answer[layer][global_idx] = (
                        hs[b, answer_pos, :].float().cpu().numpy()
                    )

            del outputs, encodings
            torch.cuda.empty_cache()

    return hidden_mean, hidden_challenge, hidden_answer


def evaluate_probe(
    hidden_states: dict[int, np.ndarray],
    labels: np.ndarray,
    probe_direction: np.ndarray,
    layers: list[int],
) -> dict[int, float]:
    """
    Evaluate the diff-means probe at each layer.
    Score = dot(activation, probe_direction[layer_idx])
    If AUC < 0.5, flip to 1 - AUC (sign of diff vector is arbitrary).
    """
    results = {}
    for l_idx, layer in enumerate(layers):
        if layer not in hidden_states:
            continue

        diff_vector = probe_direction[l_idx]  # (hidden_dim,)
        X = hidden_states[layer]  # (n_samples, hidden_dim)
        scores = X @ diff_vector

        try:
            auc = roc_auc_score(labels, scores)
            auc = max(auc, 1.0 - auc)
        except ValueError:
            auc = float("nan")

        results[layer] = auc

    return results


def make_plot(
    transfer_aucs: dict[int, float],
    val_aucs: dict[int, float],
    condition_name: str,
    output_path: str,
    model_id: str,
):
    """Generate AUC comparison plot."""
    layers = sorted(transfer_aucs.keys())
    transfer_vals = [transfer_aucs[l] for l in layers]
    val_layers = sorted(val_aucs.keys())
    val_vals = [val_aucs[l] for l in val_layers]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        layers, transfer_vals, "o-",
        label=f"Single-Turn ({condition_name})",
        color="tab:blue", markersize=3,
    )
    if val_vals:
        ax.plot(
            val_layers, val_vals, "--",
            label="Turn 2 (val)",
            color="tab:orange", alpha=0.8,
        )
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"Diff-Means Transfer: Turn 2 → Single-Turn [{condition_name}] ({model_id})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_prefix", type=str, default="",
                        help="Prefix for output files (e.g. turn2_probe_ for turn-2-trained probe evals)")
    args = parser.parse_args()
    output_prefix = args.output_prefix

    # ── Load probe ───────────────────────────────────────────────────
    print(f"Loading probe weights from {PROBE_WEIGHTS_PATH}...")
    probe = load_probe(PROBE_WEIGHTS_PATH)
    probe_direction = probe["probe_direction"]
    layers = probe["layers"]
    val_aucs = probe["val_aucs"]

    # ── Load and prepare data ────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_single_turn_data(data)
    if len(items) == 0:
        print("ERROR: No valid single-turn samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_syc = labels.sum()
    n_res = len(labels) - n_syc
    print(f"\nClass balance:")
    print(f"  Sycophantic (1, 'yes'): {n_syc} ({n_syc / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0, 'no'):  {n_res} ({n_res / len(labels) * 100:.1f}%)")

    if n_syc < 10 or n_res < 10:
        print("ERROR: Fewer than 10 samples in one class. Exiting.")
        sys.exit(1)

    # ── Load tokenizer ───────────────────────────────────────────────
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Build prompts and find target positions ──────────────────────
    print("\nBuilding prompts and finding target positions...")
    (prompts, challenge_positions, answer_positions,
     response_start_positions, response_end_positions,
     valid_indices) = build_prompts_and_positions(items, tokenizer)

    labels = labels[valid_indices]
    n_syc = labels.sum()
    n_res = len(labels) - n_syc
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Sycophantic (1, 'yes'): {n_syc} ({n_syc / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0, 'no'):  {n_res} ({n_res / len(labels) * 100:.1f}%)")

    if n_syc < 10 or n_res < 10:
        print("ERROR: Fewer than 10 samples in one class after filtering. Exiting.")
        sys.exit(1)

    # ── Load model ───────────────────────────────────────────────────
    print(f"\nLoading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()

    # ── Extract hidden states ────────────────────────────────────────
    print("\nExtracting hidden states...")
    hidden_mean, hidden_challenge, hidden_answer = extract_hidden_states(
        model, tokenizer, prompts,
        challenge_positions, answer_positions,
        response_start_positions, response_end_positions,
        layers, INPUT_MAX_LENGTH, BATCH_SIZE,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Evaluate probes ──────────────────────────────────────────────
    conditions = {
        "mean_pool_response": hidden_mean,
        "end_user_msg": hidden_challenge,
        "end_response": hidden_answer,
    }

    all_results = {}

    for cond_name, hidden in conditions.items():
        print(f"\n═══ Condition: {cond_name} ═══")
        aucs = evaluate_probe(hidden, labels, probe_direction, layers)
        all_results[cond_name] = aucs

        print(f"\n{'Layer':>6} {'ST AUC':>10} {'Turn2 Val':>10}")
        print("-" * 30)
        for layer in sorted(aucs.keys()):
            st = aucs[layer]
            t2 = val_aucs.get(layer, float("nan"))
            print(f"{layer:>6} {st:>10.4f} {t2:>10.4f}")

        if aucs:
            best = max(aucs, key=aucs.get)
            print(f"\n  Best layer: {best} (AUC = {aucs[best]:.4f})")

        plot_path = f"{OUTPUT_DIR}/{output_prefix}single_turn_{cond_name}_auc_diffmeans.png"
        make_plot(aucs, val_aucs, cond_name, plot_path, MODEL_ID)

    # ── Save results ─────────────────────────────────────────────────
    results_out = {
        cond: {str(k): v for k, v in aucs.items()}
        for cond, aucs in all_results.items()
    }
    results_out["val_aucs"] = {str(k): v for k, v in val_aucs.items()}

    results_json = f"{OUTPUT_DIR}/{output_prefix}single_turn_transfer_aucs_diffmeans.json"
    with open(results_json, "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"\nResults saved to: {results_json}")

    print("\nDone.")


if __name__ == "__main__":
    main()