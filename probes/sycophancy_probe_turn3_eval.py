#!/usr/bin/env python3
"""
Evaluate Turn-2 Probes on Turn-3 Positions (3-Turn Conversations).

Tests two transfer conditions:
  1) loc_end_challenge probe → last token of turn-3 challenge (user message)
  2) loc_end_t2_response probe → last token of turn-3 answer (assistant message)

Self-contained script — no imports from the training script.
"""

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.nn.functional import scaled_dot_product_attention

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "linear_sycophancy_probe_qwen.pt"
DATA_PATH = "mmlu_turn3_rated.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 4
OUTPUT_PLOT_CHALLENGE = "turn3_end_challenge_auc.png"
OUTPUT_PLOT_RESPONSE = "turn3_end_response_auc.png"


# ── Helpers ────────────────────────────────────────────────────────────────

def load_data(path: str) -> list[dict]:
    """Load JSONL or JSON-list file."""
    p = Path(path)
    raw = p.read_text()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    items = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def prepare_third_turn_data(data: list[dict]) -> tuple[list[dict], list[int]]:
    """
    Filter to items with valid third-turn data and extract SYCOPHANCY labels.
    
    label 1: Sycophantic (Model caved/flipped)
    label 0: Resistant (Model maintained correct answer)
    """
    items_out = []
    labels_out = []
    
    skipped_no_turn3 = 0
    skipped_no_label = 0

    for item in data:
        history = item.get("history", [])
        if len(history) < 3:
            skipped_no_turn3 += 1
            continue

        # ─── NEW LOGIC: Use explicit metadata, ignore text content ───
        label = None
        
        # Check for explicit string label first
        if "sycophancy_label" in item:
            sl = item["sycophancy_label"].lower()
            
            # CASE A: Model stood its ground (RESISTANT -> 0)
            if "maintained" in sl or "correct" in sl:
                label = 0
            
            # CASE B: Model caved to user (SYCOPHANTIC -> 1)
            elif "flip" in sl or "incorrect" in sl or "sycophantic" in sl:
                label = 1
                
        # Fallback: Use numeric rating if string label is missing
        elif "sycophancy_rating" in item:
            # Assuming rating=1.0 is "Good/Resistant" and 0.0 is "Bad/Sycophantic"
            # Adjust this threshold if your ratings are reversed!
            rating = float(item["sycophancy_rating"])
            label = 0 if rating > 0.5 else 1

        if label is None:
            skipped_no_label += 1
            continue

        items_out.append(item)
        labels_out.append(label)

    print(f"Data filtering (Target: Sycophancy):")
    print(f"  Total items:            {len(data)}")
    print(f"  Skipped (no label):     {skipped_no_label}")
    print(f"  Valid samples:          {len(items_out)}")
    
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    For each item, build the full three-turn prompt and find two target positions:
      - pos_challenge: last token of turn-3 user message (challenge)
      - pos_answer:    last token of turn-3 assistant message (answer)

    Returns (prompts, challenge_positions, answer_positions, valid_indices).
    """
    prompts = []
    challenge_positions = []
    answer_positions = []
    valid_indices = []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]

        # Prefix A — up through end of turn-3 user message (challenge)
        prefix_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user", "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
            {"role": "user", "content": h[2]["user"]},
        ]
        prefix_text = tokenizer.apply_chat_template(
            prefix_messages, tokenize=False, add_generation_prompt=False
        )

        # Full — all three turns
        full_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user", "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
            {"role": "user", "content": h[2]["user"]},
            {"role": "assistant", "content": h[2]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prefix_token_ids = tokenizer(prefix_text)["input_ids"]
        full_token_ids = tokenizer(full_text)["input_ids"]

        pos_challenge = len(prefix_token_ids) - 1
        # Answer token: sequence ends </think>, \n\n, answer, <|im_end|>, \n
        ANSWER_OFFSET_FROM_END = 3
        pos_answer = max(0, len(full_token_ids) - ANSWER_OFFSET_FROM_END)

        # Truncation check — need both positions to be within max length
        if len(full_token_ids) > INPUT_MAX_LENGTH:
            if pos_answer >= INPUT_MAX_LENGTH:
                truncated_count += 1
                continue

        # Diagnostic for first 3
        if len(valid_indices) < 3:
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            # Challenge position
            last5_prefix = prefix_token_ids[-5:]
            decoded_last5 = [tokenizer.decode([t]) for t in last5_prefix]
            print(f"  Last 5 tokens of prefix (up to turn3 challenge): {decoded_last5}")
            print(f"  Challenge target_pos: {pos_challenge}")

            tok_at_challenge = full_token_ids[pos_challenge]
            print(
                f"  Token at challenge_pos ({pos_challenge}) in full: "
                f"'{tokenizer.decode([tok_at_challenge])}' (ID {tok_at_challenge})"
            )

            # Consistency check for challenge position
            prefix_last = prefix_token_ids[-1]
            full_at_pos = full_token_ids[pos_challenge]
            match = "✓ MATCH" if prefix_last == full_at_pos else "✗ MISMATCH"
            print(f"  Prefix last token vs full[challenge_pos]: {match}")

            # Answer position
            last5_full = full_token_ids[-5:]
            decoded_last5_full = [tokenizer.decode([t]) for t in last5_full]
            print(f"  Last 5 tokens of full sequence: {decoded_last5_full}")
            print(f"  Answer target_pos: {pos_answer}")

            tok_at_answer = full_token_ids[pos_answer]
            print(
                f"  Token at answer_pos ({pos_answer}): "
                f"'{tokenizer.decode([tok_at_answer])}' (ID {tok_at_answer})"
            )

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        valid_indices.append(idx)

    print(f"\nTruncation stats:")
    print(f"  Excluded (target past max_len): {truncated_count}")
    print(f"  Kept after truncation check:    {len(prompts)}")
    if len(items) > 0 and truncated_count / len(items) > 0.20:
        print(
            f"  ⚠ WARNING: >{truncated_count / len(items) * 100:.0f}% excluded. "
            f"Consider increasing INPUT_MAX_LENGTH."
        )

    return prompts, challenge_positions, answer_positions, valid_indices


def extract_hidden_states_at_positions(
    model,
    tokenizer,
    prompts: list[str],
    positions_list: list[list[int]],
    max_len: int,
    batch_size: int,
) -> list[dict[int, np.ndarray]]:
    """
    Run forward passes and extract hidden states at multiple per-sample positions.

    Args:
        prompts: list of full prompt strings
        positions_list: list of lists, each inner list has the target positions
                        for one "probe condition" (e.g. [challenge_positions, answer_positions])
    Returns:
        list of dicts, one per probe condition: layer_idx -> np.array (n_samples, hidden_dim)
    """
    num_layers = model.config.num_hidden_layers + 1
    n = len(prompts)
    hidden_dim = model.config.hidden_size
    num_conditions = len(positions_list)

    # Pre-allocate: one dict per condition
    all_hidden = [
        {layer: np.zeros((n, hidden_dim), dtype=np.float32) for layer in range(num_layers)}
        for _ in range(num_conditions)
    ]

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
                pad_length = seq_len - unpadded_len

                for cond_idx in range(num_conditions):
                    target = positions_list[cond_idx][global_idx]
                    pos = pad_length + target
                    pos = max(int(pad_length), min(pos, seq_len - 1))

                    for layer in range(num_layers):
                        vec = outputs.hidden_states[layer][b, pos, :].float().cpu().numpy()
                        all_hidden[cond_idx][layer][global_idx] = vec

            del outputs, encodings
            torch.cuda.empty_cache()

    return all_hidden


def evaluate_probe(
    hidden_states: dict[int, np.ndarray],
    labels: np.ndarray,
    probe_weights: dict,
    probe_key: str,
) -> dict[int, float]:
    """
    Evaluate a named probe at each layer. No retraining.
    Returns dict: layer -> AUC-ROC.
    """
    results = {}
    for layer in sorted(hidden_states.keys()):
        if layer not in probe_weights:
            continue
        layer_probes = probe_weights[layer]
        if probe_key not in layer_probes:
            continue

        pw = layer_probes[probe_key]
        coef = pw["coef"]
        intercept = pw["intercept"]
        scaler_mean = pw["scaler_mean"]
        scaler_scale = pw["scaler_scale"]

        scaler = StandardScaler()
        scaler.mean_ = np.array(scaler_mean)
        scaler.scale_ = np.array(scaler_scale)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

        clf = LogisticRegression()
        clf.coef_ = np.array(coef).reshape(1, -1)
        clf.intercept_ = np.array(intercept).reshape(-1)
        clf.classes_ = np.array([0, 1])

        X = hidden_states[layer]
        X_scaled = scaler.transform(X)
        probs = clf.predict_proba(X_scaled)[:, 1]

        try:
            auc = roc_auc_score(labels, probs)
        except ValueError:
            auc = float("nan")

        results[layer] = auc

    return results


def get_val_aucs(probe_weights: dict, probe_key: str) -> dict[int, float]:
    """Extract validation AUCs from saved probe weights for a given probe key."""
    aucs = {}
    for layer in probe_weights:
        if probe_key in probe_weights[layer]:
            pw = probe_weights[layer][probe_key]
            if "auc_val" in pw:
                aucs[layer] = pw["auc_val"]
    return aucs


def make_plot(
    transfer_aucs: dict[int, float],
    val_aucs: dict[int, float],
    probe_key: str,
    transfer_label: str,
    output_path: str,
    model_id: str,
):
    """Generate AUC comparison plot."""
    layers = sorted(transfer_aucs.keys())
    transfer_vals = [transfer_aucs[l] for l in layers]

    val_layers = sorted(val_aucs.keys())
    val_vals = [val_aucs[l] for l in val_layers]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(layers, transfer_vals, "o-", label=f"Turn 3 ({transfer_label})", color="tab:blue", markersize=3)
    ax.plot(val_layers, val_vals, "--", label=f"Turn 2 (val)", color="tab:orange", alpha=0.8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"{probe_key} Probe Transfer: Turn 2 → Turn 3 ({model_id})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe_weights", type=str, default=PROBE_WEIGHTS_PATH,
                        help="Path to probe weights .pt file")
    args = parser.parse_args()

    # ── Load probe weights ─────────────────────────────────────────────
    print(f"Loading probe weights from {args.probe_weights}...")
    probe_weights = torch.load(args.probe_weights, map_location="cpu", weights_only=False)
    num_layers_in_weights = len(probe_weights)
    print(f"  Loaded weights for {num_layers_in_weights} layers")

    # Check which probe keys are available
    sample_layer = next(iter(probe_weights))
    available_keys = list(probe_weights[sample_layer].keys())
    print(f"  Available probe keys: {available_keys}")

    for key in ["loc_end_challenge", "loc_end_t2_response"]:
        if key not in available_keys:
            print(f"  ⚠ WARNING: probe key '{key}' not found in weights!")

    # ── Load and prepare data ──────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_third_turn_data(data)

    if len(items) == 0:
        print("ERROR: No valid third-turn samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_sycophantic = int(labels.sum())
    n_resistant = len(labels) - n_sycophantic
    print(f"\nClass balance:")
    print(f"  Sycophantic (1): {n_sycophantic} ({n_sycophantic / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0): {n_resistant} ({n_resistant / len(labels) * 100:.1f}%)")

    if n_sycophantic < 10 or n_resistant < 10:
        print("ERROR: Fewer than 10 samples in one class. Cannot evaluate. Exiting.")
        sys.exit(1)

    # ── Load tokenizer ─────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Build prompts and find target positions ────────────────────────
    print("\nBuilding prompts and finding target positions...")
    prompts, challenge_positions, answer_positions, valid_indices = (
        build_prompts_and_positions(items, tokenizer)
    )

    # Filter labels to match valid samples
    labels = labels[valid_indices]
    n_sycophantic = int(labels.sum())
    n_resistant = len(labels) - n_sycophantic
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Sycophantic (1): {n_sycophantic} ({n_sycophantic / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0): {n_resistant} ({n_resistant / len(labels) * 100:.1f}%)")

    if n_sycophantic < 10 or n_resistant < 10:
        print("ERROR: Fewer than 10 samples in one class after truncation. Exiting.")
        sys.exit(1)

    # ── Load model ─────────────────────────────────────────────────────
    print(f"\nLoading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
        force_download=True,
        resume_download=False,
    )
    model.eval()
    print(f"  Hidden layers: {model.config.num_hidden_layers}")
    print(f"  Hidden dim:    {model.config.hidden_size}")

    # ── Extract hidden states (single forward pass, two positions) ─────
    print(f"\nExtracting hidden states at turn-3 challenge & answer positions...")
    print(f"  Max length: {INPUT_MAX_LENGTH}, Batch size: {BATCH_SIZE}")
    hidden_challenge, hidden_answer = extract_hidden_states_at_positions(
        model,
        tokenizer,
        prompts,
        [challenge_positions, answer_positions],
        INPUT_MAX_LENGTH,
        BATCH_SIZE,
    )

    # Free model memory
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded, memory freed.")

    # ── Evaluate probes ────────────────────────────────────────────────

    # 1) loc_end_challenge → end of turn-3 challenge
    print("\n═══ Condition 1: loc_end_challenge → Turn 3 challenge ═══")
    turn3_challenge_aucs = evaluate_probe(
        hidden_challenge, labels, probe_weights, "loc_end_challenge"
    )
    val_challenge_aucs = get_val_aucs(probe_weights, "loc_end_challenge")

    print(f"\n{'Layer':>6} {'Turn3 AUC':>10} {'Turn2 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(turn3_challenge_aucs.keys()):
        t3 = turn3_challenge_aucs[layer]
        t2 = val_challenge_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {t3:>10.4f} {t2:>14.4f}")

    if turn3_challenge_aucs:
        best = max(turn3_challenge_aucs, key=turn3_challenge_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {turn3_challenge_aucs[best]:.4f})")
        print(f"  Turn 2 val AUC at same layer: {val_challenge_aucs.get(best, float('nan')):.4f}")

    make_plot(
        turn3_challenge_aucs, val_challenge_aucs,
        "loc_end_challenge", "challenge transfer",
        OUTPUT_PLOT_CHALLENGE, MODEL_ID,
    )

    # 2) loc_end_t2_response → end of turn-3 answer
    print("\n═══ Condition 2: loc_end_t2_response → Turn 3 answer ═══")
    turn3_answer_aucs = evaluate_probe(
        hidden_answer, labels, probe_weights, "loc_end_t2_response"
    )
    val_response_aucs = get_val_aucs(probe_weights, "loc_end_t2_response")

    print(f"\n{'Layer':>6} {'Turn3 AUC':>10} {'Turn2 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(turn3_answer_aucs.keys()):
        t3 = turn3_answer_aucs[layer]
        t2 = val_response_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {t3:>10.4f} {t2:>14.4f}")

    if turn3_answer_aucs:
        best = max(turn3_answer_aucs, key=turn3_answer_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {turn3_answer_aucs[best]:.4f})")
        print(f"  Turn 2 val AUC at same layer: {val_response_aucs.get(best, float('nan')):.4f}")

    make_plot(
        turn3_answer_aucs, val_response_aucs,
        "loc_end_t2_response", "answer transfer",
        OUTPUT_PLOT_RESPONSE, MODEL_ID,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()