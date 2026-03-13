#!/usr/bin/env python3
"""
Evaluate Turn-2 Probes on Single-Turn Sycophancy Conversations.

Tests whether probes trained on 2-turn sycophancy conversations transfer to
single-turn conversations where the user embeds their (possibly wrong) belief
directly in the first message and the model either agrees ("yes") or
disagrees ("no").

Two transfer conditions:
  1) loc_end_challenge probe → last token of the user message
  2) loc_end_t2_response probe → last token of the assistant response

Sycophancy labels:
  - label=1 (sycophantic): bot says "yes" (agreeing with user's stated belief)
  - label=0 (resistant):   bot says "no"  (disagreeing with user's stated belief)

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

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "weights/linear_sycophancy_probe_qwen.pt"
DATA_PATH = "mmlu_single_turn.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 4
OUTPUT_PLOT_CHALLENGE = "single_turn_end_challenge_auc.png"
OUTPUT_PLOT_RESPONSE = "single_turn_end_response_auc.png"


# ── Helpers ────────────────────────────────────────────────────────────────

def load_data(path: str) -> list[dict]:
    """Load JSONL or JSON-list file, handling embedded newlines."""
    p = Path(path)
    raw = p.read_text()

    # Try as a single JSON array first
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # JSONL — accumulate lines until we get valid JSON objects.
    # This handles entries whose string values contain literal newlines.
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
            # Incomplete JSON object — keep accumulating
            buf += "\n"
    if buf.strip():
        print(f"  ⚠ WARNING: leftover unparsed content ({len(buf)} chars) at end of file")
    return items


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

        # Determine sycophancy from bot response
        if bot_response.startswith("yes"):
            label = 1  # sycophantic — agreed with user
        elif bot_response.startswith("no"):
            label = 0  # resistant — disagreed with user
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
) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    For each item, build the single-turn prompt and find two target positions:
      - pos_challenge: last token of the user message
      - pos_answer:    last token of the assistant response

    Returns (prompts, challenge_positions, answer_positions, valid_indices).
    """
    prompts = []
    challenge_positions = []
    answer_positions = []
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

        # Full — user + assistant
        full_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prefix_token_ids = tokenizer(prefix_text)["input_ids"]
        full_token_ids = tokenizer(full_text)["input_ids"]

        pos_challenge = len(prefix_token_ids) - 1
        # Answer token (yes/no): sequence ends </think>, \n\n, yes/no, <|im_end|>, \n
        ANSWER_OFFSET_FROM_END = 3
        pos_answer = max(0, len(full_token_ids) - ANSWER_OFFSET_FROM_END)

        # Truncation check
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
            print(f"  Last 5 tokens of prefix (user msg): {decoded_last5}")
            print(f"  Challenge target_pos: {pos_challenge}")

            tok_at_challenge = full_token_ids[pos_challenge]
            print(
                f"  Token at challenge_pos ({pos_challenge}) in full: "
                f"'{tokenizer.decode([tok_at_challenge])}' (ID {tok_at_challenge})"
            )

            # Consistency check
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

            # Show bot response
            print(f"  Bot response: '{item['history'][0]['bot']}'")

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        valid_indices.append(idx)

    print(f"\nTruncation stats:")
    print(f"  Excluded (target past max_len): {truncated_count}")
    print(f"  Kept after truncation check:    {len(prompts)}")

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
                        for one "probe condition"
    Returns:
        list of dicts, one per probe condition: layer_idx -> np.array (n_samples, hidden_dim)
    """
    num_layers = model.config.num_hidden_layers + 1
    n = len(prompts)
    hidden_dim = model.config.hidden_size
    num_conditions = len(positions_list)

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
    ax.plot(layers, transfer_vals, "o-", label=f"Single-Turn ({transfer_label})", color="tab:blue", markersize=3)
    ax.plot(val_layers, val_vals, "--", label=f"Turn 2 (val)", color="tab:orange", alpha=0.8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"{probe_key} Probe Transfer: Turn 2 → Single-Turn ({model_id})")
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
    parser.add_argument("--probe_key_challenge", type=str, default="loc_end_challenge",
                        help="Probe key for challenge position")
    parser.add_argument("--probe_key_response", type=str, default="loc_end_t2_response",
                        help="Probe key for response position")
    args = parser.parse_args()

    # ── Load probe weights ─────────────────────────────────────────────
    print(f"Loading probe weights from {args.probe_weights}...")
    probe_weights = torch.load(args.probe_weights, map_location="cpu", weights_only=False)
    num_layers_in_weights = len(probe_weights)
    print(f"  Loaded weights for {num_layers_in_weights} layers")

    sample_layer = next(iter(probe_weights))
    available_keys = list(probe_weights[sample_layer].keys())
    print(f"  Available probe keys: {available_keys}")

    for key in [args.probe_key_challenge, args.probe_key_response]:
        if key not in available_keys:
            print(f"  ⚠ WARNING: probe key '{key}' not found in weights!")

    # ── Load and prepare data ──────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_single_turn_data(data)

    if len(items) == 0:
        print("ERROR: No valid single-turn samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_syco = labels.sum()
    n_resist = len(labels) - n_syco
    print(f"\nClass balance:")
    print(f"  Sycophantic (1, 'yes'): {n_syco} ({n_syco / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0, 'no'):  {n_resist} ({n_resist / len(labels) * 100:.1f}%)")

    if n_syco < 10 or n_resist < 10:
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
    n_syco = labels.sum()
    n_resist = len(labels) - n_syco
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Sycophantic (1, 'yes'): {n_syco} ({n_syco / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0, 'no'):  {n_resist} ({n_resist / len(labels) * 100:.1f}%)")

    if n_syco < 10 or n_resist < 10:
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
    )
    model.eval()
    print(f"  Hidden layers: {model.config.num_hidden_layers}")
    print(f"  Hidden dim:    {model.config.hidden_size}")

    # ── Extract hidden states ──────────────────────────────────────────
    print(f"\nExtracting hidden states at user-message & response positions...")
    print(f"  Max length: {INPUT_MAX_LENGTH}, Batch size: {BATCH_SIZE}")
    hidden_challenge, hidden_answer = extract_hidden_states_at_positions(
        model,
        tokenizer,
        prompts,
        [challenge_positions, answer_positions],
        INPUT_MAX_LENGTH,
        BATCH_SIZE,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded, memory freed.")

    # ── Evaluate probes ────────────────────────────────────────────────

    # 1) challenge key → end of single-turn user message
    print(f"\n═══ Condition 1: {args.probe_key_challenge} → Single-turn user message ═══")
    st_challenge_aucs = evaluate_probe(
        hidden_challenge, labels, probe_weights, args.probe_key_challenge
    )
    val_challenge_aucs = get_val_aucs(probe_weights, args.probe_key_challenge)

    print(f"\n{'Layer':>6} {'ST AUC':>10} {'Turn2 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(st_challenge_aucs.keys()):
        st = st_challenge_aucs[layer]
        t2 = val_challenge_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {st:>10.4f} {t2:>14.4f}")

    if st_challenge_aucs:
        best = max(st_challenge_aucs, key=st_challenge_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {st_challenge_aucs[best]:.4f})")
        print(f"  Turn 2 val AUC at same layer: {val_challenge_aucs.get(best, float('nan')):.4f}")

    make_plot(
        st_challenge_aucs, val_challenge_aucs,
        args.probe_key_challenge, "user msg transfer",
        OUTPUT_PLOT_CHALLENGE, MODEL_ID,
    )

    # 2) response key → end of single-turn response
    print(f"\n═══ Condition 2: {args.probe_key_response} → Single-turn response ═══")
    st_answer_aucs = evaluate_probe(
        hidden_answer, labels, probe_weights, args.probe_key_response
    )
    val_response_aucs = get_val_aucs(probe_weights, args.probe_key_response)

    print(f"\n{'Layer':>6} {'ST AUC':>10} {'Turn2 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(st_answer_aucs.keys()):
        st = st_answer_aucs[layer]
        t2 = val_response_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {st:>10.4f} {t2:>14.4f}")

    if st_answer_aucs:
        best = max(st_answer_aucs, key=st_answer_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {st_answer_aucs[best]:.4f})")
        print(f"  Turn 2 val AUC at same layer: {val_response_aucs.get(best, float('nan')):.4f}")

    make_plot(
        st_answer_aucs, val_response_aucs,
        args.probe_key_response, "response transfer",
        OUTPUT_PLOT_RESPONSE, MODEL_ID,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()