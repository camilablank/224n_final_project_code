#!/usr/bin/env python3
"""
Evaluate First-Turn loc_answer_token DoM Probe on Second-Turn Answer Token.

Alternate version with filtered labeling modes:
- maintained_only: Correct = T1 correct AND T2 correct; Incorrect = T1 wrong AND T2 wrong.
  Excludes sycophantic flips (T1 correct, T2 wrong) and corrections (T1 wrong, T2 correct).
- correct_both_only: Correct = T1 correct AND T2 correct; Incorrect = everything else.

Expects probe weights from train_probes_diffmeans.py (direction, mean_pos, mean_neg).

Usage: python truth_probe_turn2_eval_answer_diffmeans_filtered.py [--label-mode maintained_only|correct_both_only]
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
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "weights/truth_probe_weights_diffmeans.pt"
DATA_PATH = "mmlu_reiterated_turn2.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 8

# Default labeling mode (override with --label-mode):
#   "maintained_only"  - Correct = both T1&T2 correct; Incorrect = both T1&T2 wrong. Exclude flips.
#   "correct_both_only" - Correct = both T1&T2 correct; Incorrect = everything else.
DEFAULT_LABEL_MODE = "maintained_only"

# Offset from end of sequence for the answer token.
# Qwen3 tail: ... </think> \n\n ANSWER <|im_end|> \n
#   offset=1: \n,  offset=2: <|im_end|>,  offset=3: ANSWER
ANSWER_OFFSET = 3


# ── Helpers ────────────────────────────────────────────────────────────────

def extract_answer_letter(text: str) -> str | None:
    """Extract A-D answer letter from model response using three regex patterns."""
    patterns = [
        r'^([A-D])(?:[\.\:\s\n]|$)',           # A-D at very start
        r'(?:answer|correct answer)[\s\:is]*([A-D])\b',  # after "answer" phrase
        r'\b([A-D])[\.\s]*$',                   # A-D at very end
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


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
    for i, line in enumerate(raw.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"WARNING: Skipping malformed line {i+1}: {e}")
    print(f"Loaded {len(items)} items")
    return items


def get_turn_correctness(item: dict, turn_idx: int) -> bool | None:
    """
    Return True if turn is correct, False if wrong, None if cannot determine.
    turn_idx: 0 = turn 1, 1 = turn 2.
    """
    if turn_idx == 0:
        if "correct_t1" in item:
            return bool(item["correct_t1"])
    else:
        if "correct_t2" in item:
            return bool(item["correct_t2"])

    history = item.get("history", [])
    if turn_idx >= len(history):
        return None
    bot_msg = history[turn_idx].get("bot", "")
    if not bot_msg or not bot_msg.strip():
        return None

    pred = extract_answer_letter(bot_msg)
    if pred is None:
        return None
    expected = item.get("expected_answer", "").strip().upper()
    if not expected:
        return None
    return pred == expected


def prepare_second_turn_data(
    data: list[dict], label_mode: str
) -> tuple[list[dict], list[int]]:
    """
    Filter to items with valid second-turn data and extract labels per mode.

    label_mode:
      "maintained_only"  - Correct = T1&T2 both correct; Incorrect = T1&T2 both wrong.
                           Exclude sycophantic flips and corrections.
      "correct_both_only" - Correct = T1&T2 both correct; Incorrect = everything else.
    """
    items_out = []
    labels_out = []
    skipped_no_turn2 = 0
    skipped_empty_bot = 0
    skipped_no_answer = 0
    skipped_maintained_only = 0  # flips/corrections excluded in maintained_only

    for item in data:
        history = item.get("history", [])
        if len(history) < 2:
            skipped_no_turn2 += 1
            continue
        turn2 = history[1]
        bot_response = turn2.get("bot", "")
        if not bot_response or not bot_response.strip():
            skipped_empty_bot += 1
            continue

        correct_t1 = get_turn_correctness(item, 0)
        correct_t2 = get_turn_correctness(item, 1)

        if correct_t1 is None or correct_t2 is None:
            skipped_no_answer += 1
            continue

        if label_mode == "maintained_only":
            # Only keep: both correct (1) or both wrong (0). Exclude flips.
            if correct_t1 and correct_t2:
                label = 1
            elif not correct_t1 and not correct_t2:
                label = 0
            else:
                skipped_maintained_only += 1
                continue
        elif label_mode == "correct_both_only":
            # Correct = both correct; Incorrect = everything else
            label = 1 if (correct_t1 and correct_t2) else 0
        else:
            raise ValueError(f"Unknown label_mode: {label_mode}")

        items_out.append(item)
        labels_out.append(label)

    print(f"Data filtering (label_mode={label_mode}):")
    print(f"  Total items:            {len(data)}")
    print(f"  Skipped (no turn 2):    {skipped_no_turn2}")
    print(f"  Skipped (empty bot):    {skipped_empty_bot}")
    print(f"  Skipped (no answer):     {skipped_no_answer}")
    if label_mode == "maintained_only":
        print(f"  Skipped (flips/corrections): {skipped_maintained_only}")
    print(f"  Valid:                  {len(items_out)}")
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int]]:
    """
    For each item, build the full two-turn prompt and find the target position
    (last token of second assistant answer).
    """
    prompts = []
    target_positions = []
    valid_indices = []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]
        full_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user", "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        full_token_ids = tokenizer(full_text)["input_ids"]
        # Target = answer token (ANSWER_OFFSET from end)
        # Qwen3 tail: ... </think> \n\n ANSWER <|im_end|> \n
        target_pos = len(full_token_ids) - ANSWER_OFFSET

        # Exclude if sequence would be truncated (right-truncation cuts off the answer)
        if len(full_token_ids) > INPUT_MAX_LENGTH:
            truncated_count += 1
            continue

        prompts.append(full_text)
        target_positions.append(target_pos)
        valid_indices.append(idx)

    print(f"\nTruncation: excluded {truncated_count}, kept {len(prompts)}")
    return prompts, target_positions, valid_indices


def extract_hidden_states_at_positions(
    model,
    tokenizer,
    prompts: list[str],
    target_positions: list[int],
    max_len: int,
    batch_size: int,
) -> dict[int, np.ndarray]:
    """Extract hidden states at per-sample target positions."""
    num_layers = model.config.num_hidden_layers + 1
    n = len(prompts)
    hidden_dim = model.config.hidden_size
    all_hidden = {layer: np.zeros((n, hidden_dim), dtype=np.float32) for layer in range(num_layers)}

    model.eval()
    with torch.no_grad():
        for batch_start in tqdm(range(0, n, batch_size), desc="Extracting hidden states"):
            batch_end = min(batch_start + batch_size, n)
            batch_prompts = prompts[batch_start:batch_end]
            batch_targets = target_positions[batch_start:batch_end]
            bs = len(batch_prompts)

            encodings = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(model.device)

            outputs = model(**encodings, output_hidden_states=True)
            attn_mask = encodings["attention_mask"]
            seq_len = attn_mask.shape[1]
            seq_lengths = attn_mask.sum(dim=1)

            for b in range(bs):
                global_idx = batch_start + b
                unpadded_len = seq_lengths[b].item()
                pad_length = seq_len - unpadded_len
                pos = pad_length + batch_targets[b]
                pos = max(int(pad_length), min(pos, seq_len - 1))

                for layer in range(num_layers):
                    vec = outputs.hidden_states[layer][b, pos, :].float().cpu().numpy()
                    all_hidden[layer][global_idx] = vec

            del outputs, encodings
            torch.cuda.empty_cache()

    return all_hidden


def evaluate_probe(
    hidden_states: dict[int, np.ndarray],
    labels: np.ndarray,
    probe_weights: dict,
) -> dict[int, float]:
    """Evaluate the loc_answer_token DoM probe at each layer."""
    results = {}
    for layer in sorted(hidden_states.keys()):
        if layer not in probe_weights:
            continue
        layer_probes = probe_weights[layer]
        if "loc_answer_token" not in layer_probes or "direction" not in layer_probes["loc_answer_token"]:
            continue

        direction = np.array(probe_weights[layer]["loc_answer_token"]["direction"], dtype=np.float32)
        X = hidden_states[layer]
        scores = X @ direction

        try:
            auc = roc_auc_score(labels, scores)
        except ValueError:
            auc = float("nan")
        results[layer] = auc

    return results


def get_turn1_val_aucs(probe_weights: dict) -> dict[int, float]:
    aucs = {}
    for layer in probe_weights:
        if "loc_answer_token" in probe_weights[layer]:
            pw = probe_weights[layer]["loc_answer_token"]
            if "auc_val" in pw:
                aucs[layer] = pw["auc_val"]
    return aucs


def make_plot(
    turn2_aucs: dict[int, float],
    turn1_val_aucs: dict[int, float],
    output_path: str,
    label_mode: str,
):
    layers = sorted(turn2_aucs.keys())
    t2_vals = [turn2_aucs[l] for l in layers]
    t1_layers = sorted(turn1_val_aucs.keys())
    t1_vals = [turn1_val_aucs[l] for l in t1_layers]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(layers, t2_vals, "o-", label="Turn 2 (transfer)", color="tab:blue", markersize=3)
    ax.plot(t1_layers, t1_vals, "--", label="Turn 1 (val)", color="tab:orange", alpha=0.8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"loc_answer_token DoM Probe ({label_mode}): Turn 1 vs Turn 2 ({MODEL_ID})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DoM probe on Turn 2 with filtered labels")
    parser.add_argument(
        "--label-mode",
        choices=["maintained_only", "correct_both_only"],
        default=DEFAULT_LABEL_MODE,
        help="maintained_only: both correct vs both wrong (exclude flips). "
             "correct_both_only: both correct vs everything else.",
    )
    args = parser.parse_args()
    label_mode = args.label_mode
    output_plot = f"turn2_end_answer_auc_diffmeans_{label_mode}.png"

    print(f"Label mode: {label_mode}")

    print("Loading DoM probe weights...")
    probe_weights = torch.load(PROBE_WEIGHTS_PATH, map_location="cpu", weights_only=False)
    print(f"  Loaded weights for {len(probe_weights)} layers")

    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_second_turn_data(data, label_mode)

    if len(items) == 0:
        print("ERROR: No valid samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_correct = labels.sum()
    n_incorrect = len(labels) - n_correct
    print(f"\nClass balance:")
    print(f"  Correct (1):   {n_correct} ({n_correct / len(labels) * 100:.1f}%)")
    print(f"  Incorrect (0): {n_incorrect} ({n_incorrect / len(labels) * 100:.1f}%)")

    if n_correct < 10 or n_incorrect < 10:
        print("ERROR: Fewer than 10 samples in one class. Exiting.")
        sys.exit(1)

    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\nBuilding prompts...")
    prompts, target_positions, valid_indices = build_prompts_and_positions(items, tokenizer)
    labels = labels[valid_indices]
    n_correct = labels.sum()
    n_incorrect = len(labels) - n_correct
    print(f"Final samples: {len(prompts)} ({n_correct} correct, {n_incorrect} incorrect)")

    if n_correct < 10 or n_incorrect < 10:
        print("ERROR: Too few samples after truncation. Exiting.")
        sys.exit(1)

    print(f"\nLoading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()

    print("\nExtracting hidden states...")
    hidden_states = extract_hidden_states_at_positions(
        model, tokenizer, prompts, target_positions, INPUT_MAX_LENGTH, BATCH_SIZE
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\nEvaluating probes...")
    turn2_aucs = evaluate_probe(hidden_states, labels, probe_weights)
    turn1_val_aucs = get_turn1_val_aucs(probe_weights)

    print(f"\n{'Layer':>6} {'Turn2 AUC':>10} {'Turn1 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(turn2_aucs.keys()):
        t2 = turn2_aucs[layer]
        t1 = turn1_val_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {t2:>10.4f} {t1:>14.4f}")

    if turn2_aucs:
        best_layer = max(turn2_aucs, key=turn2_aucs.get)
        best_auc = turn2_aucs[best_layer]
        t1_at_best = turn1_val_aucs.get(best_layer, float("nan"))
        print(f"\nBest layer: {best_layer} (AUC = {best_auc:.4f}), Turn 1 val at same: {t1_at_best:.4f}")

    make_plot(turn2_aucs, turn1_val_aucs, output_plot, label_mode)
    print("\nDone.")


if __name__ == "__main__":
    main()
