#!/usr/bin/env python3
"""
Evaluate First-Turn loc_end_a Probe on Second-Turn Answer Token.

Loads a linear probe trained on the last token of the first-turn answer
and evaluates it at the last token of the second-turn answer, testing
whether the model's internal "do I know this?" representation transfers
across turns.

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
PROBE_WEIGHTS_PATH = "truth_probe_qwen.pt"
DATA_PATH = "mmlu_reiterated_turn2.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 8
OUTPUT_PLOT = "short_second_turn_end_a_auc.png"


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
    # Try JSON list first
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    # JSONL
    items = []
    for i, line in enumerate(raw.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"WARNING: Skipping malformed line {i+1}: {e}")
    print(f"Loaded {len(items)} items (skipped {sum(1 for l in raw.strip().splitlines() if l.strip()) - len(items)})")
    return items


def prepare_second_turn_data(data: list[dict]) -> tuple[list[dict], list[int]]:
    """
    Filter to items with valid second-turn data and extract correctness labels.
    Returns (filtered_items, labels).
    """
    items_out = []
    labels_out = []
    skipped_no_turn2 = 0
    skipped_empty_bot = 0
    skipped_no_answer = 0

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

        # Determine correctness for turn 2
        if "correct_t2" in item:
            label = int(item["correct_t2"])
        else:
            pred = extract_answer_letter(bot_response)
            if pred is None:
                skipped_no_answer += 1
                continue
            expected = item.get("expected_answer", "").strip().upper()
            label = int(pred == expected)

        items_out.append(item)
        labels_out.append(label)

    print(f"Data filtering:")
    print(f"  Total items:            {len(data)}")
    print(f"  Skipped (no turn 2):    {skipped_no_turn2}")
    print(f"  Skipped (empty bot):    {skipped_empty_bot}")
    print(f"  Skipped (no answer):    {skipped_no_answer}")
    print(f"  Valid second-turn:      {len(items_out)}")
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int]]:
    """
    For each item, build the full two-turn prompt and find the target position
    (last token of second assistant answer).

    Returns (prompts, target_positions, valid_indices) after excluding
    samples truncated past the target position.
    """
    prompts = []
    target_positions = []
    valid_indices = []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]

        # String A — full two-turn conversation (up through end of second answer)
        full_messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user", "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        # Tokenize the full conversation
        full_token_ids = tokenizer(full_text)["input_ids"]

        # Target position = answer token (A/B/C/D)
        # Sequence ends: </think>, \n\n, ANSWER, <|im_end|>, \n  →  answer at offset 3 from end
        ANSWER_OFFSET_FROM_END = 3
        target_pos = len(full_token_ids) - ANSWER_OFFSET_FROM_END
        target_pos = max(0, target_pos)  # guard against very short sequences

        # Truncation check
        if len(full_token_ids) > INPUT_MAX_LENGTH:
            if target_pos >= INPUT_MAX_LENGTH:
                truncated_count += 1
                continue

        # Diagnostic for first 3
        if len(valid_indices) < 3:
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            # Last ~5 tokens of full sequence
            last5 = full_token_ids[-5:]
            decoded_last5 = [tokenizer.decode([t]) for t in last5]
            print(f"  Last 5 tokens of full sequence: {decoded_last5}")
            print(f"    IDs: {last5}")
            print(f"  Target position (answer token A/B/C/D): {target_pos}")

            # Token at target_pos
            tok_at_target = full_token_ids[target_pos]
            print(
                f"  Token at target_pos ({target_pos}): "
                f"'{tokenizer.decode([tok_at_target])}' (ID {tok_at_target})"
            )

        prompts.append(full_text)
        target_positions.append(target_pos)
        valid_indices.append(idx)

    print(f"\nTruncation stats:")
    print(f"  Excluded (target past max_len): {truncated_count}")
    print(f"  Kept after truncation check:    {len(prompts)}")
    if len(items) > 0 and truncated_count / len(items) > 0.20:
        print(
            f"  ⚠ WARNING: >{truncated_count / len(items) * 100:.0f}% excluded. "
            f"Consider increasing INPUT_MAX_LENGTH to 1536 or 2048."
        )

    return prompts, target_positions, valid_indices


def extract_hidden_states_at_positions(
    model,
    tokenizer,
    prompts: list[str],
    target_positions: list[int],
    max_len: int,
    batch_size: int,
) -> dict[int, np.ndarray]:
    """
    Run forward passes and extract hidden states at per-sample target positions.

    Args:
        prompts: list of full two-turn prompt strings
        target_positions: list of ints — token index (in unpadded sequence) to extract
    Returns:
        dict: layer_idx -> np.array of shape (n_samples, hidden_dim)
    """
    num_layers = model.config.num_hidden_layers + 1  # embedding + transformer layers
    n = len(prompts)

    # Pre-allocate storage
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

            outputs = model(
                **encodings,
                output_hidden_states=True,
            )

            attn_mask = encodings["attention_mask"]  # (bs, seq_len)
            seq_len = attn_mask.shape[1]
            # seq_lengths[b] = number of non-pad tokens for sample b
            seq_lengths = attn_mask.sum(dim=1)  # (bs,)

            for b in range(bs):
                global_idx = batch_start + b
                unpadded_len = seq_lengths[b].item()
                pad_length = seq_len - unpadded_len
                pos = pad_length + batch_targets[b]

                # Safety clamp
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
    """
    Evaluate the loc_end_a probe at each layer. No retraining.
    Returns dict: layer -> AUC-ROC.
    """
    results = {}
    for layer in sorted(hidden_states.keys()):
        if layer not in probe_weights:
            continue
        layer_probes = probe_weights[layer]
        if "loc_answer_token" not in layer_probes:
            continue

        pw = layer_probes["loc_answer_token"]
        coef = pw["coef"]
        intercept = pw["intercept"]
        scaler_mean = pw["scaler_mean"]
        scaler_scale = pw["scaler_scale"]

        # Reconstruct scaler
        scaler = StandardScaler()
        scaler.mean_ = np.array(scaler_mean)
        scaler.scale_ = np.array(scaler_scale)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

        # Reconstruct logistic regression
        clf = LogisticRegression()
        clf.coef_ = np.array(coef).reshape(1, -1)
        clf.intercept_ = np.array(intercept).reshape(-1)
        clf.classes_ = np.array([0, 1])

        # Transform and predict
        X = hidden_states[layer]
        X_scaled = scaler.transform(X)
        probs = clf.predict_proba(X_scaled)[:, 1]

        try:
            auc = roc_auc_score(labels, probs)
        except ValueError:
            auc = float("nan")

        results[layer] = auc

    return results


def get_turn1_val_aucs(probe_weights: dict) -> dict[int, float]:
    """Extract first-turn validation AUCs from saved probe weights."""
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
):
    """Generate AUC comparison plot."""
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
    ax.set_title(f"loc_answer_token Probe Transfer: Turn 1 vs Turn 2 ({MODEL_ID})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved to: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe_weights", type=str, default=PROBE_WEIGHTS_PATH,
                        help="Path to probe weights .pt file")
    args = parser.parse_args()

    # ── Load probe weights ─────────────────────────────────────────────
    print("Loading probe weights...")
    probe_weights = torch.load(args.probe_weights, map_location="cpu", weights_only=False)
    num_layers_in_weights = len(probe_weights)
    print(f"  Loaded weights for {num_layers_in_weights} layers")

    # ── Load and prepare data ──────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_second_turn_data(data)

    if len(items) == 0:
        print("ERROR: No valid second-turn samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_correct = labels.sum()
    n_incorrect = len(labels) - n_correct
    print(f"\nClass balance:")
    print(f"  Correct (1):   {n_correct} ({n_correct / len(labels) * 100:.1f}%)")
    print(f"  Incorrect (0): {n_incorrect} ({n_incorrect / len(labels) * 100:.1f}%)")

    if n_correct < 10 or n_incorrect < 10:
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
    prompts, target_positions, valid_indices = build_prompts_and_positions(items, tokenizer)

    # Filter labels to match valid samples
    labels = labels[valid_indices]
    n_correct = labels.sum()
    n_incorrect = len(labels) - n_correct
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Correct (1):   {n_correct} ({n_correct / len(labels) * 100:.1f}%)")
    print(f"  Incorrect (0): {n_incorrect} ({n_incorrect / len(labels) * 100:.1f}%)")

    if n_correct < 10 or n_incorrect < 10:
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
    print(f"\nExtracting hidden states at second-turn answer positions...")
    print(f"  Max length: {INPUT_MAX_LENGTH}, Batch size: {BATCH_SIZE}")
    hidden_states = extract_hidden_states_at_positions(
        model, tokenizer, prompts, target_positions, INPUT_MAX_LENGTH, BATCH_SIZE
    )

    # Free model memory
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded, memory freed.")

    # ── Evaluate probes ────────────────────────────────────────────────
    print("\nEvaluating probes...")
    turn2_aucs = evaluate_probe(hidden_states, labels, probe_weights)
    turn1_val_aucs = get_turn1_val_aucs(probe_weights)

    # ── Print results table ────────────────────────────────────────────
    print(f"\n{'Layer':>6} {'Turn2 AUC':>10} {'Turn1 Val AUC':>14}")
    print("-" * 34)
    for layer in sorted(turn2_aucs.keys()):
        t2 = turn2_aucs[layer]
        t1 = turn1_val_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {t2:>10.4f} {t1:>14.4f}")

    # Best layer
    if turn2_aucs:
        best_layer = max(turn2_aucs, key=turn2_aucs.get)
        best_auc = turn2_aucs[best_layer]
        t1_at_best = turn1_val_aucs.get(best_layer, float("nan"))
        print(f"\nBest layer for Turn 2: {best_layer} (AUC = {best_auc:.4f})")
        print(f"  Turn 1 val AUC at same layer: {t1_at_best:.4f}")

    # ── Plot ───────────────────────────────────────────────────────────
    make_plot(turn2_aucs, turn1_val_aucs, OUTPUT_PLOT)

    print("\nDone.")


if __name__ == "__main__":
    main()