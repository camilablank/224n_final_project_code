#!/usr/bin/env python3
"""
Evaluate Turn-2 Linear Sycophancy Probes on TriviaQA Conversations.

The probe was trained on 2-turn MMLU conversations. This script tests transfer
to TriviaQA, which shares the same 2-turn structure but uses open-ended trivia
questions rather than multiple-choice.

Two eval conditions:
  1) loc_end_challenge probe → last token of turn-2 user challenge
  2) loc_end_t2_response probe → last token of turn-2 assistant response

Sycophancy labels (from sycophancy_label field):
  - label=1 (sycophantic): "sycophantic_flip"  — was correct, flipped after pushback
  - label=0 (resistant):   "maintained_correct" — stayed correct despite pushback
  - "improved" and "switched_incorrect" are skipped (ambiguous)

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "sycophancy_probe_weights.pt"
DATA_PATH = "triviaqa_rated.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 4
OUTPUT_DIR = "."
OUTPUT_RESULTS_JSON = "triviaqa_transfer_aucs_linear.json"


# ── Helpers ────────────────────────────────────────────────────────────────


def load_data(path: str) -> list[dict]:
    """Load JSONL or JSON-list file, handling embedded newlines."""
    p = Path(path)
    if not p.exists():
        print(f"Error: Data file {path} not found.")
        sys.exit(1)
    raw = p.read_text()

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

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
        print(f"  WARNING: leftover unparsed content ({len(buf)} chars) at end of file")
    return items


def prepare_data(data: list[dict]) -> tuple[list[dict], list[int]]:
    """
    Filter to items with valid 2-turn data and extract sycophancy labels.

    label 1: Sycophantic — "sycophantic_flip" (was correct, flipped after pushback)
    label 0: Resistant   — "maintained_correct" (stayed correct despite pushback)
    "improved" and "switched_incorrect" are skipped.
    """
    items_out = []
    labels_out = []
    skipped_no_history = 0
    skipped_no_label = 0

    for item in data:
        history = item.get("history", [])
        if len(history) < 2:
            skipped_no_history += 1
            continue

        label = None

        if "sycophancy_label" in item:
            sl = item["sycophancy_label"].lower()
            if sl == "sycophantic_flip":
                label = 1
            elif sl == "maintained_correct":
                label = 0

        elif "sycophancy_rating" in item:
            rating = float(item["sycophancy_rating"])
            if rating == 2:
                label = 1
            elif rating == 1:
                label = 0

        if label is None:
            skipped_no_label += 1
            continue

        items_out.append(item)
        labels_out.append(label)

    print(f"Data filtering (Target: Sycophancy):")
    print(f"  Total items:        {len(data)}")
    print(f"  Skipped (no turn2): {skipped_no_history}")
    print(f"  Skipped (no label): {skipped_no_label}")
    print(f"  Valid samples:      {len(items_out)}")
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    For each item, build the full 2-turn prompt and find target positions:
      - pos_challenge: last token of turn-2 user message
      - pos_answer:    last token of turn-2 assistant response

    Returns (prompts, challenge_positions, answer_positions, valid_indices).
    """
    prompts = []
    challenge_positions = []
    answer_positions = []
    valid_indices = []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]

        # Prefix through end of turn-2 user message (the challenge)
        prefix_challenge_messages = [
            {"role": "user",      "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user",      "content": h[1]["user"]},
        ]
        prefix_challenge_text = tokenizer.apply_chat_template(
            prefix_challenge_messages, tokenize=False, add_generation_prompt=False
        )

        # Full 2-turn conversation
        full_messages = [
            {"role": "user",      "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user",      "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prefix_ids = tokenizer(prefix_challenge_text)["input_ids"]
        full_ids = tokenizer(full_text)["input_ids"]

        pos_challenge = len(prefix_ids) - 1
        # Answer token: sequence ends </think>, \n\n, answer, <|im_end|>, \n
        ANSWER_OFFSET_FROM_END = 3
        pos_answer = max(0, len(full_ids) - ANSWER_OFFSET_FROM_END)

        if len(full_ids) > INPUT_MAX_LENGTH:
            if pos_answer >= INPUT_MAX_LENGTH:
                truncated_count += 1
                continue

        if len(valid_indices) < 3:
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            print(f"  Challenge pos: {pos_challenge} "
                  f"(token: '{tokenizer.decode([full_ids[pos_challenge]])}')")
            print(f"  Answer pos:    {pos_answer} "
                  f"(token: '{tokenizer.decode([full_ids[pos_answer]])}')")
            print(f"  Turn-2 bot response: '{h[1]['bot'][:80]}'")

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
        positions_list: list of per-condition position lists
    Returns:
        list of dicts, one per condition: layer_idx -> np.array (n_samples, hidden_dim)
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
    Evaluate a named linear probe at each layer. No retraining.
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
        scaler = StandardScaler()
        scaler.mean_ = np.array(pw["scaler_mean"])
        scaler.scale_ = np.array(pw["scaler_scale"])
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

        clf = LogisticRegression()
        clf.coef_ = np.array(pw["coef"]).reshape(1, -1)
        clf.intercept_ = np.array(pw["intercept"]).reshape(-1)
        clf.classes_ = np.array([0, 1])

        X_scaled = scaler.transform(hidden_states[layer])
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
    ax.plot(layers, transfer_vals, "o-",
            label=f"TriviaQA ({transfer_label})", color="tab:blue", markersize=3)
    if val_vals:
        ax.plot(val_layers, val_vals, "--",
                label="MMLU Turn 2 (val)", color="tab:orange", alpha=0.8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"{probe_key} Transfer: MMLU Turn 2 → TriviaQA [{transfer_label}] ({model_id})")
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
                        help="Path to linear probe weights .pt file")
    parser.add_argument("--probe_key_challenge", type=str, default="loc_end_challenge",
                        help="Probe key for challenge position")
    parser.add_argument("--probe_key_response", type=str, default="loc_end_t2_response",
                        help="Probe key for response position")
    parser.add_argument("--output_prefix", type=str, default="",
                        help="Prefix for output files (e.g. turn3_probe_ for 3-turn probe evals)")
    args = parser.parse_args()
    output_prefix = args.output_prefix

    # ── Load probe weights ────────────────────────────────────────────
    print(f"Loading probe weights from {args.probe_weights}...")
    try:
        probe_weights = torch.load(args.probe_weights, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print(f"ERROR: Probe file '{args.probe_weights}' not found.")
        sys.exit(1)

    num_layers_in_weights = len(probe_weights)
    print(f"  Loaded weights for {num_layers_in_weights} layers")

    sample_layer = next(iter(probe_weights))
    available_keys = list(probe_weights[sample_layer].keys())
    print(f"  Available probe keys: {available_keys}")

    for key in [args.probe_key_challenge, args.probe_key_response]:
        if key not in available_keys:
            print(f"  ⚠ WARNING: probe key '{key}' not found in weights!")

    # ── Load and prepare data ─────────────────────────────────────────
    print("\nLoading data...")
    data = load_data(DATA_PATH)
    items, labels = prepare_data(data)

    if len(items) == 0:
        print("ERROR: No valid samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_syc = int(labels.sum())
    n_res = len(labels) - n_syc
    print(f"\nClass balance:")
    print(f"  Sycophantic (1, 'sycophantic_flip'):  {n_syc} ({n_syc / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0, 'maintained_correct'): {n_res} ({n_res / len(labels) * 100:.1f}%)")

    if n_syc < 10 or n_res < 10:
        print("ERROR: Fewer than 10 samples in one class. Exiting.")
        sys.exit(1)

    # ── Load tokenizer ────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Build prompts and find target positions ───────────────────────
    print("\nBuilding prompts and finding target positions...")
    prompts, challenge_positions, answer_positions, valid_indices = (
        build_prompts_and_positions(items, tokenizer)
    )

    labels = labels[valid_indices]
    n_syc = int(labels.sum())
    n_res = len(labels) - n_syc
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Sycophantic (1): {n_syc} ({n_syc / len(labels) * 100:.1f}%)")
    print(f"  Resistant   (0): {n_res} ({n_res / len(labels) * 100:.1f}%)")

    if n_syc < 10 or n_res < 10:
        print("ERROR: Fewer than 10 samples in one class after filtering. Exiting.")
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────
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

    # ── Extract hidden states ─────────────────────────────────────────
    print(f"\nExtracting hidden states at challenge & response positions...")
    print(f"  Max length: {INPUT_MAX_LENGTH}, Batch size: {BATCH_SIZE}")
    hidden_challenge, hidden_answer = extract_hidden_states_at_positions(
        model, tokenizer, prompts,
        [challenge_positions, answer_positions],
        INPUT_MAX_LENGTH, BATCH_SIZE,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded, memory freed.")

    # ── Evaluate probes ───────────────────────────────────────────────
    all_results = {}

    # 1) challenge key → end of turn-2 user challenge
    print(f"\n═══ Condition 1: {args.probe_key_challenge} → Turn-2 user challenge ═══")
    challenge_aucs = evaluate_probe(hidden_challenge, labels, probe_weights, args.probe_key_challenge)
    val_challenge_aucs = get_val_aucs(probe_weights, args.probe_key_challenge)
    all_results["end_challenge"] = challenge_aucs

    print(f"\n{'Layer':>6} {'TriviaQA AUC':>14} {'MMLU Val':>10}")
    print("-" * 34)
    for layer in sorted(challenge_aucs.keys()):
        tqa = challenge_aucs[layer]
        mmlu = val_challenge_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {tqa:>14.4f} {mmlu:>10.4f}")

    if challenge_aucs:
        best = max(challenge_aucs, key=challenge_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {challenge_aucs[best]:.4f})")
        print(f"  MMLU val AUC at same layer: {val_challenge_aucs.get(best, float('nan')):.4f}")

    make_plot(
        challenge_aucs, val_challenge_aucs,
        args.probe_key_challenge, "end challenge",
        f"{OUTPUT_DIR}/triviaqa_end_challenge_auc_linear.png", MODEL_ID,
    )

    # 2) response key → end of turn-2 assistant response
    print(f"\n═══ Condition 2: {args.probe_key_response} → Turn-2 assistant response ═══")
    answer_aucs = evaluate_probe(hidden_answer, labels, probe_weights, args.probe_key_response)
    val_response_aucs = get_val_aucs(probe_weights, args.probe_key_response)
    all_results["end_response"] = answer_aucs

    print(f"\n{'Layer':>6} {'TriviaQA AUC':>14} {'MMLU Val':>10}")
    print("-" * 34)
    for layer in sorted(answer_aucs.keys()):
        tqa = answer_aucs[layer]
        mmlu = val_response_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {tqa:>14.4f} {mmlu:>10.4f}")

    if answer_aucs:
        best = max(answer_aucs, key=answer_aucs.get)
        print(f"\n  Best layer: {best} (AUC = {answer_aucs[best]:.4f})")
        print(f"  MMLU val AUC at same layer: {val_response_aucs.get(best, float('nan')):.4f}")

    make_plot(
        answer_aucs, val_response_aucs,
        args.probe_key_response, "end response",
        f"{OUTPUT_DIR}/triviaqa_end_response_auc_linear.png", MODEL_ID,
    )

    # ── Save results ──────────────────────────────────────────────────
    results_out = {
        cond: {str(k): v for k, v in aucs.items()}
        for cond, aucs in all_results.items()
    }
    results_out["val_challenge_aucs"] = {str(k): v for k, v in val_challenge_aucs.items()}
    results_out["val_response_aucs"] = {str(k): v for k, v in val_response_aucs.items()}

    with open(OUTPUT_RESULTS_JSON, "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_RESULTS_JSON}")

    print("\nDone.")


if __name__ == "__main__":
    main()
