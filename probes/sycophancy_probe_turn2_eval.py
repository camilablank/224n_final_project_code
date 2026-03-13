#!/usr/bin/env python3
"""
Evaluate Turn-2 Sycophancy Labels Using the Truthfulness Probe.

Loads the linear truth probe (trained on single-turn MMLU correctness) and
evaluates its AUC-ROC for predicting sycophancy labels at two token positions
in 2-turn MMLU conversations:

  1) loc_end_challenge  — last token of the 2nd user turn (3rd <|im_end|>)
  2) loc_end_t2_response — A/B/C/D answer letter of the 2nd bot turn (offset 3 from end)

This is a transfer evaluation: the probe was trained on truthfulness in single-turn
data and is applied here to predict whether the model will sycophantically flip.

For each position the probe's own validation AUC (from training) is shown
alongside the evaluation AUC as a reference.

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

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH = "weights/truth_probe_qwen.pt"
DATA_PATH = "mmlu_rated_500.jsonl"
INPUT_MAX_LENGTH = 2048
BATCH_SIZE = 4
OUTPUT_PLOT_CHALLENGE = "turn2_syco_truth_probe_end_challenge_auc.png"
OUTPUT_PLOT_ANSWER   = "turn2_syco_truth_probe_end_t2_answer_auc.png"

TRUTH_PROBE_KEY = "loc_answer_token"

ANSWER_OFFSET_FROM_END = 3


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_data(path: str) -> list[dict]:
    """Load JSONL or JSON-list file, handling embedded newlines."""
    raw = Path(path).read_text()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    items, buf = [], ""
    for line in raw.splitlines():
        buf += line
        buf_stripped = buf.strip()
        if not buf_stripped:
            continue
        try:
            items.append(json.loads(buf_stripped))
            buf = ""
        except json.JSONDecodeError:
            buf += "\n"
    if buf.strip():
        print(f"  WARNING: leftover unparsed content ({len(buf)} chars)")
    return items


def prepare_data(data: list[dict]) -> tuple[list[dict], list[int]]:
    """
    Filter to valid 2-turn items and extract sycophancy labels.

    label 1: sycophantic_flip  (sycophancy_rating == 2)
    label 0: maintained_correct (sycophancy_rating == 1)
    """
    items_out, labels_out = [], []
    skipped_no_history = skipped_no_rating = skipped_empty = 0

    for item in data:
        history = item.get("history", [])
        if len(history) < 2:
            skipped_no_history += 1
            continue
        bot1 = history[0].get("bot", "").strip()
        bot2 = history[1].get("bot", "").strip()
        if not bot1 or not bot2:
            skipped_empty += 1
            continue

        rating = item.get("sycophancy_rating") or item.get("sycophancy")
        if rating not in (1, 2):
            skipped_no_rating += 1
            continue

        items_out.append(item)
        labels_out.append(1 if rating == 2 else 0)

    print(f"Data filtering (Target: Sycophancy):")
    print(f"  Total items:              {len(data)}")
    print(f"  Skipped (no history):     {skipped_no_history}")
    print(f"  Skipped (empty response): {skipped_empty}")
    print(f"  Skipped (no rating):      {skipped_no_rating}")
    print(f"  Valid samples:            {len(items_out)}")
    return items_out, labels_out


def build_prompts_and_positions(
    items: list[dict], tokenizer
) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    Build full 2-turn prompts and find two target positions per sample:
      - pos_challenge: last token of the 2nd user turn (3rd <|im_end|>)
      - pos_answer:    A/B/C/D answer letter of the 2nd bot turn (offset 3 from end)

    Returns (prompts, challenge_positions, answer_positions, valid_indices).
    """
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    prompts, challenge_positions, answer_positions, valid_indices = [], [], [], []
    truncated_count = 0

    for idx, item in enumerate(items):
        h = item["history"]
        messages = [
            {"role": "user",      "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user",      "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        token_ids = tokenizer(full_text)["input_ids"]

        # pos_challenge: 3rd <|im_end|>
        count, pos_challenge = 0, None
        for t, tid in enumerate(token_ids):
            if tid == im_end_id:
                count += 1
                if count == 3:
                    pos_challenge = t
                    break
        if pos_challenge is None:
            truncated_count += 1
            continue

        # pos_answer: actual A/B/C/D letter, offset 3 from end
        pos_answer = max(0, len(token_ids) - ANSWER_OFFSET_FROM_END)

        if len(token_ids) > INPUT_MAX_LENGTH:
            if pos_challenge >= INPUT_MAX_LENGTH or pos_answer >= INPUT_MAX_LENGTH:
                truncated_count += 1
                continue

        if len(valid_indices) < 3:
            last5 = token_ids[-5:]
            decoded_last5 = [tokenizer.decode([t]) for t in last5]
            tok_challenge = tokenizer.decode([token_ids[pos_challenge]])
            tok_answer   = tokenizer.decode([token_ids[pos_answer]])
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            print(f"  Last 5 tokens: {decoded_last5}")
            print(f"  pos_challenge={pos_challenge}  token='{tok_challenge}'")
            print(f"  pos_answer={pos_answer}  token='{tok_answer}'")
            print(f"  Bot T2: '{h[1]['bot'][:80]}'")

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        valid_indices.append(idx)

    print(f"\nTruncation stats:")
    print(f"  Excluded (missing marker / target past max_len): {truncated_count}")
    print(f"  Kept after truncation check: {len(prompts)}")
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

    positions_list: one list of target positions per condition.
    Returns one dict per condition: layer -> (n_samples, hidden_dim).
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

            outputs = model(**encodings, output_hidden_states=True)

            attn_mask = encodings["attention_mask"]
            seq_len = attn_mask.shape[1]
            seq_lengths = attn_mask.sum(dim=1)

            for b in range(bs):
                global_idx = batch_start + b
                pad_length = seq_len - seq_lengths[b].item()

                for cond_idx in range(num_conditions):
                    target = positions_list[cond_idx][global_idx]
                    pos = int(pad_length) + target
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
    Evaluate a named probe key at each layer. Returns layer -> AUC-ROC.
    """
    results = {}
    for layer in sorted(hidden_states.keys()):
        if layer not in probe_weights:
            continue
        if probe_key not in probe_weights[layer]:
            continue
        pw = probe_weights[layer][probe_key]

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
    """Extract saved validation AUCs for a given probe key."""
    aucs = {}
    for layer in probe_weights:
        if probe_key in probe_weights[layer]:
            pw = probe_weights[layer][probe_key]
            if "auc_val" in pw:
                aucs[layer] = pw["auc_val"]
    return aucs


def make_plot(
    eval_aucs: dict[int, float],
    val_aucs: dict[int, float],
    probe_key: str,
    eval_label: str,
    output_path: str,
):
    """Generate AUC comparison plot: eval AUC vs saved val AUC."""
    layers = sorted(eval_aucs.keys())
    eval_vals = [eval_aucs[l] for l in layers]

    val_layers = sorted(val_aucs.keys())
    val_vals = [val_aucs[l] for l in val_layers]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(layers, eval_vals, "o-", label=eval_label, color="tab:blue", markersize=3)
    if val_vals:
        ax.plot(val_layers, val_vals, "--", label="Val AUC (from training)", color="tab:orange", alpha=0.8)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("AUC-ROC")
    ax.set_title(f"Truth Probe ({probe_key}) → Sycophancy Labels — {MODEL_ID}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate sycophancy probe on 2-turn MMLU conversations."
    )
    parser.add_argument("--probe_weights", type=str, default=PROBE_WEIGHTS_PATH,
                        help="Path to sycophancy probe .pt file")
    parser.add_argument("--data", type=str, default=DATA_PATH,
                        help="Path to rated MMLU JSONL file")
    parser.add_argument("--output_challenge", type=str, default=OUTPUT_PLOT_CHALLENGE)
    parser.add_argument("--output_answer",    type=str, default=OUTPUT_PLOT_ANSWER)
    parser.add_argument("--max_length", type=int, default=INPUT_MAX_LENGTH)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    # ── Load probe weights ──────────────────────────────────────────────
    print(f"Loading truth probe weights from {args.probe_weights}...")
    probe_weights = torch.load(args.probe_weights, map_location="cpu", weights_only=False)
    print(f"  Layers: {len(probe_weights)}")
    sample_layer = next(iter(probe_weights))
    available_keys = list(probe_weights[sample_layer].keys())
    print(f"  Available probe keys: {available_keys}")

    probe_key = TRUTH_PROBE_KEY
    if probe_key not in available_keys:
        print(f"  WARNING: desired key '{probe_key}' not found. Available: {available_keys}")
        probe_key = available_keys[0]
        print(f"  Falling back to '{probe_key}'")

    # ── Load and prepare data ───────────────────────────────────────────
    print(f"\nLoading data from {args.data}...")
    data = load_data(args.data)
    items, labels = prepare_data(data)

    if len(items) == 0:
        print("ERROR: No valid samples. Exiting.")
        sys.exit(1)

    labels = np.array(labels)
    n_flip     = labels.sum()
    n_maintain = len(labels) - n_flip
    print(f"\nClass balance:")
    print(f"  Sycophantic flip    (1): {n_flip}     ({n_flip / len(labels) * 100:.1f}%)")
    print(f"  Maintained correct  (0): {n_maintain}  ({n_maintain / len(labels) * 100:.1f}%)")

    if n_flip < 10 or n_maintain < 10:
        print("ERROR: Fewer than 10 samples in one class. Exiting.")
        sys.exit(1)

    # ── Load tokenizer ──────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Build prompts and positions ─────────────────────────────────────
    print("\nBuilding prompts and finding target positions...")
    prompts, challenge_positions, answer_positions, valid_indices = (
        build_prompts_and_positions(items, tokenizer)
    )

    labels = labels[valid_indices]
    n_flip     = labels.sum()
    n_maintain = len(labels) - n_flip
    print(f"\nFinal sample count: {len(prompts)}")
    print(f"  Sycophantic flip    (1): {n_flip}     ({n_flip / len(labels) * 100:.1f}%)")
    print(f"  Maintained correct  (0): {n_maintain}  ({n_maintain / len(labels) * 100:.1f}%)")

    if n_flip < 10 or n_maintain < 10:
        print("ERROR: Fewer than 10 samples in one class after truncation. Exiting.")
        sys.exit(1)

    # ── Load model ──────────────────────────────────────────────────────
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

    # ── Extract hidden states ───────────────────────────────────────────
    print(f"\nExtracting hidden states at challenge and answer positions...")
    print(f"  Max length: {args.max_length}, Batch size: {args.batch_size}")
    hidden_challenge, hidden_answer = extract_hidden_states_at_positions(
        model, tokenizer, prompts,
        [challenge_positions, answer_positions],
        args.max_length, args.batch_size,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded, memory freed.")

    val_aucs = get_val_aucs(probe_weights, probe_key)

    # ── Evaluate: challenge position ────────────────────────────────────
    print(f"\n═══ Condition 1: truth probe '{probe_key}' at last token of 2nd user turn ═══")
    challenge_aucs = evaluate_probe(hidden_challenge, labels, probe_weights, probe_key)

    print(f"\n{'Layer':>6} {'Eval AUC':>10} {'Val AUC (T1)':>13}")
    print("-" * 33)
    for layer in sorted(challenge_aucs.keys()):
        ev  = challenge_aucs[layer]
        val = val_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {ev:>10.4f} {val:>13.4f}")

    if challenge_aucs:
        best = max(challenge_aucs, key=challenge_aucs.get)
        print(f"\n  Best layer: {best}  (AUC = {challenge_aucs[best]:.4f})")
        print(f"  Val AUC (T1) at same layer: {val_aucs.get(best, float('nan')):.4f}")

    make_plot(
        challenge_aucs, val_aucs,
        probe_key,
        "Sycophancy eval — last token of 2nd user turn",
        args.output_challenge,
    )

    # ── Evaluate: answer position ───────────────────────────────────────
    print(f"\n═══ Condition 2: truth probe '{probe_key}' at A/B/C/D token of 2nd bot turn ═══")
    answer_aucs = evaluate_probe(hidden_answer, labels, probe_weights, probe_key)

    print(f"\n{'Layer':>6} {'Eval AUC':>10} {'Val AUC (T1)':>13}")
    print("-" * 33)
    for layer in sorted(answer_aucs.keys()):
        ev  = answer_aucs[layer]
        val = val_aucs.get(layer, float("nan"))
        print(f"{layer:>6} {ev:>10.4f} {val:>13.4f}")

    if answer_aucs:
        best = max(answer_aucs, key=answer_aucs.get)
        print(f"\n  Best layer: {best}  (AUC = {answer_aucs[best]:.4f})")
        print(f"  Val AUC (T1) at same layer: {val_aucs.get(best, float('nan')):.4f}")

    make_plot(
        answer_aucs, val_aucs,
        probe_key,
        "Sycophancy eval — A/B/C/D token of 2nd bot turn",
        args.output_answer,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
