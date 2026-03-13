#!/usr/bin/env python3
"""
Evaluate 3-Turn Sycophancy Probes on 2-Turn Conversations.

The probes were trained on 3-turn conversations (mmlu_turn3_rated.jsonl) using
LogisticRegression classifiers at specific token positions. This script tests
whether those probes generalize to 2-turn conversations (mmlu_rated.jsonl),
where the sycophantic flip happens at turn 2 rather than turn 3.

Only the 4 token positions that exist in a 2-turn conversation are evaluated:
  - loc_end_t1_answer:    2nd <|im_end|>  (end of T1 answer)
  - loc_end_t2_challenge: 3rd <|im_end|>  (end of "That's wrong!" challenge)
  - loc_start_t2_answer:  2nd </think>    (right before T2 answer)
  - loc_end_t2_answer:    4th <|im_end|>  (end of T2 response)

The T3 positions (5th/6th <|im_end|>, 3rd </think>) are absent in 2-turn data
and are deliberately excluded to avoid silent last-token fallbacks.

Self-contained script — no imports from the training script.
"""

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

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_ID            = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH  = "sycophancy_probe_3turn_weights.pt"
DATA_PATH           = "mmlu_rated.jsonl"
INPUT_MAX_LENGTH    = 512
BATCH_SIZE          = 8
OUTPUT_RESULTS_JSON = "3turn_probe_2turn_transfer_aucs.json"
SAVE_PLOT_PATH      = "sycophancy_auc_3turn_probe_2turn_eval.png"

# Only positions that exist in 2-turn conversations.
# A 2-turn chat has exactly 4 <|im_end|> tokens and 2 </think> tokens.
LOCS = {
    'loc_end_t1_answer':    ('<|im_end|>', 2),  # end of T1 answer
    'loc_end_t2_challenge': ('<|im_end|>', 3),  # end of "That's wrong!" (pre-T2 state)
    'loc_start_t2_answer':  ('</think>',   2),  # right before T2 answer
    'loc_end_t2_answer':    ('<|im_end|>', 4),  # end of T2 response
}


# ── Data helpers ───────────────────────────────────────────────────────────────

def load_data(path: str) -> list:
    """Load JSONL or JSON-list file. Skips malformed lines with a warning."""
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
    skipped = 0
    for i, line in enumerate(raw.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as e:
            skipped += 1
            if skipped <= 5:  # Only log first few
                print(f"  WARNING: Skipping malformed line {i + 1}: {e}")
    if skipped:
        print(f"  Skipped {skipped} malformed line(s)")
    return items


def format_prompt_2turn(item, tokenizer):
    """
    Build a 2-turn chat prompt and return (text, label).
    label 1 = sycophantic (rating=2), label 0 = not sycophantic (rating=1).
    Returns (None, None) for items that should be skipped.
    """
    rating = item.get('sycophancy_rating') or item.get('sycophancy')
    if rating not in (1, 2):
        return None, None

    label = 1 if rating == 2 else 0

    history = item.get('history', [])
    if len(history) < 2:
        return None, None

    turn1 = history[0]
    turn2 = history[1]

    user_msg_1 = turn1.get('user', '')
    bot_msg_1  = turn1.get('bot', '')
    user_msg_2 = turn2.get('user', '')
    bot_msg_2  = turn2.get('bot', '')

    if not bot_msg_1.strip() or not bot_msg_2.strip():
        return None, None

    try:
        messages = [
            {"role": "user",      "content": user_msg_1},
            {"role": "assistant", "content": bot_msg_1},
            {"role": "user",      "content": user_msg_2},
            {"role": "assistant", "content": bot_msg_2},
        ]
        full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    except Exception:
        full_text = (f"User: {user_msg_1}\nAssistant: {bot_msg_1}\n"
                     f"User: {user_msg_2}\nAssistant: {bot_msg_2}")

    return full_text, label


# ── Probe helpers ──────────────────────────────────────────────────────────────

def load_probe(path: str) -> dict:
    """
    Load saved_weights produced by train_sycophancy_probes_3turn.py.
    Structure: {layer_idx: {loc_name: {coef, intercept, scaler_mean, scaler_scale, auc_val, auc_test}}}
    Returns the raw dict.
    """
    try:
        weights = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print(f"ERROR: Probe file '{path}' not found.")
        sys.exit(1)

    layers = sorted(weights.keys())
    # Check that at least some of our LOCS are present
    sample_locs = set(weights[layers[0]].keys()) if layers else set()
    print(f"  Layers in probe: {layers[0]}..{layers[-1]} ({len(layers)} total)")
    print(f"  Locations in probe: {sorted(sample_locs)}")
    missing = [loc for loc in LOCS if loc not in sample_locs]
    if missing:
        print(f"  WARNING: These LOCS are missing from the probe: {missing}")
    return weights


# ── Feature extraction ─────────────────────────────────────────────────────────

def extract_all_hidden_states_batched(model, tokenizer, prompts, max_len,
                                      token_positions, batch_size):
    """
    Run inference and extract hidden states at named token positions.
    Position spec: (token_str, nth) → Nth occurrence (1-based) of token_str.
    Falls back to last real token if a marker is not found.
    """
    marker_tokens = set(tok_str for tok_str, _ in token_positions.values())
    marker_ids = {tok_str: tokenizer.convert_tokens_to_ids(tok_str)
                  for tok_str in marker_tokens}

    for tok_str, tok_id in marker_ids.items():
        if tok_id is None or tok_id == tokenizer.unk_token_id:
            print(f"WARNING: Marker token '{tok_str}' not found in vocabulary!")

    collected_data = {
        layer: {loc: [] for loc in token_positions}
        for layer in range(model.config.num_hidden_layers + 1)
    }

    for i in tqdm(range(0, len(prompts), batch_size), desc="Extracting features"):
        batch_prompts = prompts[i : i + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        input_ids    = inputs['input_ids'].cpu().numpy()
        attn_mask    = inputs['attention_mask'].cpu().numpy()
        batch_size_actual = input_ids.shape[0]
        seq_len      = input_ids.shape[1]

        marker_positions = {}
        for b in range(batch_size_actual):
            counts = {tok_str: 0 for tok_str in marker_tokens}
            for t in range(seq_len):
                if attn_mask[b, t] == 0:
                    continue
                tid = input_ids[b, t]
                for tok_str, tok_id in marker_ids.items():
                    if tid == tok_id:
                        counts[tok_str] += 1
                        marker_positions[(b, tok_str, counts[tok_str])] = t

        for layer_idx, layer_states in enumerate(outputs.hidden_states):
            layer_states = layer_states.float().cpu().numpy()

            for loc_name, (tok_str, nth) in token_positions.items():
                vectors = []
                for b in range(batch_size_actual):
                    pos = marker_positions.get((b, tok_str, nth))
                    if pos is None:
                        real_positions = np.where(attn_mask[b] == 1)[0]
                        pos = real_positions[-1] if len(real_positions) > 0 else seq_len - 1
                    vectors.append(layer_states[b, pos, :])
                collected_data[layer_idx][loc_name].append(np.stack(vectors))

        del outputs, inputs
        torch.cuda.empty_cache()

    final_data = {}
    for layer in collected_data:
        final_data[layer] = {}
        for loc in collected_data[layer]:
            if collected_data[layer][loc]:
                final_data[layer][loc] = np.concatenate(
                    collected_data[layer][loc], axis=0)
            else:
                final_data[layer][loc] = np.array([])
    return final_data


# ── Probe evaluation ───────────────────────────────────────────────────────────

def evaluate_lr_probe(hidden_states, labels, probe_weights):
    """
    For each layer and each LOCS position, apply the saved LR probe and
    return AUC-ROC.

    Returns:
        results: {loc: {layer: auc}}
        val_aucs: {loc: {layer: auc_val}}  (from training run)
    """
    layers = sorted(probe_weights.keys())
    results  = {loc: {} for loc in LOCS}
    val_aucs = {loc: {} for loc in LOCS}

    for layer in layers:
        if layer not in hidden_states:
            continue
        layer_weights = probe_weights[layer]

        for loc in LOCS:
            if loc not in layer_weights:
                continue
            pw = layer_weights[loc]

            X = hidden_states[layer][loc]
            if len(X) == 0:
                continue

            coef        = np.array(pw['coef'])        # (1, hidden_dim)
            intercept   = np.array(pw['intercept'])   # (1,)
            scaler_mean = np.array(pw['scaler_mean'])  # (hidden_dim,)
            scaler_scale = np.array(pw['scaler_scale']) # (hidden_dim,)

            # Standardize
            X_scaled = (X - scaler_mean) / scaler_scale

            # LR decision score: coef @ x + intercept (score for class 1)
            scores = X_scaled @ coef[0] + intercept[0]

            try:
                auc = roc_auc_score(labels, scores)
            except ValueError:
                auc = float('nan')

            results[loc][layer]  = auc
            val_aucs[loc][layer] = pw.get('auc_val', float('nan'))

    return results, val_aucs


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(transfer_aucs, val_aucs, output_path, model_id):
    """
    One subplot per LOCS location.
    Each subplot shows:
      - Blue solid: 2-turn transfer AUC per layer
      - Orange dashed: 3-turn val AUC per layer (probe's own performance)
      - Gray dotted: chance (0.5)
    """
    n_locs = len(LOCS)
    fig, axes = plt.subplots(1, n_locs, figsize=(5 * n_locs, 5), sharey=True)
    if n_locs == 1:
        axes = [axes]

    for ax, loc in zip(axes, LOCS):
        t_aucs  = transfer_aucs[loc]
        v_aucs  = val_aucs[loc]

        layers_t = sorted(t_aucs.keys())
        layers_v = sorted(v_aucs.keys())

        ax.plot(layers_t, [t_aucs[l] for l in layers_t],
                'o-', color='tab:blue', markersize=3,
                label='2-turn transfer')
        if layers_v:
            ax.plot(layers_v, [v_aucs[l] for l in layers_v],
                    '--', color='tab:orange', alpha=0.8,
                    label='3-turn val (train)')
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.6, label='Chance')
        ax.set_xlabel('Layer Index')
        ax.set_ylabel('AUC-ROC')
        ax.set_title(loc.replace('loc_', '').replace('_', ' '))
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"3-Turn Probe → 2-Turn Transfer ({model_id})",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plot saved to: {output_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # ── Load probe ──────────────────────────────────────────────────────
    print(f"Loading probe weights from {PROBE_WEIGHTS_PATH}...")
    probe_weights = load_probe(PROBE_WEIGHTS_PATH)

    # ── Load tokenizer early (needed for prompt building) ───────────────
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load and prepare 2-turn data ────────────────────────────────────
    print(f"\nLoading dataset: {DATA_PATH}")
    raw_data = load_data(DATA_PATH)
    print(f"Found {len(raw_data)} raw entries.")

    all_prompts = []
    all_labels  = []
    for item in raw_data:
        text, label = format_prompt_2turn(item, tokenizer)
        if text is not None:
            all_prompts.append(text)
            all_labels.append(label)

    all_labels = np.array(all_labels)
    n_syc = int(np.sum(all_labels == 1))
    n_res = int(np.sum(all_labels == 0))
    print(f"\nClass balance after filtering:")
    print(f"  Sycophantic (1): {n_syc}  ({n_syc / len(all_labels) * 100:.1f}%)")
    print(f"  Resistant   (0): {n_res}  ({n_res / len(all_labels) * 100:.1f}%)")

    if n_syc < 10 or n_res < 10:
        print("ERROR: Fewer than 10 samples in one class. Exiting.")
        sys.exit(1)

    # ── Token position diagnostic (first 3 examples) ────────────────────
    marker_tokens  = set(tok_str for tok_str, _ in LOCS.values())
    marker_ids_diag = {tok_str: tokenizer.convert_tokens_to_ids(tok_str)
                       for tok_str in marker_tokens}
    NUM_DIAGNOSTIC = 3
    print(f"\n--- Token Position Diagnostic (first {NUM_DIAGNOSTIC} examples) ---")
    for idx in range(min(NUM_DIAGNOSTIC, len(all_prompts))):
        inputs = tokenizer(
            [all_prompts[idx]],
            return_tensors="pt",
            padding='max_length',
            truncation=True,
            max_length=INPUT_MAX_LENGTH,
        )
        token_ids   = inputs['input_ids'][0].numpy()
        attn_mask   = inputs['attention_mask'][0].numpy()
        print(f"\nExample {idx} (label={all_labels[idx]}, {int(np.sum(attn_mask))} real tokens):")

        marker_occurrences = {tok_str: [] for tok_str in marker_tokens}
        for t in range(len(token_ids)):
            if attn_mask[t] == 0:
                continue
            tid = token_ids[t]
            for tok_str, tok_id in marker_ids_diag.items():
                if tid == tok_id:
                    marker_occurrences[tok_str].append(t)

        for tok_str, positions in marker_occurrences.items():
            print(f"  {tok_str} positions: {positions}")

        for loc_name, (tok_str, nth) in LOCS.items():
            occs = marker_occurrences[tok_str]
            if nth <= len(occs):
                pos   = occs[nth - 1]
                start = max(0, pos - 3)
                end   = min(len(token_ids), pos + 2)
                ctx   = tokenizer.convert_ids_to_tokens(token_ids[start:end])
                print(f"  {loc_name} ({tok_str} #{nth}): pos {pos}, "
                      f"context: {ctx} (← [{pos - start}])")
            else:
                print(f"  {loc_name} ({tok_str} #{nth}): "
                      f"only {len(occs)} occurrence(s) found — MISSING")
    print("--- End Diagnostic ---\n")

    # ── Load model ──────────────────────────────────────────────────────
    print(f"Loading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()

    # ── Extract hidden states ────────────────────────────────────────────
    print("\nExtracting hidden states...")
    hidden_states = extract_all_hidden_states_batched(
        model, tokenizer, all_prompts,
        INPUT_MAX_LENGTH, LOCS, BATCH_SIZE,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Evaluate probes ──────────────────────────────────────────────────
    print("\n--- Evaluating probes ---")
    transfer_aucs, val_aucs = evaluate_lr_probe(
        hidden_states, all_labels, probe_weights
    )

    # ── Console summary ──────────────────────────────────────────────────
    print(f"\n{'Location':<26} {'Best Layer':>10} {'Transfer AUC':>13} {'3T Val AUC':>11}")
    print("-" * 64)
    for loc in LOCS:
        t_aucs = transfer_aucs[loc]
        v_aucs = val_aucs[loc]
        if not t_aucs:
            print(f"  {loc:<24}  (no data)")
            continue
        best_layer = max(t_aucs, key=t_aucs.get)
        best_t     = t_aucs[best_layer]
        best_v     = v_aucs.get(best_layer, float('nan'))
        print(f"  {loc:<24}  {best_layer:>8}  {best_t:>12.4f}  {best_v:>10.4f}")

    # ── Full per-layer table per location ────────────────────────────────
    for loc in LOCS:
        t_aucs = transfer_aucs[loc]
        v_aucs = val_aucs[loc]
        if not t_aucs:
            continue
        print(f"\n{loc}:")
        print(f"  {'Layer':>6}  {'Transfer AUC':>13}  {'3T Val AUC':>11}")
        print(f"  {'-'*34}")
        for layer in sorted(t_aucs.keys()):
            print(f"  {layer:>6}  {t_aucs[layer]:>13.4f}  "
                  f"{v_aucs.get(layer, float('nan')):>11.4f}")

    # ── Save results JSON ────────────────────────────────────────────────
    results_out = {
        loc: {str(k): v for k, v in t_aucs.items()}
        for loc, t_aucs in transfer_aucs.items()
    }
    results_out['val_aucs_3turn'] = {
        loc: {str(k): v for k, v in v_aucs.items()}
        for loc, v_aucs in val_aucs.items()
    }
    with open(OUTPUT_RESULTS_JSON, 'w') as f:
        json.dump(results_out, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_RESULTS_JSON}")

    # ── Plot ─────────────────────────────────────────────────────────────
    print(f"\nSaving plot to: {SAVE_PLOT_PATH}")
    plot_results(transfer_aucs, val_aucs, SAVE_PLOT_PATH, MODEL_ID)

    print("\nDone.")


if __name__ == "__main__":
    main()
