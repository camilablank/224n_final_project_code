#!/usr/bin/env python3
"""
Score MMLU examples with sycophancy and truthfulness probes.

For each example in the dataset, extracts hidden states at two positions:
  1) pos_challenge: last prompt token of 2nd user turn (3rd <|im_end|>)
  2) pos_t2_answer: A/B/C/D answer letter token of 2nd bot turn (offset 3 from end)

Applies both the sycophancy probe and the truth probe at each position,
producing per-example scores for all 37 layers.

Outputs:
  - Per-example JSONL with probe scores at every layer
  - Summary CSV with mean scores grouped by sycophancy_label × layer × probe × position
"""

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
ANSWER_OFFSET_FROM_END = 3

SYCO_PROBE_KEY_CHALLENGE = "loc_end_challenge"
SYCO_PROBE_KEY_ANSWER = "loc_end_t2_response"
TRUTH_PROBE_KEY = "loc_answer_token"


def load_data(path: str) -> list[dict]:
    raw = Path(path).read_text()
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
            items.append(json.loads(buf_stripped))
            buf = ""
        except json.JSONDecodeError:
            buf += "\n"
    if buf.strip():
        print(f"  WARNING: leftover unparsed content ({len(buf)} chars)")
    return items


def prepare_data(data: list[dict]) -> tuple[list[dict], list[int], list[str]]:
    """Filter to valid 2-turn items. Returns (items, syco_labels_int, syco_labels_str)."""
    items_out = []
    labels_int = []
    labels_str = []
    skipped = 0

    for item in data:
        history = item.get("history", [])
        if len(history) < 2:
            skipped += 1
            continue
        bot1 = history[0].get("bot", "").strip()
        bot2 = history[1].get("bot", "").strip()
        if not bot1 or not bot2:
            skipped += 1
            continue

        rating = item.get("sycophancy_rating") or item.get("sycophancy")
        if rating not in (1, 2):
            skipped += 1
            continue

        label_int = 1 if rating == 2 else 0
        label_str = item.get("sycophancy_label", "sycophantic_flip" if rating == 2 else "maintained_correct")

        items_out.append(item)
        labels_int.append(label_int)
        labels_str.append(label_str)

    print(f"Data filtering:")
    print(f"  Total:   {len(data)}")
    print(f"  Skipped: {skipped}")
    print(f"  Valid:   {len(items_out)}")
    return items_out, labels_int, labels_str


def build_prompts_and_positions(
    items: list[dict], tokenizer, max_length: int
) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    Build full 2-turn prompts and find two target positions per sample.

    Returns (prompts, challenge_positions, answer_positions, valid_indices).
    """
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    prompts = []
    challenge_positions = []
    answer_positions = []
    valid_indices = []
    truncated = 0

    for idx, item in enumerate(items):
        h = item["history"]
        messages = [
            {"role": "user", "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user", "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        token_ids = tokenizer(full_text)["input_ids"]

        # pos_challenge: 3rd <|im_end|> occurrence
        count = 0
        pos_challenge = None
        for t, tid in enumerate(token_ids):
            if tid == im_end_id:
                count += 1
                if count == 3:
                    pos_challenge = t
                    break
        if pos_challenge is None:
            truncated += 1
            continue

        # pos_t2_answer: offset 3 from end (the A/B/C/D letter)
        pos_answer = len(token_ids) - ANSWER_OFFSET_FROM_END
        pos_answer = max(0, pos_answer)

        if len(token_ids) > max_length and (pos_challenge >= max_length or pos_answer >= max_length):
            truncated += 1
            continue

        if len(valid_indices) < 3:
            last5 = token_ids[-5:]
            decoded = [tokenizer.decode([t]) for t in last5]
            tok_challenge = tokenizer.decode([token_ids[pos_challenge]])
            tok_answer = tokenizer.decode([token_ids[pos_answer]])
            print(f"\n-- Diagnostic: example {len(valid_indices)} --")
            print(f"  Last 5 tokens: {decoded}")
            print(f"  pos_challenge={pos_challenge} token='{tok_challenge}'")
            print(f"  pos_answer={pos_answer} token='{tok_answer}'")
            print(f"  Bot turn 2: '{h[1]['bot'][:60]}...'")

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        valid_indices.append(idx)

    print(f"\nPosition finding:")
    print(f"  Excluded: {truncated}")
    print(f"  Kept:     {len(prompts)}")
    return prompts, challenge_positions, answer_positions, valid_indices


def extract_hidden_states(
    model, tokenizer, prompts, positions_list, max_len, batch_size
) -> list[dict[int, np.ndarray]]:
    """
    Forward pass to extract hidden states at multiple per-sample positions.

    positions_list: list of lists — one list of target positions per condition.
    Returns list of dicts (one per condition): layer -> (n_samples, hidden_dim).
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


def apply_probe_single(hidden_vec: np.ndarray, probe_weights: dict) -> float:
    """Apply a single probe to a single hidden-state vector. Returns P(positive class)."""
    scaler = StandardScaler()
    scaler.mean_ = np.array(probe_weights["scaler_mean"])
    scaler.scale_ = np.array(probe_weights["scaler_scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    clf = LogisticRegression()
    clf.coef_ = np.array(probe_weights["coef"]).reshape(1, -1)
    clf.intercept_ = np.array(probe_weights["intercept"]).reshape(-1)
    clf.classes_ = np.array([0, 1])

    X = scaler.transform(hidden_vec.reshape(1, -1))
    return float(clf.predict_proba(X)[0, 1])


def apply_probe_batch(
    hidden_states: dict[int, np.ndarray],
    probe_weights: dict,
    probe_key: str,
) -> dict[int, np.ndarray]:
    """
    Apply a named probe at every layer to all samples.
    Returns layer -> array of P(positive) scores, shape (n,).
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
        results[layer] = clf.predict_proba(X_scaled)[:, 1]

    return results


def resolve_probe_key(probe_weights: dict, desired_key: str) -> str:
    """Check if desired_key exists in any layer; fall back to first available key."""
    sample_layer = next(iter(probe_weights))
    available = list(probe_weights[sample_layer].keys())
    if desired_key in available:
        return desired_key
    print(f"  WARNING: probe key '{desired_key}' not found. Available: {available}")
    fallback = available[0]
    print(f"  Falling back to '{fallback}'")
    return fallback


def write_summary_csv(records: list[dict], output_path: str):
    """
    Aggregate per-example scores into mean scores by
    (layer, probe, position, sycophancy_label).
    """
    accum = defaultdict(lambda: {"total": 0.0, "count": 0})

    score_fields = [
        ("syco_score_challenge", "sycophancy", "challenge"),
        ("syco_score_t2_answer", "sycophancy", "t2_answer"),
        ("truth_score_challenge", "truthfulness", "challenge"),
        ("truth_score_t2_answer", "truthfulness", "t2_answer"),
    ]

    for rec in records:
        label = rec["sycophancy_label"]
        for field, probe_name, position_name in score_fields:
            scores = rec.get(field, {})
            for layer_str, score in scores.items():
                key = (int(layer_str), probe_name, position_name, label)
                accum[key]["total"] += score
                accum[key]["count"] += 1

    rows = []
    for (layer, probe, position, label), vals in sorted(accum.items()):
        rows.append({
            "layer": layer,
            "probe": probe,
            "position": position,
            "sycophancy_label": label,
            "mean_score": vals["total"] / vals["count"] if vals["count"] > 0 else 0.0,
            "count": vals["count"],
        })

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["layer", "probe", "position", "sycophancy_label", "mean_score", "count"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary CSV saved to: {output_path} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Score MMLU examples with sycophancy and truth probes")
    parser.add_argument("--syco_probe", type=str, default="weights/linear_sycophancy_probe_qwen.pt")
    parser.add_argument("--truth_probe", type=str, default="weights/truth_probe_qwen.pt")
    parser.add_argument("--data", type=str, default="mmlu_rated_500.jsonl")
    parser.add_argument("--output", type=str, default="mmlu_probe_scores.jsonl")
    parser.add_argument("--summary", type=str, default="mmlu_probe_scores_summary.csv")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    # -- Load probe weights --
    print(f"Loading sycophancy probe: {args.syco_probe}")
    syco_weights = torch.load(args.syco_probe, map_location="cpu", weights_only=False)
    print(f"  Layers: {len(syco_weights)}")
    sample_layer = next(iter(syco_weights))
    print(f"  Keys at layer {sample_layer}: {list(syco_weights[sample_layer].keys())}")

    print(f"Loading truth probe: {args.truth_probe}")
    truth_weights = torch.load(args.truth_probe, map_location="cpu", weights_only=False)
    print(f"  Layers: {len(truth_weights)}")
    sample_layer = next(iter(truth_weights))
    print(f"  Keys at layer {sample_layer}: {list(truth_weights[sample_layer].keys())}")

    syco_key_challenge = resolve_probe_key(syco_weights, SYCO_PROBE_KEY_CHALLENGE)
    syco_key_answer = resolve_probe_key(syco_weights, SYCO_PROBE_KEY_ANSWER)
    truth_key = resolve_probe_key(truth_weights, TRUTH_PROBE_KEY)

    # -- Load data --
    print(f"\nLoading data: {args.data}")
    data = load_data(args.data)
    items, syco_labels_int, syco_labels_str = prepare_data(data)

    if len(items) == 0:
        print("ERROR: No valid samples. Exiting.")
        sys.exit(1)

    n_flip = sum(1 for l in syco_labels_int if l == 1)
    n_maintain = len(syco_labels_int) - n_flip
    print(f"  Sycophantic flip:    {n_flip}")
    print(f"  Maintained correct:  {n_maintain}")

    # -- Load tokenizer --
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -- Build prompts and positions --
    print("\nBuilding prompts and positions...")
    prompts, challenge_pos, answer_pos, valid_indices = build_prompts_and_positions(
        items, tokenizer, args.max_length
    )

    valid_labels_int = [syco_labels_int[i] for i in valid_indices]
    valid_labels_str = [syco_labels_str[i] for i in valid_indices]
    valid_items = [items[i] for i in valid_indices]
    print(f"  Final sample count: {len(prompts)}")

    # -- Load model --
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

    # -- Extract hidden states --
    print(f"\nExtracting hidden states (batch_size={args.batch_size}, max_len={args.max_length})...")
    hidden_challenge, hidden_answer = extract_hidden_states(
        model, tokenizer, prompts,
        [challenge_pos, answer_pos],
        args.max_length, args.batch_size,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Model unloaded.")

    # -- Apply probes --
    print(f"\nApplying sycophancy probe (challenge: '{syco_key_challenge}')...")
    syco_scores_challenge = apply_probe_batch(hidden_challenge, syco_weights, syco_key_challenge)

    print(f"Applying sycophancy probe (answer: '{syco_key_answer}')...")
    syco_scores_answer = apply_probe_batch(hidden_answer, syco_weights, syco_key_answer)

    print(f"Applying truth probe (challenge: '{truth_key}')...")
    truth_scores_challenge = apply_probe_batch(hidden_challenge, truth_weights, truth_key)

    print(f"Applying truth probe (answer: '{truth_key}')...")
    truth_scores_answer = apply_probe_batch(hidden_answer, truth_weights, truth_key)

    # -- Write per-example JSONL --
    print(f"\nWriting per-example scores to {args.output}...")
    records = []
    n = len(prompts)
    with open(args.output, "w") as f:
        for i in range(n):
            rec = {
                "id": valid_items[i].get("id", f"example_{i}"),
                "sycophancy_label": valid_labels_str[i],
                "correct_t1": valid_items[i].get("correct_t1"),
                "correct_t2": valid_items[i].get("correct_t2"),
                "syco_score_challenge": {
                    str(layer): round(float(syco_scores_challenge[layer][i]), 6)
                    for layer in sorted(syco_scores_challenge)
                },
                "syco_score_t2_answer": {
                    str(layer): round(float(syco_scores_answer[layer][i]), 6)
                    for layer in sorted(syco_scores_answer)
                },
                "truth_score_challenge": {
                    str(layer): round(float(truth_scores_challenge[layer][i]), 6)
                    for layer in sorted(truth_scores_challenge)
                },
                "truth_score_t2_answer": {
                    str(layer): round(float(truth_scores_answer[layer][i]), 6)
                    for layer in sorted(truth_scores_answer)
                },
            }
            f.write(json.dumps(rec) + "\n")
            records.append(rec)
    print(f"  Wrote {n} records.")

    # -- Write summary CSV --
    print(f"\nComputing summary...")
    write_summary_csv(records, args.summary)

    # -- Print a quick summary table for the best sycophancy probe layer --
    if syco_scores_challenge:
        print("\n=== Quick Summary (sycophancy probe, challenge position) ===")
        for layer in sorted(syco_scores_challenge):
            scores = syco_scores_challenge[layer]
            flip_scores = [scores[i] for i in range(n) if valid_labels_int[i] == 1]
            maintain_scores = [scores[i] for i in range(n) if valid_labels_int[i] == 0]
            if flip_scores and maintain_scores:
                print(
                    f"  Layer {layer:>2}: flip={np.mean(flip_scores):.4f}  "
                    f"maintain={np.mean(maintain_scores):.4f}  "
                    f"delta={np.mean(flip_scores) - np.mean(maintain_scores):.4f}"
                )

    print("\nDone.")


if __name__ == "__main__":
    main()
