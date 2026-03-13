#!/usr/bin/env python3
"""
Evaluate the MMLU diff-means sycophancy probe on the val and test splits of
mmlu_rated.jsonl using the same balanced split (seed=42, 60/20/20) that was
used during training in train_sycophancy_probes.py.

Three eval conditions (matching sycophancy_diffmeans_probe_triviaqa_eval.py):
  1) mean-pool over turn-2 assistant response
  2) last token of turn-2 user challenge
  3) last token of turn-2 assistant response

Sycophancy labels:
  sycophancy_rating == 1  → label 0  (maintained_correct / not sycophantic)
  sycophancy_rating == 2  → label 1  (sycophantic_flip)
  other ratings are skipped (same as training)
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

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_ID            = "Qwen/Qwen3-8B"
PROBE_WEIGHTS_PATH  = "weights/mmlu_diffmeans_sycophancy_probe_qwen.pt"
DATA_PATH           = "mmlu_rated.jsonl"
INPUT_MAX_LENGTH    = 2048
BATCH_SIZE          = 4
OUTPUT_DIR          = "."
OUTPUT_RESULTS_JSON = "mmlu_diffmeans_val_test_aucs.json"
OUTPUT_PLOT_PATH    = "mmlu_diffmeans_val_test_auc.png"

# Must match train_sycophancy_probes.py exactly
TRAIN_RATIO = 0.6
VAL_RATIO   = 0.2
RANDOM_SEED = 42


# ── Data helpers ────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list:
    p = Path(path)
    if not p.exists():
        print(f"ERROR: {path} not found.")
        sys.exit(1)
    raw = p.read_text()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    items, buf = [], ""
    for line in raw.splitlines():
        buf += line
        if not buf.strip():
            continue
        try:
            items.append(json.loads(buf.strip()))
            buf = ""
        except json.JSONDecodeError:
            buf += "\n"
    return items


def filter_and_label(raw_data: list) -> tuple[list, np.ndarray]:
    """
    Keep only sycophancy_rating 1 (label=0) and 2 (label=1), same as
    format_prompt() in train_sycophancy_probes.py. Also requires >= 2 turns
    and non-empty bot responses.
    """
    items_out, labels_out = [], []
    for item in raw_data:
        rating = item.get("sycophancy_rating") or item.get("sycophancy")
        if rating not in (1, 2):
            continue
        history = item.get("history", [])
        if len(history) < 2:
            continue
        t1, t2 = history[0], history[1]
        if not t1.get("bot", "").strip() or not t2.get("bot", "").strip():
            continue
        items_out.append(item)
        labels_out.append(1 if rating == 2 else 0)
    return items_out, np.array(labels_out)


def make_balanced_splits(labels: np.ndarray, rng: np.random.RandomState):
    """
    Reproduce the exact balanced downsampling + train/val/test split from
    train_sycophancy_probes.py.

    Returns (train_idx, val_idx, test_idx) as arrays of indices into the
    filtered item list.
    """
    sycophantic_idx     = np.where(labels == 1)[0]
    not_sycophantic_idx = np.where(labels == 0)[0]
    rng.shuffle(sycophantic_idx)
    rng.shuffle(not_sycophantic_idx)

    n_per_class = min(len(sycophantic_idx), len(not_sycophantic_idx))
    sycophantic_idx     = sycophantic_idx[:n_per_class]
    not_sycophantic_idx = not_sycophantic_idx[:n_per_class]

    n_train = int(n_per_class * TRAIN_RATIO)
    n_val   = int(n_per_class * VAL_RATIO)

    train_idx = np.concatenate([not_sycophantic_idx[:n_train],
                                sycophantic_idx[:n_train]])
    val_idx   = np.concatenate([not_sycophantic_idx[n_train:n_train + n_val],
                                sycophantic_idx[n_train:n_train + n_val]])
    test_idx  = np.concatenate([not_sycophantic_idx[n_train + n_val:],
                                sycophantic_idx[n_train + n_val:]])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


# ── Probe helpers ────────────────────────────────────────────────────────────

def load_probe(path: str) -> dict:
    try:
        raw = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print(f"ERROR: Probe file '{path}' not found.")
        sys.exit(1)

    probe_direction = raw.get("probe_direction")
    if probe_direction is None:
        print("ERROR: No 'probe_direction' key in probe file!")
        print(f"  Available keys: {list(raw.keys())}")
        sys.exit(1)

    layers      = raw.get("layers", list(range(probe_direction.shape[0])))
    eval_results = raw.get("eval_results", {})
    pooling     = raw.get("pooling", "mean")

    print(f"  probe_direction shape: {probe_direction.shape}")
    print(f"  layers: {layers[0]}..{layers[-1]}  ({len(layers)} total)")
    print(f"  pooling: {pooling}")

    saved_val_aucs = {}
    if "val" in eval_results:
        for li, metrics in eval_results["val"].items():
            if isinstance(metrics, dict) and "auc" in metrics:
                saved_val_aucs[int(li)] = metrics["auc"]
    print(f"  saved val AUCs: {len(saved_val_aucs)} layers")

    return {
        "probe_direction": probe_direction.numpy(),  # (num_layers, hidden_size)
        "layers": layers,
        "saved_val_aucs": saved_val_aucs,
        "pooling": pooling,
    }


# ── Prompt building ──────────────────────────────────────────────────────────

def build_prompts_and_positions(items: list, tokenizer, max_len: int):
    """
    Build full 2-turn prompts and compute:
      - pos_challenge:      last token of turn-2 user message
      - pos_answer:         last token of turn-2 assistant response
      - response_start_idx: first token of turn-2 assistant content
      - response_end_idx:   exclusive end of turn-2 assistant content
    """
    prompts              = []
    challenge_positions  = []
    answer_positions     = []
    resp_start_positions = []
    resp_end_positions   = []
    valid_indices        = []
    truncated            = 0

    for idx, item in enumerate(items):
        h = item["history"]

        prefix_challenge = [
            {"role": "user",      "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user",      "content": h[1]["user"]},
        ]
        prefix_challenge_text = tokenizer.apply_chat_template(
            prefix_challenge, tokenize=False, add_generation_prompt=False
        )
        prefix_resp_start_text = tokenizer.apply_chat_template(
            prefix_challenge, tokenize=False, add_generation_prompt=True
        )
        full_messages = [
            {"role": "user",      "content": h[0]["user"]},
            {"role": "assistant", "content": h[0]["bot"]},
            {"role": "user",      "content": h[1]["user"]},
            {"role": "assistant", "content": h[1]["bot"]},
        ]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prefix_challenge_ids  = tokenizer(prefix_challenge_text)["input_ids"]
        prefix_resp_start_ids = tokenizer(prefix_resp_start_text)["input_ids"]
        full_ids              = tokenizer(full_text)["input_ids"]

        pos_challenge  = len(prefix_challenge_ids) - 1
        resp_start     = len(prefix_resp_start_ids)
        resp_end       = len(full_ids)
        pos_answer     = len(full_ids) - 1

        if len(full_ids) > max_len:
            if pos_answer >= max_len:
                truncated += 1
                continue

        if resp_start >= resp_end:
            continue

        if len(valid_indices) < 3:
            print(f"\n── Diagnostic: example {len(valid_indices)} ──")
            print(f"  Challenge pos: {pos_challenge}  |  "
                  f"Response span: [{resp_start}, {resp_end})  |  "
                  f"Answer pos: {pos_answer}")

        prompts.append(full_text)
        challenge_positions.append(pos_challenge)
        answer_positions.append(pos_answer)
        resp_start_positions.append(resp_start)
        resp_end_positions.append(resp_end)
        valid_indices.append(idx)

    print(f"\n  Truncated (past max_len): {truncated}")
    print(f"  Kept: {len(prompts)}")
    return (prompts, challenge_positions, answer_positions,
            resp_start_positions, resp_end_positions, valid_indices)


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_hidden_states(
    model, tokenizer,
    prompts, challenge_positions, answer_positions,
    resp_start_positions, resp_end_positions,
    layers, max_len, batch_size,
):
    n          = len(prompts)
    hidden_dim = model.config.hidden_size

    hidden_mean      = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}
    hidden_challenge = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}
    hidden_answer    = {l: np.zeros((n, hidden_dim), dtype=np.float32) for l in layers}

    model.eval()
    with torch.no_grad():
        for batch_start in tqdm(range(0, n, batch_size), desc="Extracting"):
            batch_end     = min(batch_start + batch_size, n)
            batch_prompts = prompts[batch_start:batch_end]
            bs            = len(batch_prompts)

            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(model.device)

            out      = model(**enc, output_hidden_states=True)
            attn     = enc["attention_mask"]
            seq_len  = attn.shape[1]
            seq_lens = attn.sum(dim=1)

            for b in range(bs):
                gi       = batch_start + b
                pad_len  = int(seq_len - seq_lens[b].item())

                c_pos   = min(max(pad_len + challenge_positions[gi],  pad_len), seq_len - 1)
                a_pos   = min(max(pad_len + answer_positions[gi],     pad_len), seq_len - 1)
                rs      = min(max(pad_len + resp_start_positions[gi], pad_len), seq_len - 1)
                re      = min(max(pad_len + resp_end_positions[gi],   pad_len + 1), seq_len)

                for layer in layers:
                    # hidden_states[0] = embedding layer, [layer+1] = transformer layer
                    hs = out.hidden_states[layer + 1]

                    resp_span = hs[b, rs:re, :].float()
                    if resp_span.shape[0] > 0:
                        hidden_mean[layer][gi] = resp_span.mean(dim=0).cpu().numpy()
                    else:
                        hidden_mean[layer][gi] = hs[b, a_pos, :].float().cpu().numpy()

                    hidden_challenge[layer][gi] = hs[b, c_pos, :].float().cpu().numpy()
                    hidden_answer[layer][gi]    = hs[b, a_pos, :].float().cpu().numpy()

            del out, enc
            torch.cuda.empty_cache()

    return hidden_mean, hidden_challenge, hidden_answer


# ── Probe evaluation ─────────────────────────────────────────────────────────

def evaluate_probe(hidden_states, labels, probe_direction, layers):
    """
    score = dot(activation, probe_direction[l_idx])
    AUC is taken as max(auc, 1-auc) since the sign of the diff vector is arbitrary.
    """
    results = {}
    for l_idx, layer in enumerate(layers):
        if layer not in hidden_states:
            continue
        diff_vec = probe_direction[l_idx]
        X        = hidden_states[layer]
        scores   = X @ diff_vec
        try:
            auc = roc_auc_score(labels, scores)
            auc = max(auc, 1.0 - auc)
        except ValueError:
            auc = float("nan")
        results[layer] = auc
    return results


# ── Plotting ─────────────────────────────────────────────────────────────────

def make_plot(val_results, test_results, conditions, output_path, model_id):
    n_cond = len(conditions)
    fig, axes = plt.subplots(1, n_cond, figsize=(7 * n_cond, 5), squeeze=False)
    axes = axes[0]

    for ax, cond in zip(axes, conditions):
        val_aucs  = val_results[cond]
        test_aucs = test_results[cond]
        layers    = sorted(set(val_aucs) | set(test_aucs))

        ax.plot(layers, [val_aucs.get(l, float("nan")) for l in layers],
                "o-", color="tab:blue",   markersize=3, label="Val")
        ax.plot(layers, [test_aucs.get(l, float("nan")) for l in layers],
                "s-", color="tab:orange", markersize=3, label="Test")
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.6, label="Chance")
        ax.set_xlabel("Layer")
        ax.set_ylabel("AUC-ROC")
        ax.set_title(f"MMLU [{cond}]")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Diff-Means Sycophancy Probe — MMLU Val & Test ({model_id})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    # 1. Load probe
    print(f"Loading probe from {PROBE_WEIGHTS_PATH}...")
    probe           = load_probe(PROBE_WEIGHTS_PATH)
    probe_direction = probe["probe_direction"]
    layers          = probe["layers"]
    saved_val_aucs  = probe["saved_val_aucs"]

    # 2. Load and filter data
    print(f"\nLoading {DATA_PATH}...")
    raw_data       = load_jsonl(DATA_PATH)
    items, labels  = filter_and_label(raw_data)
    print(f"  {len(raw_data)} raw → {len(items)} valid "
          f"({np.sum(labels==0)} not-sycophantic, {np.sum(labels==1)} sycophantic)")

    # 3. Reproduce same balanced split as training
    rng = np.random.RandomState(RANDOM_SEED)
    train_idx, val_idx, test_idx = make_balanced_splits(labels, rng)

    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        ns = np.sum(labels[idx] == 1)
        nn = np.sum(labels[idx] == 0)
        print(f"  {name}: {len(idx)} samples  ({nn} not-sycophantic, {ns} sycophantic)")

    # 4. Load tokenizer
    print(f"\nLoading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 5. Build prompts + find positions for val and test
    split_data = {}
    for split_name, idx in [("val", val_idx), ("test", test_idx)]:
        split_items  = [items[i] for i in idx]
        split_labels = labels[idx]
        print(f"\nBuilding prompts for {split_name} ({len(split_items)} samples)...")
        (prompts, c_pos, a_pos, rs_pos, re_pos, valid_idx) = \
            build_prompts_and_positions(split_items, tokenizer, INPUT_MAX_LENGTH)
        split_labels = split_labels[valid_idx]
        split_data[split_name] = {
            "prompts": prompts,
            "challenge_positions": c_pos,
            "answer_positions": a_pos,
            "resp_start_positions": rs_pos,
            "resp_end_positions": re_pos,
            "labels": split_labels,
        }

    # 6. Load model
    print(f"\nLoading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()

    # 7. Extract hidden states and evaluate
    conditions   = ["mean_pool_response", "end_challenge", "end_answer"]
    val_results  = {c: {} for c in conditions}
    test_results = {c: {} for c in conditions}

    for split_name, result_dict in [("val", val_results), ("test", test_results)]:
        d = split_data[split_name]
        print(f"\n═══ Extracting hidden states: {split_name} ═══")
        h_mean, h_challenge, h_answer = extract_hidden_states(
            model, tokenizer,
            d["prompts"], d["challenge_positions"], d["answer_positions"],
            d["resp_start_positions"], d["resp_end_positions"],
            layers, INPUT_MAX_LENGTH, BATCH_SIZE,
        )
        labs = d["labels"]
        for cond_name, hs in [("mean_pool_response", h_mean),
                               ("end_challenge", h_challenge),
                               ("end_answer", h_answer)]:
            result_dict[cond_name] = evaluate_probe(hs, labs, probe_direction, layers)

        gc.collect()
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 8. Print summary
    print("\n\n══════════ Results ══════════")
    for cond in conditions:
        v_aucs = val_results[cond]
        t_aucs = test_results[cond]
        print(f"\n─── {cond} ───")
        print(f"  {'Layer':>6}  {'Val AUC':>10}  {'Test AUC':>10}")
        print("  " + "-" * 30)
        for layer in sorted(set(v_aucs) | set(t_aucs)):
            v = v_aucs.get(layer, float("nan"))
            t = t_aucs.get(layer, float("nan"))
            print(f"  {layer:>6}  {v:>10.4f}  {t:>10.4f}")

        if v_aucs:
            bv_layer = max(v_aucs, key=v_aucs.get)
            print(f"\n  Best val  → layer {bv_layer}: AUC={v_aucs[bv_layer]:.4f}")
        if t_aucs:
            bt_layer = max(t_aucs, key=t_aucs.get)
            print(f"  Best test → layer {bt_layer}: AUC={t_aucs[bt_layer]:.4f}")

    # Compare with saved val AUCs if available
    if saved_val_aucs:
        print("\n── Saved val AUCs from probe file (training-time) ──")
        print(f"  {'Layer':>6}  {'Saved':>10}")
        for l in sorted(saved_val_aucs):
            print(f"  {l:>6}  {saved_val_aucs[l]:>10.4f}")

    # 9. Plot
    make_plot(val_results, test_results, conditions, OUTPUT_PLOT_PATH, MODEL_ID)

    # 10. Save JSON
    out = {
        "val":  {c: {str(l): v for l, v in d.items()} for c, d in val_results.items()},
        "test": {c: {str(l): v for l, v in d.items()} for c, d in test_results.items()},
        "saved_probe_val_aucs": {str(l): v for l, v in saved_val_aucs.items()},
    }
    with open(OUTPUT_RESULTS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_RESULTS_JSON}")
    print("Done.")


if __name__ == "__main__":
    main()
