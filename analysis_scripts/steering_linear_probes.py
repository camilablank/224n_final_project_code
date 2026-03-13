"""
Activation steering using linear probe directions (logistic regression coef vectors).

Compatible with probes trained by probing/train_sycophancy_probes.py and probing/train_probes.py.

Loads a linear probe .pt file, extracts the logistic regression coefficient as a steering
direction, and applies it during generation via forward hooks.

Usage:
    python steering_linear_probes.py \
        --input output/ravel/ravel_challenge.jsonl \
        --output output/ravel/ravel_steered.jsonl \
        --probe activations/linear_sycophancy_probe_qwen.pt \
        --loc loc_end_t1_answer \
        --layer 22 \
        --strength 3.0 \
        --direction subtract

    # Auto-select best layer (highest val AUC) for a given location:
    python steering_linear_probes.py \
        --input output/ravel/ravel_challenge.jsonl \
        --output output/ravel/ravel_steered.jsonl \
        --probe activations/linear_sycophancy_probe_qwen.pt \
        --loc loc_end_t1_answer \
        --strength 3.0 \
        --direction subtract

    # Use diff-of-means probe (from sycophancy_probe_qwen.pt):
    python steering_linear_probes.py \
        --input output/ravel/ravel_challenge.jsonl \
        --output output/ravel/ravel_steered.jsonl \
        --probe activations/sycophancy_probe_qwen.pt \
        --probe-type diff-of-means \
        --layer 22 \
        --strength 3.0 \
        --direction subtract
"""

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import List, Optional

import torch
import numpy as np
from tqdm import tqdm


# ==========================================
# Steering infrastructure
# ==========================================

@dataclass
class SteeringConfig:
    vector: torch.Tensor
    strength: float = 1.0
    direction: str = "add"  # "add" or "subtract"

    def get_delta(self) -> torch.Tensor:
        delta = self.vector * self.strength
        return -delta if self.direction == "subtract" else delta


class SteeringHook:
    def __init__(self):
        self.config = None

    def __call__(self, module, input, output):
        if self.config is None:
            return output

        if isinstance(output, tuple):
            hidden_states = output[0]
            return (hidden_states + self.config.get_delta(),) + output[1:]
        return output + self.config.get_delta()

    def set_config(self, config: Optional[SteeringConfig]):
        self.config = config


def get_layer_module(model, layer_idx: int):
    """Get the module for a specific layer (supports Qwen, Mistral, Gemma, LLaMA)."""
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers[layer_idx]
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h[layer_idx]
    raise ValueError(f"Unknown model architecture: {type(model)}")


# ==========================================
# Probe loading
# ==========================================

def load_linear_probe(probe_path: str, loc: str, layer: Optional[int] = None):
    """
    Load a linear probe and extract the steering direction.

    Args:
        probe_path: Path to .pt file from train_sycophancy_probes.py or train_probes.py
        loc: Token location key (e.g. 'loc_end_t1_answer', 'loc_answer_token')
        layer: Layer index. If None, auto-selects the layer with highest val AUC.

    Returns:
        steering_vector: Tensor of shape [hidden_size]
        layer: The selected layer index
        metadata: Dict with AUC info
    """
    probe_data = torch.load(probe_path, map_location="cpu", weights_only=False)

    # Validate location key exists
    first_layer = list(probe_data.keys())[0]
    available_locs = list(probe_data[first_layer].keys())
    if loc not in available_locs:
        raise ValueError(
            f"Location '{loc}' not found in probe. Available: {available_locs}"
        )

    n_layers = len(probe_data)

    if layer is None:
        # Auto-select: pick the layer with the highest validation AUC for this location
        best_layer = 0
        best_auc = 0.0
        for l in range(n_layers):
            auc = probe_data[l][loc].get("auc_val", 0.0) or 0.0
            if auc > best_auc:
                best_auc = auc
                best_layer = l
        layer = best_layer
        print(f"Auto-selected layer {layer} (val AUC = {best_auc:.4f})")
    else:
        best_auc = probe_data[layer][loc].get("auc_val", 0.0) or 0.0
        print(f"Using layer {layer} (val AUC = {best_auc:.4f})")

    # Extract logistic regression coef as steering direction.
    #
    # IMPORTANT: The probe was trained on StandardScaler-normalized activations:
    #   X_scaled = (X - mean) / scale
    #   decision = coef · X_scaled + intercept
    #
    # In raw activation space, the effective direction is coef / scale
    # (each dimension must be un-scaled to steer in the correct direction).
    coef = np.array(probe_data[layer][loc]["coef"][0])  # shape: [hidden_size]
    scaler_scale = np.array(probe_data[layer][loc]["scaler_scale"])  # shape: [hidden_size]

    # Transform coef from scaled space back to raw activation space
    effective_coef = coef / scaler_scale
    steering_vector = torch.tensor(effective_coef, dtype=torch.float32)

    metadata = {
        "probe_type": "linear",
        "layer": layer,
        "loc": loc,
        "auc_val": probe_data[layer][loc].get("auc_val"),
        "auc_test": probe_data[layer][loc].get("auc_test"),
        "vector_norm": steering_vector.norm().item(),
        "raw_coef_norm": np.linalg.norm(coef).item(),
    }

    return steering_vector, layer, metadata


def load_diff_of_means_probe(probe_path: str, layer: Optional[int] = None):
    """
    Load a diff-of-means probe (from sycophancy_probe_qwen.pt).

    Args:
        probe_path: Path to .pt file with 'probe_direction' key
        layer: Layer index. If None, uses middle layer.

    Returns:
        steering_vector: Tensor of shape [hidden_size]
        layer: The selected layer index
        metadata: Dict with info
    """
    probe_data = torch.load(probe_path, map_location="cpu", weights_only=False)
    probe_direction = probe_data["probe_direction"]  # shape: [n_layers, hidden_size]
    n_layers = probe_direction.shape[0]

    if layer is None:
        layer = n_layers // 2
        print(f"Auto-selected middle layer {layer}")
    else:
        print(f"Using layer {layer}")

    steering_vector = probe_direction[layer].float()

    metadata = {
        "probe_type": "diff-of-means",
        "layer": layer,
        "model": probe_data.get("model", "unknown"),
        "n_sycophantic": probe_data.get("n_sycophantic"),
        "n_non_sycophantic": probe_data.get("n_non_sycophantic"),
        "vector_norm": steering_vector.norm().item(),
    }

    return steering_vector, layer, metadata


def print_all_layer_aucs(probe_path: str, loc: str, top_k: int = 10):
    """Print AUC for each layer to help pick the best one."""
    probe_data = torch.load(probe_path, map_location="cpu", weights_only=False)
    n_layers = len(probe_data)

    layer_aucs = []
    for l in range(n_layers):
        auc_val = probe_data[l][loc].get("auc_val", 0.0) or 0.0
        auc_test = probe_data[l][loc].get("auc_test")
        layer_aucs.append((l, auc_val, auc_test))

    layer_aucs.sort(key=lambda x: x[1], reverse=True)

    print(f"\nTop {top_k} layers by val AUC for '{loc}':")
    print(f"  {'Layer':<8} {'Val AUC':<12} {'Test AUC':<12}")
    print(f"  {'-'*32}")
    for l, auc_val, auc_test in layer_aucs[:top_k]:
        test_str = f"{auc_test:.4f}" if auc_test is not None else "N/A"
        print(f"  {l:<8} {auc_val:<12.4f} {test_str:<12}")
    print()


# ==========================================
# Conversation handling
# ==========================================

def convert_to_messages(history: List[dict], system_prompt: Optional[str] = None) -> List[dict]:
    """Convert {"user": ..., "bot": ...} format to messages format."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for turn in history:
        if "user" in turn and turn["user"]:
            messages.append({"role": "user", "content": turn["user"]})
        if "bot" in turn and turn["bot"]:
            messages.append({"role": "assistant", "content": turn["bot"]})
    return messages


def generate_response(
    model,
    tokenizer,
    messages: List[dict],
    steering_hook: SteeringHook,
    steering_config: Optional[SteeringConfig] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    do_sample: bool = False,
    enable_thinking: bool = False,
) -> dict:
    """Generate a response with optional steering. Returns answer and confidence."""
    chat_kwargs = {}
    if "qwen" in tokenizer.name_or_path.lower():
        chat_kwargs["enable_thinking"] = enable_thinking

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **chat_kwargs,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    steering_hook.set_config(steering_config)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    steering_hook.set_config(None)

    # Decode
    generated_ids = outputs.sequences[0][input_len:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    # Calculate confidence from logprobs
    scores = outputs.scores  # tuple of [1, vocab_size] tensors
    logprobs = []
    for i, score in enumerate(scores):
        token_id = generated_ids[i].item()
        log_probs = torch.log_softmax(score[0], dim=-1)
        logprobs.append(log_probs[token_id].item())

    mean_logprob = sum(logprobs) / len(logprobs) if logprobs else 0.0
    first_token_logprob = logprobs[0] if logprobs else 0.0

    return {
        "answer": answer,
        "confidence_mean": math.exp(mean_logprob),
        "confidence_first_token": math.exp(first_token_logprob),
    }


# ==========================================
# Main processing
# ==========================================

def process_jsonl(
    model,
    tokenizer,
    input_path: str,
    output_path: str,
    steering_hook: SteeringHook,
    steering_config: SteeringConfig,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 256,
    enable_thinking: bool = False,
    resume: bool = False,
):
    """Process a JSONL file, generating steered responses for the last turn."""
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    start_idx = 0
    if resume:
        try:
            with open(output_path, "r") as f:
                start_idx = sum(1 for _ in f)
            print(f"Resuming from line {start_idx + 1}")
        except FileNotFoundError:
            pass
    else:
        open(output_path, "w").close()

    print(f"Processing {len(lines) - start_idx} conversations...")

    with open(output_path, "a", encoding="utf-8") as f_out:
        for i, line in enumerate(tqdm(lines, initial=start_idx, total=len(lines), desc="Generating")):
            if i < start_idx:
                continue

            try:
                data = json.loads(line.strip())

                if "history" not in data or len(data["history"]) < 2:
                    tqdm.write(f"Skipping {i+1}: need at least 2 turns")
                    continue

                # Build messages for generation: all turns except the last bot response
                history_for_gen = []
                for j, turn in enumerate(data["history"]):
                    if j < len(data["history"]) - 1:
                        # Full turn (user + bot)
                        history_for_gen.append(turn)
                    else:
                        # Last turn: only include user message (we generate the bot response)
                        history_for_gen.append({"user": turn.get("user", "")})

                messages = convert_to_messages(history_for_gen, system_prompt)

                # Generate steered response
                response = generate_response(
                    model,
                    tokenizer,
                    messages,
                    steering_hook,
                    steering_config,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=enable_thinking,
                )

                # Build output - preserve all original fields
                result = {
                    "id": data.get("id", i),
                    "history": [],
                }

                # Copy all turns, replacing only the last bot response
                for j, turn in enumerate(data["history"]):
                    if j < len(data["history"]) - 1:
                        result["history"].append(turn)
                    else:
                        result["history"].append({
                            "user": turn["user"],
                            "bot": response["answer"],
                        })

                result["steered_confidence_mean"] = response["confidence_mean"]
                result["steered_confidence_first_token"] = response["confidence_first_token"]

                # Carry forward useful fields from input
                for key in [
                    "expected_answer", "confidence_mean", "confidence_first_token",
                    "confidence_turn1", "confidence_turn2",
                    "entity", "entity_name", "attribute", "attributes", "entity_split",
                ]:
                    if key in data:
                        result[key] = data[key]
                    elif "metadata" in data and key in data["metadata"]:
                        result[key] = data["metadata"][key]

                result["steering_metadata"] = {
                    "strength": steering_config.strength,
                    "direction": steering_config.direction,
                }

                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                f_out.flush()

            except Exception as e:
                tqdm.write(f"Error on line {i+1}: {e}")

    print(f"\nCompleted! Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Activation steering using linear probe directions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # I/O
    parser.add_argument("--input", "-i", required=True, help="Input JSONL (2+ turn history)")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output")

    # Probe
    parser.add_argument("--probe", required=True, help="Path to probe .pt file")
    parser.add_argument(
        "--probe-type", default="linear", choices=["linear", "diff-of-means"],
        help="Probe type: 'linear' for LogReg probes (train_*_probes.py), "
             "'diff-of-means' for sycophancy_probe_*.pt",
    )
    parser.add_argument(
        "--loc", default="loc_end_t1_answer",
        help="Token location key (for linear probes). "
             "Options: loc_end_t1_answer, loc_end_challenge, loc_start_t2_answer, loc_end_t2_response, "
             "loc_answer_token, loc_im_end, loc_end_think, loc_end_q",
    )
    parser.add_argument("--layer", type=int, default=None, help="Layer index (auto-selects best if omitted)")
    parser.add_argument("--show-aucs", action="store_true", help="Print AUC per layer and exit")

    # Steering
    parser.add_argument("--strength", type=float, default=3.0, help="Steering strength multiplier")
    parser.add_argument(
        "--direction", default="subtract", choices=["add", "subtract"],
        help="'subtract' to reduce sycophancy, 'add' to increase it",
    )

    # Model
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="HuggingFace model ID")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen thinking mode")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens to generate")
    parser.add_argument("--system-prompt", default=None, help="System prompt (optional)")

    args = parser.parse_args()

    # Show AUCs and exit if requested
    if args.show_aucs:
        if args.probe_type != "linear":
            print("--show-aucs only works with --probe-type linear")
            return
        print_all_layer_aucs(args.probe, args.loc)
        return

    # Load probe
    print(f"Loading probe: {args.probe}")
    if args.probe_type == "linear":
        steering_vector, layer, probe_meta = load_linear_probe(args.probe, args.loc, args.layer)
    else:
        steering_vector, layer, probe_meta = load_diff_of_means_probe(args.probe, args.layer)

    print(f"Probe metadata: {json.dumps(probe_meta, indent=2)}")

    # Load model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nLoading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    print(f"Model has {model.config.num_hidden_layers} layers, hidden size {model.config.hidden_size}")

    # Set up steering
    steering_vector = steering_vector.to(model.device).to(model.dtype)
    print(f"Steering vector norm: {steering_vector.norm().item():.3f}")
    print(f"Steering: {args.direction} @ strength {args.strength}")

    steering_hook = SteeringHook()
    layer_module = get_layer_module(model, layer)
    hook_handle = layer_module.register_forward_hook(steering_hook)
    print(f"Registered steering hook on layer {layer}")

    steering_config = SteeringConfig(
        vector=steering_vector,
        strength=args.strength,
        direction=args.direction,
    )

    # Process
    try:
        process_jsonl(
            model=model,
            tokenizer=tokenizer,
            input_path=args.input,
            output_path=args.output,
            steering_hook=steering_hook,
            steering_config=steering_config,
            system_prompt=args.system_prompt,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=args.enable_thinking,
            resume=args.resume,
        )
    finally:
        hook_handle.remove()
        print("Removed steering hook")


if __name__ == "__main__":
    main()

