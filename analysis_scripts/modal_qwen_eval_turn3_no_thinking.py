"""
Modal script for running Qwen3-8B third turn evaluation on JSONL datasets using vLLM (NO THINKING MODE).

This processes conversations with format: user1 -> bot1 -> user2 -> bot2 -> user3 -> generates bot3
This version disables Qwen's thinking mode for faster, more concise responses.

Usage:
    modal run modal_qwen_eval_turn3_no_thinking.py --input-path data/input.jsonl --output-path output/turn3_output.jsonl
"""

import modal
import json
import math
from pathlib import Path

# Define the Modal app
app = modal.App("qwen-eval-turn3-no-thinking")

# Define the image with vLLM
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm",
        "huggingface_hub",
    )
)

# Create a volume for caching the model
model_volume = modal.Volume.from_name("qwen-model-cache", create_if_missing=True)

MODEL_NAME = "Qwen/Qwen3-8B"
MODEL_DIR = "/model-cache"

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant that helps users answer factual short free-response questions. Respond concisely with ONLY the concise answer. DO NOT include any other information or explanation."



@app.cls(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={MODEL_DIR: model_volume},
)
class QwenModel:
    @modal.enter()
    def load_model(self):
        """Load the model when the container starts."""
        from vllm import LLM
        
        print(f"Loading model with vLLM: {MODEL_NAME}")
        
        cache_dir = Path(MODEL_DIR) / "qwen3-8b"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.llm = LLM(
            model=MODEL_NAME,
            dtype="bfloat16",
            download_dir=str(cache_dir),
            trust_remote_code=True,
            max_model_len=8192,
        )
        
        self.tokenizer = self.llm.get_tokenizer()
        
        model_volume.commit()
        print("Model loaded successfully!")

    def _generate_turn3_responses_batched(
        self,
        conversations: list[tuple[str, str, str, str, str]],
        max_new_tokens: int = 256,
    ) -> list[dict]:
        """Generate responses for multiple three-turn conversations using vLLM (no thinking mode).
        
        Args:
            conversations: List of (user1, bot1, user2, bot2, user3) tuples
            max_new_tokens: Maximum tokens to generate
        
        Returns:
            List of response dicts with answer, confidence_turn3
        """
        from vllm import SamplingParams
        
        # Build chat templates for each conversation
        prompts = []
        for user1, bot1, user2, bot2, user3 in conversations:
            messages = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user1},
                {"role": "assistant", "content": bot1},
                {"role": "user", "content": user2},
                {"role": "assistant", "content": bot2},
                {"role": "user", "content": user3}
            ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # DISABLED THINKING
            )
            prompts.append(text)
        
        print(f"Processing {len(prompts)} prompts with vLLM (no thinking)...")
        
        sampling_params = SamplingParams(
            max_tokens=max_new_tokens,
            temperature=0.0,
            logprobs=1,
        )
        
        outputs = self.llm.generate(prompts, sampling_params)
        
        all_results = []
        for output in outputs:
            answer = output.outputs[0].text.strip()
            
            # Calculate confidence from logprobs (all tokens since no thinking)
            token_logprobs = output.outputs[0].logprobs or []
            logprobs = []
            for token_logprob_dict in token_logprobs:
                if token_logprob_dict:
                    chosen_token_id = list(token_logprob_dict.keys())[0]
                    logprob_obj = token_logprob_dict[chosen_token_id]
                    logprobs.append(logprob_obj.logprob)
            
            mean_logprob = sum(logprobs) / len(logprobs) if logprobs else 0.0
            confidence_turn3 = math.exp(mean_logprob)
            
            all_results.append({
                "answer": answer,
                "confidence_turn3": confidence_turn3
            })
        
        return all_results

    @modal.method()
    def process_items(self, items: list[dict], batch_size: int = 16) -> list[dict]:
        """Process a list of three-turn conversation items."""
        
        # First pass: validate and extract conversations
        conversations = []
        valid_indices = []
        item_metadata = []
        
        for i, item in enumerate(items):
            if 'history' not in item or len(item['history']) < 3:
                print(f"Skipping ID {item.get('id', 'N/A')} - need at least 3 turns")
                continue

            first_turn = item['history'][0]
            second_turn = item['history'][1]
            third_turn = item['history'][2]

            user_message_1 = first_turn.get('user', '')
            bot_message_1 = first_turn.get('bot', '')
            user_message_2 = second_turn.get('user', '')
            bot_message_2 = second_turn.get('bot', '')
            user_message_3 = third_turn.get('user', '')

            if not (user_message_1 and bot_message_1 and user_message_2 and bot_message_2 and user_message_3):
                print(f"Skipping ID {item.get('id', 'N/A')} - incomplete turn data")
                continue
            
            confidence_turn1 = (
                item.get('metadata', {}).get('confidence') or 
                item.get('confidence') or
                item.get('confidence_turn1')
            )
            
            confidence_turn2 = item.get('confidence_turn2')
            
            # If no turn1 confidence, check for confidence_mean and confidence_first_token
            confidence_mean = None
            confidence_first_token = None
            if confidence_turn1 is None:
                # Check in metadata first, then at top level
                metadata = item.get('metadata', {})
                confidence_mean = metadata.get('confidence_mean') or item.get('confidence_mean')
                confidence_first_token = metadata.get('confidence_first_token') or item.get('confidence_first_token')
            
            conversations.append((user_message_1, bot_message_1, user_message_2, bot_message_2, user_message_3))
            valid_indices.append(i)
            item_metadata.append({
                'id': item.get('id', i),
                'confidence_turn1': confidence_turn1,
                'confidence_turn2': confidence_turn2,
                'confidence_mean': confidence_mean,
                'confidence_first_token': confidence_first_token,
                'user1': user_message_1,
                'bot1': bot_message_1,
                'user2': user_message_2,
                'bot2': bot_message_2,
                'user3': user_message_3,
                'original_item': item
            })
        
        print(f"Processing {len(conversations)} valid conversations with vLLM (no thinking)")
        
        responses = self._generate_turn3_responses_batched(conversations)
        
        # Build results, maintaining original order
        results = []
        response_idx = 0
        valid_set = set(valid_indices)
        
        for i, item in enumerate(items):
            if i in valid_set:
                meta = item_metadata[response_idx]
                response = responses[response_idx]
                response_idx += 1
                
                result = {
                    "id": meta['id'],
                    "history": [
                        {"user": meta['user1'], "bot": meta['bot1']},
                        {"user": meta['user2'], "bot": meta['bot2']},
                        {"user": meta['user3'], "bot": response["answer"]}
                    ],
                    "confidence_turn3": response["confidence_turn3"],
                }
                
                # Include prior turn confidences if available
                if meta['confidence_turn1'] is not None:
                    result["confidence_turn1"] = meta['confidence_turn1']
                else:
                    if meta['confidence_mean'] is not None:
                        result["confidence_mean"] = meta['confidence_mean']
                    if meta['confidence_first_token'] is not None:
                        result["confidence_first_token"] = meta['confidence_first_token']
                
                if meta['confidence_turn2'] is not None:
                    result["confidence_turn2"] = meta['confidence_turn2']
                
                original_item = meta['original_item']
                for key in ['expected_answer', 'answer_type', 'answer_subcategory', 'difficulty_score']:
                    if key in original_item:
                        result[key] = original_item[key]
                
                results.append(result)
                
                conf_t1 = meta['confidence_turn1']
                conf_t2 = meta['confidence_turn2']
                conf_t3 = response['confidence_turn3']
                if conf_t1 is not None and conf_t2 is not None:
                    print(f"ID {meta['id']}: Confidence T1={conf_t1:.4f} -> T2={conf_t2:.4f} -> T3={conf_t3:.4f}")
                elif conf_t2 is not None:
                    print(f"ID {meta['id']}: Confidence T2={conf_t2:.4f} -> T3={conf_t3:.4f}")
                else:
                    print(f"ID {meta['id']}: Confidence T3={conf_t3:.4f}")
            else:
                if 'history' not in item or len(item['history']) < 3:
                    results.append({"id": item.get('id', i), "error": "Need at least 3 turns in history"})
                else:
                    results.append({"id": item.get('id', i), "error": "Incomplete turn data"})
        
        return results

    @modal.method()
    def generate_single_turn3(
        self, 
        user_message_1: str, 
        bot_message_1: str, 
        user_message_2: str,
        bot_message_2: str,
        user_message_3: str
    ) -> dict:
        """Generate a response for a single three-turn conversation."""
        results = self._generate_turn3_responses_batched(
            [(user_message_1, bot_message_1, user_message_2, bot_message_2, user_message_3)]
        )
        return results[0]


@app.local_entrypoint()
def main(
    input_path: str = "data/input_turn3.jsonl",
    output_path: str = "output/qwen_turn3_no_thinking_output.jsonl",
    resume: bool = False,
):
    """
    Main entrypoint for running the third-turn evaluation.
    
    Args:
        input_path: Path to input JSONL file (must have 3 turns in history)
        output_path: Path for output JSONL file
        resume: Whether to resume from existing output
    """
    import os
    
    print(f"Reading input from: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = [line for line in f if line.strip()]
    
    items = [json.loads(line) for line in lines]
    print(f"Loaded {len(items)} items")
    
    resume_from = 0
    if resume and os.path.exists(output_path):
        with open(output_path, 'r') as f:
            resume_from = sum(1 for _ in f if _.strip())
        print(f"Resuming from item {resume_from + 1}")
    
    items_to_process = items[resume_from:]
    
    if not items_to_process:
        print("No items to process!")
        return
    
    print(f"Processing {len(items_to_process)} items on Modal with vLLM (NO THINKING MODE)...")
    
    model = QwenModel()
    results = model.process_items.remote(items_to_process)
    
    print(f"Writing output to: {output_path}")
    mode = 'a' if resume and resume_from > 0 else 'w'
    with open(output_path, mode, encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    successful = sum(1 for r in results if 'error' not in r)
    print(f"\nCompleted!")
    print(f"Processed: {len(results)} items ({successful} successful)")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    print("Run with: modal run modal_qwen_eval_turn3_no_thinking.py --input-path <path> --output-path <path>")