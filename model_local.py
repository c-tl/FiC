import torch
import json
import re
import os
import random
import threading
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Any, Union, Optional

# Use HF_TOKEN from environment variable if set (for gated models like Llama)
# Set via: huggingface-cli login
token = os.environ.get("HF_TOKEN", None)

def format_messages(messages, variables={}):
    last_user_msg = [msg for msg in messages if msg["role"] == "user"][-1]

    for k, v in variables.items():
        key_string = f"[[{k}]]"
        if key_string not in last_user_msg["content"]:
            print(f"[prompt] Key {k} not found in prompt; effectively ignored")
        assert type(v) == str, f"[prompt] Variable {k} is not a string"
        last_user_msg["content"] = last_user_msg["content"].replace(key_string, v)

    # find all the keys that are still in the prompt using regex [[STR]] where STR is alnum witout space
    keys_still_in_prompt = re.findall(r"\[\[([^\]]+)\]\]", last_user_msg["content"])
    if len(keys_still_in_prompt) > 0:
        print(f"[prompt] The following keys were not replaced: {keys_still_in_prompt}")

    return messages

class LocalTransformerModel:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        attn_implementation: Optional[str] = None,
        dtype: torch.dtype = torch.float16,
    ):
        """Initialize local transformer model (Qwen, Llama, etc)."""
        print(f"[LocalModel] Loading model {model_name} (dtype={dtype}, attn_implementation={attn_implementation})...")
        self.model_name = model_name
        self.attn_implementation = attn_implementation
        self.dtype = dtype

        # Load tokenizer with optional token for gated models
        tokenizer_kwargs = {} if token is None else {"token": token}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)

        # Set pad token if not already set (prevents warning about attention mask)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Configure model loading parameters
        load_kwargs = {
            "torch_dtype": dtype,
        }
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        # Try to use device_map="auto" (requires accelerate), fallback to None
        try:
            import accelerate
            load_kwargs["device_map"] = "auto"
            print(f"[LocalModel] Using device_map='auto' with accelerate")
        except ImportError:
            print(f"[LocalModel] Note: accelerate not installed, using default device placement")
            print(f"[LocalModel] For better memory efficiency, install: pip install accelerate")

        # Load model with optional token
        model_kwargs = {} if token is None else {"token": token}
        model_kwargs.update(load_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        print(f"[LocalModel] Model {model_name} loaded successfully")

        # Optional LoRA adapter: if LORA_ADAPTER_PATH is set, load + merge it
        # on top of the base weights so inference has no PEFT overhead.
        adapter_path = os.environ.get("LORA_ADAPTER_PATH", "").strip()
        if adapter_path:
            print(f"[LocalModel] Loading LoRA adapter from {adapter_path}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model = self.model.merge_and_unload()
            print(f"[LocalModel] LoRA adapter merged into base model")

    def _set_seed(self, seed: Optional[int]):
        """Set seed for reproducibility."""
        if seed is None:
            return
        
        # Set seeds for all random number generators
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Set CUDA seeds if available
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def generate(self, messages: List[Dict[str, str]], model: str = None, timeout: int = 30,
                 max_retries: int = 3, temperature: float = 1.0, is_json: bool = False,
                 return_metadata: bool = False, max_tokens: int = None, variables: Dict[str, str] = {},
                 seed: Optional[int] = None, num_return_sequences: int = 1):
        """Generate response(s) using Llama/Qwen/etc. model.

        Args:
            seed: Optional integer for reproducible generation. If set, generation will be deterministic.
                  Leave as None for stochastic generation.
            num_return_sequences: If >1, sample this many completions in a single batched forward
                pass (requires do_sample=True, i.e. temperature>0). Return becomes a list of length N.
        """

        # Set seed for reproducibility if provided
        self._set_seed(seed)

        messages = format_messages(messages, variables)

        # Keep only role and content; apply_chat_template below renders each model's own chat format
        chat_messages = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            chat_messages.append({"role": role, "content": content})

        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, return_attention_mask=True).to(self.model.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # Calculate tokens
        prompt_tokens = input_ids.shape[1]

        do_sample = temperature > 0
        # num_return_sequences > 1 requires sampling (greedy would return identical outputs)
        if num_return_sequences > 1 and not do_sample:
            do_sample = True

        # Generate. Only pass sampling-only kwargs (temperature, top_p) when
        # do_sample=True, otherwise transformers warns about them being ignored.
        gen_kwargs = dict(
            attention_mask=attention_mask,
            max_new_tokens=max_tokens if max_tokens else 1000,
            do_sample=do_sample,
            num_return_sequences=num_return_sequences,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        with torch.no_grad():
            output = self.model.generate(input_ids, **gen_kwargs)

        # Decode response(s) (handle both tensor and CPU tensors)
        if hasattr(output, 'cpu'):
            output = output.cpu()

        # output shape: (num_return_sequences, total_tokens)
        new_tokens_only = output[:, input_ids.shape[1]:]
        completion_tokens_per_seq = new_tokens_only.shape[1]
        total_tokens_per_seq = output.shape[1]
        total_usd = 0.0

        responses_text = [
            self.tokenizer.decode(new_tokens_only[i], skip_special_tokens=True)
            for i in range(output.shape[0])
        ]

        if num_return_sequences == 1:
            response_text = responses_text[0]
            if not return_metadata:
                return response_text
            return {
                "message": response_text,
                "total_tokens": total_tokens_per_seq,
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_cached": 0,
                "completion_tokens": completion_tokens_per_seq,
                "total_usd": total_usd,
            }

        # N > 1: return a list
        if not return_metadata:
            return responses_text
        return [
            {
                "message": r,
                "total_tokens": total_tokens_per_seq,
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_cached": 0,
                "completion_tokens": completion_tokens_per_seq,
                "total_usd": total_usd,
            }
            for r in responses_text
        ]

    def generate_json(self, messages: List[Dict[str, str]], model: str = "llama-3.1-8b", **kwargs):
        """Generate a response and parse it as JSON."""
        response = self.generate(messages, model, is_json=True, **kwargs)
        
        # Parse JSON from response
        try:
            if isinstance(response, dict):
                # If return_metadata=True
                response["message"] = json.loads(response["message"])
            else:
                # If return_metadata=False
                response = json.loads(response)
        except json.JSONDecodeError as e:
            print(f"[LocalModel] Failed to parse JSON response: {e}")
            print(f"[LocalModel] Raw response: {response}")
            raise
        
        return response


# Lazy initialization - cache one instance per (name, attn_implementation, dtype) key.
# Serialized behind a lock: without it, concurrent worker threads race and each
# calls LocalTransformerModel(...) on the same GPU, which with device_map="auto"
# non-deterministically corrupts dtype state and breaks subsequent .generate().
_model_cache: Dict[tuple, "LocalTransformerModel"] = {}
_model_cache_lock = threading.Lock()

def _get_model(
    model_name: str,
    attn_implementation: Optional[str] = None,
    dtype: torch.dtype = torch.float16,
):
    key = (model_name, attn_implementation, dtype)
    # Fast path: avoid lock contention once the model is loaded.
    if key in _model_cache:
        return _model_cache[key]
    with _model_cache_lock:
        if key not in _model_cache:
            _model_cache[key] = LocalTransformerModel(
                model_name, attn_implementation=attn_implementation, dtype=dtype
            )
        return _model_cache[key]

def generate(messages, model="Qwen/Qwen2.5-7B-Instruct", **kwargs):
    return _get_model(model).generate(messages, model, **kwargs)

def generate_json(messages, model="Qwen/Qwen2.5-7B-Instruct", **kwargs):
    return _get_model(model).generate_json(messages, model, **kwargs)
