"""
Model backend switcher - routes to model_openai or model_local based on model name.
Automatically detects model type from the model name passed to generate functions.
"""

import os
from typing import List, Dict, Any

_MODEL_BACKEND_OVERRIDE = os.environ.get("MODEL_BACKEND", None)

def is_openai_model(model_name: str) -> bool:
    """Check if a model name is an OpenAI model."""
    openai_prefixes = ["gpt-", "o1", "o3", "ft:"]
    return any(model_name.startswith(prefix) for prefix in openai_prefixes)

def is_local_model(model_name: str) -> bool:
    """Check if a model name is a local transformer model (Llama, Qwen, Mistral, etc)."""
    local_prefixes = [
        "llama", "meta-llama",  # Llama models
        "qwen",  # Qwen models
        "phi", "microsoft",  # Microsoft Phi-3 / Phi-4
        "olmo", "allenai",  # AllenAI OLMo / OLMo 2ß
    ]
    return any(model_name.lower().startswith(prefix) for prefix in local_prefixes)

def determine_backend(model_name: str) -> str:
    """Determine which backend to use based on model name."""
    if _MODEL_BACKEND_OVERRIDE:
        return _MODEL_BACKEND_OVERRIDE

    if is_local_model(model_name):
        return "local"
    else:
        return "openai"

def get_generate_function(model_name: str):
    """Get the appropriate generate function based on model name."""
    backend = determine_backend(model_name)
    if backend == "local":
        from model_local import generate
        return generate
    else:
        from model_openai import generate
        return generate

def get_generate_json_function(model_name: str):
    """Get the appropriate generate_json function based on model name."""
    backend = determine_backend(model_name)
    if backend == "local":
        from model_local import generate_json
        return generate_json
    else:
        from model_openai import generate_json
        return generate_json

# Default exports - these will route based on model name
def generate(messages: List[Dict[str, str]], model: str = "gpt-4o-mini", **kwargs):
    """Route to appropriate generate function based on model name."""
    func = get_generate_function(model)
    return func(messages, model, **kwargs)

def generate_json(messages: List[Dict[str, str]], model: str = "gpt-4o-mini", **kwargs):
    """Route to appropriate generate_json function based on model name."""
    func = get_generate_json_function(model)
    return func(messages, model, **kwargs)

def get_model_signature(model_type: str) -> str:
    """Get a standardized model signature for logging.
    
    Maps the evaluation names of the five FiC backbones (see README) to full
    HuggingFace model identifiers, e.g. 'Qwen2.5-7B' -> 'Qwen/Qwen2.5-7B-Instruct'.
    Any other name is returned unchanged.
    """
    # Llama models
    if model_type == 'llama-3.1':
        return "meta-llama/Llama-3.1-8B-Instruct"
    elif model_type.lower() == 'llama-3.2-3b':
        return "meta-llama/Llama-3.2-3B-Instruct"
    # Qwen models
    if model_type.lower() == 'qwen2.5-7b':
        return "Qwen/Qwen2.5-7B-Instruct"
    # Microsoft Phi-4 (14B). needs transformers >= 4.47.
    elif model_type.lower() == 'phi-4':
        return "microsoft/phi-4"
    # AllenAI OLMo 2 Instruct. needs transformers >= 4.47.
    elif model_type.lower() == 'olmo-2-13b':
        return "allenai/OLMo-2-1124-13B-Instruct"
    # If not mapped, return as-is (assumes it's already a full model identifier)
    else:
        return model_type