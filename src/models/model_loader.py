from typing import Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_tokenizer(model_name: str, extra_special_tokens: Optional[List[str]] = None):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    added = 0
    extra_tokens = extra_special_tokens or []
    if extra_tokens:
        added += tokenizer.add_special_tokens({"additional_special_tokens": extra_tokens})

    # Ensure we have a pad token for padding/training
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            added += tokenizer.add_special_tokens({"pad_token": "<pad>"})

    tokenizer.model_max_length = tokenizer.model_max_length or 2048
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"

    # Return tokenizer plus count of new tokens so the model can resize
    tokenizer._added_tokens_count = added  # type: ignore[attr-defined]
    return tokenizer


def build_model(
    model_name: str,
    lora_cfg: Dict,
    tokenizer,
    load_in_4bit: bool = False,
    device_map: str = "auto",
):
    quantization_cfg = (
        {"load_in_4bit": True, "bnb_4bit_compute_dtype": torch.bfloat16}
        if load_in_4bit
        else {}
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        **quantization_cfg,
    )

    # Resize embeddings if we added tokens (pad or control tokens).
    # Disable mean_resizing to avoid issues with meta tensors when using offload/quantization.
    added = getattr(tokenizer, "_added_tokens_count", 0)
    if added > 0 or len(getattr(tokenizer, "additional_special_tokens", [])) > 0:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    # Keep config in sync with tokenizer padding
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model
