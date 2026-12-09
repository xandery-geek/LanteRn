import logging
from pathlib import Path
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoProcessor, GenerationConfig

logger = logging.getLogger("LantErn-Trainer")


def apply_lora(model, processor, lora_config, *, base_revision=None):
    if not isinstance(lora_config, dict) or not lora_config.get("target_modules"):
        raise ValueError("lora must be a mapping with explicit target_modules")
    config = dict(lora_config)
    if "trainable_token_indices" in config:
        raise ValueError("trainable_token_indices are derived from the processor's LVR tokens")
    config["trainable_token_indices"] = [processor.lvr_start_id, processor.lvr_sep_id, processor.lvr_end_id]
    config["revision"] = base_revision
    model = get_peft_model(model, LoraConfig(**config))

    counts = dict(language=0, vision=0, merger=0, tokens=0)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "trainable_tokens_delta" in name:
            group = "tokens"
        elif "lora_" not in name:
            raise ValueError(f"Unexpected trainable base parameter in LoRA mode: {name}")
        elif ".merger." in name:
            group = "merger"
        elif ".visual." in name:
            group = "vision"
        else:
            group = "language"
        counts[group] += param.numel()
    logger.info("LoRA trainable parameters: %s; total=%d", counts, sum(counts.values()))
    return model


def load_adapter_model(model_ref, compute_dtype, use_cache, **kwargs):
    from src.models import load_model

    path = Path(model_ref)
    adapter_config = PeftConfig.from_pretrained(path, local_files_only=True)
    base_ref = adapter_config.base_model_name_or_path
    if not base_ref or (Path(base_ref) / "adapter_config.json").exists():
        raise ValueError("Adapter must reference an original base model, not another adapter")
    saved_config = AutoConfig.from_pretrained(path, local_files_only=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    kwargs.pop("revision", None)
    model, _ = load_model(
        base_ref, compute_dtype=compute_dtype, use_cache=use_cache,
        revision=adapter_config.revision, **kwargs,
    )
    vocab_size = saved_config.text_config.vocab_size
    if vocab_size != len(processor.tokenizer):
        raise ValueError("Adapter tokenizer size does not match its saved model config")
    model.resize_token_embeddings(vocab_size)
    for field in ("latent_size", "lvr_start_id", "lvr_sep_id", "lvr_end_id"):
        value = getattr(saved_config, field)
        if field.endswith("_id"):
            token = f"<|{field[:-3]}|>"
            if processor.tokenizer.convert_tokens_to_ids(token) != value:
                raise ValueError(f"Adapter tokenizer does not match {field}={value}")
        setattr(model.config, field, value)
        setattr(processor, field, value)
    model.config.additional_special_tokens = saved_config.additional_special_tokens
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model = PeftModel.from_pretrained(model, path, is_trainable=False)
    return model, processor
