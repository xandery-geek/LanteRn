import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from huggingface_hub import snapshot_download
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

from src.models import load_model
from src.models.utils import apply_latent_compression


@torch.inference_mode()
def encode_images(model, processor, images):
    messages = [[{"role": "assistant", "content": [
        {"type": "image", "image": image.convert("RGB")},
    ]}] for image in images]
    texts = [processor.apply_chat_template(message, tokenize=False) for message in messages]
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=texts, images=image_inputs, padding=True, return_tensors="pt")
    return apply_latent_compression(
        model,
        latent_values=inputs["pixel_values"].to(model.device),
        latent_grid_thw=inputs["image_grid_thw"].to(model.device),
        latent_size=model.config.latent_size,
    ).cpu()


def main():
    parser = argparse.ArgumentParser(description="Compute per-slot oracle means over the full train split.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty")

    config = yaml.safe_load(args.config.read_text())
    model_config, data_config = config["model"], config["data"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    torch.manual_seed(config["seed"])

    data_snapshot = snapshot_download(
        data_config["repo_id"], repo_type="dataset", revision=data_config.get("revision"),
        allow_patterns=["data/train-*.parquet"], max_workers=1,
    )
    train_files = sorted((Path(data_snapshot) / "data").glob("train-*.parquet"))
    if not train_files:
        raise FileNotFoundError("No train parquet files in the dataset snapshot")
    dataset = load_dataset("parquet", data_files={"train": [str(p) for p in train_files]}, split="train")
    dataset = dataset.select_columns(["sample_id", "intermediate_image"])
    sample_ids = [int(value) for value in dataset["sample_id"]]
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Expected a nonempty train split with unique sample IDs")
    print(f"Train samples: {len(dataset)}", flush=True)

    model_kwargs = dict(model_config)
    model_ref = model_kwargs.pop("base_model")
    model_kwargs.pop("model_class", None)
    dtype = getattr(torch, model_kwargs.pop("torch_dtype"))
    model_kwargs["device_map"] = args.device
    model_kwargs["use_cache"] = False
    model, processor = load_model(model_ref, compute_dtype=dtype, **model_kwargs)
    model.eval().requires_grad_(False)
    processor.tokenizer.padding_side = "left"
    size, width = model.config.latent_size, model.config.hidden_size

    total = torch.zeros(size, width, dtype=torch.float64)
    total_square = torch.zeros_like(total)
    count = 0
    for start in tqdm(range(0, len(dataset), args.batch_size), desc="Train oracle encoding", mininterval=10):
        batch = dataset[start:start + args.batch_size]
        latents = encode_images(model, processor, batch["intermediate_image"])
        if latents.shape != (len(batch["sample_id"]), size, width) or not torch.isfinite(latents).all():
            raise ValueError(f"Invalid train oracle batch at row {start}")
        values = latents.double()
        total += values.sum(dim=0)
        total_square += values.square().sum(dim=0)
        count += len(values)

    if count != len(dataset):
        raise AssertionError("The encoded sample count differs from the full train split")
    mean = total / count
    variance = (total_square / count - mean.square()).clamp_min(0)
    torch.save({"mean": mean, "variance": variance, "count": count}, args.output_dir / "train_oracle_mean.pt")
    finished = datetime.now(timezone.utc)
    summary = {
        "status": "complete", "count": count, "mean_shape": list(mean.shape),
        "model": model_config, "data": {**data_config, "split": "train", "filename": None},
        "sample_ids": sample_ids,
        "device": args.device, "batch_size": args.batch_size,
        "accumulation_dtype": "float64", "oracle_dtype": str(latents.dtype),
        "weighting": "Each train row contributes once; repeated images retain their dataset frequency.",
        "variance_definition": "Population variance, denominator=count, per slot and coordinate.",
        "started_at": started.isoformat(), "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "slots": [{
            "slot": slot + 1,
            "mean_norm": mean[slot].norm().item(),
            "variance_trace": variance[slot].sum().item(),
            "common_energy_fraction": (mean[slot].square().sum() / (total_square[slot].sum() / count)).item(),
        } for slot in range(size)],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "count", "mean_shape", "slots")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
