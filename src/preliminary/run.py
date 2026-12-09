import argparse
import json
import re
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi
from tqdm import tqdm

from src.lantern_generate.generate import generate
from src.models import load_model
from src.models.utils import apply_latent_compression
from src.preliminary.data import load_eval, prepare_sample


@torch.inference_mode()
def rollout(model, inputs, oracle=None, k=0, max_new_tokens=526, record_predictions=True):
    base_model = model.get_base_model() if hasattr(model, "peft_config") else model
    base_model.rope_deltas = None
    base_model.model.rope_deltas = None
    injected = None if oracle is None else oracle.unsqueeze(0).to(model.device, model.dtype)
    output = model.generate(
        **inputs,
        custom_generate=partial(
            generate, gt_latent_embeds=injected, oracle_prefix_length=k,
            record_latent_predictions=record_predictions,
        ),
        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        use_cache=True, return_dict_in_generate=True, output_attentions=False,
        output_hidden_states=False, output_scores=False, output_logits=False,
    )
    fed = output.latent_embeds[0] if output.latent_embeds else []
    predicted = output.predicted_latents[0] if output.predicted_latents else []
    return {
        "token_ids": output.sequences[0, inputs["input_ids"].shape[1]:].cpu(),
        "fed_latents": torch.stack(fed).detach().cpu() if fed else None,
        "predictions": torch.stack(predicted).detach().cpu() if predicted else None,
    }


def replay_answer(model, inputs, sequence, max_new_tokens=526):
    return rollout(model, inputs, oracle=sequence, k=None, max_new_tokens=max_new_tokens, record_predictions=False)


def describe(output, processor, model, answer):
    ids = output["token_ids"].tolist()
    text = processor.decode(ids, skip_special_tokens=False)
    match = re.search(r"<answer>\s*([a-d])\s*</answer>", text, re.IGNORECASE)
    predicted = match.group(1).lower() if match else None
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])
    return {
        "text": text, "token_ids": ids, "prediction": predicted, "correct": predicted == answer,
        "parse_failed": predicted is None, "truncated": not ids or ids[-1] not in eos,
        "n_tokens": len(ids), "n_latents": ids.count(model.config.lvr_sep_id),
    }


def check_block(output, model, reference=None):
    ids = output["token_ids"].tolist()
    start, sep, end = model.config.lvr_start_id, model.config.lvr_sep_id, model.config.lvr_end_id
    size = model.config.latent_size
    if ids.count(start) != 1 or ids.count(end) != 1 or ids.count(sep) != size:
        raise ValueError("Expected exactly one complete latent block")
    first, last = ids.index(start), ids.index(end)
    if ids[first + 1:last] != [sep] * size:
        raise ValueError("Latent boundary/slot mismatch")
    z = output["fed_latents"]
    if z is None or z.shape != (size, model.config.hidden_size) or not torch.isfinite(z).all():
        raise ValueError("Invalid latent tensor")
    predicted = output["predictions"]
    if predicted is not None and (predicted.shape != z.shape or not torch.isfinite(predicted).all()):
        raise ValueError("Invalid predicted latent tensor")
    if reference is not None:
        ref = reference["token_ids"].tolist()
        if ids[:first + 1] != ref[:ref.index(start) + 1]:
            raise AssertionError("Text before the latent block changed between conditions")


def check_replay(original, replayed, config):
    if not torch.equal(original["token_ids"], replayed["token_ids"]):
        raise AssertionError("Rollout and replay token IDs differ")
    torch.testing.assert_close(
        original["fed_latents"], replayed["fed_latents"],
        atol=config["latent_atol"], rtol=config["latent_rtol"],
    )


def run_sample(model, processor, sample, config, record, tensors, verify=False):
    inputs, oracle_inputs = prepare_sample(sample, processor)
    inputs = inputs.to(model.device)
    oracle_inputs = {key: value.to(model.device) for key, value in oracle_inputs.items()}
    with torch.inference_mode():
        oracle = apply_latent_compression(model, **oracle_inputs, latent_size=8)[0].cpu()
    if oracle.shape != (8, model.config.hidden_size) or not torch.isfinite(oracle).all():
        raise ValueError("Invalid oracle tensor")
    tensors["oracle"] = oracle
    budget = config["max_new_tokens"]

    def save_answer(name, output):
        record["groups"][name] = describe(output, processor, model, record["answer"])
        if name in ("fr", "oracle"):
            k = 0 if name == "fr" else 8
            record["groups"][f"fresh_{k}"] = record["groups"][name]
            record["groups"][f"cached_{k}"] = record["groups"][name]

    def save_rollout(name, output):
        record.setdefault("rollouts", {})[name] = describe(output, processor, model, record["answer"])

    fr = rollout(model, inputs, max_new_tokens=budget)
    save_answer("fr_original", fr)
    tensors["fr"] = fr["predictions"]
    check_block(fr, model)
    tf = rollout(model, inputs, oracle=oracle, k=8, max_new_tokens=budget)
    save_rollout("tf", tf)
    tensors["tf"] = tf["predictions"]
    check_block(tf, model, fr)
    torch.testing.assert_close(
        fr["predictions"][0], tf["predictions"][0],
        atol=config["latent_atol"], rtol=config["latent_rtol"],
    )
    torch.testing.assert_close(tf["fed_latents"], oracle.to(tf["fed_latents"]), atol=0, rtol=0)

    replays = {}
    for name in ("fr", "tf", "oracle"):
        out = replay_answer(model, inputs, tensors[name], budget)
        save_answer(name, out)
        check_block(out, model, fr)
        replays[name] = out
    check_replay(fr, replays["fr"], config)
    check_replay(tf, replays["oracle"], config)

    if verify:
        baseline = rollout(model, inputs, max_new_tokens=budget, record_predictions=False)
        check_replay(baseline, fr, config)
        zero = rollout(model, inputs, oracle=oracle, k=0, max_new_tokens=budget)
        check_replay(fr, zero, config)

    for k in config["prefix_lengths"]:
        if k in (0, 8):
            continue
        fresh = rollout(model, inputs, oracle=oracle, k=k, max_new_tokens=budget)
        save_rollout(f"fresh_{k}", fresh)
        tensors[f"fresh_{k}"] = fresh["fed_latents"]
        check_block(fresh, model, fr)
        cached = torch.cat([oracle[:k], tensors["fr"][k:]])
        for name, sequence in ((f"fresh_{k}", fresh["fed_latents"]), (f"cached_{k}", cached)):
            out = replay_answer(model, inputs, sequence, budget)
            save_answer(name, out)
            check_block(out, model, fr)
            if name.startswith("fresh"):
                check_replay(fresh, out, config)
    record["checks_passed"] = True


def main():
    parser = argparse.ArgumentParser(description="Run the three preliminary latent diagnostics.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be positive")
    if args.start_index < 0:
        parser.error("--start-index must be nonnegative")
    if config["max_new_tokens"] <= 0 or config["bootstrap_samples"] <= 0:
        parser.error("Token and bootstrap budgets must be positive")
    if not set(config["prefix_lengths"]).issubset(range(9)) or not {0, 8}.issubset(config["prefix_lengths"]):
        parser.error("prefix_lengths must contain 0 and 8, and use values in [0, 8]")
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    output_dir = args.output_dir or Path("results/preliminary") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Use an empty output directory: {output_dir}")

    api = HfApi()
    model_revision = config["model"].get("revision") or "main"
    if not Path(config["model"]["base_model"]).is_dir() and not re.fullmatch(r"[0-9a-fA-F]{40}", model_revision):
        config["model"]["revision"] = api.model_info(
            config["model"]["base_model"], revision=model_revision,
        ).sha
    data_revision = config["data"].get("revision") or "main"
    if not re.fullmatch(r"[0-9a-fA-F]{40}", data_revision):
        config["data"]["revision"] = api.dataset_info(
            config["data"]["repo_id"], revision=data_revision,
        ).sha
    dataset = load_eval(config["data"])
    total = len(dataset)
    if args.start_index >= total:
        parser.error("--start-index is outside the evaluation split")
    end_index = total if args.max_samples is None else min(args.start_index + args.max_samples, total)
    dataset = dataset.select(range(args.start_index, end_index))
    sample_ids = [int(value) for value in dataset["sample_id"]]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample IDs in the evaluation split")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "samples").mkdir()
    manifest = {
        "config": config, "sample_ids": sample_ids, "eval_size": total,
        "start_index": args.start_index, "end_index": end_index,
        "subset": len(dataset) != total,
        "answer_rule": "First <answer>a-d</answer> match, ignoring case and surrounding whitespace; no fallback.",
        "retrieval_tie_rule": "Descending cosine, stable ascending sample_id for exact ties.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    model_kwargs = dict(config["model"])
    model_ref = model_kwargs.pop("base_model")
    model_kwargs.pop("model_class", None)
    dtype = getattr(torch, model_kwargs.pop("torch_dtype"))
    model_kwargs["use_cache"] = True
    model, processor = load_model(model_ref, compute_dtype=dtype, **model_kwargs)
    model.eval().requires_grad_(False)
    processor.tokenizer.padding_side = "left"
    if model.config.latent_size != 8:
        raise ValueError("This study requires the checkpoint's eight latent slots")
    for token in ("start", "sep", "end"):
        if processor.tokenizer.convert_tokens_to_ids(f"<|lvr_{token}|>") != getattr(model.config, f"lvr_{token}_id"):
            raise ValueError(f"Tokenizer/config mismatch for lvr_{token}")

    with (output_dir / "results.jsonl").open("w") as results:
        for index in tqdm(range(len(dataset)), desc="Preliminary study"):
            sample_id = sample_ids[index]
            record = {"sample_id": sample_id, "groups": {}, "status": "ok", "checks_passed": False}
            tensors = {}
            try:
                sample = dataset[index]
                record.update({
                    "answer": sample["answer"].strip().lower(),
                    "shape_C_family": sample.get("shape_C_family"),
                    "transform_description": sample.get("transform_description"),
                })
                if record["answer"] not in "abcd" or len(record["answer"]) != 1:
                    raise ValueError("Invalid ground-truth answer")
                run_sample(model, processor, sample, config, record, tensors, index < config["verification_samples"])
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
                tqdm.write(f"Sample {sample_id}: {record['error']}")
                if isinstance(exc, (AssertionError, RuntimeError)):
                    raise
            finally:
                torch.save(tensors, output_dir / "samples" / f"{sample_id}.pt")
                results.write(json.dumps(record, ensure_ascii=False) + "\n")
                results.flush()
    print(f"Results saved to {output_dir}; analyze with python -m src.preliminary.analyze {output_dir}")


if __name__ == "__main__":
    main()
