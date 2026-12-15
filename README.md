# LantErn: Latent Visual Reasoning


## Papers

This codebase covers two works:

**1. LantErn: Latent Visual Reasoning in Vision-Language Models**
[![arXiv](https://img.shields.io/badge/arXiv-2603.25629-b31b1b.svg)](https://arxiv.org/abs/2603.25629)
> Introduces Latent Visual Reasoning (LVR) tokens — compressed visual embeddings interleaved with text during reasoning. Extends Qwen2.5-VL with SFT and GRPO training to emit non-verbalized visual representations.

**2. What's Holding Back Latent Visual Reasoning?** (NeurIPS 2026) [![arXiv](https://img.shields.io/badge/arXiv-2605.18445-b31b1b.svg)](https://arxiv.org/abs/2605.18445)
> Follow-up work using the Tetris synthetic analogy benchmark to diagnose what prevents LVR from working. Isolates representation failure from interface/routing failure via controlled experiments.

**Models on HuggingFace:** [AGViveiros/lantern-models](https://huggingface.co/collections/AGViveiros/lantern-models)

| Model | Description |
|-------|-------------|
| [AGViveiros/LanteRn-3B-SFT](https://huggingface.co/AGViveiros/LanteRn-3B-SFT) | 3B model SFT on VisCoT visual question answering with reasoning traces |
| [AGViveiros/LanteRn-3B-RL](https://huggingface.co/AGViveiros/LanteRn-3B-RL) | 3B model GRPO fine-tuned from SFT checkpoint |
| [AGViveiros/LanteRn-3B-Tetris](https://huggingface.co/AGViveiros/LanteRn-3B-Tetris) | 3B model fine-tuned on the Tetris analogy benchmark |

---

## Overview

LantErn extends Qwen2.5-VL to produce interleaved text and **Latent Visual Reasoning (LVR)** tokens. Instead of always describing what it sees in words, the model can emit compressed visual embeddings (`<|lvr_start|>...<|lvr_end|>`) during its reasoning chain.

**Special tokens:**
- `<|lvr_start|>` — begins a latent reasoning block
- `<|lvr_sep|>` — placeholder replaced by compressed visual embeddings during training
- `<|lvr_end|>` — ends a latent reasoning block

**Training loss:** `CE_loss(text tokens) + γ · MSE_loss(latent positions)`

---

## Installation

```bash
git clone https://github.com/GuilhermeViveiros/LantErn.git
cd LantErn
pip install -r requirements.txt
```

---

## Training

### SFT — VisCoT (3B)
```bash
sbatch scripts/finetune_lantern_sft_3b.sh
```

### SFT — VisCoT (7B)
```bash
sbatch scripts/finetune_lantern_sft_7b.sh
```

### SFT — Tetris (LVR model)
```bash
sbatch scripts/finetune_tetris_sft_3b.sh
```

### SFT — Tetris (two GPUs)

```bash
bash scripts/finetune_tetris_sft_2gpu.sh
```

Uses Conda `lvr` and [`configs/tetris_sft_2gpu.yaml`](configs/tetris_sft_2gpu.yaml).

### SFT — Tetris (LoRA, two GPUs)

```bash
bash scripts/finetune_tetris_sft_2gpu.sh configs/tetris_sft_2gpu_lora.yaml
```

Settings are in [`configs/tetris_sft_2gpu_lora.yaml`](configs/tetris_sft_2gpu_lora.yaml).

### SFT — Tetris (NTP baseline, no LVR)
```bash
sbatch scripts/finetune_tetris_ntp_3b.sh
```

### GRPO (RL fine-tuning from SFT checkpoint)
```bash
sbatch scripts/finetune_lantern_rl_3b.sh
```

Key hyperparameters (see `src/params.py` for all defaults):

| Param | Description | Default |
|-------|-------------|---------|
| `--latent_size` | Number of LVR tokens per block | `-1` (dynamic) |
| `--gamma` | Weight on latent loss (added to CE) | `0.1` |
| `--latent_loss_type` | `mse` \| `infonce` \| `cosine` | `mse` |
| `--freeze_vision_tower` | Freeze vision encoder | `True` |
| `--use_lvr` | Enable LVR tokens (False = NTP baseline) | `True` |

Add `--dummy True` to any training command to run on the first 1000 samples for quick testing.

---

## Evaluation

### VisCoT / BLINK / V* (combined)
```bash
python -m evals.viscot_blink_vstar_eval \
    --model_ref /path/to/checkpoint \
    --benchmarks viscot blink vstar \
    --output_dir results/
```

### Latent Retrieval (R@k, MRR)
```bash
python -m evals.latent_retrieval_eval \
    --model_ref /path/to/checkpoint \
    --output_dir results/latent_retrieval
```

### OOD Generalization (Tetris held-out shapes)
```bash
python -m evals.generalization \
    --checkpoints_dir /path/to/checkpoints \
    --held_out_path /path/to/analogy_data/held_out/held_out.json \
    --eval_path /path/to/analogy_data/eval.json \
    --n_samples 200 --batch_size 8
```

### Preliminary study (TF / FR, prefix intervention, replay)

```bash
conda activate lvr
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    python -m src.preliminary.run --max-samples 5 --output-dir results/preliminary/smoke
python -m src.preliminary.analyze results/preliminary/smoke
```

Remove `--max-samples` and use a new output directory for the full eval split.
See [`src/preliminary/config.yaml`](src/preliminary/config.yaml) and
[the study protocol](docs/preliminary-study.md#65-运行与输出) for details.

---

## Tetris Synthetic Benchmark

The Tetris benchmark (`synthetic/Tetris/`) is a controlled analogy task used in Paper 2. The model is given a visual analogy over Tetris pieces and must identify the correct transformation applied to a query shape.

Generate the dataset:
```bash
# Training + eval split
python -m synthetic.Tetris.create_dataset \
    --output_dir /path/to/analogy_data

# Held-out shapes (for generalization eval)
python -m synthetic.Tetris.create_dataset \
    --output_dir /path/to/analogy_data \
    --held_out
```

---

## Data Format (SFT)

```json
{
  "question": "...",
  "img_path": "/path/to/image.jpg",
  "bboxs": [[x1, y1, x2, y2], ...],
  "reasoning_traces": {
    "pre_visual_text_think": "...",
    "post_visual_latent_reasoning": ["...", "..."],
    "text_think": "...",
    "answer": "..."
  }
}
```

`len(bboxs)` must equal `len(post_visual_latent_reasoning)`.

---

## Project Structure

```
LantErn/
├── src/
│   ├── models/             # load_model(), patched Qwen2.5-VL forward
│   ├── train/              # train_sft.py, train_grpo.py
│   ├── trainer/            # LantErnSFTrainer, LantErnGRPOTrainer
│   ├── lantern_generate/   # Custom token-by-token generation loop
│   ├── datasets/           # SFT dataset loaders (viscot, tetris, monet)
│   ├── rl/                 # GRPO reward functions
│   └── params.py           # All config dataclasses
├── evals/
│   ├── viscot_blink_vstar_eval.py   # Main eval (VisCoT, BLINK, V*)
│   ├── latent_retrieval_eval.py     # Retrieval metrics (R@k, MRR)
│   └── generalization.py            # OOD generalization on Tetris
├── synthetic/Tetris/       # Tetris analogy dataset generator
├── scripts/                # SLURM training scripts + DeepSpeed configs
└── experiments/            # Analysis notebooks and notes
```

## Fixes

- **Dynamic Padding:** Padding to the longest sequence by batch.
- **EOS supervision:** Include `<|im_end|>` in Tetris LVR/NTP labels so training teaches the model to stop after its answer.
- **Vision freezing:** Restrict LLM freezing/unfreezing to the language model, preserving the vision encoder and merger freeze settings.
- **DeepSpeed gradient scaling:** Pin `deepspeed==0.18.4` to fix the repeated gradient-accumulation scaling in 0.18.3 that distorted the relative CE/MSE gradient weights.
- **Evaluation coverage:** Run all four latent conditions (`gt`, `own`, `zeros`, `random`) with any GPU count, including one or two GPUs; ensure a full Tetris evaluation at the final training step.
- **Checkpoint handling:** Select the latest SFT checkpoint by numeric step, save the processor/tokenizer with checkpoints, and restrict the final processor save to rank zero.
- **Initialization seed:** Set the seed before model loading and LVR token initialization, rather than waiting for Trainer construction.
