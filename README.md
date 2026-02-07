# OpenRLHF Reward Model Training

> Train a reward model from human preference data to score language model response quality -- the critical second step in the RLHF alignment pipeline.

## Overview

### What is this?

A reward model is a neural network that learns to assign scalar quality scores to language model responses. Given a prompt and a response, it outputs a single number indicating how "good" that response is. This workflow trains such a model using human preference data -- pairs of responses where one is labeled as preferred over the other.

### Why use this?

Reinforcement Learning from Human Feedback (RLHF) needs a way to automatically evaluate response quality at scale. Collecting human judgments for every response during RL training is impractical. A trained reward model serves as a proxy for human preferences, enabling automated scoring of millions of responses during PPO training, rejection sampling, or iterative DPO.

### When to use this?

Use this workflow when you have:
- A dataset of human preference pairs (chosen/rejected responses for the same prompt)
- A supervised fine-tuned (SFT) model checkpoint to start from
- A need for a reward signal in downstream RLHF training

**Example use cases:**
- Training a reward model for PPO-based RLHF alignment
- Building a scoring model for rejection sampling (best-of-N selection)
- Creating preference labels for iterative DPO data generation
- Batch scoring model outputs for quality filtering

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ with compatible GPU(s) (A100/H100 recommended)
- At least 1 GPU (multi-GPU recommended for full-scale training)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openrlhf-openrlhf-reward-model-training.git
cd workflow-openrlhf-openrlhf-reward-model-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Multi-GPU training with DeepSpeed (recommended)
deepspeed --module scripts.train \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
    --zero_stage 3 \
    --train_batch_size 256 \
    --learning_rate 9e-6 \
    --max_len 8192 \
    --apply_chat_template \
    --gradient_checkpointing \
    --save_path ./checkpoint/reward_model

# Or use the example shell script
bash scripts/train_rm.sh
```

---

## Project Structure

```
workflow-openrlhf-openrlhf-reward-model-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py             # RewardDataset: preference pair processing
│   │   └── loading.py             # Dataset loading and blending utilities
│   ├── models/
│   │   ├── __init__.py
│   │   ├── reward_model.py        # Model factory with value head attachment
│   │   └── loss.py                # PairWiseLoss and LogExpLoss functions
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py             # RewardModelTrainer training loop
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Strategy, tokenizer, config utilities
├── scripts/
│   ├── train.py                   # Main training entry point
│   ├── evaluate.py                # Evaluation script
│   └── train_rm.sh                # Example DeepSpeed launch script
└── tests/
    ├── __init__.py
    └── test_loss.py               # Unit tests for loss functions
```

**Why this structure?** This follows standard ML training repository conventions. Source code is organized by responsibility (data loading, model definition, training loop, utilities), with clear entry points in `scripts/`. Configuration is separated from code in `config/`, and tests live alongside the source.

---

## Configuration

The default configuration is in `config/default.yaml`. All parameters can be overridden via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--pretrain` | Base model (HuggingFace ID or local path) | `None` |
| `--dataset` | Training dataset (HuggingFace ID or local path) | `None` |
| `--learning_rate` | Learning rate (higher than SFT, typically 5e-6 to 2e-5) | `9e-6` |
| `--train_batch_size` | Global training batch size | `128` |
| `--micro_train_batch_size` | Per-GPU batch size | `1` |
| `--max_epochs` | Training epochs (1 typical to avoid overfitting) | `1` |
| `--max_len` | Maximum sequence length | `512` |
| `--zero_stage` | DeepSpeed ZeRO stage (3 recommended) | `2` |
| `--loss` | Loss function: `sigmoid` or `logexp` | `sigmoid` |
| `--lora_rank` | LoRA rank (0 = disabled, 8-64 for param-efficient) | `0` |
| `--value_head_prefix` | Name of the reward head layer | `score` |
| `--save_path` | Output directory for the trained model | `./checkpoint/reward_model` |

---

## Detailed Usage

### Step-by-Step Guide

The training pipeline follows these steps:

1. **Configure distributed strategy**: Initialize DeepSpeed with ZeRO-3 to shard model states across GPUs
2. **Load model with value head**: Load a pretrained/SFT model and attach a linear layer (hidden_size -> 1) for scalar reward prediction
3. **Prepare preference dataset**: Load chosen/rejected pairs, tokenize, and create batched dataloaders
4. **Setup optimizer and scheduler**: Configure AdamW with cosine LR scheduling
5. **Train the reward model**: Run the pairwise ranking loss (Bradley-Terry model) to maximize the margin between chosen and rejected scores
6. **Save the reward model**: Save model with value head weights and normalization statistics

### Loss Functions

- **`sigmoid` (default)**: Standard Bradley-Terry loss: `-log(sigmoid(chosen - rejected))`. Most commonly used.
- **`logexp`**: Alternative formulation: `log(1 + exp(rejected - chosen))`. Produces larger gradients for hard examples.

### Advanced Options

```bash
# LoRA for parameter-efficient training
deepspeed --module scripts.train \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --lora_rank 64 --lora_alpha 64 \
    ...

# 4-bit quantization (QLoRA)
deepspeed --module scripts.train \
    --load_in_4bit --lora_rank 64 \
    ...

# W&B logging
deepspeed --module scripts.train \
    --use_wandb true \
    --wandb_project my_reward_model \
    ...

# Custom dataset with explicit keys
deepspeed --module scripts.train \
    --dataset my_org/my_preference_data \
    --chosen_key preferred \
    --rejected_key rejected \
    --prompt_key instruction \
    ...
```

### Evaluation

After training, evaluate the model on a held-out preference set:

```bash
python scripts/evaluate.py \
    --pretrain ./checkpoint/reward_model \
    --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
    --max_len 8192 \
    --max_samples 10000
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Docstrings use Google-style formatting.

---

## References

- [OpenRLHF Repository](https://github.com/OpenRLHF/OpenRLHF) -- Source framework
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) -- InstructGPT paper (RLHF pipeline)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861) -- Anthropic's reward model training approach
- [DeepSpeed Documentation](https://www.deepspeed.ai/docs/) -- Distributed training framework
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) -- Model loading and tokenization

---

## License

This project is based on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), which is licensed under the Apache License 2.0.
