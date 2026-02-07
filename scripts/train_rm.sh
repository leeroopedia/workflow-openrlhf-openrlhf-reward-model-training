#!/bin/bash
# =============================================================================
# Reward Model Training - Example Launch Script
# =============================================================================
# Train a reward model using DeepSpeed with ZeRO-3 parallelism.
#
# Prerequisites:
#   - Multiple GPUs (recommended: 4-8 x A100/H100)
#   - DeepSpeed installed: pip install deepspeed
#   - Flash Attention 2 installed: pip install flash-attn
#
# Usage:
#   bash scripts/train_rm.sh          # Local multi-GPU
#   bash scripts/train_rm.sh slurm    # Submit to SLURM
# =============================================================================

set -x

read -r -d '' training_commands <<EOF
scripts.train \
   --save_path ./checkpoint/llama3-8b-rm \
   --save_steps -1 \
   --logging_steps 1 \
   --eval_steps -1 \
   --train_batch_size 256 \
   --micro_train_batch_size 1 \
   --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
   --param_dtype bf16 \
   --max_epochs 1 \
   --max_len 8192 \
   --zero_stage 3 \
   --learning_rate 9e-6 \
   --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
   --apply_chat_template \
   --chosen_key chosen \
   --rejected_key rejected \
   --attn_implementation flash_attention_2 \
   --load_checkpoint \
   --packing_samples \
   --gradient_checkpointing
EOF
   # --use_wandb [WANDB_TOKEN] or True (use wandb login first)
   # --lora_rank 64 --lora_alpha 64   # Enable LoRA for parameter-efficient training

if [[ ${1} != "slurm" ]]; then
    deepspeed --module $training_commands
fi
