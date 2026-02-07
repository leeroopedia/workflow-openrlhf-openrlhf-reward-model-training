#!/usr/bin/env python3
"""
Reward Model Training Script

Trains a reward model from human preference data to score language model
response quality. The model learns to assign higher scalar rewards to
preferred (chosen) responses over dispreferred (rejected) ones.

Usage:
    # Single GPU (for testing)
    python scripts/train.py --pretrain meta-llama/Llama-3-8b --dataset my_dataset

    # Multi-GPU with DeepSpeed
    deepspeed --module scripts.train \\
        --pretrain OpenRLHF/Llama-3-8b-sft-mixture \\
        --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \\
        --zero_stage 3 \\
        --train_batch_size 256 \\
        --learning_rate 9e-6 \\
        --max_len 8192

    # Show all options
    python scripts/train.py --help
"""

import argparse
import math
import os
import logging
from datetime import datetime

from transformers.trainer import get_scheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train(args):
    """Execute the full reward model training pipeline.

    Steps:
        1. Configure distributed training strategy (DeepSpeed ZeRO)
        2. Load pretrained model with value head for scalar reward prediction
        3. Prepare preference dataset (chosen/rejected pairs)
        4. Setup optimizer and learning rate scheduler
        5. Train the reward model with pairwise ranking loss
        6. Save the trained reward model
    """
    # --- Step 1: Configure distributed strategy ---
    from src.utils.helpers import get_strategy, get_tokenizer
    from src.models.reward_model import get_llm_for_sequence_regression
    from src.data.loading import blending_datasets
    from src.data.dataset import RewardDataset
    from src.training.trainer import RewardModelTrainer

    logger.info("Step 1: Configuring distributed training strategy...")
    strategy = get_strategy(args)
    strategy.setup_distributed()

    # --- Step 2: Load model with value head ---
    logger.info("Step 2: Loading model with value head...")
    model = get_llm_for_sequence_regression(
        args.pretrain,
        "reward",
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        ds_config=strategy.get_ds_train_config(is_actor=False),
        init_value_head=True,
        value_head_prefix=args.value_head_prefix,
        packing_samples=args.packing_samples,
    )

    tokenizer = get_tokenizer(args.pretrain, model, "left", strategy, use_fast=not args.disable_fast_tokenizer)
    strategy.print(model)

    # --- Step 3: Prepare preference dataset ---
    logger.info("Step 3: Preparing preference dataset...")
    optim = strategy.create_optimizer(model, lr=args.learning_rate, betas=args.adam_betas, weight_decay=args.l2)

    train_data = blending_datasets(
        args.dataset,
        args.dataset_probs,
        strategy,
        args.seed,
        max_count=args.max_samples,
        dataset_split=args.dataset_split,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))
    train_dataset = RewardDataset(train_data, tokenizer, args.max_len, strategy, input_template=args.input_template)

    train_dataloader = strategy.setup_dataloader(
        train_dataset, args.micro_train_batch_size, True, True, train_dataset.collate_fn,
    )

    # Evaluation dataset
    if getattr(args, "eval_dataset", None):
        eval_data = blending_datasets(
            args.eval_dataset, None, strategy, dataset_split=args.eval_split,
        )
    else:
        eval_data = train_data.select(range(min(args.max_samples, int(len(train_data) * 0.01))))

    eval_dataset = RewardDataset(eval_data, tokenizer, args.max_len, strategy, input_template=args.input_template)
    eval_dataloader = strategy.setup_dataloader(
        eval_dataset, args.micro_train_batch_size, True, False, eval_dataset.collate_fn,
    )

    # --- Step 4: Setup optimizer and scheduler ---
    logger.info("Step 4: Setting up optimizer and scheduler...")
    num_update_steps_per_epoch = len(train_dataset) // args.train_batch_size
    max_steps = math.ceil(args.max_epochs * num_update_steps_per_epoch)

    scheduler = get_scheduler(
        args.lr_scheduler,
        optim,
        num_warmup_steps=math.ceil(max_steps * args.lr_warmup_ratio),
        num_training_steps=max_steps,
        scheduler_specific_kwargs={"min_lr": args.learning_rate * 0.1},
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": args.gradient_checkpointing_use_reentrant}
        )

    (model, optim, scheduler) = strategy.prepare((model, optim, scheduler))

    # Load checkpoint if available
    consumed_samples = 0
    if args.load_checkpoint and os.path.exists(args.ckpt_path):
        _, states = strategy.load_ckpt(model, args.ckpt_path)
        consumed_samples = states["consumed_samples"]
        strategy.print(f"Loaded checkpoint: {args.ckpt_path}, consumed_samples: {consumed_samples}")

    os.makedirs(args.save_path, exist_ok=True)

    # --- Step 5: Train the reward model ---
    logger.info("Step 5: Training the reward model...")
    trainer = RewardModelTrainer(
        model=model,
        strategy=strategy,
        optim=optim,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        scheduler=scheduler,
        max_norm=args.max_norm,
        max_epochs=args.max_epochs,
        loss=args.loss,
        save_hf_ckpt=args.save_hf_ckpt,
        disable_ds_ckpt=args.disable_ds_ckpt,
    )
    trainer.fit(args, consumed_samples, num_update_steps_per_epoch)

    # --- Step 6: Save the reward model ---
    logger.info("Step 6: Saving the reward model...")
    strategy.print("Saving value_head_prefix in config")
    unwrap_model = strategy._unwrap_model(model)
    unwrap_model.config.value_head_prefix = args.value_head_prefix

    strategy.save_model(model, tokenizer, args.save_path)
    logger.info(f"Reward model saved to {args.save_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- Checkpoint ---
    ckpt = parser.add_argument_group("Checkpointing")
    ckpt.add_argument("--save_path", type=str, default="./checkpoint/reward_model")
    ckpt.add_argument("--save_steps", type=int, default=-1, help="Steps between saves (-1 = no intermediate)")
    ckpt.add_argument("--save_hf_ckpt", action="store_true", default=False)
    ckpt.add_argument("--disable_ds_ckpt", action="store_true", default=False)
    ckpt.add_argument("--logging_steps", type=int, default=1)
    ckpt.add_argument("--eval_steps", type=int, default=-1, help="Steps between evals (-1 = once per epoch)")
    ckpt.add_argument("--ckpt_path", type=str, default="./checkpoint/checkpoints_rm")
    ckpt.add_argument("--max_ckpt_num", type=int, default=3)
    ckpt.add_argument("--max_ckpt_mem", type=int, default=int(1e8))
    ckpt.add_argument("--load_checkpoint", action="store_true", default=False)
    ckpt.add_argument("--use_ds_universal_ckpt", action="store_true", default=False)

    # --- DeepSpeed ---
    ds = parser.add_argument_group("DeepSpeed")
    ds.add_argument("--max_norm", type=float, default=1.0, help="Gradient clipping norm")
    ds.add_argument("--gradient_checkpointing", action="store_true", default=False)
    ds.add_argument("--seed", type=int, default=42)
    ds.add_argument("--full_determinism", action="store_true", default=False)
    ds.add_argument("--local_rank", type=int, default=-1)
    ds.add_argument("--zero_stage", type=int, default=2, help="DeepSpeed ZeRO stage (2 or 3)")
    ds.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    ds.add_argument("--zpg", type=int, default=1, help="ZeRO++ max partition size")
    ds.add_argument("--adam_offload", action="store_true", default=False)
    ds.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    ds.add_argument("--grad_accum_dtype", type=str, default=None)
    ds.add_argument("--overlap_comm", action="store_true", default=False)
    ds.add_argument("--gradient_checkpointing_use_reentrant", action="store_true", default=False)
    ds.add_argument("--disable_fast_tokenizer", action="store_true", default=False)
    ds.add_argument("--ds_tensor_parallel_size", type=int, default=1)
    ds.add_argument("--deepcompile", action="store_true", default=False)

    # --- Model ---
    mdl = parser.add_argument_group("Model")
    mdl.add_argument("--pretrain", type=str, default=None, help="Pretrained model name or path")
    mdl.add_argument("--value_head_prefix", type=str, default="score", help="Name of the reward head")

    # --- Context Parallel ---
    ctx = parser.add_argument_group("Context Parallel")
    ctx.add_argument("--ring_attn_size", type=int, default=1)
    ctx.add_argument("--ring_head_stride", type=int, default=1)

    # --- LoRA ---
    lora = parser.add_argument_group("LoRA")
    lora.add_argument("--load_in_4bit", action="store_true", default=False)
    lora.add_argument("--lora_rank", type=int, default=0, help="LoRA rank (0 = disabled)")
    lora.add_argument("--lora_alpha", type=int, default=16)
    lora.add_argument("--lora_dropout", type=float, default=0)
    lora.add_argument("--target_modules", type=str, nargs="*", default="all-linear")

    # --- Training ---
    trn = parser.add_argument_group("Training")
    trn.add_argument("--max_epochs", type=int, default=1, help="Training epochs (1 typical for RM)")
    trn.add_argument("--aux_loss_coef", type=float, default=0, help="MoE balancing loss coefficient")
    trn.add_argument("--compute_fp32_loss", action="store_true", default=False)
    trn.add_argument("--margin_loss", action="store_true", default=False)
    trn.add_argument("--learning_rate", type=float, default=9e-6, help="Learning rate (9e-6 typical for RM)")
    trn.add_argument("--lr_warmup_ratio", type=float, default=0.03)
    trn.add_argument("--lr_scheduler", type=str, default="cosine_with_min_lr")
    trn.add_argument("--micro_train_batch_size", type=int, default=1, help="Per-GPU batch size")
    trn.add_argument("--train_batch_size", type=int, default=128, help="Global batch size")
    trn.add_argument("--loss", type=str, default="sigmoid", choices=["sigmoid", "logexp"])
    trn.add_argument("--l2", type=float, default=0.0, help="Weight decay")
    trn.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95))
    trn.add_argument("--packing_samples", action="store_true", default=False)

    # --- Dataset ---
    data = parser.add_argument_group("Dataset")
    data.add_argument("--dataset", type=str, default=None, help="Training dataset path(s)")
    data.add_argument("--dataset_probs", type=str, default=None, help="Sampling probabilities")
    data.add_argument("--eval_dataset", type=str, default=None, help="Evaluation dataset path")
    data.add_argument("--dataset_split", type=str, default="train")
    data.add_argument("--eval_split", type=str, default="train")
    data.add_argument("--max_samples", type=int, default=1000000)
    data.add_argument("--prompt_key", type=str, default=None)
    data.add_argument("--chosen_key", type=str, default="chosen")
    data.add_argument("--rejected_key", type=str, default="rejected")
    data.add_argument("--input_template", type=str, default=None)
    data.add_argument("--apply_chat_template", action="store_true", default=False)
    data.add_argument("--tokenizer_chat_template", type=str, default=None)
    data.add_argument("--max_len", type=int, default=512, help="Maximum sequence length")

    # --- Logging ---
    log = parser.add_argument_group("Logging")
    log.add_argument("--use_wandb", type=str, default=None, help="W&B API key or 'true'")
    log.add_argument("--wandb_org", type=str, default=None)
    log.add_argument("--wandb_group", type=str, default=None)
    log.add_argument("--wandb_project", type=str, default="openrlhf_train_rm")
    log.add_argument("--wandb_run_name", type=str, default="rm_%s" % datetime.now().strftime("%m%dT%H:%M"))
    log.add_argument("--use_tensorboard", type=str, default=None, help="TensorBoard log directory")
    log.add_argument("--use_ms", action="store_true", default=False, help="Use ModelScope")

    args = parser.parse_args()

    # Validate
    if args.input_template and "{}" not in args.input_template:
        logger.warning("{} not in input_template, setting to None")
        args.input_template = None

    if args.ring_attn_size > 1:
        assert args.packing_samples, "packing_samples must be enabled with ring attention"

    if args.packing_samples and "flash_attention" not in args.attn_implementation:
        logger.warning("Enabling flash_attention_2 for packing_samples")
        args.attn_implementation = "flash_attention_2"

    train(args)


if __name__ == "__main__":
    main()
