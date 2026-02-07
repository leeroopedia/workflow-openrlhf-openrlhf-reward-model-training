#!/usr/bin/env python3
"""
Reward Model Evaluation Script

Evaluates a trained reward model on a preference dataset, reporting
accuracy (how often the model ranks chosen > rejected) and reward
distribution statistics.

Usage:
    python scripts/evaluate.py \\
        --pretrain ./checkpoint/reward_model \\
        --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \\
        --max_len 8192

    python scripts/evaluate.py --help
"""

import argparse
import logging

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate(args):
    """Evaluate a trained reward model on preference data."""
    from src.models.reward_model import get_llm_for_sequence_regression
    from src.utils.helpers import get_tokenizer
    from src.data.loading import blending_datasets
    from src.data.dataset import RewardDataset

    logger.info(f"Loading reward model from {args.pretrain}...")
    model = get_llm_for_sequence_regression(
        args.pretrain,
        "reward",
        param_dtype=args.param_dtype,
        attn_implementation=args.attn_implementation,
        normalize_reward=args.normalize_reward,
        device_map="auto",
    )
    model.eval()

    tokenizer = get_tokenizer(args.pretrain, model, "left")

    logger.info(f"Loading evaluation dataset: {args.dataset}")
    eval_data = blending_datasets(args.dataset, dataset_split=args.dataset_split)
    eval_data = eval_data.select(range(min(args.max_samples, len(eval_data))))

    # Create a minimal args-like object for the dataset
    class MinimalArgs:
        prompt_key = args.prompt_key
        chosen_key = args.chosen_key
        rejected_key = args.rejected_key
        apply_chat_template = args.apply_chat_template
        tokenizer_chat_template = None

    class MinimalStrategy:
        args = MinimalArgs()

    eval_dataset = RewardDataset(
        eval_data, tokenizer, args.max_len,
        strategy=MinimalStrategy(),
        input_template=args.input_template,
    )

    from torch.utils.data import DataLoader
    eval_dataloader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=eval_dataset.collate_fn,
    )

    logger.info(f"Evaluating on {len(eval_dataset)} preference pairs...")
    device = next(model.parameters()).device

    correct = 0
    total = 0
    chosen_rewards_all = []
    rejected_rewards_all = []

    with torch.no_grad():
        for batch in eval_dataloader:
            chosen_ids, c_mask, reject_ids, r_mask, _ = batch
            chosen_ids = chosen_ids.squeeze(1).to(device)
            c_mask = c_mask.squeeze(1).to(device)
            reject_ids = reject_ids.squeeze(1).to(device)
            r_mask = r_mask.squeeze(1).to(device)

            chosen_reward = model(chosen_ids, attention_mask=c_mask)
            reject_reward = model(reject_ids, attention_mask=r_mask)

            correct += (chosen_reward > reject_reward).float().sum().item()
            total += chosen_reward.shape[0]

            chosen_rewards_all.append(chosen_reward.cpu())
            rejected_rewards_all.append(reject_reward.cpu())

    accuracy = correct / total
    chosen_rewards = torch.cat(chosen_rewards_all)
    rejected_rewards = torch.cat(rejected_rewards_all)
    all_rewards = torch.cat([chosen_rewards, rejected_rewards])

    print("\n" + "=" * 60)
    print("REWARD MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Dataset:           {args.dataset}")
    print(f"  Samples:           {total}")
    print(f"  Accuracy:          {accuracy:.4f} ({int(correct)}/{total})")
    print(f"  Chosen reward:     {chosen_rewards.mean():.4f} +/- {chosen_rewards.std():.4f}")
    print(f"  Rejected reward:   {rejected_rewards.mean():.4f} +/- {rejected_rewards.std():.4f}")
    print(f"  Reward margin:     {(chosen_rewards - rejected_rewards).mean():.4f}")
    print(f"  Overall mean:      {all_rewards.mean():.4f}")
    print(f"  Overall std:       {all_rewards.std():.4f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pretrain", type=str, required=True, help="Trained reward model path")
    parser.add_argument("--dataset", type=str, required=True, help="Evaluation dataset")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--max_len", type=int, default=8192, help="Max sequence length")
    parser.add_argument("--max_samples", type=int, default=10000, help="Max samples to evaluate")
    parser.add_argument("--batch_size", type=int, default=4, help="Evaluation batch size")
    parser.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    parser.add_argument("--normalize_reward", action="store_true", default=False)
    parser.add_argument("--prompt_key", type=str, default=None)
    parser.add_argument("--chosen_key", type=str, default="chosen")
    parser.add_argument("--rejected_key", type=str, default="rejected")
    parser.add_argument("--input_template", type=str, default=None)
    parser.add_argument("--apply_chat_template", action="store_true", default=False)

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
