"""Reward model training loop.

Implements the full training loop for reward model training with:
- Concatenated forward pass (chosen + rejected in one batch for efficiency)
- Pairwise ranking loss computation
- Gradient accumulation and distributed training support
- Evaluation with accuracy and reward statistics
- W&B and TensorBoard logging
- Checkpoint saving
"""

import os
import logging
from abc import ABC

import torch
from torch.optim import Optimizer
from tqdm import tqdm

from src.models.loss import LogExpLoss, PairWiseLoss

logger = logging.getLogger(__name__)


class RewardModelTrainer(ABC):
    """Trainer for reward model training with pairwise preference data.

    Trains a reward model to assign higher scalar scores to preferred
    (chosen) responses than to dispreferred (rejected) responses using
    a pairwise ranking loss.

    The training uses a concatenated forward pass where chosen and rejected
    inputs are batched together for efficiency (single forward pass instead
    of two separate passes).

    Args:
        model: The reward model to train.
        strategy: DeepSpeed training strategy.
        optim: Optimizer instance.
        train_dataloader: Training data loader with preference pairs.
        eval_dataloader: Evaluation data loader.
        scheduler: Learning rate scheduler.
        tokenizer: Tokenizer for padding operations.
        max_norm: Maximum gradient norm for clipping.
        max_epochs: Number of training epochs.
        loss: Loss function name ("sigmoid" for PairWiseLoss, "logexp" for LogExpLoss).
        disable_ds_ckpt: Disable DeepSpeed checkpointing.
        save_hf_ckpt: Save HuggingFace-format checkpoints.
    """

    def __init__(
        self,
        model,
        strategy,
        optim: Optimizer,
        train_dataloader,
        eval_dataloader,
        scheduler,
        tokenizer,
        max_norm: float = 0.5,
        max_epochs: int = 2,
        loss: str = "sigmoid",
        disable_ds_ckpt: bool = False,
        save_hf_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.epochs = max_epochs
        self.max_norm = max_norm
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.scheduler = scheduler
        self.optimizer = optim
        self.tokenizer = tokenizer
        self.args = strategy.args
        self.disable_ds_ckpt = disable_ds_ckpt
        self.save_hf_ckpt = save_hf_ckpt

        # Select loss function
        if loss == "sigmoid":
            self.loss_fn = PairWiseLoss()
            self.strategy.print("Using PairWise (sigmoid) loss")
        else:
            self.loss_fn = LogExpLoss()
            self.strategy.print("Using LogExp loss")

        # MoE auxiliary loss
        self.aux_loss = self.args.aux_loss_coef > 1e-8
        self.packing_samples = strategy.args.packing_samples
        self.margin_loss = self.strategy.args.margin_loss
        self.compute_fp32_loss = self.strategy.args.compute_fp32_loss

        # Logging setup
        self._wandb = None
        self._tensorboard = None
        if self.strategy.args.use_wandb and self.strategy.is_rank_0():
            import wandb
            self._wandb = wandb
            if not wandb.api.api_key:
                wandb.login(key=strategy.args.use_wandb)
            wandb.init(
                entity=strategy.args.wandb_org,
                project=strategy.args.wandb_project,
                group=strategy.args.wandb_group,
                name=strategy.args.wandb_run_name,
                config=strategy.args.__dict__,
                reinit=True,
            )
            wandb.define_metric("train/global_step")
            wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
            wandb.define_metric("eval/global_step")
            wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)

        if self.strategy.args.use_tensorboard and self._wandb is None and self.strategy.is_rank_0():
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(self.strategy.args.use_tensorboard, exist_ok=True)
            log_dir = os.path.join(self.strategy.args.use_tensorboard, strategy.args.wandb_run_name)
            self._tensorboard = SummaryWriter(log_dir=log_dir)

    def fit(self, args, consumed_samples: int = 0, num_update_steps_per_epoch: int = None):
        """Run the full reward model training loop.

        Args:
            args: Training arguments.
            consumed_samples: Number of samples already consumed (for checkpoint recovery).
            num_update_steps_per_epoch: Number of optimizer steps per epoch.
        """
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")
        self.num_update_steps_per_epoch = num_update_steps_per_epoch

        # Restore from checkpoint
        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)

        epoch_bar = tqdm(
            range(start_epoch, self.epochs),
            desc="Train epoch",
            disable=not self.strategy.is_rank_0(),
        )
        acc_sum = 0
        loss_sum = 0

        for epoch in range(start_epoch, self.epochs):
            if hasattr(self.train_dataloader.sampler, "set_epoch"):
                self.train_dataloader.sampler.set_epoch(
                    epoch, consumed_samples=0 if epoch > start_epoch else consumed_samples
                )

            step_bar = tqdm(
                range(len(self.train_dataloader)),
                desc=f"Train step of epoch {epoch}",
                disable=not self.strategy.is_rank_0(),
            )

            self.model.train()
            for data in self.train_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, margin = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                # Concatenated forward: chosen + rejected in one batch
                chosen_reward, reject_reward, aux_loss = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask
                )

                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None

                if self.compute_fp32_loss:
                    chosen_reward = chosen_reward.float()
                    reject_reward = reject_reward.float()

                preference_loss = self.loss_fn(chosen_reward, reject_reward, margin)
                if not self.aux_loss:
                    aux_loss = 0
                loss = preference_loss + aux_loss * self.args.aux_loss_coef

                self.strategy.backward(loss, self.model, self.optimizer)
                self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)

                # Track accuracy: how often chosen > rejected
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_sum += acc
                loss_sum += preference_loss.item()

                logs_dict = {
                    "loss": preference_loss.item(),
                    "acc": acc,
                    "chosen_reward": chosen_reward.mean().item(),
                    "reject_reward": reject_reward.mean().item(),
                    "lr": self.scheduler.get_last_lr()[0],
                }
                if self.aux_loss:
                    logs_dict["aux_loss"] = aux_loss.item()

                logs_dict = self.strategy.all_reduce(logs_dict)
                step_bar.set_postfix(logs_dict)
                step_bar.update()

                if step % self.strategy.accumulated_gradient == 0:
                    logs_dict["loss_mean"] = loss_sum / self.strategy.accumulated_gradient
                    logs_dict["acc_mean"] = acc_sum / self.strategy.accumulated_gradient
                    loss_sum = 0
                    acc_sum = 0
                    global_step = step // self.strategy.accumulated_gradient
                    client_states = {"consumed_samples": global_step * args.train_batch_size}
                    self._save_logs_and_checkpoints(args, global_step, step_bar, logs_dict, client_states)

                step += 1
            epoch_bar.update()

        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()

    def evaluate(self, eval_dataloader, steps: int = 0):
        """Evaluate the reward model on preference pairs.

        Computes accuracy (how often chosen > rejected), loss, and reward
        distribution statistics (mean, std).
        """
        step_bar = tqdm(
            range(len(eval_dataloader)),
            desc=f"Eval stage of steps {steps}",
            disable=not self.strategy.is_rank_0(),
        )
        self.model.eval()
        with torch.no_grad():
            acc = 0
            rewards = []
            loss_sum = 0
            for data in eval_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, margin = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                chosen_reward, reject_reward, _ = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask
                )

                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None

                loss = self.loss_fn(chosen_reward, reject_reward, margin)
                rewards += [chosen_reward.flatten(), reject_reward.flatten()]
                acc += (chosen_reward > reject_reward).float().mean().item()
                loss_sum += loss.item()
                step_bar.update()

            acc_mean = acc / len(eval_dataloader)
            loss_mean = loss_sum / len(eval_dataloader)

            rewards = torch.cat(rewards).float()
            rewards = self.strategy.all_gather(rewards)
            reward_mean = torch.mean(rewards)
            reward_std = torch.std(rewards).clamp(min=1e-8)

            # Save mean/std for reward normalization at inference time
            self.strategy.print("Setting reward mean/std for normalization")
            unwrap_model = self.strategy._unwrap_model(self.model)
            unwrap_model.config.mean = reward_mean.item()
            unwrap_model.config.std = reward_std.item()

            bar_dict = {
                "eval_loss": loss_mean,
                "acc_mean": acc_mean,
                "reward_mean": reward_mean.item(),
                "reward_std": reward_std.item(),
            }
            logs = self.strategy.all_reduce(bar_dict)
            step_bar.set_postfix(logs)

            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    logs = {"eval/%s" % k: v for k, v in {**logs, "global_step": steps}.items()}
                    self._wandb.log(logs)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)
        self.model.train()

    def concatenated_forward(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Run chosen and rejected inputs through the model in a single forward pass.

        Concatenates chosen and rejected inputs along the batch dimension to
        avoid two separate forward passes. This is more efficient, especially
        with DeepSpeed/FSDP.
        """
        input_ids, att_masks = self._concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        all_values, output = model(
            input_ids,
            attention_mask=att_masks,
            return_output=True,
            ring_attn_group=self.strategy.ring_attn_group,
        )
        chosen_rewards = all_values[:chosen_ids.shape[0]]
        rejected_rewards = all_values[chosen_ids.shape[0]:]
        aux_loss = output.aux_loss if "aux_loss" in output else []
        return chosen_rewards, rejected_rewards, aux_loss

    def _concatenated_inputs(self, chosen_ids, c_mask, reject_ids, r_mask):
        """Concatenate chosen and rejected inputs, padding to equal length."""
        def _pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            pad_size = list(tensor.shape)
            pad_size[dim] = length - tensor.size(dim)
            return torch.cat(
                [pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device), tensor],
                dim=dim,
            )

        max_length = max(chosen_ids.shape[1], reject_ids.shape[1])
        inputs_ids = torch.cat(
            (
                _pad_to_length(chosen_ids, max_length, self.tokenizer.pad_token_id),
                _pad_to_length(reject_ids, max_length, self.tokenizer.pad_token_id),
            ),
            dim=0,
        )
        max_length = max(c_mask.shape[1], r_mask.shape[1])
        att_masks = torch.cat(
            (_pad_to_length(c_mask, max_length, 0), _pad_to_length(r_mask, max_length, 0)),
            dim=0,
        )
        return inputs_ids, att_masks

    def _save_logs_and_checkpoints(self, args, global_step, step_bar, logs_dict=None, client_states=None):
        """Handle logging, evaluation, and checkpoint saving."""
        if logs_dict is None:
            logs_dict = {}
        if client_states is None:
            client_states = {}

        if global_step % args.logging_steps == 0:
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {"train/%s" % k: v for k, v in {**logs_dict, "global_step": global_step}.items()}
                self._wandb.log(logs)
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)

        if (
            global_step % args.eval_steps == 0 or global_step % self.num_update_steps_per_epoch == 0
        ) and self.eval_dataloader is not None:
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)

        if global_step % args.save_steps == 0:
            tag = f"global_step{global_step}"
            if not self.disable_ds_ckpt:
                self.strategy.save_ckpt(
                    self.model, args.ckpt_path, tag, args.max_ckpt_num, args.max_ckpt_mem, client_states
                )
            if self.save_hf_ckpt:
                save_path = os.path.join(args.ckpt_path, f"{tag}_hf")
                self.strategy.save_model(self.model, self.tokenizer, save_path)
