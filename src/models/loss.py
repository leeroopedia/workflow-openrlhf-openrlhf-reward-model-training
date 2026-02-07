"""Loss functions for reward model training.

Implements pairwise ranking losses that train the model to score preferred
(chosen) responses higher than dispreferred (rejected) responses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PairWiseLoss(nn.Module):
    """Bradley-Terry pairwise ranking loss (sigmoid variant).

    Computes: -log(sigmoid(chosen_reward - rejected_reward - margin))

    This is the standard loss for reward model training. It pushes the
    chosen reward above the rejected reward by maximizing the log-sigmoid
    of their difference. An optional margin term can enforce a minimum gap.

    Reference: https://arxiv.org/abs/2204.05862
    """

    def forward(
        self,
        chosen_reward: torch.Tensor,
        reject_reward: torch.Tensor,
        margin: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute pairwise loss.

        Args:
            chosen_reward: Scalar rewards for preferred responses. Shape: (batch_size,).
            reject_reward: Scalar rewards for dispreferred responses. Shape: (batch_size,).
            margin: Optional margin to enforce minimum reward gap. Shape: (batch_size,).

        Returns:
            Scalar loss value.
        """
        if margin is not None:
            loss = -F.logsigmoid(chosen_reward - reject_reward - margin)
        else:
            loss = -F.logsigmoid(chosen_reward - reject_reward)
        return loss.mean()


class LogExpLoss(nn.Module):
    """Log-exponential pairwise ranking loss.

    Computes: log(1 + exp(rejected_reward - chosen_reward))

    An alternative to the sigmoid loss that is numerically equivalent
    but can have different gradient dynamics. Tends to produce larger
    gradients for hard examples where rejected > chosen.

    Reference: https://arxiv.org/abs/2204.05862
    """

    def forward(
        self,
        chosen_reward: torch.Tensor,
        reject_reward: torch.Tensor,
        margin: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute log-exp loss.

        Args:
            chosen_reward: Scalar rewards for preferred responses. Shape: (batch_size,).
            reject_reward: Scalar rewards for dispreferred responses. Shape: (batch_size,).
            margin: Unused (kept for API compatibility with PairWiseLoss).

        Returns:
            Scalar loss value.
        """
        loss = torch.log(1 + torch.exp(reject_reward - chosen_reward)).mean()
        return loss
