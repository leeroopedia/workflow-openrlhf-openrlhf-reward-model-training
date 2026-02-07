"""Tests for reward model loss functions."""

import torch
import pytest

from src.models.loss import PairWiseLoss, LogExpLoss


class TestPairWiseLoss:
    """Tests for the sigmoid pairwise ranking loss."""

    def setup_method(self):
        self.loss_fn = PairWiseLoss()

    def test_correct_ranking_low_loss(self):
        """When chosen > rejected, loss should be small."""
        chosen = torch.tensor([2.0, 3.0, 4.0])
        rejected = torch.tensor([0.0, 1.0, 1.0])
        loss = self.loss_fn(chosen, rejected)
        assert loss.item() < 0.2

    def test_wrong_ranking_high_loss(self):
        """When rejected > chosen, loss should be large."""
        chosen = torch.tensor([0.0, 0.0])
        rejected = torch.tensor([5.0, 5.0])
        loss = self.loss_fn(chosen, rejected)
        assert loss.item() > 4.0

    def test_equal_rewards(self):
        """When chosen == rejected, loss = -log(0.5) = log(2) ~ 0.693."""
        chosen = torch.tensor([1.0, 1.0])
        rejected = torch.tensor([1.0, 1.0])
        loss = self.loss_fn(chosen, rejected)
        assert abs(loss.item() - 0.6931) < 0.01

    def test_with_margin(self):
        """Margin should increase loss when margin > 0."""
        chosen = torch.tensor([2.0])
        rejected = torch.tensor([1.0])
        loss_no_margin = self.loss_fn(chosen, rejected)
        loss_with_margin = self.loss_fn(chosen, rejected, margin=torch.tensor([0.5]))
        assert loss_with_margin.item() > loss_no_margin.item()

    def test_output_is_scalar(self):
        """Loss should be a scalar (0-dimensional tensor)."""
        chosen = torch.tensor([1.0, 2.0, 3.0])
        rejected = torch.tensor([0.0, 1.0, 2.0])
        loss = self.loss_fn(chosen, rejected)
        assert loss.dim() == 0

    def test_gradient_flow(self):
        """Gradients should flow through the loss."""
        chosen = torch.tensor([1.0], requires_grad=True)
        rejected = torch.tensor([0.5], requires_grad=True)
        loss = self.loss_fn(chosen, rejected)
        loss.backward()
        assert chosen.grad is not None
        assert rejected.grad is not None


class TestLogExpLoss:
    """Tests for the log-exponential pairwise loss."""

    def setup_method(self):
        self.loss_fn = LogExpLoss()

    def test_correct_ranking_low_loss(self):
        """When chosen > rejected, loss should be small."""
        chosen = torch.tensor([5.0, 5.0])
        rejected = torch.tensor([0.0, 0.0])
        loss = self.loss_fn(chosen, rejected)
        assert loss.item() < 0.1

    def test_wrong_ranking_high_loss(self):
        """When rejected > chosen, loss should be large."""
        chosen = torch.tensor([0.0])
        rejected = torch.tensor([5.0])
        loss = self.loss_fn(chosen, rejected)
        assert loss.item() > 4.0

    def test_equal_rewards(self):
        """When chosen == rejected, loss = log(2) ~ 0.693."""
        chosen = torch.tensor([1.0])
        rejected = torch.tensor([1.0])
        loss = self.loss_fn(chosen, rejected)
        assert abs(loss.item() - 0.6931) < 0.01

    def test_gradient_flow(self):
        """Gradients should flow through the loss."""
        chosen = torch.tensor([1.0], requires_grad=True)
        rejected = torch.tensor([0.5], requires_grad=True)
        loss = self.loss_fn(chosen, rejected)
        loss.backward()
        assert chosen.grad is not None
        assert rejected.grad is not None
