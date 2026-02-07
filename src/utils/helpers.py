"""Helper utilities for training setup.

Provides functions for creating the distributed training strategy,
loading tokenizers, and reading YAML configuration files.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def get_strategy(args):
    """Create a DeepSpeed distributed training strategy.

    Args:
        args: Namespace with training configuration including zero_stage,
            seed, max_norm, micro_train_batch_size, and train_batch_size.

    Returns:
        Initialized DeepspeedStrategy instance.
    """
    from openrlhf.utils.deepspeed import DeepspeedStrategy

    strategy = DeepspeedStrategy(
        seed=getattr(args, "seed", 42),
        full_determinism=getattr(args, "full_determinism", False),
        max_norm=getattr(args, "max_norm", 1.0),
        micro_train_batch_size=getattr(args, "micro_train_batch_size", 1),
        train_batch_size=getattr(args, "train_batch_size", 128),
        zero_stage=args.zero_stage,
        args=args,
    )
    return strategy


def get_tokenizer(pretrain: str, model=None, padding_side: str = "left", strategy=None, use_fast: bool = True):
    """Load and configure a tokenizer for reward model training.

    Handles pad token configuration (defaults to EOS if no pad token exists)
    and sets the padding side (left for reward models).

    Args:
        pretrain: Model name or path for the tokenizer.
        model: Optional model to sync pad_token_id with.
        padding_side: Side to pad on ("left" or "right").
        strategy: Optional training strategy (unused, kept for API compatibility).
        use_fast: Whether to use the fast tokenizer implementation.

    Returns:
        Configured AutoTokenizer instance.
    """
    tokenizer = AutoTokenizer.from_pretrained(pretrain, trust_remote_code=True, use_fast=use_fast)
    tokenizer.padding_side = padding_side

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        if model is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary with configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config
