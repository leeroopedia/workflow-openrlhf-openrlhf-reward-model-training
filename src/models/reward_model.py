"""Reward model factory.

Constructs a transformer model with a scalar value head for sequence regression.
The value head is a single linear layer that projects the final hidden state at
the EOS token position to a scalar reward score. Supports LoRA, quantization,
and DeepSpeed ZeRO-3 initialization.
"""

import logging
from typing import Optional

import deepspeed
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoConfig, AutoModel, BitsAndBytesConfig
from transformers.integrations.deepspeed import HfDeepSpeedConfig

logger = logging.getLogger(__name__)


def get_llm_for_sequence_regression(
    model_name_or_path: str,
    model_type: str,
    *,
    param_dtype: str = "bf16",
    load_in_4bit: bool = False,
    lora_rank: int = 0,
    lora_alpha: int = 16,
    target_modules=None,
    lora_dropout: float = 0,
    normalize_reward: bool = False,
    attn_implementation: str = "flash_attention_2",
    ds_config: Optional[dict] = None,
    init_value_head: bool = False,
    value_head_prefix: str = "score",
    device_map=None,
    packing_samples: bool = False,
    **kwargs,
) -> nn.Module:
    """Load a pretrained transformer and attach a reward (value) head.

    The reward head is a linear projection from hidden_size to 1 that produces
    scalar reward scores. The score is extracted from the last non-padding token
    (EOS position) in each sequence.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        model_type: Must be "reward" or "critic".
        param_dtype: Model precision ("bf16" or "fp16").
        load_in_4bit: Enable 4-bit quantization (QLoRA).
        lora_rank: LoRA rank. Set to 0 to disable LoRA.
        lora_alpha: LoRA alpha scaling parameter.
        target_modules: Modules to apply LoRA to (e.g., "all-linear").
        lora_dropout: Dropout rate for LoRA layers.
        normalize_reward: Normalize rewards using running mean/std at inference.
        attn_implementation: Attention backend (e.g., "flash_attention_2").
        ds_config: DeepSpeed config dict for ZeRO-3.
        init_value_head: Initialize value head weights (required for training).
        value_head_prefix: Name of the value head attribute (default: "score").
        device_map: Device placement map.
        packing_samples: Enable sample packing for efficient training.

    Returns:
        nn.Module with a value head attached.
    """
    assert model_type in ("critic", "reward"), (
        f"Invalid model_type: {model_type}, must be 'critic' or 'reward'"
    )

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    config.normalize_reward = normalize_reward
    config._attn_implementation = attn_implementation

    # Use value_head_prefix from model config if available
    value_head_prefix = getattr(config, "value_head_prefix", value_head_prefix)
    logger.info(f"Value head prefix: '{value_head_prefix}'")

    base_class = AutoModel._model_mapping[type(config)]
    base_pretrained_class = base_class.__base__
    cls_class = _get_reward_model(base_pretrained_class, base_class, value_head_prefix, packing_samples)

    # ZeRO-3 support
    dschf = None
    if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
        dschf = HfDeepSpeedConfig(ds_config)

    torch_dtype = torch.bfloat16 if param_dtype == "bf16" else torch.float16

    # 4-bit quantization config
    nf4_config = None
    if load_in_4bit:
        assert param_dtype == "bf16", "4-bit quantization only supports bf16 compute dtype"
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = cls_class.from_pretrained(
        model_name_or_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        quantization_config=nf4_config,
        device_map=device_map,
        **kwargs,
    )

    # Apply LoRA
    if lora_rank > 0:
        model.enable_input_require_grads()
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

        if load_in_4bit:
            for name, module in model.named_modules():
                if isinstance(module, LoraLayer):
                    module = module.to(torch.bfloat16)
                if "norm" in name:
                    module = module.to(torch.float32)
                if value_head_prefix in name or "embed_tokens" in name:
                    if hasattr(module, "weight"):
                        module = module.to(torch.bfloat16)

    # MoE balancing loss
    model_config = model.config.to_dict()
    if "output_router_logits" in model_config:
        logger.info("[MoE] Enabling output_router_logits")
        model.config.output_router_logits = True
        for m in model.modules():
            if "SparseMoeBlock" in m.__class__.__name__:
                deepspeed.utils.set_z3_leaf_modules(model, [m.__class__])
                break

    model.config.use_cache = False

    # Initialize value head weights for training
    if init_value_head:
        value_head = getattr(model, value_head_prefix)
        if dschf is not None:
            logger.info("Initializing value head for ZeRO-3")
            with deepspeed.zero.GatheredParameters([value_head.weight], modifier_rank=0):
                if torch.distributed.get_rank() == 0:
                    value_head.weight.data.normal_(mean=0.0, std=1 / (config.hidden_size + 1))
        else:
            value_head.weight.data.normal_(mean=0.0, std=1 / (config.hidden_size + 1))

    return model


def _get_reward_model(
    base_pretrained_model, base_llm_model, value_head_prefix: str = "score", packing_samples: bool = False
):
    """Dynamically create a RewardModel class from the base model class.

    The reward model wraps a base transformer and adds:
    - A linear value head (hidden_size -> 1) for scalar reward prediction
    - Reward normalization buffers (mean/std) for inference
    - Support for sample packing with Flash Attention

    Returns:
        A RewardModel class (not an instance).
    """

    class RewardModel(base_pretrained_model):
        supports_gradient_checkpointing = True

        def __init__(self, config: AutoConfig):
            super().__init__(config)
            setattr(self, self.base_model_prefix, base_llm_model(config))
            self.value_head_prefix = value_head_prefix
            setattr(self, value_head_prefix, nn.Linear(config.hidden_size, 1, bias=False))
            self.packing_samples = packing_samples

            # Reward normalization
            self.normalize_reward = config.normalize_reward
            self.register_buffer("mean", torch.zeros(1), persistent=False)
            self.register_buffer("std", torch.ones(1), persistent=False)
            if hasattr(config, "mean"):
                self.mean[0] = config.mean
                self.std[0] = config.std

        def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            return_output: bool = False,
            ring_attn_group=None,
            pad_sequence: bool = False,
            packed_seq_lens=None,
        ) -> torch.Tensor:
            # Find EOS token positions (last non-padding token per sequence)
            eos_indices = (
                attention_mask.size(1) - 1 - attention_mask.long().fliplr().argmax(dim=1, keepdim=True)
            )

            # Compute position IDs respecting padding
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)

            outputs = getattr(self, self.base_model_prefix)(
                input_ids, attention_mask=attention_mask, position_ids=position_ids
            )
            last_hidden_states = outputs["last_hidden_state"]

            # Project to scalar reward via value head
            values = getattr(self, self.value_head_prefix)(last_hidden_states).squeeze(-1)
            reward = values.gather(dim=1, index=eos_indices).squeeze(1)

            # Normalize at inference time
            if not self.training and self.normalize_reward:
                reward = (reward - self.mean) / self.std

            return (reward, outputs) if return_output else reward

    return RewardModel
