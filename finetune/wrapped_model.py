import logging
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from moshi_mlx.models.loaders import CheckpointInfo

from .args import TrainArgs

logger = logging.getLogger(__name__)


def log_train_params(model: nn.Module) -> None:
    all_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    logger.info(
        f"{trainable:,.0f} out of {all_params:,.0f} parameters are finetuned "
        f"({trainable / max(all_params, 1) * 100:.2f}%)."
    )


def initialize_lora_parameters(model: nn.Module) -> None:
    """
    Initialize LoRA A with Kaiming uniform and LoRA B with zeros.
    See https://arxiv.org/abs/2106.09685
    """
    for name, module in model.named_modules() if hasattr(model, "named_modules") else []:
        for pname, param in module.parameters().items() if hasattr(module, "parameters") else []:
            full = f"{name}.{pname}"
            if full.endswith("lora_A"):
                # Kaiming uniform initialization
                fan_in = param.shape[-1] if param.ndim >= 2 else param.shape[0]
                std = math.sqrt(1.0 / fan_in)
                module.update({pname: mx.random.uniform(-std, std, param.shape)})
            elif full.endswith("lora_B"):
                module.update({pname: mx.zeros_like(param)})


def _init_lora_via_flat(model: nn.Module) -> None:
    """Fallback: initialize LoRA params by walking the flat parameter tree."""
    updates = {}
    for key, val in tree_flatten(model.parameters()):
        name = key.split(".")[-1]
        if name == "lora_A":
            fan_in = val.shape[-1] if val.ndim >= 2 else val.shape[0]
            std = math.sqrt(1.0 / fan_in)
            updates[key] = mx.random.uniform(-std, std, val.shape)
        elif name == "lora_B":
            updates[key] = mx.zeros(val.shape)

    if updates:
        # Rebuild the nested param tree and update the model
        from mlx.utils import tree_unflatten

        # Flatten current params, patch, rebuild
        flat = dict(tree_flatten(model.parameters()))
        flat.update(updates)
        model.load_weights(list(flat.items()))


def get_model(args: TrainArgs, checkpoint_info: CheckpointInfo) -> nn.Module:
    """
    Load and return the Moshi LM using moshi_mlx.

    Args:
        args: Training configuration.
        checkpoint_info: Checkpoint metadata from which to load the model.
    """
    logger.info("Loading Moshi LM with moshi_mlx...")

    lm_kwargs: dict = {}
    if checkpoint_info.raw_config is not None:
        lm_kwargs.update(checkpoint_info.raw_config)

    lm_kwargs.update(
        {
            "lora": args.lora.enable,
            "lora_rank": args.lora.rank,
            "lora_scaling": args.lora.scaling,
        }
    )

    model: nn.Module = checkpoint_info.get_moshi(lm_kwargs_overrides=lm_kwargs)

    # Handle parameter freezing for LoRA / full finetuning
    if args.lora.enable and not args.full_finetuning:
        # Freeze everything, then unfreeze LoRA (and optionally embeddings)
        model.freeze()

        def _unfreeze(path: str, module: nn.Module) -> None:
            if "lora" in path.lower():
                module.unfreeze()
            elif args.lora.ft_embed and "emb" in path.lower():
                module.unfreeze()

        model.apply_to_modules(_unfreeze)

        # Initialize LoRA params (they start uninitialized / zero after loading base weights)
        _init_lora_via_flat(model)
    else:
        # Full finetuning: all parameters are trainable (MLX default)
        model.unfreeze()

    # Force evaluation of all parameters so they are materialized
    mx.eval(model.parameters())

    log_train_params(model)
    return model
