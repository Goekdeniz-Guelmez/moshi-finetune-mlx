import mlx.core as mx
import mlx.nn as nn


def compute_loss_with_mask(
    logits: mx.array,
    target: mx.array,
    target_mask: mx.array,
    mode: str,
    first_codebook_weight_multiplier: float = 1.0,
    text_padding_weight: float = 1.0,
    text_padding_ids: set[int] | None = None,
) -> mx.array:
    target = mx.where(target_mask, target, mx.zeros_like(target))

    weights = target_mask.astype(mx.float32)
    if mode == "audio":
        if first_codebook_weight_multiplier != 1.0:
            # weights shape: [batch, codebooks, time] — upweight first codebook
            first = weights[:, 0:1] * first_codebook_weight_multiplier
            rest = weights[:, 1:]
            weights = mx.concatenate([first, rest], axis=1)
    elif mode == "text":
        assert text_padding_ids is not None
        for pid in text_padding_ids:
            weights = mx.where(target == pid, weights * text_padding_weight, weights)

    logits_2d = logits.reshape(-1, logits.shape[-1]).astype(mx.float32)
    target_1d = target.reshape(-1)
    weights_1d = weights.reshape(-1)

    mb_loss = nn.losses.cross_entropy(logits_2d, target_1d, reduction="none")
    mb_loss = mx.where(weights_1d > 0.0, mb_loss * weights_1d, mx.zeros_like(mb_loss))
    mb_loss = mx.sum(mb_loss) / mx.maximum(mx.sum(weights_1d), mx.array(1e-8))

    return mb_loss
