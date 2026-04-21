import logging
from typing import Iterator

import mlx.core as mx
import mlx.nn as nn

from finetune.args import TrainArgs

from .data.data_loader import Batch
from .loss import compute_loss_with_mask
from .utils import TrainState

logger = logging.getLogger("eval")

_MAX_EVAL_BATCHES = 40


def evaluate(
    model: nn.Module,
    eval_data_loader: Iterator[Batch],
    state: TrainState,
    args: TrainArgs,
) -> None:
    num_samples = 0
    text_loss_acc = mx.array(0.0)
    audio_loss_acc = mx.array(0.0)

    for batch in eval_data_loader:
        if num_samples >= _MAX_EVAL_BATCHES:
            break

        codes = batch.codes
        condition_tensors = None
        if batch.condition_attributes is not None:
            condition_tensors = model.condition_provider.prepare(batch.condition_attributes)

        output = model(codes=codes, condition_tensors=condition_tensors)

        text_loss_acc = text_loss_acc + compute_loss_with_mask(
            output.text_logits,
            codes[:, : model.audio_offset],
            output.text_mask,
            mode="text",
            text_padding_weight=args.text_padding_weight,
            text_padding_ids={model.text_padding_token_id, model.end_of_text_padding_id},
        )
        audio_loss_acc = audio_loss_acc + compute_loss_with_mask(
            output.logits,
            codes[:, model.audio_offset : model.audio_offset + model.dep_q],
            output.mask,
            mode="audio",
            first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,
        )

        mx.eval(text_loss_acc, audio_loss_acc)
        num_samples += 1

    denom = max(num_samples, 1)
    text_loss = text_loss_acc / denom
    audio_loss = audio_loss_acc / denom
    eval_loss = text_loss + audio_loss

    mx.eval(text_loss, audio_loss, eval_loss)

    state.this_eval_loss = float(eval_loss.item())
    state.this_eval_perplexity = float((2**eval_loss).item())
    state.this_audio_loss = float(audio_loss.item())
    state.this_text_loss = float(text_loss.item())

    logger.info("Eval finished!")
