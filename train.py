import dataclasses
import logging
import math
import shutil
from contextlib import ExitStack
from pathlib import Path

import fire
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from finetune.args import TrainArgs
from finetune.checkpointing import Checkpointer
from finetune.data.data_loader import build_data_loader
from finetune.data.interleaver import InterleavedTokenizer, Interleaver
from finetune.distributed import avg_aggregate, get_rank
from finetune.eval import evaluate
from finetune.loss import compute_loss_with_mask
from finetune.monitoring.metrics_logger import (
    MetricsLogger,
    eval_log_msg,
    get_eval_logs,
    get_train_logs,
    train_log_msg,
)
from finetune.monitoring.utils import set_logger
from finetune.utils import TrainState, logged_closing, set_random_seed
from finetune.wrapped_model import get_model
from moshi_mlx.models import loaders

logger = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Gradient utilities
# ---------------------------------------------------------------------------

def _clip_grad_norm(grads, max_norm: float):
    """Clip gradient norm in-place (returns clipped grads and the original norm)."""
    flat = [v for _, v in tree_flatten(grads)]
    total_norm = mx.sqrt(sum(mx.sum(g * g) for g in flat))
    scale = mx.minimum(mx.array(1.0), max_norm / (total_norm + 1e-8))
    clipped = tree_unflatten([(k, v * scale) for k, v in tree_flatten(grads)])
    return clipped, total_norm


def _get_lr(step: int, max_lr: float, total_steps: int, warmup_frac: float) -> float:
    """Linear warmup then cosine decay (approximates OneCycleLR)."""
    warmup_steps = int(total_steps * warmup_frac)
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def train(config: str):
    args: TrainArgs = TrainArgs.load(config, drop_extra_fields=False)
    set_logger(logging.INFO)
    with ExitStack() as exit_stack:
        _train(args, exit_stack)
    logger.info("Closed everything!")


def _train(args: TrainArgs, exit_stack: ExitStack):
    import pprint

    set_random_seed(args.seed)

    # ------------------------------------------------------------------ run dir
    run_dir = Path(args.run_dir)
    logger.info(f"Run dir: {run_dir}")

    if run_dir.exists() and not args.overwrite_run_dir:
        raise RuntimeError(
            f"Run dir {run_dir} already exists. Rename `run_dir` or set overwrite_run_dir=true."
        )
    elif run_dir.exists():
        logger.info(f"Removing existing run dir {run_dir} ...")
        shutil.rmtree(run_dir)

    if args.full_finetuning:
        assert not args.lora.enable, "LoRA should not be enabled for full finetuning."
    else:
        assert args.lora.enable, "LoRA should be enabled for partial finetuning."

    run_dir.mkdir(exist_ok=True, parents=True)
    args_path = run_dir / "args.yaml"
    if not args_path.exists():
        args.save(args_path)

    logger.info(f"TrainArgs: {pprint.pformat(dataclasses.asdict(args))}")

    # ------------------------------------------------------------------ loggers
    metrics_logger: MetricsLogger = MetricsLogger(
        run_dir,
        tag="train",
        is_master=True,
        wandb_args=args.wandb,
        config=dataclasses.asdict(args),
    )
    exit_stack.enter_context(logged_closing(metrics_logger, "metrics_logger"))

    eval_logger: MetricsLogger = MetricsLogger(
        run_dir,
        tag="eval",
        is_master=True,
        wandb_args=args.wandb,
        config=dataclasses.asdict(args),
    )
    exit_stack.enter_context(logged_closing(eval_logger, "eval_logger"))

    # ------------------------------------------------------------------ model
    logger.info("Loading Mimi and Moshi via moshi_mlx ...")
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(
        hf_repo=args.moshi_paths.hf_repo_id,
        moshi_weights=args.moshi_paths.moshi_path,
        mimi_weights=args.moshi_paths.mimi_path,
        tokenizer=args.moshi_paths.tokenizer_path,
        config_path=args.moshi_paths.config_path,
    )

    lm_config: dict = dict(checkpoint_info.raw_config or {})
    lm_config["lora"] = args.lora.enable
    lm_config["lora_rank"] = args.lora.rank
    lm_config["lora_scaling"] = args.lora.scaling

    # Frozen audio tokenizer (Mimi)
    mimi = checkpoint_info.get_mimi()
    mimi.freeze()

    # Trainable language model (with optional LoRA)
    model = get_model(args, checkpoint_info)

    spm = checkpoint_info.get_text_tokenizer()

    interleaver = Interleaver(
        spm,
        mimi.frame_rate,
        model.text_padding_token_id,
        model.end_of_text_padding_id,
        model.zero_token_id,
        keep_main_only=True,
    )
    interleaved_tokenizer = InterleavedTokenizer(
        mimi, interleaver, duration_sec=args.duration_sec
    )

    # ------------------------------------------------------------------ data
    data_loader = build_data_loader(
        instruct_tokenizer=interleaved_tokenizer,
        args=args.data,
        batch_size=args.batch_size,
        seed=args.seed,
        rank=get_rank(),
        world_size=1,
        is_eval=False,
    )

    eval_data_loader = None
    if args.do_eval:
        eval_data_loader = build_data_loader(
            instruct_tokenizer=interleaved_tokenizer,
            args=args.data,
            batch_size=args.batch_size,
            seed=None,
            rank=get_rank(),
            world_size=1,
            is_eval=True,
        )

    # ------------------------------------------------------------------ optimizer
    assert args.lora is not None, "`args.lora` must be set."

    optimizer = optim.AdamW(
        learning_rate=args.optim.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.optim.weight_decay,
    )

    state = TrainState(args.max_steps)

    # ------------------------------------------------------------------ checkpointer
    checkpointer: Checkpointer | None = None
    if args.do_ckpt:
        checkpointer = Checkpointer(
            model=model,
            state=state,
            config=lm_config,
            run_dir=run_dir,
            num_ckpt_keep=args.num_ckpt_keep,
            full_finetuning=args.full_finetuning,
        )

    # ------------------------------------------------------------------ loss fn
    def loss_fn(model, all_codes, all_conditions):
        """Compute average loss over all microbatches."""
        total = mx.array(0.0)
        text_masks = []
        audio_masks = []
        for codes, cond in zip(all_codes, all_conditions):
            output = model(codes=codes, condition_tensors=cond)
            tl = compute_loss_with_mask(
                output.text_logits,
                codes[:, : model.audio_offset],
                output.text_mask,
                mode="text",
                text_padding_weight=args.text_padding_weight,
                text_padding_ids={
                    model.text_padding_token_id,
                    model.end_of_text_padding_id,
                },
            )
            al = compute_loss_with_mask(
                output.logits,
                codes[:, model.audio_offset : model.audio_offset + model.dep_q],
                output.mask,
                mode="audio",
                first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,
            )
            total = total + tl + al
            text_masks.append(output.text_mask)
            audio_masks.append(output.mask)
        return total / len(all_codes), (text_masks, audio_masks)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # ------------------------------------------------------------------ training loop
    while state.step < args.max_steps:
        state.start_step()
        is_last_step = state.step == args.max_steps

        # Collect microbatches
        batches = [next(data_loader) for _ in range(args.num_microbatches)]
        all_codes = [b.codes for b in batches]
        all_conditions = [
            (
                model.condition_provider.prepare(b.condition_attributes)
                if b.condition_attributes is not None
                else None
            )
            for b in batches
        ]

        # Forward + backward
        (loss, (text_masks, audio_masks)), grads = loss_and_grad(
            model, all_codes, all_conditions
        )

        # Gradient clipping
        grads, _ = _clip_grad_norm(grads, args.max_norm)

        # Update learning rate
        last_lr = _get_lr(
            state.step, args.optim.lr, args.max_steps, args.optim.pct_start
        )
        optimizer.learning_rate = last_lr

        # Optimizer step
        optimizer.update(model, grads)

        # Force evaluation of all lazy arrays
        mx.eval(loss, model.parameters(), optimizer.state)

        loss_item = float(loss.item())
        avg_loss = avg_aggregate(loss_item)

        n_batch_tokens = sum(
            math.prod(tm.shape) + math.prod(am.shape)
            for tm, am in zip(text_masks, audio_masks)
        )
        n_real_tokens = sum(
            int(mx.sum(tm).item()) + int(mx.sum(am).item())
            for tm, am in zip(text_masks, audio_masks)
        )

        # ---------------------------------------------------------------- eval
        if args.do_eval and eval_data_loader is not None and (
            (args.eval_freq > 0 and state.step % args.eval_freq == 0) or is_last_step
        ):
            evaluate(model, eval_data_loader, state, args)
            eval_logs = get_eval_logs(
                state.step,
                avg_loss,
                state.this_eval_perplexity,
                state.this_eval_loss,
                state.this_text_loss,
                state.this_audio_loss,
            )
            logger.info(eval_log_msg(eval_logs))
            eval_logger.log(eval_logs, step=state.step)

        state.end_step(n_batch_tokens)

        # ---------------------------------------------------------------- logging
        if state.step % args.log_freq == 0:
            train_logs = get_train_logs(
                state,
                avg_loss,
                n_real_tokens,
                last_lr,
                args,
            )
            logger.info(train_log_msg(state, logs=train_logs, loss=avg_loss))
            metrics_logger.log(train_logs, step=state.step)

        # ---------------------------------------------------------------- checkpoint
        if checkpointer is not None and (
            (args.ckpt_freq > 0 and state.step % args.ckpt_freq == 0) or is_last_step
        ):
            checkpointer.save_checkpoint(
                save_only_lora=not args.full_finetuning and args.save_adapters,
                dtype=args.param_dtype,
            )

    logger.info("done!")


if __name__ == "__main__":
    """See README.md for usage."""
    fire.Fire(train)
