import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter

from finetune.args import TrainArgs, WandbArgs
from finetune.utils import TrainState

logger = logging.getLogger("metrics_logger")


def get_train_logs(
    state: TrainState,
    loss: float,
    num_real_tokens: int,
    lr: float,
    train_args: TrainArgs,
) -> dict[str, float | int]:
    return {
        "lr": lr,
        "step": state.step,
        "loss": loss,
        "prob_real_tokens": num_real_tokens / max(state.this_step_tokens, 1),
        "percent_done": 100 * state.step / train_args.max_steps,
        "wps": state.wps,
        "avg_wps": state.avg_wps,
        "eta_in_seconds": state.eta,
    }


def get_eval_logs(
    step: int,
    train_loss: float,
    perplexity: float | None = None,
    eval_loss: float | None = None,
    text_eval_loss: float | None = None,
    audio_eval_loss: float | None = None,
) -> dict[str, float | int]:
    d: dict[str, float | int] = {"step": step, "train_loss": train_loss}
    if perplexity is not None:
        d["perplexity"] = perplexity
    if eval_loss is not None:
        d["eval_loss"] = eval_loss
    if text_eval_loss is not None:
        d["text_eval_loss"] = text_eval_loss
    if audio_eval_loss is not None:
        d["audio_eval_loss"] = audio_eval_loss
    return d


def train_log_msg(state: TrainState, logs: dict[str, float | int], loss: float) -> str:
    metrics: dict[str, Any] = dict(logs)
    metrics.pop("eta_in_seconds", None)
    metrics["eta"] = datetime.now() + timedelta(seconds=state.eta)
    metrics["step"] = state.step
    metrics["loss"] = loss

    parts = []
    for key, fmt, new_name in [
        ("step", "06", None),
        ("percent_done", "03.1f", "done (%)"),
        ("loss", ".3f", None),
        ("lr", ".1e", None),
        ("wps", ".1f", "words_per_second"),
        ("avg_wps", ".1f", "avg_words_per_second"),
        ("eta", "%Y-%m-%d %H:%M:%S", "ETA"),
    ]:
        name = key if new_name is None else new_name
        if key in metrics:
            parts.append(f"{name}: {metrics[key]:>{fmt}}")

    return " - ".join(parts)


def eval_log_msg(logs: dict[str, float | int]) -> str:
    parts = []
    for key, fmt, new_name in [
        ("step", "06", None),
        ("perplexity", ".3f", "eval_perplexity"),
        ("eval_loss", ".3f", None),
        ("train_loss", ".3f", None),
        ("text_eval_loss", ".3f", None),
        ("audio_eval_loss", ".3f", None),
    ]:
        name = key if new_name is None else new_name
        if key in logs:
            parts.append(f"{name}: {logs[key]:>{fmt}}")
    return " - ".join(parts)


class MetricsLogger:
    def __init__(
        self,
        dst_dir: Path,
        tag: str,
        is_master: bool,
        wandb_args: WandbArgs,
        config: dict[str, Any] | None = None,
    ):
        self.dst_dir = dst_dir
        self.tag = tag
        self.is_master = is_master
        self.jsonl_path = dst_dir / f"metrics.{tag}.jsonl"
        self.tb_dir = dst_dir / "tb"
        self.summary_writer: SummaryWriter | None = None
        self.is_wandb = False

        if not self.is_master:
            return

        self.tb_dir.mkdir(exist_ok=True)
        self.summary_writer = SummaryWriter(
            log_dir=str(self.tb_dir),
            max_queue=1000,
            filename_suffix=f".{tag}",
        )
        self.is_wandb = wandb_args.project is not None

        if self.is_wandb:
            import wandb

            if wandb_args.key is not None:
                wandb.login(key=wandb_args.key)
            if wandb_args.offline:
                os.environ["WANDB_MODE"] = "offline"
            if wandb.run is None:
                wandb.init(
                    config=config,
                    dir=dst_dir,
                    project=wandb_args.project,
                    job_type="training",
                    name=wandb_args.run_name or dst_dir.name,
                    resume=False,
                )
            self.wandb_log = wandb.log

    def log(self, metrics: dict[str, float | int], step: int):
        if not self.is_master:
            return
        assert self.summary_writer is not None
        ignore = {"step"}
        for key, value in metrics.items():
            if key in ignore:
                continue
            assert isinstance(value, (int, float)), (key, value)
            self.summary_writer.add_scalar(
                tag=f"{self.tag}.{key}", scalar_value=value, global_step=step
            )
        if self.is_wandb:
            self.wandb_log(
                {
                    f"{self.tag}/{k}": v
                    for k, v in metrics.items()
                    if k not in ignore
                },
                step=step,
            )
        out: dict[str, Any] = dict(metrics)
        out.setdefault("step", step)
        out["at"] = datetime.utcnow().isoformat()
        with self.jsonl_path.open("a") as fp:
            fp.write(f"{json.dumps(out)}\n")

    def close(self):
        if not self.is_master:
            return
        if self.summary_writer is not None:
            self.summary_writer.close()
            self.summary_writer = None
        if self.is_wandb:
            import wandb
            wandb.finish()

    def __del__(self):
        if self.summary_writer is not None:
            raise RuntimeError(
                "MetricsLogger not closed properly! Call close() before discarding."
            )
