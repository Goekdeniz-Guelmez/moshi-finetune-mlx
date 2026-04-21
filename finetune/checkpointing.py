import json
import logging
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .utils import TrainState

logger = logging.getLogger("checkpointing")


class Checkpointer:
    """Save MLX model checkpoints (LoRA-only or full model)."""

    def __init__(
        self,
        model: nn.Module,
        state: TrainState,
        run_dir: Path | str,
        config: dict,
        num_ckpt_keep: int | None = None,
        full_finetuning: bool = False,
    ):
        self.model = model
        self.state = state
        self.run_dir = Path(run_dir)
        self.num_ckpt_keep = num_ckpt_keep
        self.full_finetuning = full_finetuning
        self.config = config

    @property
    def ckpt_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def dst_dir(self) -> Path:
        return self.ckpt_dir / f"checkpoint_{self.state.step:06d}" / "consolidated"

    @staticmethod
    def _tmp(ckpt_dir: Path) -> Path:
        return ckpt_dir.with_name(f"tmp.{ckpt_dir.name}")

    def delete_old_ckpts(self) -> list[Path]:
        all_saved = sorted(
            [d for d in self.ckpt_dir.iterdir() if d.is_dir()],
            key=lambda x: x.stat().st_ctime,
            reverse=True,
        )
        to_delete = all_saved[self.num_ckpt_keep :]
        for ckpt in to_delete:
            try:
                shutil.rmtree(ckpt)
                logger.info(f"Deleted ckpt: {ckpt}")
            except OSError as e:
                logger.info(f"Error deleting {ckpt}: {e}")
        return to_delete

    def write_config(self, dst: Path) -> None:
        with open(dst / "config.json", "w") as f:
            json.dump(self.config, f, indent=4)

    def save_checkpoint(self, save_only_lora: bool, dtype: str = "bfloat16") -> None:
        assert not (save_only_lora and self.full_finetuning), (
            "Cannot save LoRA-only checkpoint when full_finetuning is enabled."
        )

        tmp_dst = self._tmp(self.dst_dir)
        logger.info(f"Saving checkpoint to {self.dst_dir} (tmp: {tmp_dst.name})")

        assert not self.dst_dir.exists(), f"Destination already exists: {self.dst_dir}"
        tmp_dst.mkdir(parents=True, exist_ok=True)

        mx_dtype = mx.bfloat16 if dtype == "bfloat16" else mx.float32

        if save_only_lora:
            # Only save trainable (LoRA) parameters
            flat = {
                k: v.astype(mx_dtype)
                for k, v in tree_flatten(self.model.trainable_parameters())
            }
            out_name = "lora.safetensors"
        else:
            # Save all parameters (with LoRA merged if applicable)
            flat = {
                k: v.astype(mx_dtype)
                for k, v in tree_flatten(self.model.parameters())
                if "lora" not in k and "frozen" not in k
            }
            out_name = "consolidated.safetensors"

        mx.save_safetensors(str(tmp_dst / out_name), flat)
        self.write_config(tmp_dst)

        assert not self.dst_dir.exists()
        tmp_dst.rename(self.dst_dir)
        logger.info(f"Checkpoint saved: {self.dst_dir} (step {self.state.step})")

        if self.num_ckpt_keep is not None:
            deleted = self.delete_old_ckpts()
            if deleted:
                logger.info(f"Deleted old ckpts: {[str(d) for d in deleted]}")
