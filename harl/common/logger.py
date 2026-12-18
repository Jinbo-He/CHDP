"""Unified experiment logger (CSV + optional TensorBoard + optional Weights & Biases)."""
import csv
import os
import time
from typing import Dict, Optional


class ExperimentLogger:
    """Manages run directories, CSV progress logs, TensorBoard, and optional W&B."""

    def __init__(
        self,
        run_dir: str,
        config: dict,
        project: str,
        exp_name: str,
        wandb_mode: str = "disabled",
        use_tensorboard: bool = True,
    ):
        self.run_dir = run_dir
        self.log_dir = os.path.join(run_dir, "logs")
        self.save_dir = os.path.join(run_dir, "models")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.save_dir, exist_ok=True)

        self._csv_path = os.path.join(run_dir, "progress.csv")
        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer: Optional[csv.DictWriter] = None

        self.tb_writer = None
        if use_tensorboard:
            self.tb_writer = self._init_tensorboard(self.log_dir)

        self.wandb_run = None
        if wandb_mode in ("online", "offline"):
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=project,
                    group="CHDP",
                    name=exp_name,
                    config=config,
                    mode=wandb_mode,
                )
            except Exception as exc:
                print(f"[Logger] Warning: failed to initialize wandb ({exc}); continuing without wandb.")

    @staticmethod
    def _init_tensorboard(log_dir: str):
        for module_name in ("tensorboardX", "torch.utils.tensorboard"):
            try:
                mod = __import__(module_name, fromlist=["SummaryWriter"])
                return mod.SummaryWriter(log_dir)
            except Exception:
                continue
        return None

    def log_scalars(self, metrics: Dict[str, float], step: int) -> None:
        """Log scalar metrics to TensorBoard and W&B."""
        clean = {k: float(v) for k, v in metrics.items()}
        if self.tb_writer is not None:
            for k, v in clean.items():
                self.tb_writer.add_scalar(k, v, step)
        if self.wandb_run is not None:
            self.wandb_run.log({**clean, "steps": step})

    def log_eval_row(self, row: Dict[str, float]) -> None:
        """Append an evaluation summary row to progress.csv."""
        if self._csv_writer is None:
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=list(row.keys()))
            self._csv_writer.writeheader()
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def close(self) -> None:
        if self.tb_writer is not None:
            try:
                if hasattr(self.tb_writer, "export_scalars_to_json"):
                    self.tb_writer.export_scalars_to_json(
                        os.path.join(self.log_dir, "summary.json")
                    )
            except Exception:
                pass
            self.tb_writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
        if not self._csv_file.closed:
            self._csv_file.close()


def make_run_dir(
    logger_path: str,
    env: str,
    task: str,
    algo: str,
    exp_name: str,
    seed: int,
) -> str:
    """Create a deterministic, filesystem-safe run directory path."""
    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    safe_exp = exp_name.strip().replace(" ", "_") or "default"
    run_dir = os.path.join(
        logger_path,
        env,
        task,
        algo,
        safe_exp,
        f"seed-{int(seed):05d}-{timestamp}",
    )
    os.makedirs(run_dir, exist_ok=True)
    return run_dir
