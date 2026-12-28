"""Project checkpoint hooks with bounded weight retention."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path

from detectron2.engine.train_loop import HookBase
from detectron2.utils import comm


class LossEarlyStopping(HookBase):
    """Stop on a plateau of unsmoothed training loss over complete epochs."""

    def __init__(self, *, epoch_iters, monitor_start, patience, min_rel_delta):
        self.epoch_iters = epoch_iters
        self.monitor_start = monitor_start
        self.patience = patience
        self.min_rel_delta = min_rel_delta
        self.stop_iteration = None
        self._last_step = monitor_start
        self._loss_sum = 0.0
        self._count = 0
        self._reference_loss = None
        self._wait = 0

    def state_dict(self):
        return {
            "last_step": self._last_step,
            "loss_sum": self._loss_sum,
            "count": self._count,
            "reference_loss": self._reference_loss,
            "wait": self._wait,
            "stop_iteration": self.stop_iteration,
        }

    def load_state_dict(self, state_dict):
        self._last_step = state_dict["last_step"]
        self._loss_sum = state_dict["loss_sum"]
        self._count = state_dict["count"]
        self._reference_loss = state_dict["reference_loss"]
        self._wait = state_dict["wait"]
        self.stop_iteration = state_dict["stop_iteration"]

    def before_train(self):
        if self._last_step != max(self.monitor_start, self.trainer.start_iter):
            raise ValueError("loss 早停状态与已完成的优化步数不一致。")

    def _observe(self, step):
        metric = self.trainer.storage.latest().get("total_loss")
        if metric is None or metric[1] != self.trainer.iter or not math.isfinite(metric[0]):
            raise ValueError(f"第 {step} 步缺少有效的原始 total_loss，无法计算早停。")
        self._loss_sum += float(metric[0])
        self._count += 1
        self._last_step = step

    def _finish_epoch(self, step):
        if self._count != self.epoch_iters:
            raise ValueError("loss 早停窗口未包含一个完整 epoch。")
        mean = self._loss_sum / self._count
        self._loss_sum = 0.0
        self._count = 0
        reference = self._reference_loss
        if reference is None or (
            mean < reference and (reference - mean) >= abs(reference) * self.min_rel_delta
        ):
            self._reference_loss = mean
            self._wait = 0
        else:
            self._wait += 1
        self.trainer.storage.put_scalars(
            smoothing_hint=False,
            **{"early_stop/epoch_loss_mean": mean, "early_stop/epochs_without_improvement": self._wait},
        )
        logging.getLogger(__name__).info(
            "Loss plateau monitor at epoch %d: mean=%g, reference=%g, wait=%d/%d",
            step // self.epoch_iters, mean, self._reference_loss, self._wait, self.patience,
        )
        return self._wait >= self.patience and step < self.trainer.max_iter

    def after_step(self):
        step = self.trainer.iter + 1
        if step <= self.monitor_start:
            return
        stop = False
        at_epoch_end = (step - self.monitor_start) % self.epoch_iters == 0
        if comm.is_main_process():
            self._observe(step)
            if at_epoch_end:
                stop = self._finish_epoch(step)
        # EventStorage 的总 loss 已由 trainer 聚合到主进程。
        # 只在整轮结束时同步，所有进程在同一优化步退出。
        if at_epoch_end and comm.all_gather(stop)[0]:
            self.stop_iteration = step
            self.trainer.max_iter = step
            logging.getLogger(__name__).info("Loss plateau stopped training after %d steps.", step)


# 本地实验保障：latest 携带 optimizer/scheduler/iteration 用于恢复。
# best 依据验证指标保存，不应替代 last_checkpoint 指向的 latest。
class LatestCheckpointer(HookBase):
    """Overwrite one resumable checkpoint periodically and at the final step."""

    def __init__(self, checkpointer, period: int, file_prefix: str = "model_latest"):
        if period <= 0:
            raise ValueError("checkpoint period must be positive")
        self._checkpointer = checkpointer
        self._period = int(period)
        self._file_prefix = file_prefix

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if next_iter % self._period == 0 or next_iter >= self.trainer.max_iter:
            self._checkpointer.save(
                self._file_prefix,
                iteration=self.trainer.iter,
            )


class PersistentBestCheckpointer(HookBase):
    """Keep one best checkpoint and preserve its score across resume."""

    def __init__(
        self,
        eval_period: int,
        checkpointer,
        val_metric: str,
        mode: str = "max",
        file_prefix: str = "model_best",
        state_filename: str = "best_checkpoint.json",
    ):
        if eval_period <= 0:
            raise ValueError("evaluation period must be positive")
        if mode not in {"max", "min"}:
            raise ValueError("best checkpoint mode must be 'max' or 'min'")
        if not val_metric:
            raise ValueError("best checkpoint metric must not be empty")

        self._logger = logging.getLogger(__name__)
        self._period = int(eval_period)
        self._checkpointer = checkpointer
        self._val_metric = val_metric
        self._mode = mode
        self._file_prefix = file_prefix
        self._state_path = Path(checkpointer.save_dir) / state_filename
        self.best_metric = None
        self.best_iter = None

    def state_dict(self):
        if self.best_metric is None:
            return {}
        return {
            "metric_name": self._val_metric,
            "mode": self._mode,
            "best_metric": self.best_metric,
            "best_iter": self.best_iter,
        }

    def load_state_dict(self, state_dict):
        if not state_dict:
            return
        if state_dict.get("metric_name") != self._val_metric:
            return
        if state_dict.get("mode") != self._mode:
            return
        self.best_metric = float(state_dict["best_metric"])
        self.best_iter = int(state_dict["best_iter"])

    def before_train(self):
        if not self._state_path.is_file():
            return
        try:
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
            self.load_state_dict(state)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._logger.warning(
                "Ignoring invalid best-checkpoint state %s: %s",
                self._state_path,
                error,
            )

    def _is_better(self, value: float) -> bool:
        if self.best_metric is None:
            return True
        if self._mode == "max":
            return value > self.best_metric
        return value < self.best_metric

    def _write_state(self):
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self._state_path.name}.",
            suffix=".tmp",
            dir=self._state_path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(
                    self.state_dict(),
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self._state_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _best_checking(self):
        metric_tuple = self.trainer.storage.latest().get(self._val_metric)
        if metric_tuple is None:
            self._logger.warning(
                "Best-checkpoint metric %s was not computed; skipping save.",
                self._val_metric,
            )
            return

        latest_metric, metric_iter = metric_tuple
        latest_metric = float(latest_metric)
        metric_iter = int(metric_iter)
        if not math.isfinite(latest_metric):
            self._logger.warning(
                "Best-checkpoint metric %s is not finite: %r",
                self._val_metric,
                latest_metric,
            )
            return
        if not self._is_better(latest_metric):
            self._logger.info(
                "Keeping best %s=%0.5f @ iteration %s; latest is %0.5f.",
                self._val_metric,
                self.best_metric,
                self.best_iter,
                latest_metric,
            )
            return

        previous_checkpoint = self._checkpointer.get_checkpoint_file()
        self.best_metric = latest_metric
        self.best_iter = metric_iter
        self._checkpointer.save(
            self._file_prefix,
            iteration=metric_iter,
            best_metric=latest_metric,
            best_metric_name=self._val_metric,
        )
        if previous_checkpoint:
            self._checkpointer.tag_last_checkpoint(
                os.path.basename(previous_checkpoint)
            )
        self._write_state()
        self._logger.info(
            "Saved best checkpoint with %s=%0.5f @ iteration %s.",
            self._val_metric,
            self.best_metric,
            self.best_iter,
        )

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if (
            next_iter % self._period == 0
            and next_iter < self.trainer.max_iter
        ):
            self._best_checking()

    def after_train(self):
        if self.trainer.iter >= self.trainer.max_iter:
            self._best_checking()
