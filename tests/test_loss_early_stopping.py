import tempfile
import unittest
from pathlib import Path

import torch
from fvcore.common.checkpoint import Checkpointer

from detectron2.engine.hooks import EvalHook
from detectron2.engine.train_loop import TrainerBase
from diffusiondet.checkpointing import (
    LatestCheckpointer,
    LossEarlyStopping,
    PersistentBestCheckpointer,
)
from experiment_manager import (
    ExperimentError,
    early_stopping_monitor_start,
    validate_early_stopping_policy,
)
from train_net import Trainer


class LossTrainer(TrainerBase):
    def __init__(self, losses, *, monitor_start=0, patience=2, enabled=True):
        super().__init__()
        self.losses = losses
        self.steps = []
        self.early = (
            LossEarlyStopping(
                epoch_iters=2,
                monitor_start=monitor_start,
                patience=patience,
                min_rel_delta=0.01,
            )
            if enabled
            else None
        )
        self.register_hooks([self.early])

    def run_step(self):
        self.steps.append(self.iter + 1)
        if self.losses[self.iter] is not None:
            self.storage.put_scalar("total_loss", self.losses[self.iter])


class LossEarlyStoppingTests(unittest.TestCase):
    def test_ignores_pre_schedule_losses_and_resets_wait_after_improvement(self):
        losses = [4, 4, 2, 2, 2, 2, 1.6, 1.6, 1.599, 1.599, 1.60, 1.60, 1, 1]
        trainer = LossTrainer(losses, monitor_start=2)
        trainer.train(0, len(losses))
        self.assertEqual(trainer.steps, list(range(1, 13)))
        self.assertEqual(trainer.iter, 12)
        state = trainer.early.state_dict()
        self.assertEqual(state["reference_loss"], 1.6)
        self.assertEqual(state["stop_iteration"], 12)

    def test_partial_epoch_and_patience_survive_resume(self):
        losses = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        initial = LossTrainer(losses)
        initial.train(0, 5)
        resumed = LossTrainer(losses)
        resumed.load_state_dict(initial.state_dict())
        self.assertEqual(resumed.early.state_dict()["count"], 1)
        self.assertEqual(resumed.early.state_dict()["wait"], 1)
        resumed.train(5, len(losses))
        self.assertEqual(resumed.steps, [6])
        self.assertEqual(resumed.early.stop_iteration, 6)

    def test_terminal_latest_has_early_state_and_validates_once(self):
        losses = [1] * 8
        with tempfile.TemporaryDirectory() as output:
            trainer = LossTrainer(losses, patience=1)
            model = torch.nn.Linear(1, 1)
            checkpointer = Checkpointer(model, output, trainer=trainer)
            evaluated = []

            def evaluate():
                evaluated.append(trainer.iter)
                return {"bbox": {"AP": 65.0}}

            trainer.register_hooks([
                LatestCheckpointer(checkpointer, period=3),
                EvalHook(3, evaluate),
                PersistentBestCheckpointer(3, checkpointer, "bbox/AP"),
            ])
            trainer.train(0, len(losses))
            self.assertEqual(evaluated, [2, 4])
            self.assertEqual((Path(output) / "last_checkpoint").read_text(), "model_latest.pth")
            self.assertTrue((Path(output) / "model_best.pth").is_file())

    def test_terminal_recovery_finishes_a_failed_final_validation_without_updates(self):
        losses = [1] * 8
        with tempfile.TemporaryDirectory() as output:
            trainer = LossTrainer(losses, patience=1)
            checkpointer = Checkpointer(torch.nn.Linear(1, 1), output, trainer=trainer)

            def failed_validation():
                raise RuntimeError("interrupted during validation")

            trainer.register_hooks([
                LatestCheckpointer(checkpointer, period=3),
                EvalHook(0, failed_validation),
            ])
            with self.assertRaisesRegex(RuntimeError, "interrupted during validation"):
                trainer.train(0, len(losses))

            recovered = LossTrainer(losses, patience=1)
            loader = Checkpointer(torch.nn.Linear(1, 1), output, trainer=recovered)
            loader.resume_or_load("", resume=True)
            recovered.full_max_iter = len(losses)
            recovered.run_until_iter = None
            recovered.loss_early_stopping = recovered.early
            recovered.start_iter = recovered.iter + 1
            self.assertEqual(Trainer.recovered_terminal_iteration(recovered), 4)
            evaluated = []
            recovered.register_hooks([EvalHook(0, lambda: evaluated.append(recovered.iter))])
            Trainer.evaluate_resumed_rung(recovered, 4)
            self.assertEqual(recovered.steps, [])
            self.assertEqual(evaluated, [4])

    def test_loss_missing_and_nonfinite_fail_visibly(self):
        for invalid in (None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertLogs("detectron2.engine.train_loop", level="ERROR"):
                    with self.assertRaisesRegex(ValueError, "total_loss"):
                        LossTrainer([1, invalid]).train(0, 2)

    def test_disabled_and_natural_cap_finish_without_early_stop(self):
        disabled = LossTrainer([1] * 8, enabled=False)
        disabled.train(0, 8)
        self.assertEqual(disabled.steps, list(range(1, 9)))
        enabled = LossTrainer([1] * 6)
        enabled.train(0, 6)
        self.assertEqual(enabled.steps, list(range(1, 7)))
        self.assertIsNone(enabled.early.stop_iteration)

    def test_validation_and_rounding_first_full_epoch(self):
        cfg = {
            "SOLVER": {
                "EARLY_STOPPING": {"ENABLED": True, "EPOCH_ITERS": 10, "PATIENCE": 2, "MIN_REL_DELTA": .005},
                "STEPS": "(15, 21)",
                "WARMUP_ITERS": 7,
                "MAX_ITER": 70,
                "CHECKPOINT_RETENTION": "latest",
            },
            "TEST": {"BEST_CHECKPOINT": {"ENABLED": True}},
        }
        validate_early_stopping_policy(cfg)
        self.assertEqual(early_stopping_monitor_start(cfg), 30)
        cfg["SOLVER"]["EARLY_STOPPING"]["PATIENCE"] = 0
        with self.assertRaisesRegex(ExperimentError, "PATIENCE"):
            validate_early_stopping_policy(cfg)


if __name__ == "__main__":
    unittest.main()
