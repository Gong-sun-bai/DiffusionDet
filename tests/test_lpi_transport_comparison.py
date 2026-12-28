import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools.compare_lpi_transports import (
    SCHEDULE_BUFFERS, checkpoint_at, frozen_val_groups, native_history, strict_state,
)


class TransportComparisonTest(unittest.TestCase):
    def test_strict_warm_start_allows_only_the_known_flow_schedule_difference(self):
        model = torch.nn.Linear(2, 1)
        weights = {name: torch.ones_like(value) for name, value in model.state_dict().items()}
        old_ddim = {**weights, **{name: torch.zeros(1) for name in SCHEDULE_BUFFERS}}
        strict_state(model, weights)
        strict_state(model, old_ddim, remove_schedule=True)
        self.assertTrue(torch.equal(model.weight, weights["weight"]))

        with self.assertRaisesRegex(ValueError, "权重键不一致"):
            strict_state(model, {**old_ddim, "unknown": torch.zeros(1)}, remove_schedule=True)
        with self.assertRaisesRegex(ValueError, "权重键不一致"):
            strict_state(model, {k: v for k, v in old_ddim.items() if k != "betas"}, remove_schedule=True)
        with self.assertRaisesRegex(ValueError, "dtype"):
            strict_state(model, {**weights, "weight": weights["weight"].double()})

    def test_calibration_scenes_are_excluded_from_assessment(self):
        images = {1: {"scene_id": 10}, 2: {"scene_id": 20}, 3: {"scene_id": 20}}
        with (
            patch("tools.screen_lpi_flow.select_scenes", side_effect=[([1], [10]), ([2, 3], [20])]),
            patch("tools.compare_lpi_transports.sha256", return_value="fixed"),
        ):
            groups = frozen_val_groups(images, {})
        self.assertEqual(groups["calibration_ids"], [1])
        self.assertEqual(groups["assessment_ids"], [2, 3])
        self.assertEqual(groups["probe_ids"], [2, 3])

        images[3]["scene_id"] = 10
        with (
            patch("tools.screen_lpi_flow.select_scenes", side_effect=[([1], [10]), ([2], [20])]),
            patch("tools.compare_lpi_transports.sha256", return_value="fixed"),
            self.assertRaisesRegex(ValueError, "场景分组错误"),
        ):
            frozen_val_groups(images, {})

    def test_compares_matching_steps_separate_from_native_loss(self):
        rows = [
            {"iteration": 3299, "bbox/AP": 92.0, "bbox/AP75": 91.0, "total_loss": .65},
            {"iteration": 6599, "total_loss": .5, "loss_ce": .4},
            {"iteration": 6600, "bbox/AP": 93.0, "bbox/AP75": 92.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "metrics.json").write_text("\n".join(map(json.dumps, rows)) + "\n")
            result = native_history(run)
        self.assertEqual(result["validation"]["3300"]["iteration"], 3299)
        self.assertEqual(result["validation"]["6600"]["iteration"], 6600)
        self.assertEqual(result["terminal_loss_median"], .5)
        self.assertEqual(checkpoint_at(run, 3300).name, "model_0003299.pth")
        self.assertEqual(checkpoint_at(run, 6600).name, "model_final.pth")


if __name__ == "__main__":
    unittest.main()
