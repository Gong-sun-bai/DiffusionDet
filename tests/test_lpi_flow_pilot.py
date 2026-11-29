"""Regression tests for the frozen Flow pilot data, schedule, and promotion gate."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.lpi_common import write_json
from tools.screen_lpi_flow import SNRS, budget_seconds, configure, gate, select_scenes


class FlowPilotTest(unittest.TestCase):
    def test_completed_fit_is_charged_if_controller_receipt_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "lpi-test-014__mnv4-flow-pilot-flow"
            run.mkdir()
            write_json(run / "flow_pilot_training.json", {
                "status": "completed", "id": "lpi-test-014", "seconds": 90,
            })
            with patch("tools.screen_lpi_flow.RUN_ROOT", root):
                self.assertEqual(budget_seconds([]), 90)
                receipt = {"args": ["_train", "flow", "lpi-test-014"], "seconds": 100}
                self.assertEqual(budget_seconds([receipt]), 100)

    def test_scene_selection_keeps_every_snr_and_disjoint_holdouts(self):
        images, gt = {}, {}
        for count in (0, 1, 2):
            for replica in (0, 1):
                for snr in SNRS if count else (None,):
                    image_id = len(images)
                    images[image_id] = {
                        "scene_id": f"scene-{count}-{replica}",
                        "snr_db": snr,
                    }
                    gt[image_id] = [None] * count
        tune_ids, tune_scenes = select_scenes(images, gt, (1, 1), 1)
        confirm_ids, confirm_scenes = select_scenes(images, gt, (1, 1), 1, offset=1)
        self.assertEqual(len(tune_ids), 23)
        self.assertEqual(len(confirm_ids), 23)
        self.assertTrue(set(tune_ids).isdisjoint(confirm_ids))
        self.assertTrue(set(tune_scenes).isdisjoint(confirm_scenes))
        self.assertEqual(
            [images[i]["snr_db"] for i in tune_ids if len(gt[i]) == 1], list(SNRS),
        )
        images.pop(tune_ids[-1])
        with self.assertRaisesRegex(ValueError, "场景不完整"):
            select_scenes(images, gt, (1, 1), 1)

    def test_redesigns_change_only_one_flow_hyperparameter(self):
        baseline = configure("flow", "lpi-test-014")
        common = baseline["MODEL"]["DiffusionDet"]
        for variant, expected in (
            ("time-zero", {"FLOW_T0_PROB": 0.1}),
            ("paired-endpoint", {"FLOW_ENDPOINT_LOSS_WEIGHT": 0.1}),
        ):
            config = configure(variant, "lpi-test-015")
            self.assertEqual(config["MODEL"]["DiffusionDet"], {**common, **expected})
            self.assertEqual(config["SOLVER"], baseline["SOLVER"])
            self.assertEqual(config["SEED"], baseline["SEED"])
        self.assertEqual(baseline["SOLVER"]["CHECKPOINT_PERIOD"], 440)
        self.assertEqual(baseline["SOLVER"]["MAX_ITER"], 1320)
        self.assertEqual(baseline["SOLVER"]["IMS_PER_BATCH"], 24)

    @staticmethod
    def result(ap, ap75, pd, p95, *, false_alarms=0, low_fa=True):
        return {
            "groups": {
                "overall": {"coco": {"all": {"AP": ap, "AP75": ap75}}},
                "snr_-10": {"f1": {"Pd": pd}},
                "snr_-8": {"f1": {"Pd": pd}},
            },
            "latency_ms": {"p95": p95},
            "background": {
                "f1": {"FP_win": false_alarms},
                "low_fa": {"FP_win": false_alarms} if low_fa else None,
            },
        }

    def test_holdout_applies_extra_background_gates(self):
        baseline = self.result(0.9, 0.85, 0.7, 20)
        candidate = self.result(0.905, 0.84, 0.68, 21, false_alarms=2)
        self.assertTrue(gate(baseline, candidate)["passed"])
        result = gate(baseline, candidate, confirm_background=True)
        self.assertFalse(result["passed"])
        self.assertEqual(result["delta_background_windows"], {"f1": 2, "low_fa": 2})
        candidate = self.result(0.905, 0.84, 0.68, 21, false_alarms=1)
        self.assertTrue(gate(baseline, candidate, confirm_background=True)["passed"])
        candidate = self.result(0.905, 0.84, 0.68, 21, low_fa=False)
        self.assertFalse(gate(baseline, candidate, confirm_background=True)["passed"])


if __name__ == "__main__":
    unittest.main()
