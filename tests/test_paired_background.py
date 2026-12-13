"""独立背景校正研究的分组、模型和晋级判据。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from tools.paired_bg.data import SIZES, axes, jobs, generate
from tools.paired_bg.model import K, Background, correct, profiles, energy_offset, training_data, fit
from tools.paired_bg.report import groups, interval, compare
from tools.paired_bg.run import arms
from tools.paired_bg.axis_report import arm_points, paired_f1
from tools.paired_bg.adapt import SETTINGS, batch_items
from tools.paired_bg.diagnose import interaction
from tools.paired_bg.spectral import conditional
from tools.paired_bg.full import CFG, pooled_comparison, save_state


class PairedBackgroundTests(unittest.TestCase):
    def test_disjoint_scene_plans(self):
        seen = set()
        for stage, specs in SIZES.items():
            for split, (n, b) in specs.items():
                counts = np.zeros(5, dtype=int)
                empty = 0
                for cfg, job in jobs(stage, split):
                    self.assertNotIn(job["scene_id"], seen)
                    seen.add(job["scene_id"])
                    for k in job["classes"]:
                        counts[k] += 1
                    for family, snr in job["views"]:
                        self.assertEqual(snr is None, not job["classes"])
                        if split in ("train", "cal"):
                            self.assertNotEqual(family, "mixed")
                        empty += snr is None
                self.assertTrue(np.all(counts == n*8//15))
                families = {"cal": 1, "train": 3, "screen": 3, "confirm": 4, "test": 4}
                self.assertEqual(empty, b*families[split])

    def test_paired_data_and_identity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows, _ = generate(next(jobs("short", "train")), folder, "train")
            self.assertEqual(len({r["noise_seed"] for r in rows}), 3)
            self.assertTrue(all(r["labels"][0]["bbox"] == rows[0]["labels"][0]["bbox"] for r in rows))
            data = training_data(folder, rows)
            self.assertTrue(torch.equal(data[1][0], torch.zeros_like(data[1][0])))
            self.assertTrue(data[1][1].abs().sum() > 0)
            self.assertEqual(data[1].shape, (3, 2, 2, 640))
            history = fit(data, "twin", 12, 2, folder)
            self.assertTrue(np.isfinite(history).all())
            net = Background()
            net.load_state_dict(torch.load(folder / "final.pth", weights_only=True))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 1418)
            x = torch.rand(2, 64, 64) * 255
            self.assertIs(correct(x, "raw"), x)
            self.assertEqual(correct(x, "twin", net).shape, x.shape)
            self.assertEqual(profiles(x).shape, (2, 2, 2, 64))
            rows, _ = generate(next(jobs("short", "screen")), folder, "screen")
            self.assertTrue(all("teacher" not in r for r in rows))
            labels, _, scenes = groups(rows)
            self.assertEqual(len(labels["shift"]), 4)
            self.assertEqual(len(scenes), 1)

    def test_additive_projection_and_mean_gain(self):
        u = np.arange(12)
        d = u[:, None] - 2 * u[None, :] + 5
        curves, offset = axes(d)
        np.testing.assert_allclose(curves[0, :, None]+curves[1, None, :]+offset, d)
        x = torch.tensor(curves)[None]
        gain = ((x[:, 0, :, None]+x[:, 1, None, :]+energy_offset(x)[:, None, None])/K).exp()
        self.assertAlmostEqual(float(gain.mean()), 1.)

    def test_resampling_counts_and_denominators(self):
        ref = {"a": [0, 1], "b": [2, 4]}
        trial = {"a": [1, 1], "b": [2, 4]}
        pair = interval([ref], [trial])
        self.assertAlmostEqual(pair["delta"], .2)
        self.assertEqual(interval([ref, ref], [trial, trial]), pair)
        with self.assertRaises(ValueError):
            interval([ref], [{"a": [1, 2], "b": [2, 4]}])

    def test_axis_effects_and_constant_input(self):
        c = torch.full((1, 64, 64), 120.)
        for arm in ("frequency", "time", "analytic", "no_offset"):
            self.assertTrue(torch.equal(correct(c, arm), c))
        horizontal = c + torch.arange(64).view(1, -1, 1)
        vertical = c.clone()
        vertical[:, :, 20] += 45
        self.assertTrue(torch.equal(correct(horizontal, "time"), horizontal))
        self.assertTrue(torch.equal(correct(vertical, "frequency"), vertical))
        self.assertFalse(torch.equal(correct(horizontal, "frequency"), horizontal))
        self.assertFalse(torch.equal(correct(vertical, "time"), vertical))

    def test_background_clusters_count_all_fp_in_f1(self):
        a = {"signal": {"s1": [2, 1, 3]}, "color": {"n1": [0, 3, 0]}}
        b = {"signal": {"s1": [2, 1, 3]}, "color": {"n1": [0, 0, 0]}}
        delta = 4/6 - 4/9
        result = paired_f1(a, b)
        self.assertAlmostEqual(result["delta"], delta)
        np.testing.assert_allclose(result["ci95"], [delta, delta])
        with self.assertRaises(ValueError):
            paired_f1(a, {"signal": {"s1": [2, 1, 3]}})

    def test_reused_baseline_single_arm_calibration(self):
        own = {"f1": {"threshold": .33}}
        common = {"f1": {"threshold": .45}}
        self.assertEqual(arm_points({"frequency": own}, "frequency"), own)
        self.assertEqual(arm_points({"raw": common}, "frequency"), common)
        self.assertEqual(arm_points({"raw": common, "frequency": own}, "frequency"), own)

    def test_matched_training_inputs(self):
        self.assertEqual(SETTINGS["steps_per_epoch"] * SETTINGS["batch"], 510)
        imgs = torch.rand(2, 64, 64) * 255
        rows = [{"labels": [{"bbox": [4, 5, 11, 20], "category_id": 2}]}, {"labels": []}]
        for arm in SETTINGS["arms"]:
            signal, empty = batch_items(imgs, rows, arm)
            self.assertEqual(signal["instances"].gt_classes.tolist(), [1])
            self.assertEqual(signal["instances"].gt_boxes.tensor.tolist(), [[4, 5, 15, 25]])
            self.assertEqual(empty["instances"].gt_boxes.tensor.shape, (0, 4))
            self.assertEqual(set(signal), {"image", "height", "width", "instances"})

    def test_column_shrinkage_is_local(self):
        image = torch.arange(64).float()[None, :, None].expand(1, 64, 64).clone() + 105
        torch.testing.assert_close(conditional(image), correct(image, "frequency"))
        image[:, :, 5] += 30
        a, b = correct(image, "frequency"), conditional(image)
        torch.testing.assert_close(a[:, :, :5], b[:, :, :5])
        self.assertLess((b-image)[:, :, 5].abs().sum(), (a-image)[:, :, 5].abs().sum())

    def test_paired_interaction_uses_windows(self):
        results = {arm: {"clusters": {"mixed": {"x": [0, fp, 0]}}}
                   for arm, fp in (("raw", 0), ("frequency", 1), ("time", 0), ("analytic", 8))}
        self.assertEqual(interaction(results, "mixed")["difference_in_differences"], 0.)

    def test_latest_checkpoint_can_be_loaded_after_atomic_save(self):
        with TemporaryDirectory() as tmp, patch("torch.cuda.get_rng_state", return_value=torch.zeros(1)):
            folder = Path(tmp)
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            torch.save(model.state_dict(), folder / "model_best.pth")
            save_state(folder, model, optimizer, 5, .6, 5)
            target = (folder / "last_checkpoint").read_text().strip()
            self.assertEqual(target, "model_latest.pth")
            state = torch.load(folder / target, map_location="cpu", weights_only=False)
            self.assertEqual(state["epoch"], 5)
            torch.testing.assert_close(state["model"]["weight"], model.weight)

    def test_full_training_design_and_pool(self):
        steps = CFG["steps_per_epoch"] * CFG["epochs"]
        self.assertEqual(steps, 100000)
        self.assertEqual(CFG["steps_per_epoch"] * CFG["batch"], 12000)
        self.assertEqual(CFG["monitor_epochs"], [50, 100, 150, 200])
        self.assertNotIn(CFG["monitor"], (CFG["blind"], CFG["calibrate"], CFG["select"]))
        self.assertTrue(all(m < steps for m in CFG["milestones"]))
        records = {}
        for arm, tp in [("raw", 1), ("frequency", 2)]:
            for seed in CFG["seed_pairs"]:
                records[arm, seed] = {"clusters": {"signal": {"1": [tp, 0, 2]}},
                                      "primary": {"all": {"F1": 2*tp/(tp+2)}}}
        r = pooled_comparison(records, "frequency")
        self.assertAlmostEqual(r["pooled"]["delta"], 1/3)
        self.assertAlmostEqual(r["mean"], 1/3)
        self.assertAlmostEqual(r["sd"], 0)

    def test_progress_requires_generalization_and_preservation(self):
        def entry(t):
            return dict(coco={"all": {"AP": .9}}, p95_ms=20, scenes={"a": [t, 100]},
                        primary={"groups": {"shift": {"Pd": t/100}, "white_6": {"Pd": .9},
                                            "white_-10": {"Pd": .9}},
                                 "families": {"color": {"FP_win": 0}}})
        results = {name: entry(80 if arm == "twin" else 75)
                   for arm, seed, name in arms("medium")}
        self.assertTrue(compare(results, "medium")["advance"])
        results["analytic"] = entry(81)
        self.assertFalse(compare(results, "medium")["advance"])
        results["twin-40244023"]["primary"]["families"]["color"]["FP_win"] = 2
        self.assertFalse(compare(results, "medium")["checks"]["windows"])
        results["twin-40244023"]["primary"]["groups"]["white_6"]["Pd"] = .8
        self.assertFalse(compare(results, "medium")["checks"]["white"])


if __name__ == "__main__":
    unittest.main()
