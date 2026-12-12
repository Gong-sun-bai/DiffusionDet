"""Protocol, model and gate checks. No network access or user datasets required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from diffusiondet.s3f import pair_loss, ranking_loss, window_loss
from tools.s3f.__main__ import dispatch
from tools.s3f.center import center
from tools.s3f.data import SIZES, jobs, make_scene, write_json
from tools.s3f.decision import (
    differences,
    evaluated_arms,
    gate,
    interaction,
    paired_interval,
    previous,
    training_arms,
)
from tools.s3f.evaluate import metrics
from tools.s3f.train import (
    ARMS,
    BUDGET,
    build_model,
    config,
    initial_hash,
    sample,
    stream,
)


class SceneTests(unittest.TestCase):
    def test_disjoint_balanced_plan_and_exact_epoch(self):
        seen = set()
        for profile, splits in SIZES.items():
            for split in splits:
                rows = []
                for j in jobs(profile, split):
                    self.assertNotIn(j["scene_id"], seen)
                    seen.add(j["scene_id"])
                    for n, (f, s) in enumerate(j["views"]):
                        self.assertEqual(s is None, not j["classes"])
                        if split in ("train", "cal"):
                            self.assertEqual(f, "awgn")
                        elif j["classes"]:
                            self.assertTrue(
                                any(name != "awgn" for name, _ in j["views"])
                            )
                            self.assertIn(("awgn", -14), j["views"])
                        rows.append(
                            {
                                "scene_id": j["scene_id"],
                                "id": j["offset"] + n,
                                "labels": j["classes"],
                                "snr_db": s,
                            }
                        )
                self.assertEqual(len(rows), len({r["id"] for r in rows}))
                if split != "train":
                    continue
                self.assertEqual(
                    {r["snr_db"] for r in rows if r["labels"] and r["snr_db"] < -10},
                    set(),
                )
                batch = BUDGET[profile][0]
                self.assertEqual(
                    len(rows),
                    config(profile, "flow", 1, "cpu", False).SOLVER.MAX_ITER
                    * batch
                    // BUDGET[profile][1],
                )
                use = []
                for group in stream(rows, batch, 7, 1):
                    self.assertEqual(len(group), batch)
                    for a, b in zip(group[::2], group[1::2]):
                        if a["labels"]:
                            self.assertEqual(a["scene_id"], b["scene_id"])
                            self.assertLess(a["snr_db"], b["snr_db"])
                        else:
                            self.assertFalse(b["labels"])
                    use.extend(r["id"] for r in group)
                self.assertEqual(sorted(use), sorted(r["id"] for r in rows))

    def test_pixels_train_pair_noise_and_inference_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            plan = list(jobs("cpu", "train"))
            rows, _, mask = make_scene((folder, "cpu", "train", plan[6]))
            self.assertTrue(mask)
            self.assertEqual(rows, make_scene((folder, "cpu", "train", plan[6]))[0])
            low, high = [sample(folder, r, True, True) for r in (rows[0], rows[-1])]
            self.assertEqual(low["components"], high["components"])
            self.assertTrue(torch.equal(low["support"], high["support"]))
            self.assertFalse(torch.equal(low["image"], high["image"]))
            self.assertEqual(set(sample(folder, rows[0])), {"image", "height", "width"})
            blank = make_scene((folder, "cpu", "train", plan[-1]))[0][0]
            neg = sample(folder, blank, True, True)
            self.assertIsNone(neg["snr_db"])
            self.assertEqual(len(neg["instances"]), 0)
            self.assertFalse(neg["support"].any())
            torch.manual_seed(1)
            baseline = build_model(config("cpu", "flow", 1, "cpu", False))
            mix = {
                "QUALITY": "film",
                "PAIR": "exclusive",
                "FA_WEIGHT": 0.1,
                "RANK_WEIGHT": 0.25,
                "MASK_WEIGHT": 0.25,
            }
            with patch.dict(ARMS, {"test": mix}):
                torch.manual_seed(1)
                model = build_model(config("cpu", "test", 1, "cpu", False))
            self.assertEqual(initial_hash(model), initial_hash(baseline))
            self.assertFalse(any(k.startswith("s3f.") for k in baseline.state_dict()))
            loss = model.train()([low, high, neg])
            self.assertTrue(
                {
                    "loss_pair",
                    "loss_quality",
                    "loss_rank",
                    "loss_window",
                    "loss_support",
                }
                <= set(loss)
            )
            sum(loss.values()).backward()
            for p in model.s3f.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            with torch.no_grad():
                model.eval()
                torch.manual_seed(1)
                a = model([sample(folder, rows[0])])[0]["instances"]
                torch.manual_seed(1)
                b = model([dict(low, snr_db=100)])[0]["instances"]
                torch.testing.assert_close(a.scores, b.scores)
                torch.testing.assert_close(a.pred_boxes.tensor, b.pred_boxes.tensor)


class LossTests(unittest.TestCase):
    def test_exclusive_ignores_overlap_and_detaches_high(self):
        m = torch.tensor([[[1, 1, 0]], [[0, 1, 1]]], dtype=torch.bool)
        items = [
            {"scene_id": "x", "components": [0, 1], "snr_db": s, "support": m}
            for s in (-10, 6)
        ]
        z = torch.randn(2, 4, 1, 3, requires_grad=True)
        pair_loss(z, items, "exclusive").backward()
        self.assertGreater(float(z.grad[0].abs().sum()), 0.0)
        self.assertEqual(float(z.grad[1].abs().sum()), 0.0)
        self.assertEqual(float(z.grad[:, :, :, 1].abs().sum()), 0.0)
        items[0]["components"] = [1, 0]
        with self.assertRaises(ValueError):
            pair_loss(z, items, "exclusive")

    def test_rank_ignores_empty_and_window_ignores_positive(self):
        logits = torch.ones(2, 3, 2, requires_grad=True)
        targets = [{"labels": torch.tensor([0])}, {"labels": torch.tensor([])}]

        def match(_, __):
            return [
                (torch.tensor([True, False, False]), torch.tensor([0])),
                (None, None),
            ], None

        ranking_loss({"pred_logits": logits}, targets, match).backward()
        self.assertLess(float(logits.grad[0, 0, 0]), 0.0)
        self.assertGreater(float(logits.grad[0, 1, 0]), 0.0)
        self.assertEqual(float(logits.grad[1].sum()), 0.0)
        logits.grad = None
        window_loss(logits, targets).backward()
        self.assertEqual(float(logits.grad[0].sum()), 0.0)
        self.assertGreater(float(logits.grad[1].sum()), 0.0)


class DispatchTests(unittest.TestCase):
    def test_derived_controls_never_train_twice(self):
        arms = ["flow", "rank", "flow_center", "rank_center"]
        self.assertEqual(training_arms(arms), ["flow", "rank"])
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as mock:
            dispatch(
                Path(tmp),
                "pilot",
                [("flow", 1, "tune"), ("rank", 1, "tune")],
                ["0", "2"],
                False,
                arms,
            )
            self.assertEqual(mock.call_count, 2)
            self.assertEqual(
                {c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in mock.call_args_list},
                {"0", "2"},
            )
            self.assertTrue(all("--center" in c.args[0] for c in mock.call_args_list))

    def test_frozen_interaction_uses_all_four_cells(self):
        arms = evaluated_arms(["flow", "rank_center"])
        self.assertEqual(set(arms), {"flow", "flow_center", "rank", "rank_center"})
        self.assertEqual(evaluated_arms(["flow", "roi"]), ["flow", "roi"])
        result = interaction(
            {
                k: {"s": [v, 10]}
                for k, v in zip(
                    ["flow", "rank", "flow_center", "rank_center"], [2, 3, 1, 6]
                )
            }
        )
        self.assertAlmostEqual(result["estimate"], 0.4)
        self.assertEqual(result["ci95"], [0.4, 0.4])

    def test_center_does_not_need_labels(self):
        gray = torch.tensor([[90, 120, 90], [140, 180, 140]]).expand(3, -1, -1).float()
        torch.testing.assert_close(
            center(gray, 100)[0],
            torch.tensor([[100, 130, 100], [100, 140, 100]]).float(),
        )


class DecisionTests(unittest.TestCase):
    def test_multiple_detections_are_one_false_window(self):
        ann = {
            "id": 1,
            "image_id": 1,
            "area": 100,
            "category_id": 1,
            "iscrowd": 0,
            "bbox": [1, 1, 10, 10],
        }
        pred = {"category_id": 1, "bbox": ann["bbox"], "score": 0.9}
        rows = [
            {
                "id": i,
                "scene_id": str(i),
                "width": 20,
                "height": 20,
                "noise": "awgn",
                "overlap": 0,
                "snr_db": -14 if i == 1 else None,
                "labels": [ann] if i == 1 else [],
            }
            for i in (1, 2)
        ]
        result, scene = metrics(
            rows, {1: [pred, pred], 2: [pred, pred]}, {"f1": 0.5, "low_fa": 0.95}
        )
        self.assertEqual(result["f1"]["FP_win"], 1)
        self.assertEqual(result["f1"]["FP_obj"], 3)
        self.assertEqual(scene, {"1": [1, 1]})
        self.assertEqual(result["low_fa"]["FP_win"], 0)
        self.assertAlmostEqual(result["low_fa"]["Pfa_upper95"], 0.95)

    def test_intervals_cannot_treat_views_as_independent(self):
        self.assertEqual(paired_interval([({"a": [1, 4]}, {"a": [3, 4]})]), [0.5, 0.5])
        with self.assertRaises(ValueError):
            paired_interval([({"a": [1, 4]}, {"b": [3, 4]})])
        with self.assertRaises(ValueError):
            differences({"initial": "A"}, {"initial": "B"})

    def test_guardrails_and_no_automatic_promotion(self):
        row = {
            "shift": 0.02,
            "ap": 0.0,
            "ap75": 0.0,
            "id_pd": 0.0,
            "precision": 0.0,
            "low_fp": 0,
            "low_fp_allowance": 2,
            "extra_windows": 1,
            "latency_ratio": 1.0,
        }
        self.assertFalse(gate([row] * 3, [0.01, 0.03], True)[1])
        self.assertIn("positive_interval", gate([row] * 3, [0, 0.03], True)[1])
        self.assertIn("low_fa_FP_obj", gate([dict(row, low_fp=3)], [0, 0.03], False)[1])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_json(
                root / "screen.json",
                {
                    "stage": "screen",
                    "profile": "cpu",
                    "selected": ["mask"],
                    "evidence": {},
                },
            )
            with self.assertRaises(ValueError):
                previous(root, "screen")
            with self.assertRaises(ValueError):
                write_json(root / "screen.json", {"selected": ["film"]})


if __name__ == "__main__":
    unittest.main()
