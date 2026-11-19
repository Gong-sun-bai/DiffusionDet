"""图片入口的输入保护、完整权重和 LPI 配置契约。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from detectron2.data import MetadataCatalog
from detectron2.structures import Boxes, Instances

import demo


ROOT = Path(__file__).resolve().parents[1]


class LpiDemoTests(unittest.TestCase):
    def test_directories_multiple_globs_and_duplicates_have_stable_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("b.JPG", "a.png", "ignore.txt"):
                (root / name).touch()
            actual = demo.expand_image_inputs([str(root / "*.png"), str(root), str(root / "b.JPG")])
            self.assertEqual(actual, [root / "a.png", root / "b.JPG"])
            with self.assertRaises(ValueError):
                demo.expand_image_inputs([str(root / "missing*.png")])

    def test_output_preflight_refuses_collisions_and_existing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "results"
            with self.assertRaises(ValueError):
                demo.image_outputs([root / "a" / "same.png", root / "b" / "same.png"], output, True)
            with self.assertRaises(ValueError):
                demo.image_outputs([root / "same.jpg", root / "same.png"], output, True)
            output.mkdir()
            (output / "image.json").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                demo.image_outputs([root / "image.png"], output, True)
            self.assertEqual((output / "image.json").read_text(), "keep")
            with self.assertRaises(ValueError):
                demo.image_outputs([root / "a.png", root / "b.png"], root / "single.png", True)

    def test_checkpoint_requires_every_parameter_and_shape(self):
        model = torch.nn.Linear(3, 2)
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "model_best.pth"
            actual = {name: torch.full_like(value, 0.75) for name, value in model.state_dict().items()}
            torch.save({"model": actual}, weights)
            demo.load_complete_checkpoint(model, weights)
            self.assertTrue(all(torch.equal(value, actual[name]) for name, value in model.state_dict().items()))
            for invalid in ({"weight": actual["weight"]}, {**actual, "weight": torch.zeros(2, 4)}):
                torch.save({"model": invalid}, weights)
                with self.assertRaises(ValueError):
                    demo.load_complete_checkpoint(model, weights)

    def test_all_lpi_configs_are_readable_without_loading_annotations(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "model_best.pth"
            weights.touch()
            for exp_id in ("lpi-000", "lpi-001", "lpi-002"):
                with self.subTest(exp_id=exp_id):
                    args = demo.get_parser().parse_args([
                        "--config-file", str(ROOT / "configs" / "experiments" / "lpi" / f"{exp_id}.yaml"),
                        "--weights", str(weights),
                    ])
                    cfg = demo.setup_cfg(args)
                    self.assertTrue(demo.is_lpi_config(cfg))
                    self.assertFalse(cfg.MODEL.TIMM.PRETRAINED)
                    self.assertEqual(cfg.SEED, 40244023)
                    self.assertEqual(MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes, demo.LPI_CLASSES)
            args.weights = None
            with self.assertRaises(ValueError):
                demo.setup_cfg(args)

    def test_json_uses_coco_category_ids_and_xywh(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "model_best.pth"
            weights.touch()
            args = demo.get_parser().parse_args([
                "--config-file", str(ROOT / "configs/experiments/lpi/lpi-001.yaml"),
                "--weights", str(weights),
            ])
            cfg = demo.setup_cfg(args)
            instances = Instances((20, 30))
            instances.pred_boxes = Boxes(torch.tensor([[1.0, 2.0, 4.0, 6.0], [5.0, 6.0, 9.0, 12.0]]))
            instances.pred_classes = torch.tensor([0, 4])
            instances.scores = torch.tensor([0.6, 0.9])
            record = demo.prediction_json(
                {"instances": instances}, np.zeros((20, 30, 3), np.uint8), weights,
                cfg, MetadataCatalog.get(cfg.DATASETS.TEST[0]),
            )
            self.assertEqual([row["category_id"] for row in record["detections"]], [5, 1])
            self.assertEqual(record["detections"][0]["bbox"], [5.0, 6.0, 4.0, 6.0])
            self.assertEqual((record["width"], record["height"]), (30, 20))


if __name__ == "__main__":
    unittest.main()
