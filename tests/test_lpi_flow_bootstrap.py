"""Scene-paired screening intervals use the same matches as COCO AP."""

import unittest

import numpy as np

from tools.lpi_flow_bootstrap import _coco_matches, paired_intervals
from tools.lpi_metrics import coco_metrics


class LpiFlowBootstrapTests(unittest.TestCase):
    def setUp(self):
        images = [
            {"id": 1, "scene_id": "a", "snr_db": -10},
            {"id": 2, "scene_id": "a", "snr_db": -8},
            {"id": 3, "scene_id": "b", "snr_db": -10},
            {"id": 4, "scene_id": "b", "snr_db": -8},
            {"id": 5, "scene_id": "noise", "snr_db": None},
        ]
        self.images = {image["id"]: image for image in images}
        self.gt = {
            i: [{"id": i, "image_id": i, "category_id": 1, "bbox": [0, 0, 16, 16],
                 "area": 256, "iscrowd": 0}] if i != 5 else []
            for i in self.images
        }
        self.coco = {
            "images": images, "annotations": [a for rows in self.gt.values() for a in rows],
            "categories": [{"id": i, "name": str(i)} for i in range(1, 6)],
        }
        true_positive = {"category_id": 1, "bbox": [0, 0, 16, 16], "score": 0.9}
        false_positive = {"category_id": 1, "bbox": [20, 20, 2, 2], "score": 0.9}
        self.predictions = {
            i: [false_positive, true_positive] if i != 5 else [false_positive]
            for i in self.images
        }

    def test_resampled_ap_matches_coco_with_duplicated_images_and_ties(self):
        counts = np.array([2, 2, 0, 0, 1])
        rows = np.repeat(np.arange(5), counts)
        old_ids = list(self.images)
        categories, grid = _coco_matches(self.coco, self.predictions, old_ids)
        cached = categories[0].average_precision(rows, counts, grid)
        copied_images = []
        copied_gt = []
        copied_predictions = {}
        for new_id, row in enumerate(rows, 1):
            old_id = old_ids[row]
            copied_images.append({**self.images[old_id], "id": new_id})
            copied_predictions[new_id] = self.predictions[old_id]
            copied_gt.extend(
                {**ann, "id": new_id, "image_id": new_id} for ann in self.gt[old_id]
            )
        copied_coco = {**self.coco, "images": copied_images, "annotations": copied_gt}
        expected = coco_metrics(copied_coco, copied_predictions, list(copied_predictions))
        self.assertAlmostEqual(cached, expected["all"]["AP"])

    def test_identical_predictions_have_zero_paired_intervals(self):
        result = paired_intervals(
            self.coco, self.images, self.gt, self.predictions, self.predictions, 0.5, 0.5,
            samples=10,
        )
        self.assertEqual(result["delta_intervals"], {
            "AP": [0.0, 0.0], "Pd_-10": [0.0, 0.0], "Pd_-8": [0.0, 0.0],
        })
