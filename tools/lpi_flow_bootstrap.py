"""Paired uncertainty intervals for the frozen LPI Flow screening cohort."""

from dataclasses import dataclass

import numpy as np

from tools.lpi_metrics import build_statistics, coco_evaluator


@dataclass(frozen=True)
class CategoryMatches:
    sizes: np.ndarray
    starts: np.ndarray
    gt_counts: np.ndarray
    scores: np.ndarray
    matched: np.ndarray
    ignored: np.ndarray

    @classmethod
    def from_coco(cls, records, num_iou):
        sizes = np.array([len(record["dtScores"]) if record else 0 for record in records])
        observed = [record for record in records if record and len(record["dtScores"])]
        return cls(
            sizes=sizes,
            starts=np.cumsum(sizes) - sizes,
            gt_counts=np.array([np.count_nonzero(~record["gtIgnore"].astype(bool)) if record else 0
                                for record in records]),
            scores=np.concatenate([record["dtScores"] for record in observed])
            if observed else np.empty(0),
            matched=np.concatenate([record["dtMatches"] > 0 for record in observed], axis=1)
            if observed else np.empty((num_iou, 0), dtype=bool),
            ignored=np.concatenate([record["dtIgnore"] for record in observed], axis=1)
            if observed else np.empty((num_iou, 0), dtype=bool),
        )

    def average_precision(self, image_rows, multiplicity, recall_grid):
        n_gt = self.gt_counts @ multiplicity
        if not n_gt:
            return None
        sizes = self.sizes[image_rows]
        if not sizes.sum():
            return 0.0
        starts = self.starts[image_rows] - (np.cumsum(sizes) - sizes)
        detections = np.repeat(starts, sizes) + np.arange(sizes.sum())
        # Maintain COCO's stable score order even when one image is sampled multiple times.
        detections = detections[np.argsort(-self.scores[detections], kind="stable")]
        active = ~self.ignored[:, detections]
        tp = np.cumsum(self.matched[:, detections] & active, axis=1, dtype=np.int32)
        total = np.cumsum(active, axis=1, dtype=np.int32)
        precision = tp / (total + np.spacing(1))
        precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        values = np.zeros((tp.shape[0], len(recall_grid)))
        for idx, row in enumerate(tp):
            locations = np.searchsorted(row / n_gt, recall_grid, side="left")
            valid = locations < row.size
            values[idx, valid] = precision[idx, locations[valid]]
        return float(values.mean())


def _coco_matches(coco, predictions, ids):
    evaluator = coco_evaluator(coco, predictions, ids)
    params = evaluator.params
    stride = len(params.areaRng) * len(ids)
    matches = [
        CategoryMatches.from_coco(evaluator.evalImgs[start:start + len(ids)], len(params.iouThrs))
        for start in range(0, len(evaluator.evalImgs), stride)
    ]
    return matches, params.recThrs


def _threshold_counts(images, gt, predictions, ids, threshold):
    statistics = build_statistics(images, gt, predictions)
    return np.array([
        np.count_nonzero(statistics[i]["tp"] & (statistics[i]["scores"] >= threshold))
        for i in ids
    ])


def paired_intervals(
    coco, images, gt, baseline_predictions, candidate_predictions,
    baseline_f1_threshold, candidate_f1_threshold, *, samples=500, seed=40244023,
):
    """Resample whole signal scenes and individual noise windows, with paired draws."""
    ids = sorted(images)
    signal_ids = sorted({im["scene_id"] for im in images.values() if im["snr_db"] is not None})
    noise_ids = [i for i in ids if images[i]["snr_db"] is None]
    if not signal_ids or not noise_ids or samples < 2:
        raise ValueError("配对 bootstrap 需要信号场景、纯噪声窗和多次采样")
    signal_index = {scene: i for i, scene in enumerate(signal_ids)}
    noise_index = {image: i for i, image in enumerate(noise_ids)}
    group_idx = np.array([
        signal_index[images[i]["scene_id"]] if i not in noise_index
        else len(signal_ids) + noise_index[i] for i in ids
    ])
    baseline_matches, grid = _coco_matches(coco, baseline_predictions, ids)
    candidate_matches, _ = _coco_matches(coco, candidate_predictions, ids)
    tp_delta = _threshold_counts(images, gt, candidate_predictions, ids, candidate_f1_threshold)
    tp_delta -= _threshold_counts(images, gt, baseline_predictions, ids, baseline_f1_threshold)
    gt_counts = np.array([len(gt[i]) for i in ids])
    snr_rows = {snr: np.array([images[i]["snr_db"] == snr for i in ids]) for snr in (-10, -8)}
    draws = {"AP": [], "Pd_-10": [], "Pd_-8": []}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        signal = np.bincount(rng.integers(len(signal_ids), size=len(signal_ids)),
                             minlength=len(signal_ids))
        noise = np.bincount(rng.integers(len(noise_ids), size=len(noise_ids)),
                            minlength=len(noise_ids))
        multiplicity = np.concatenate((signal, noise))[group_idx]
        image_rows = np.repeat(np.arange(len(ids)), multiplicity)
        ap = []
        for matches in (baseline_matches, candidate_matches):
            categories = [cat.average_precision(image_rows, multiplicity, grid) for cat in matches]
            ap.append(np.mean([value for value in categories if value is not None]))
        draws["AP"].append(ap[1] - ap[0])
        for snr, mask in snr_rows.items():
            n_gt = gt_counts[mask] @ multiplicity[mask]
            if n_gt:
                draws[f"Pd_{snr}"].append((tp_delta[mask] @ multiplicity[mask]) / n_gt)
    return {
        "samples": samples,
        "seed": seed,
        "confidence": 0.95,
        "method": "paired percentile bootstrap of complete signal scenes and independent noise windows",
        "delta_intervals": {
            name: np.quantile(values, [0.025, 0.975]).tolist() if values else None
            for name, values in draws.items()
        },
    }
