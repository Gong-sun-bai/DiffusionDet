"""Opt-in conditioning and training-only losses for paired spectral images."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align


def pair_loss(feature, batch, mode):
    """Pair by scene + component identity. Only the low-quality feature receives gradients."""
    groups = {}
    for i, item in enumerate(batch):
        if item["snr_db"] is not None:
            groups.setdefault(item["scene_id"], []).append(i)
    lows, highs = [], []
    for ids in groups.values():
        if len(ids) != 2:
            raise ValueError("Each signal scene needs exactly two views")
        lo, hi = sorted(ids, key=lambda i: batch[i]["snr_db"])
        a, b = batch[lo], batch[hi]
        if a["snr_db"] == b["snr_db"] or a["components"] != b["components"]:
            raise ValueError(
                "Pair requires distinct SNR and identical ordered GT components"
            )
        if mode == "roi":
            boxes = a["instances"].gt_boxes.tensor.to(feature)
            pooled = roi_align(
                feature[[lo, hi]],
                [boxes, boxes],
                (3, 3),
                spatial_scale=0.25,
                sampling_ratio=2,
                aligned=True,
            ).mean((-2, -1))
            x, y = pooled.chunk(2)
        else:
            m = a["support"].to(feature)
            if mode in ("exclusive", "shuffle"):
                # Remove bins belonging to multiple components instead of teaching a mixture.
                m = m * (m.sum(0) == 1)
            weights = m.flatten(1)
            valid = weights.sum(1) > 0
            weights = F.normalize(weights[valid], p=1, dim=1)
            x, y = weights @ feature[[lo, hi]].flatten(2).transpose(1, 2)
        lows.append(x)
        highs.append(y.detach())
    if not lows or not sum(len(x) for x in lows):
        return feature.sum() * 0
    teacher = torch.cat(highs)
    if mode == "shuffle":
        teacher = teacher.roll(1, 0)
    return (1 - F.cosine_similarity(torch.cat(lows), teacher, dim=1)).mean()


def window_loss(logits, targets):
    empty = [i for i, t in enumerate(targets) if len(t["labels"]) == 0]
    if not empty:
        return logits.sum() * 0
    scores = logits[empty].flatten(1)
    tau = 0.20
    smooth_peak = tau * (
        torch.logsumexp(scores / tau, dim=1) - math.log(scores.shape[1])
    )
    return F.relu(smooth_peak + 3.0).square().mean()


def ranking_loss(output, targets, matcher):
    """Separate true-class matched logits from the top unmatched logits on positive images."""
    logits = output["pred_logits"]
    matches, _ = matcher(output, targets)
    losses = []
    for z, t, (fg, idx) in zip(logits, targets, matches):
        if not len(t["labels"]):
            continue
        pos = z[fg, t["labels"][idx]]
        neg = z[~fg].flatten()
        if neg.numel():
            hard = neg.topk(min(5, neg.numel())).values
            losses.append(F.softplus(0.5 + hard[None, :] - pos[:, None]).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0


class S3F(nn.Module):
    def __init__(self, cfg, channels):
        super().__init__()
        self.cfg = cfg
        if cfg.PAIR not in ("off", "roi", "support", "exclusive", "shuffle"):
            raise ValueError("Unknown pairing mode")
        if cfg.QUALITY not in ("off", "aux", "film"):
            raise ValueError("Unknown conditioning mode")
        if cfg.QUALITY != "off":
            self.quality = nn.Sequential(
                nn.LayerNorm(channels),
                nn.Linear(channels, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
        if cfg.QUALITY == "film":
            self.affine = nn.Linear(2, 2 * channels)
            nn.init.zeros_(self.affine.weight)
            nn.init.zeros_(self.affine.bias)
        if cfg.MASK_WEIGHT:
            self.mask = nn.Conv2d(channels, 1, 1)

    def condition(self, features):
        if self.cfg.QUALITY == "off" or (
            not self.training and self.cfg.QUALITY == "aux"
        ):
            return features, None
        # Supervision labels are unavailable here, even during training.
        q = self.quality(features[-1].mean((-2, -1)))
        if self.cfg.QUALITY == "film":
            scale, bias = self.affine(q).chunk(2, dim=1)
            gate = q[:, 1:].sigmoid()
            features = [
                f * (1 + (gate * scale)[:, :, None, None])
                + (gate * bias)[:, :, None, None]
                for f in features
            ]
        return features, q

    def losses(self, p2, q, batch, output, targets, matcher):
        losses = {}
        c = self.cfg
        if q is not None:
            presence = q.new_tensor([len(t["labels"]) > 0 for t in targets])
            value = q.new_tensor([(x["snr_db"] or 0) / 10 for x in batch])
            reg = F.smooth_l1_loss(q[:, 0], value, reduction="none")
            losses["loss_quality"] = c.QUALITY_WEIGHT * (
                (reg * presence).sum() / presence.sum().clamp_min(1)
                + F.binary_cross_entropy_with_logits(q[:, 1], presence)
            )
        if c.PAIR != "off":
            losses["loss_pair"] = c.PAIR_WEIGHT * pair_loss(p2, batch, c.PAIR)
        if c.MASK_WEIGHT:
            target = torch.stack([item["support"].any(0) for item in batch]).to(p2)
            z = self.mask(p2)[:, 0]
            p = z.sigmoid()
            dice = 1 - (2 * (p * target).sum((1, 2)) + 1) / (
                (p + target).sum((1, 2)) + 1
            )
            losses["loss_support"] = c.MASK_WEIGHT * (
                F.binary_cross_entropy_with_logits(z, target) + dice.mean()
            )
        if c.FA_WEIGHT:
            losses["loss_window"] = c.FA_WEIGHT * window_loss(
                output["pred_logits"], targets
            )
        if c.RANK_WEIGHT:
            losses["loss_rank"] = c.RANK_WEIGHT * ranking_loss(output, targets, matcher)
        return losses
