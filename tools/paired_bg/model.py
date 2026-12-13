"""训练仅见行列统计量。推理用一张灰度图，无需噪声参数或第二幅图。"""
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .data import REPOSITORY, read_json

PROTOCOL = REPOSITORY / "docs/reports/paired-background/protocol.json"
PLAN = read_json(PROTOCOL)
# 640 图固定显示范围 -60 至 6 dB。k 将自然对数功率换算为灰度。
K = 2550 / (66 * math.log(10))


def smooth(x, width):
    radius = width // 2
    return F.avg_pool1d(F.pad(x, (radius, radius), mode="reflect"), width, 1)


def center(x):
    return x - x.mean(-1, keepdim=True)


def profiles(x):
    means = torch.stack([x.mean(2), x.mean(1)], dim=1)
    squares = torch.stack([x.square().mean(2), x.square().mean(1)], dim=1)
    std = (squares - means.square()).clamp_min(0).sqrt()
    return torch.stack([center(means), center(std)], dim=2) / K


def energy_offset(curves):
    # exp((f_i+t_j+c)/k) 的全图平均值为 1。约束的是校正增益场。
    return -K * (torch.logsumexp(curves / K, -1) - math.log(curves.size(-1))).sum(-1)


def subtract(x, curves, bias):
    delta = curves[:, 0, :, None] + curves[:, 1, None, :] + bias[:, None, None]
    return (x - delta).round().clamp(0, 255)


class Background(nn.Module):
    def __init__(self, free=False):
        super().__init__()
        self.axes = nn.ModuleList([
            nn.Sequential(nn.Conv1d(4, 12, 5, padding=2, padding_mode="reflect"),
                          nn.SiLU(), nn.Conv1d(12, 12, 3, padding=1, padding_mode="reflect"),
                          nn.SiLU(), nn.Conv1d(12, 1, 1)) for _ in range(2)
        ])
        self.free = free

    def forward(self, stats):
        raw = []
        for q, net in zip(stats.unbind(1), self.axes):
            x = q[:, :1]
            raw.append(net(torch.cat([q, smooth(x, 9), smooth(x, 41)], 1)))
        out = K * torch.cat(raw, 1)
        curves = center(out)
        bias = out.mean(-1).sum(-1) if self.free else energy_offset(curves)
        return curves, bias


def correct(x, arm, model=None, white_level=None):
    if arm == "raw":
        return x
    if arm == "row":
        return (x - x.median(-1, keepdim=True).values + white_level).round().clamp(0, 255)
    stats = profiles(x)
    if arm in ("analytic", "frequency", "time", "no_offset"):
        means = stats[:, :, 0] * K
        slow = smooth(means, 41)
        curves = center(torch.stack([slow[:, 0], means[:, 1] - slow[:, 1]], 1))
        if arm in ("frequency", "time"):
            curves[:, 1 if arm == "frequency" else 0] = 0
        bias = energy_offset(curves) if arm != "no_offset" else x.new_zeros(len(x))
        return subtract(x, curves, bias)
    return subtract(x, *model(stats))


def pixels(path):
    with Image.open(path) as img:
        return torch.from_numpy(np.array(img, dtype=np.uint8)).float()


def training_data(folder, rows):
    stats, targets, offsets = [], [], []
    for r in rows:
        path = folder / r["file_name"]
        stats.append(profiles(pixels(path)[None])[0])
        with np.load(path.with_suffix(".npz")) as t:
            targets.append(np.stack([t["twin"], t["mix"]]))
            offsets.append(t["offsets"])
    return torch.stack(stats), torch.tensor(np.stack(targets)), torch.tensor(np.stack(offsets))


def fit(data, arm, seed, epochs, dest: Path, device="cpu"):
    cfg = PLAN["train"]
    torch.manual_seed(seed)
    model = Background(free=arm == "free").to(device)
    stats, targets, offsets = data
    k = int(arm == "mix")
    stats, target, bias = (v.to(device) for v in (stats, targets[:, k], offsets[:, k]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    for _ in range(epochs):
        total = 0.
        for ids in torch.randperm(len(stats)).split(cfg["batch"]):
            curves, c = model(stats[ids])
            loss = F.smooth_l1_loss(curves, target[ids]) + F.smooth_l1_loss(c, bias[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        schedule.step()
        history.append(total / len(stats))
    torch.save(model.state_dict(), dest / "final.pth")
    return history
