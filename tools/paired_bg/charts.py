"""用报告中的逐组计数绘制中文论文图。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from .data import REPOSITORY, read_json

FOLDER = REPOSITORY / "docs/reports/paired-background"
DATA = FOLDER / "evidence"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if FONT.exists():
    matplotlib.font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = FontProperties(fname=FONT).get_name()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#BDCAD1",
                     "font.size": 11, "axes.titlepad": 16, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "text.color": "#143147",
                     "ytick.color": "#425567", "xtick.color": "#425567",
                     "axes.labelcolor": "#425567", "ytick.major.size": 0,
                     "xtick.major.size": 0, "ytick.major.pad": 7, "xtick.major.pad": 7})
NAVY, RED, BLUE, GREEN = "#203F59", "#B43E24", "#007988", "#136555"


def canvas():
    f, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    f.subplots_adjust(left=.065, bottom=.2, right=.965, top=.82, wspace=.25)
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#DEE7EB", linewidth=.85)
    return f, axes


def interaction():
    results = read_json(DATA / "axis-lpi-002.json")["results"]
    counts = {k: r["primary"]["families"]["mixed"]["FP_win"] for k,r in results.items()}
    hit = {k:r["primary"]["groups"]["mixed_-14"]["TP_obj"] for k,r in results.items()}
    fig, (left, right) = canvas()
    left.set_title("A   混合噪声空窗中出现误报的窗数（共 240 窗）")
    left.set(xlim=(-.17, 1.18), ylim=(0, 205), yticks=range(0, 201, 50))
    left.set_xticks([0, 1], ["未校正时间轴", "校正时间轴"])
    for arms, name, col in [(("raw","time"), "不校正频率", NAVY),
                             (("frequency","analytic"), "校正频率", RED)]:
        y = [counts[k] for k in arms]
        left.plot([0,1], y, marker="o", ms=8, lw=2.5, color=col, label=name)
        for i, v in enumerate(y):
            left.text(i+(.035 if i else -.035), v, str(v), color=col,
                      ha="left" if i else "right", va="center", weight="bold", fontsize=13)
    left.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.8, fontsize=10)
    right.set_title("B   混合噪声下的误报与检出（共 640 个目标）")
    right.set(xlim=(-12,210), ylim=(320,560), yticks=[340,390,440,490,540])
    right.set_xlabel("出现误报的空窗数（越少越好）", labelpad=8)
    right.set_ylabel("正确检出的目标数（越多越好）")
    for key, name, col, dx, dy in [
            ("raw", "原图", NAVY, -15, 13), ("analytic", "双轴", RED, -8, -19),
            ("frequency", "仅频率", BLUE, -18, 13), ("time", "仅时间", "#826031", -18, -20),
            ("no_offset", "去偏移", "#66567E", 9, 4), ("row", "行中位数", "#617483", 9, 3)]:
        x, y = counts[key], hit[key]
        right.scatter([x], [y], s=80, color=col, zorder=2)
        right.annotate(name, (x,y), xytext=(dx,dy), textcoords="offset points", color=col, fontsize=10)
    fig.savefig(FOLDER/"interaction.png",dpi=200,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def duration():
    stages = [read_json(DATA / "axis-lpi-002.json")["results"]]
    for epoch in (1, 3, 9):
        pair = read_json(DATA / f"epoch-{epoch}.json")["results"]
        added = read_json(DATA / f"frequency-epoch-{epoch}.json")["results"]
        assert pair["raw"] == added["raw"]
        stages.append({**pair, **added})
    fig, (left, right) = canvas()
    x = np.arange(len(stages))
    for ax, label, key in [(left, "A   全体图像的目标级 F1（%）", lambda r: 100*r["all"]["F1"]),
                           (right, "B   出现误报的空窗数（共 960 窗）", lambda r: r["noise"]["FP_win"])]:
        ax.set_title(label)
        for arm, name, color, marker in [("raw", "原图", NAVY, "o"), ("analytic", "双轴", RED, "s"),
                                          ("frequency", "仅频率", BLUE, "D")]:
            vals = [key(r[arm]["primary"]) for r in stages]
            ax.plot(x, vals, marker=marker, ms=6, color=color, lw=2.1, label=name)
        ax.margins(y=.19)
        ax.set_xlim(-.17, 3.17)
        ax.set_xticks(x, ["初始", "1 轮", "3 轮", "9 轮"])
    right.set_ylim(bottom=0)
    left.legend(loc="upper left", bbox_to_anchor=(.08,-.13), ncol=3, frameon=False, fontsize=10)
    fig.savefig(FOLDER/"duration.png",dpi=200,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def sensitivity():
    record = read_json(DATA / "sensitivity.json")
    fig, (left, right) = canvas()
    fig.subplots_adjust(left=.123, wspace=.27)
    left.set_title("A   各条件检出率差与 95% 区间（百分点）")
    labels = {"white_6":"白噪声 +6", "white_-10":"白噪声 −10", "white_-14":"白噪声 −14",
              "color_-10":"有色 −10", "color_-14":"有色 −14", "burst_-10":"脉冲 −10",
              "mixed_-14":"混合 −14"}
    left.axvline(0, color=NAVY, lw=1.3)
    left.set_yticks(np.arange(len(labels)), labels.values())
    left.set_ylim(6.65, -.65)
    left.set_xlim(-4.6, 5.4)
    left.set_xlabel("仅频率减原图", labelpad=9)
    for i, name in enumerate(labels):
        r = record["pd_effects"][name]
        low, high = np.multiply(r["ci95"],100)
        x = r["delta"]*100
        left.errorbar(x, i, xerr=[[x-low],[high-x]], fmt='o', ms=6.5, elinewidth=2.2, capsize=4,
                      color=BLUE if x > 0 else (NAVY if x == 0 else RED))
    right.set_title("B   不同共同阈值下的全体 F1（%）")
    thresholds = sorted(record["points"]["raw"])
    right.set_ylim(87.5,94.3)
    right.set_xlabel("共同置信阈值", labelpad=9)
    right.set_xticks(range(3),thresholds)
    right.set_xlim(-.3,2.3)
    for arm, name, color, offset in [("raw","原图",NAVY,-17),("frequency","仅频率",BLUE,8)]:
        vals = [record["points"][arm][t]["all"]["F1"]*100 for t in thresholds]
        right.plot(range(3),vals,marker="o",lw=2.2,color=color,label=name)
        for i, v in enumerate(vals):
            right.annotate(f"{v:.2f}", (i, v), xytext=(0,offset), textcoords="offset points",
                           color=color, ha="center", fontsize=10)
    right.legend(loc="upper left",frameon=False,ncol=2,fontsize=10)
    fig.savefig(FOLDER/"sensitivity.png",dpi=200,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


if __name__ == "__main__":
    interaction()
    sensitivity()
    if (DATA/"frequency-epoch-9.json").exists():
        duration()
