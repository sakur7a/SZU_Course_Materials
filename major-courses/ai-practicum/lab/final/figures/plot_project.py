"""Build the two PNG figures for the project page from the published tables.

Requires Python 3.10+, Matplotlib, SciencePlots and Source Han Serif CN
(Regular and Bold). Set SOURCE_HAN_SERIF_DIR for an unregistered font folder.
"""
import csv
import os
from pathlib import Path

import scienceplots  # registers the SciencePlots styles
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

PROJECT = Path(__file__).resolve().parents[1]
MEDIA = PROJECT / "demo/media"
INK, MUTED, GRID = "#142139", "#41516b", "#dce3ed"
BLUE, TEAL, AMBER = "#365fc4", "#008274", "#b36821"


def rows(name):
    with (PROJECT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["测试组"] == "独立48页"]


def setup():
    plt.style.use(['science', 'no-latex', 'bright'])
    directories = [Path(os.environ.get("LOCALAPPDATA", ".")) / "Microsoft/Windows/Fonts"]
    if os.getenv("SOURCE_HAN_SERIF_DIR"):
        directories.insert(0, Path(os.environ["SOURCE_HAN_SERIF_DIR"]))
    for directory in directories:
        for file in directory.glob("SourceHanSerif*-*.otf"):
            fm.fontManager.addfont(str(file))
    families = {f.name for f in fm.fontManager.ttflist}
    family = next((x for x in ("Source Han Serif CN", "Source Han Serif SC") if x in families), None)
    if not family:
        raise RuntimeError("Install Source Han Serif CN or set SOURCE_HAN_SERIF_DIR")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", family], "font.size": 13.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#aab5c7", "axes.linewidth": 0.9,
        "xtick.top": False, "ytick.right": False, "xtick.bottom": False,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.labelcolor": MUTED, "savefig.bbox": None,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def panel(title, subtitle, bounds):
    fig = plt.figure(figsize=(7.2, 5.2), dpi=200)
    fig.text(.5, .895, title, ha="center", weight="bold", fontsize=18)
    ax = fig.add_axes(bounds)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=8)
    if subtitle:
        fig.text(.5, .805, subtitle, color=MUTED, ha="center", fontsize=13.3)
    return fig, ax


def finish(fig, name):
    fig.savefig(MEDIA / name, dpi=200)
    plt.close(fig)


def rounds():
    observations = rows("独立确认_进化账本.csv")
    f1 = {(r["策略"], int(r["轮次"])): float(r["端到端F1%"]) for r in observations}
    fig, ax = panel("三轮训练的整页 F1（%）", None, [.11, .148, .82, .55])
    ax.set(xlim=(-.13, 3.23), ylim=(15, 46), yticks=[15, 20, 25, 30, 35, 40, 45])
    ax.set_xticks(range(4), ["冷启动", "第一轮", "第二轮", "第三轮"])
    ax.grid(axis="y", color=GRID, linewidth=.9)
    ax.spines["left"].set_visible(False)
    for key, lab, color, style, marker in [
        ("同池随机", "同池随机", BLUE, "--", "o"),
        ("固定题型配额", "固定均分", AMBER, "-.", "s"),
        ("自主反馈配额", "反馈配额", TEAL, "-", "D"),
    ]:
        values = [f1["冷启动", 0]] + [f1[key, i] for i in (1, 2, 3)]
        ax.plot(range(4), values, marker=marker, ls=style, label=lab, lw=2.5,
                markersize=8, mec="white", mew=1.2, color=color)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.07), ncol=3,
              handletextpad=.5, columnspacing=1.2, fontsize=13.5, frameon=False)
    finish(fig, "rounds.png")


def effects():
    comparisons = rows("独立确认_配对区间.csv")
    contrasts = {r["构成"]: r for r in comparisons if r["轮次"] == "3"
                 and r["左侧"] == "自主反馈配额" and r["右侧"] == "同池随机"}
    fig, ax = panel("第三轮整页 F1 差值（百分点）", "反馈配额减去同池随机，线段为配对 95% 置信区间",
                    [.225, .148, .582, .55])
    ax.set(xlim=(-8, 20.5), ylim=(-.54, 3.54), xticks=[-5, 0, 5, 10, 15, 20])
    ax.grid(axis="x", color=GRID, linewidth=.9)
    ax.axvline(0, color="#657284", lw=1.4, ls="--")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([3, 2, 1, 0], ["含字母页", "数字页", "两类各半", "4∶1 加权"])
    for y, key in enumerate(["按候选比例4比1", "完整测试集", "仅数字算式", "仅含字母"]):
        r = contrasts[key]
        mean, lo, hi = (float(r[k]) for k in ("差值_百分点", "配对95%下限", "配对95%上限"))
        color = TEAL if lo > 0 else AMBER if hi < 0 else MUTED
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o", color=color,
                    markersize=9, linewidth=2.5, capsize=5, capthick=2)
        ax.text(1.245, y, f"{mean:+.2f}".replace("-", "−"), fontsize=14,
                weight="bold", color=color, ha="right", va="center", transform=ax.get_yaxis_transform())
    finish(fig, "effects.png")


if __name__ == "__main__":
    setup()
    rounds()
    effects()
