"""Build the PNG figures for the project page from the published tables.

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
        "font.family": ["DejaVu Sans", family], "font.size": 16.5,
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
    fig.text(.5, .89, title, ha="center", weight="bold", fontsize=21)
    ax = fig.add_axes(bounds)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=8)
    if subtitle:
        fig.text(.5, .78, subtitle, color=MUTED, ha="center", fontsize=15.5)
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
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=3,
              handletextpad=.35, columnspacing=1, fontsize=16, frameon=False)
    finish(fig, "rounds.png")


def effects():
    comparisons = rows("独立确认_配对区间.csv")
    contrasts = {r["构成"]: r for r in comparisons if r["轮次"] == "3"
                 and r["左侧"] == "自主反馈配额" and r["右侧"] == "同池随机"}
    fig, ax = panel("第三轮整页 F1 差值（百分点）", "反馈配额减去同池随机，线段为配对 95% 置信区间",
                    [.222, .148, .55, .55])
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
        ax.text(1.35, y, f"{mean:+.2f}".replace("-", "−"), fontsize=16.5,
                weight="bold", color=color, ha="right", va="center", transform=ax.get_yaxis_transform())
    finish(fig, "effects.png")


def strategy_comparison():
    """The shift study's matched arm reuses the high-error arm's quotas."""
    with (PROJECT / "results" / "整页进化账本.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = {(r["策略"], int(r["轮次"])): float(r["端到端F1%"])
                  for r in csv.DictReader(f) if r["任务"] == "新题型回流"
                  and r["分区"] == "锁定测试" and r["模型数"] == "12"}
    fig, ax = plt.subplots(figsize=(13, 5.3), dpi=180)
    fig.subplots_adjust(left=.068, right=.985, top=.79, bottom=.135)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines["left"].set_visible(False)
    ax.set(ylim=(0, 50), yticks=range(0, 51, 10), xlim=(0, 12))
    ax.set_xticks([2, 6, 10], ["第一轮", "第二轮", "第三轮"])
    ax.tick_params(length=0, pad=9)
    fig.text(.04, .902, "整页 F1（%）", fontsize=18, weight="bold", color=INK, va="center")
    for offset, key, label, color in [
        (-1.08, "分层随机", "分层随机", BLUE),
        (0, "反馈选样", "高错页优先", TEAL),
        (1.08, "题型配平随机", "反馈配额", "#ce8527"),
    ]:
        vals = [scores[key, r] for r in (1, 2, 3)]
        bars = ax.bar([x + offset for x in (2, 6, 10)], vals, .91, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=16, weight="bold", color=INK, padding=5)
    fig.legend(loc="center right", bbox_to_anchor=(.995, .90), ncol=3, handlelength=1.1,
               handletextpad=.5, columnspacing=1.3, frameon=False, fontsize=16)
    finish(fig, "strategy-comparison.png")


def annotation_time():
    from statistics import mean
    with (PROJECT / "results" / "标注耗时.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    fig.subplots_adjust(left=.18, right=.95, bottom=.23, top=.94)
    ax.set(xlim=(0, 620), ylim=(-.38, 1.62), xticks=range(0,601,100))
    ax.set_yticks([1, 0], ["从零手工标注", "预标注后校正"])
    ax.set_xlabel("每页人工操作时间（秒）", labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.tick_params(length=0, pad=8)
    for y, key, color in [(1,"manual",BLUE),(0,"prelabel",TEAL)]:
        values = sorted(float(r["seconds"]) for r in data if r["condition"] == key)
        assert len(values) == 3
        avg = mean(values)
        ax.hlines(y, min(values), max(values), color=color, lw=2, alpha=.5)
        ax.scatter(values, [y-.115,y+.115,y-.115], color=color, s=95, zorder=3)
        ax.scatter(avg, y, marker="D", s=112, facecolor="white", edgecolor=INK, lw=2, zorder=4)
        ax.text(avg, y+.28, f"平均 {avg:.1f} 秒", color=color, ha="center", weight="bold", fontsize=18)
    finish(fig, "annotation-time.png")


if __name__ == "__main__":
    setup()
    annotation_time()
    strategy_comparison()
    rounds()
    effects()
