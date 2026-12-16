"""V4: effect of input view count on reconstruction quality.

Parses the v3 MDM pretraining log and produces view_count_cd, training_curve,
and view_count_fscore (from the exported v4_metrics_fscore.pth) as PNG + PDF.
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import C_CTRL, C_MAIN, C_MID, despine, paper_rc

paper_rc()

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(VIS_ROOT)
DEFAULT_LOG = os.path.join(
    REPO_ROOT, "output", "mdm_pretrain", "2026-09-09-14-25-38", "log.txt")
DEFAULT_METRICS = os.path.join(
    VIS_ROOT, "output", "data", "mdm_export", "v4_metrics_fscore.pth")
OUTDIR = os.path.join(VIS_ROOT, "output", "ch3_v4_view_count")

LINE_RE = re.compile(
    r"eval@(\d+): cd_1v=([\d.]+) cd_2v=([\d.]+) cd_3v=([\d.]+) cd_dup=([\d.]+)")

C_1V = C_MID
C_2V = "#DD8452"
C_3V = C_MAIN
C_DUP = C_CTRL


def parse_log(path):
    epochs, cd = [], {"1v": [], "2v": [], "3v": [], "dup": []}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE_RE.search(line)
            if m:
                epochs.append(int(m.group(1)))
                cd["1v"].append(float(m.group(2)))
                cd["2v"].append(float(m.group(3)))
                cd["3v"].append(float(m.group(4)))
                cd["dup"].append(float(m.group(5)))
    if not epochs:
        raise ValueError(f"no eval lines found in {path}")
    return epochs, cd


def save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"saved {path}")
    plt.close(fig)


def plot_view_count(epochs, cd, best_epoch):
    i = epochs.index(best_epoch)
    vals = [cd["1v"][i], cd["2v"][i], cd["3v"][i]]
    dup = cd["dup"][i]

    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.plot([1, 2, 3], vals, "-o", color=C_3V, lw=1.6, ms=6,
            label="真实多视角输入", zorder=3)
    ax.plot([3], [dup], "s", color=C_DUP, ms=6, mfc="none", mew=1.4,
            label="单视角复制×3 对照", zorder=3)
    for x, v in zip((1, 2, 3), vals):
        offset, ha = ((10, 5), "left") if x == 2 else ((0, 7), "center")
        ax.annotate(f"{v:.4f}", (x, v), textcoords="offset points",
                    xytext=offset, ha=ha, fontsize=8, color=C_3V)
    ax.annotate(f"{dup:.4f}", (3, dup), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8, color=C_DUP)
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.75, 3.35)
    lo = min(vals) - 0.004
    hi = dup + 0.004
    ax.set_ylim(lo, hi)
    ax.set_xlabel("输入视角数")
    ax.set_ylabel("重建 CD (↓)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
    despine(ax)
    save(fig, "view_count_cd")


def plot_view_count_fscore(metrics_path):
    data = torch.load(metrics_path, map_location="cpu", weights_only=False)
    cond = data["conditions"]
    xs = [1, 2, 3]
    vals = [cond[k]["fscore"].mean().item() for k in ("1v", "2v", "3v")]
    dup = cond["dup"]["fscore"].mean().item()

    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    rng = np.random.default_rng(0)
    for x, k in zip(xs, ("1v", "2v", "3v")):
        pts = cond[k]["fscore"].numpy()
        ax.scatter(x + rng.uniform(-0.09, 0.09, pts.size), pts,
                   s=4, color=C_3V, alpha=0.18, linewidths=0, zorder=2)
    ax.plot(xs, vals, "-o", color=C_3V, lw=1.6, ms=6,
            label="真实多视角输入", zorder=3)
    ax.plot([3], [dup], "s", color=C_DUP, ms=6, mfc="none", mew=1.4,
            label="单视角复制×3 对照", zorder=3)
    for x, v in zip(xs, vals):
        offset, ha = ((10, 5), "left") if x == 2 else ((0, 7), "center")
        ax.annotate(f"{v:.4f}", (x, v), textcoords="offset points",
                    xytext=offset, ha=ha, fontsize=8, color=C_3V)
    ax.annotate(f"{dup:.4f}", (3, dup), textcoords="offset points",
                xytext=(0, -11), ha="center", fontsize=8, color=C_DUP)
    ax.set_xticks(xs)
    ax.set_xlim(0.75, 3.35)
    pad = 0.012
    ax.set_ylim(min(vals + [dup]) - pad, max(vals + [dup]) + pad)
    ax.set_xlabel("输入视角数")
    ax.set_ylabel("F-score")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
    despine(ax)
    save(fig, "view_count_fscore")


def plot_training_curve(epochs, cd, best_epoch):
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.plot(epochs, cd["1v"], "-o", ms=3, lw=1.2, color=C_1V, label="1 视角")
    ax.plot(epochs, cd["2v"], "-s", ms=3, lw=1.2, color=C_2V, label="2 视角")
    ax.plot(epochs, cd["3v"], "-^", ms=3, lw=1.2, color=C_3V, label="3 视角")
    ax.plot(epochs, cd["dup"], "--", lw=0.9, color=C_DUP, alpha=0.7,
            label="复制对照")
    ax.axvline(best_epoch, color="#555555", ls=":", lw=0.9)
    ax.annotate(f"eval@{best_epoch}", (best_epoch, ax.get_ylim()[0]),
                textcoords="offset points", xytext=(4, 2), fontsize=7.5,
                color="#555555")
    ax.set_xlabel("训练轮数 (epoch)")
    ax.set_ylabel("重建 CD (↓)")
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), columnspacing=1.2,
              handlelength=1.6)
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
    despine(ax)
    save(fig, "training_curve")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=DEFAULT_LOG)
    parser.add_argument("--metrics", default=DEFAULT_METRICS,
                        help="pth with per-object CD/F-score (part A export)")
    parser.add_argument("--best-epoch", type=int, default=220,
                        help="eval point used for the view-count figure")
    args = parser.parse_args()

    epochs, cd = parse_log(args.log)
    print(f"parsed {len(epochs)} eval points: epochs {epochs[0]}..{epochs[-1]}")
    plot_view_count(epochs, cd, args.best_epoch)
    plot_training_curve(epochs, cd, args.best_epoch)
    if os.path.exists(args.metrics):
        plot_view_count_fscore(args.metrics)
    else:
        print(f"metrics file not found, skipping F-score figure: {args.metrics}")


if __name__ == "__main__":
    main()
