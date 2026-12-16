"""Compose the V3 c-swap 2x2 matrices into single grid figures.

Reads the individual cell renders in output/ch3_v3_swap_interp/ and writes
pd_swap_matrix (encoding layer) and swap_matrix (task layer) as PNG + PDF.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from common import paper_rc

paper_rc()

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(VIS_ROOT, "output", "ch3_v3_swap_interp")

C_MATCH = "#4C9A2A"
C_SWAP = "#D62728"

CELL = 2.15  # inches per cell
ROW_LABEL_W = 0.42
COL_TITLE_H = 0.34
BOTTOM_H = 0.5
PAD = 0.06


def load(name):
    path = os.path.join(OUTDIR, name + ".png")
    return np.asarray(Image.open(path))


def compose(cells, out_name, dual_color):
    """cells: {(row, col): image}, rows = obs A/B, cols = GT/c(A)/c(B)."""
    nrows, ncols = 2, 3
    fig_w = ROW_LABEL_W + ncols * (CELL + PAD)
    fig_h = COL_TITLE_H + nrows * (CELL + PAD) + BOTTOM_H
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows, ncols,
        left=ROW_LABEL_W / fig_w, right=0.995,
        top=1 - COL_TITLE_H / fig_h, bottom=BOTTOM_H / fig_h,
        wspace=PAD / CELL, hspace=PAD / CELL)

    col_titles = ["GT 参照", "c = c(A)", "c = c(B)"]
    row_labels = ["观测 = A", "观测 = B"]

    for r in range(nrows):
        for c in range(ncols):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(load(cells[(r, c)]))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, pad=6)
            border = None
            if c == 1 and r == 0 or c == 2 and r == 1:
                border = C_MATCH
            elif c == 1 and r == 1 or c == 2 and r == 0:
                border = C_SWAP
            for side, spine in ax.spines.items():
                if border:
                    spine.set_visible(True)
                    spine.set_color(border)
                    spine.set_linewidth(2.6)
                else:
                    spine.set_visible(False)
        ax0 = fig.axes[r * ncols]
        pos = ax0.get_position()
        fig.text(pos.x0 - 0.035, (pos.y0 + pos.y1) / 2, row_labels[r],
                 rotation=90, va="center", ha="center", fontsize=11)

    handles = [
        Line2D([0], [0], marker="s", color="none", mfc="none",
               mec=C_MATCH, mew=2.2, ms=11, label="c 与观测同源"),
        Line2D([0], [0], marker="s", color="none", mfc="none",
               mec=C_SWAP, mew=2.2, ms=11, label="c 来自另一物体"),
    ]
    if dual_color:
        handles = [
            Line2D([0], [0], marker="o", color="none", mfc="#D9A441",
                   mec="none", ms=7, label="观测局部点云"),
            Line2D([0], [0], marker="o", color="none", mfc="#4C72B0",
                   mec="none", ms=7, label="模型补全部分"),
        ] + handles
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.53, 0.005), ncol=len(handles),
               fontsize=9, frameon=False, handletextpad=0.5,
               columnspacing=1.6)

    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, out_name + ext)
        fig.savefig(path, dpi=300)
        print(f"saved {path}")
    plt.close(fig)


def main():
    compose(
        {(0, 0): "pd_gt_A", (0, 1): "pd_obsA_cA", (0, 2): "pd_obsA_cB",
         (1, 0): "pd_gt_B", (1, 1): "pd_obsB_cA", (1, 2): "pd_obsB_cB"},
        "pd_swap_matrix", dual_color=True)
    compose(
        {(0, 0): "swap_gt_A", (0, 1): "swap_obsA_mdmA", (0, 2): "swap_obsA_mdmB",
         (1, 0): "swap_gt_B", (1, 1): "swap_obsB_mdmA", (1, 2): "swap_obsB_mdmB"},
        "swap_matrix", dual_color=False)


if __name__ == "__main__":
    main()
