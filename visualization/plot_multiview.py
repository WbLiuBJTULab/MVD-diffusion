"""Multi-view dependency panels: one complete cloud + three partial views.

Renders each cloud as a separate image (PNG + PDF) with the same camera and
shaded style; partial views come from extract_partial_views.py.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (DEFAULT_SOURCE, OUTPUT_DIR, draw_shaded_points, load_chair,
                    new_axis, subsample, to_display)


def save_both(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(outdir, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02,
                    transparent=True)
        print(f"saved {path}")
    plt.close(fig)


def render(pc, name, outdir, size=3.0):
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_shaded_points(ax, to_display(pc), size=size)
    save_both(fig, name, outdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="complete cloud source (recon_gt.pth or gt h5)")
    parser.add_argument("--partials", default=os.path.join(
        OUTPUT_DIR, "data", "chair13_partial_views.pth"),
        help="[26, N, 3] partial views from extract_partial_views.py")
    parser.add_argument("--index", type=int, default=13)
    parser.add_argument("--views", default="0,6,14",
                        help="comma-separated view indices (of 26)")
    parser.add_argument("--npoints", type=int, default=1500)
    parser.add_argument("--prefix", default="multiview",
                        help="output filename prefix")
    parser.add_argument("--outdir", default=os.path.join(OUTPUT_DIR, "ch3_multiview_chair"))
    args = parser.parse_args()

    pc, mean, scale = load_chair(args.source, args.index,
                                 return_transform=True)
    render(subsample(pc, args.npoints), f"{args.prefix}_complete", args.outdir)

    views = torch.load(args.partials, map_location="cpu").numpy()
    views = (views - mean) / scale  # same frame as the complete cloud
    for i, v in enumerate(int(s) for s in args.views.split(",")):
        render(views[v], f"{args.prefix}_partial_{i + 1}_v{v}", args.outdir)


if __name__ == "__main__":
    main()
