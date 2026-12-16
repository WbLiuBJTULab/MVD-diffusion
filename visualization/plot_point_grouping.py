"""Schematic: PointNet-style hierarchical point grouping (set abstraction).

Saves one image per panel: full point cloud, first grouping level (FPS
centers + grouping circles), second grouping level with fewer centers
and larger radii.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from common import (DEFAULT_SOURCE, OUTPUT_DIR, covering_radius, draw_circle,
                    draw_point_mix, draw_shaded_points, farthest_point_sampling,
                    load_chair, new_axis, rgba, save, shaded_colors, subsample,
                    to_display)

CENTER_COLOR = "#C44E52"
CIRCLE_COLOR = "#4C72B0"


def panel_full(pc_disp, outdir):
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_shaded_points(ax, pc_disp, size=3.0)
    save(fig, "point_grouping_1_full.png", outdir)


def panel_level(pc_disp, centers_disp, radius, name, outdir):
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    cloud_colors = np.column_stack([
        shaded_colors(pc_disp, dark="#C9AE7E", light="#F0E5C8"),
        np.full(len(pc_disp), 0.55)])
    center_colors = np.tile(rgba(CENTER_COLOR), (len(centers_disp), 1))
    draw_point_mix(ax, [(pc_disp, cloud_colors, 2.2),
                        (centers_disp, center_colors, 9.0)])
    for c in centers_disp:
        draw_circle(ax, c, radius, color=CIRCLE_COLOR, lw=0.5,
                    linestyle=(0, (4, 2)), alpha=0.85)
    save(fig, name, outdir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--npoints", type=int, default=1500,
                        help="points kept for rendering")
    parser.add_argument("--level1", type=int, default=20,
                        help="number of first-level grouping centers")
    parser.add_argument("--level2", type=int, default=6,
                        help="number of second-level grouping centers")
    parser.add_argument("--outdir", default=os.path.join(OUTPUT_DIR, "fig2-1_encoding"))
    args = parser.parse_args()

    pc = subsample(load_chair(args.source, args.index), args.npoints)
    pc_disp = to_display(pc)

    idx1 = farthest_point_sampling(pc, args.level1)
    idx2 = idx1[farthest_point_sampling(pc[idx1], args.level2)]
    centers1, centers2 = to_display(pc[idx1]), to_display(pc[idx2])
    r1 = covering_radius(pc, pc[idx1], quantile=0.9)
    r2 = covering_radius(pc, pc[idx2], quantile=0.9)

    panel_full(pc_disp, args.outdir)
    panel_level(pc_disp, centers1, r1, "point_grouping_2_level1.png", args.outdir)
    panel_level(pc_disp, centers2, r2, "point_grouping_3_level2.png", args.outdir)


if __name__ == "__main__":
    main()
