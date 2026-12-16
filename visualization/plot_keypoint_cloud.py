"""Stylized point cloud: red-to-green depth colormap along the view
direction (near = red, far = green), with a few blue keypoints on top.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from common import (DEFAULT_SOURCE, OUTPUT_DIR, draw_point_mix,
                    farthest_point_sampling, load_chair, new_axis, rgba,
                    subsample, to_display, view_dir)

KEYPOINT_COLOR = "#2166AC"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--index", type=int, default=13)
    parser.add_argument("--npoints", type=int, default=1500,
                        help="points kept for rendering")
    parser.add_argument("--keypoints", type=int, default=8,
                        help="number of blue keypoints")
    parser.add_argument("--outdir", default=os.path.join(OUTPUT_DIR, "keypoint_cloud"))
    args = parser.parse_args()

    pc = subsample(load_chair(args.source, args.index), args.npoints)
    pc_disp = to_display(pc)

    depth = pc_disp @ view_dir()
    t = (depth - depth.min()) / (depth.max() - depth.min())
    colors = plt.get_cmap("RdYlGn")(1.0 - t)

    kp_idx = farthest_point_sampling(pc, args.keypoints)
    kp_disp = pc_disp[kp_idx]
    kp_colors = np.tile(rgba(KEYPOINT_COLOR), (len(kp_idx), 1))

    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_point_mix(ax, [(pc_disp, colors, 3.0),
                        (kp_disp, kp_colors, 14.0)])

    os.makedirs(args.outdir, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(args.outdir, "keypoint_cloud" + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02,
                    transparent=True)
        print(f"saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
