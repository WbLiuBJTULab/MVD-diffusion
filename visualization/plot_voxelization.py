"""Schematic: voxelization of a point cloud.

Saves one image per panel: full point cloud, empty spatial grid, grid with
the point cloud inside and occupied voxels filled semi-transparently.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from common import (DEFAULT_SOURCE, OUTPUT_DIR, draw_point_mix,
                    draw_shaded_points, load_chair, new_axis, rgba, save,
                    shaded_colors, subsample, to_display)

GRID_COLOR = "#555555"
VOXEL_COLOR = "#4C72B0"
GRID_CENTER_COLOR = "#8A9BB5"
VOXEL_CENTER_COLOR = "#1F4E9C"


def cube_bounds(pc_disp, pad=0.05):
    lo = pc_disp.min(axis=0) - pad
    hi = pc_disp.max(axis=0) + pad
    center, half = (lo + hi) / 2, (hi - lo).max() / 2
    return center - half, center + half


def voxel_centers(lo, hi, res):
    mids = [(np.linspace(lo[d], hi[d], res + 1)[:-1]
             + np.linspace(lo[d], hi[d], res + 1)[1:]) / 2 for d in range(3)]
    grid = np.meshgrid(*mids, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1).reshape(res, res, res, 3)


def occupancy(pc_disp, lo, hi, res):
    edges = [np.linspace(lo[d], hi[d], res + 1) for d in range(3)]
    idx = [np.clip(np.digitize(pc_disp[:, d], edges[d]) - 1, 0, res - 1)
           for d in range(3)]
    filled = np.zeros((res, res, res), dtype=bool)
    filled[idx[0], idx[1], idx[2]] = True
    return filled


def draw_grid(ax, lo, hi, res, lw=0.5, alpha=0.6):
    """Wireframe grid lines on all six faces of the [lo, hi] cube."""
    ticks = [np.linspace(lo[d], hi[d], res + 1) for d in range(3)]
    corners = [(lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])]
    for fixed in range(3):
        u, v = [d for d in range(3) if d != fixed]
        for face in (lo[fixed], hi[fixed]):
            for t in ticks[u]:
                line = np.zeros((2, 3))
                line[:, fixed] = face
                line[:, u] = t
                line[:, v] = corners[v]
                ax.plot(*line.T, color=GRID_COLOR, lw=lw, alpha=alpha)
            for t in ticks[v]:
                line = np.zeros((2, 3))
                line[:, fixed] = face
                line[:, v] = t
                line[:, u] = corners[u]
                ax.plot(*line.T, color=GRID_COLOR, lw=lw, alpha=alpha)


def draw_voxels(ax, filled, lo, hi, res):
    edges = [np.linspace(lo[d], hi[d], res + 1) for d in range(3)]
    x, y, z = np.meshgrid(edges[0], edges[1], edges[2], indexing="ij")
    ax.voxels(x, y, z, filled, facecolors=VOXEL_COLOR + "2E",
              edgecolors=VOXEL_COLOR + "55", linewidth=0.4, shade=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=8,
                        help="grid cells per axis")
    parser.add_argument("--npoints", type=int, default=1500,
                        help="points kept for rendering")
    parser.add_argument("--outdir", default=os.path.join(OUTPUT_DIR, "fig2-1_encoding"))
    args = parser.parse_args()

    pc = subsample(load_chair(args.source, args.index), args.npoints)
    pc_disp = to_display(pc)
    lo, hi = cube_bounds(pc_disp)
    res = args.resolution
    filled = occupancy(pc_disp, lo, hi, res)
    centers = voxel_centers(lo, hi, res)

    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_shaded_points(ax, pc_disp, size=3.0)
    save(fig, "voxelization_1_full.png", args.outdir)

    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_grid(ax, lo, hi, res)
    all_centers = centers.reshape(-1, 3)
    center_colors = np.tile(rgba(GRID_CENTER_COLOR, 0.8), (len(all_centers), 1))
    draw_point_mix(ax, [(all_centers, center_colors, 2.0)])
    save(fig, "voxelization_2_grid.png", args.outdir)

    fig = plt.figure(figsize=(4.2, 4.2))
    ax = new_axis(fig, 111)
    draw_voxels(ax, filled, lo, hi, res)
    cloud_colors = np.column_stack([
        shaded_colors(pc_disp, dark="#4A4A4A", light="#B0B0B0"),
        np.full(len(pc_disp), 0.6)])
    occ_centers = centers[filled]
    occ_colors = np.tile(rgba(VOXEL_CENTER_COLOR), (len(occ_centers), 1))
    draw_point_mix(ax, [(pc_disp, cloud_colors, 1.2),
                        (occ_centers, occ_colors, 5.0)])
    draw_grid(ax, lo, hi, res, lw=0.3, alpha=0.35)
    save(fig, "voxelization_3_occupied.png", args.outdir)


if __name__ == "__main__":
    main()
