"""V3: render the latent swap 2x2 and the interpolation sequence from the
exported visualization/output/data/mdm_export/v3_*.pth files.

Figures (PNG+PDF, one cloud per file): swap_gt_A/B, swap_obsA_mdmA ...
swap_obsB_mdmB, swap_selectivity, interp_frame_0..6, interp_morph_curve.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (C_CTRL, C_MAIN, C_MID, OUTPUT_DIR, despine, draw_shaded_points,
                    new_axis, paper_rc, subsample, to_display)

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(VIS_ROOT, "output", "data", "mdm_export")
OUTDIR = os.path.join(VIS_ROOT, "output", "ch3_v3_swap_interp")

RENDER_POINTS = 1500


class FrameNormalizer:
    """Shared (mean, scale) so every cloud of one figure set is rendered in
    the same coordinate frame (relative sizes/orientations preserved)."""

    def __init__(self, reference_clouds):
        all_pts = np.concatenate(reference_clouds, axis=0)
        self.mean = all_pts.mean(axis=0, keepdims=True)
        self.scale = np.sqrt(((all_pts - self.mean) ** 2).sum(axis=1)).max()

    def __call__(self, pc):
        return (pc - self.mean) / self.scale


def render(pc, name, size=2.5):
    pc = subsample(np.asarray(pc, dtype=np.float32), RENDER_POINTS)
    pc = to_display(pc)
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = new_axis(fig, 111)
    draw_shaded_points(ax, pc, size=size)
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02,
                    transparent=True)
        print(f"saved {path}")
    plt.close(fig)


def render_mix(observed, predicted, name, size=2.5,
               pred_color="#4C72B0"):
    """Two-tone composite: observed views in gold shading, the latent-driven
    reconstruction in a distinct flat color (single merged scatter so the
    occlusion between the two sets is correct)."""
    from common import draw_point_mix, rgba, shaded_colors
    observed = to_display(np.asarray(observed, dtype=np.float32))
    predicted = to_display(np.asarray(predicted, dtype=np.float32))
    obs_rgba = np.concatenate(
        [shaded_colors(observed), np.full((len(observed), 1), 1.0)], axis=1)
    pred_rgba = np.tile(rgba(pred_color), (len(predicted), 1))
    fig = plt.figure(figsize=(3.2, 3.2))
    ax = new_axis(fig, 111)
    draw_point_mix(ax, [(observed, obs_rgba, size),
                        (predicted, pred_rgba, size)])
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02,
                    transparent=True)
        print(f"saved {path}")
    plt.close(fig)


def plot_bars(cd_a, cd_b, xlabels, name, target_names=("GT(A)", "GT(B)")):
    paper_rc()
    x = np.arange(len(xlabels))
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(x - 0.19, cd_a, width=0.36, color=C_MID,
           label=f"对 {target_names[0]} 的 CD")
    ax.bar(x + 0.19, cd_b, width=0.36, color=C_CTRL,
           label=f"对 {target_names[1]} 的 CD")
    for xi, v in zip(x - 0.19, cd_a):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
    for xi, v in zip(x + 0.19, cd_b):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Chamfer Distance (↓)")
    ax.set_ylim(0, max(cd_a + cd_b) * 1.18)
    ax.legend(frameon=False, fontsize=8)
    despine(ax)
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"saved {path}")
    plt.close(fig)


def plot_morph(ts, frame_metrics, prefix, name,
               target_names=("GT(A)", "GT(B)")):
    paper_rc()
    cd_a = [m[f"{prefix}A"] for m in frame_metrics]
    cd_b = [m[f"{prefix}B"] for m in frame_metrics]
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.plot(ts, cd_a, "-o", ms=4, lw=1.4, color=C_MID,
            label=f"对 {target_names[0]} 的 CD")
    ax.plot(ts, cd_b, "-s", ms=4, lw=1.4, color=C_CTRL,
            label=f"对 {target_names[1]} 的 CD")
    ax.set_xlabel("插值系数 t(c = (1−t)·c_A + t·c_B)")
    ax.set_ylabel("Chamfer Distance (↓)")
    ax.set_xticks(ts)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
    despine(ax)
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swap", default=os.path.join(DATA_DIR, "v3_swap.pth"))
    parser.add_argument("--interp", default=os.path.join(DATA_DIR,
                                                         "v3_interp.pth"))
    parser.add_argument("--pretrain", default=os.path.join(
        DATA_DIR, "v3_pretrain_swap.pth"))
    parser.add_argument("--skip-task", action="store_true")
    parser.add_argument("--skip-pretrain", action="store_true")
    args = parser.parse_args()

    if not args.skip_task:
        swap = torch.load(args.swap, map_location="cpu")
        norm = FrameNormalizer([swap["gts"]["A"][0].numpy(),
                                swap["gts"]["B"][0].numpy()])
        render(norm(swap["gts"]["A"][0].numpy()), "swap_gt_A")
        render(norm(swap["gts"]["B"][0].numpy()), "swap_gt_B")
        for key in ("obsA_mdmA", "obsA_mdmB", "obsB_mdmA", "obsB_mdmB"):
            render(norm(swap["cells"][key][0].numpy()), f"swap_{key}")
        cells = ["obsA_mdmA", "obsA_mdmB", "obsB_mdmA", "obsB_mdmB"]
        plot_bars([swap["metrics"][c]["cd_gtA"] for c in cells],
                  [swap["metrics"][c]["cd_gtB"] for c in cells],
                  ["观测A\nc(A)", "观测A\nc(B)", "观测B\nc(A)", "观测B\nc(B)"],
                  "swap_selectivity")

        interp = torch.load(args.interp, map_location="cpu")
        for i, frame in enumerate(interp["frames"]):
            render(norm(frame.numpy()), f"interp_frame_{i}")
        plot_morph(interp["ts"], interp["frame_metrics"], "cd_gt",
                   "interp_morph_curve")
    if not args.skip_pretrain:
        d = torch.load(args.pretrain, map_location="cpu")
        norm = FrameNormalizer([d["gts"]["A"][0].numpy(),
                                d["gts"]["B"][0].numpy()])
        views = {k: v.reshape(-1, 3).numpy() for k, v in d["views"].items()}

        def composite(obs, src):
            return views[obs], d["preds"][src][0].numpy()

        render(norm(d["gts"]["A"][0].numpy()), "pd_gt_A")
        render(norm(d["gts"]["B"][0].numpy()), "pd_gt_B")
        for obs in ("A", "B"):
            for src in ("A", "B"):
                o_pc, p_pc = composite(obs, src)
                render_mix(norm(o_pc), norm(p_pc), f"pd_obs{obs}_c{src}")
        plot_bars([d["metrics"]["A"]["cd_compA"], d["metrics"]["B"]["cd_compA"]],
                  [d["metrics"]["A"]["cd_compB"], d["metrics"]["B"]["cd_compB"]],
                  ["c(A) 重建", "c(B) 重建"], "pd_selectivity",
                  target_names=("comp(A)", "comp(B)"))
        for i, frame in enumerate(d["interp_frames"]):
            render_mix(norm(views["A"]), norm(frame.numpy()),
                       f"pd_interp_frame_{i}")
        plot_morph(d["ts"], d["frame_metrics"], "cd_comp",
                   "pd_morph_curve", target_names=("comp(A)", "comp(B)"))


if __name__ == "__main__":
    main()
