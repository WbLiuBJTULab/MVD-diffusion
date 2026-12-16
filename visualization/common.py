"""Shared helpers for paper schematic figures."""
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(VIS_ROOT)
OUTPUT_DIR = os.path.join(VIS_ROOT, "output")

DEFAULT_SOURCE = os.path.join(
    REPO_ROOT, "output", "test", "2026-09-05-10-36-51",
    "2026-09-06-09-46-23", "syn", "recon_gt.pth",
)

CHAIR_LABEL = 3
MAX_VIEWS = 26

ELEV = 18.0
AZIM = -65.0


def load_chair(source=DEFAULT_SOURCE, index=0, return_transform=False):
    """Load one complete point cloud from the MVP dataset.

    `source` is one of: a recon_gt.pth saved by a test run; a single-cloud .pth
    (e.g. from extract_partial_views.py); or a raw mvp_*_gt_2048pts.h5.
    `index` counts category samples. With return_transform=True, also returns
    (mean, scale) so related clouds can be normalized in the same frame.
    """
    if source.endswith(".pth"):
        import torch
        data = torch.load(source, map_location="cpu")
        if data.ndim == 2:
            pc = data.numpy()
        elif data.ndim == 3:  # [B, N, 3]
            pc = data[index * MAX_VIEWS].numpy()
        else:
            pc = data[index * MAX_VIEWS, 0].numpy()
    elif source.endswith(".h5"):
        import h5py
        input_h5 = os.path.join(
            os.path.dirname(source),
            os.path.basename(source).replace("_gt_2048pts", "_input"),
        )
        with h5py.File(source, "r") as f:
            gt = np.array(f["complete_pcds"])
        with h5py.File(input_h5, "r") as f:
            labels = np.array(f["labels"])
        chair_gt = gt[labels[::MAX_VIEWS] == CHAIR_LABEL]
        pc = chair_gt[index]
    else:
        raise ValueError(f"unsupported source: {source}")
    pc = pc.astype(np.float32)
    mean = pc.mean(axis=0, keepdims=True)
    scale = np.sqrt(((pc - mean) ** 2).sum(axis=1)).max()
    if return_transform:
        return (pc - mean) / scale, mean, scale
    return (pc - mean) / scale


def normalize(pc):
    pc = pc - pc.mean(axis=0, keepdims=True)
    scale = np.sqrt((pc ** 2).sum(axis=1)).max()
    return pc / scale


def subsample(pc, n, seed=0):
    if n >= len(pc):
        return pc
    rng = np.random.default_rng(seed)
    return pc[rng.choice(len(pc), n, replace=False)]


def to_display(pc):
    """ShapeNet chairs stand along +Y; matplotlib draws Z up."""
    return pc[:, [0, 2, 1]]


def style_3d_ax(ax, lim=1.15):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=ELEV, azim=AZIM)


def new_axis(fig, position, lim=1.15):
    args = position if isinstance(position, tuple) else (position,)
    ax = fig.add_subplot(*args, projection="3d")
    style_3d_ax(ax, lim)
    return ax


def draw_points(ax, pc, size=2.0, color="#4C72B0", alpha=1.0):
    ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], s=size, c=color,
               alpha=alpha, depthshade=False, edgecolors="none")


def view_dir(elev=ELEV, azim=AZIM):
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def estimate_normals(pc, k=16):
    """Per-point normals from local PCA of the k nearest neighbors."""
    diff = pc[:, None, :] - pc[None, :, :]
    dist = np.sum(diff ** 2, axis=-1)
    idx = np.argpartition(dist, k, axis=1)[:, :k]
    nb = pc[idx]
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    normals = np.linalg.eigh(cov)[1][:, :, 0]
    flip = np.einsum("ni,i->n", normals, view_dir()) < 0
    normals[flip] *= -1
    return normals


def shaded_colors(pc, light_dir=(0.5, -0.8, 0.6),
                  dark="#8C5E1A", light="#F7DC6F"):
    """Fake-lit point colors: Lambert shading on estimated normals."""
    light_dir = np.asarray(light_dir, dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    lam = np.clip(estimate_normals(pc) @ light_dir, -1.0, 1.0)
    intensity = 0.25 + 0.75 * np.clip(lam, 0.0, 1.0)
    dark, light = (np.array(matplotlib.colors.to_rgb(c)) for c in (dark, light))
    return dark[None, :] + (light - dark)[None, :] * intensity[:, None]


def draw_shaded_points(ax, pc, size=2.5, alpha=1.0, **kwargs):
    colors = shaded_colors(pc, **kwargs)
    ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], s=size, c=colors,
               alpha=alpha, depthshade=False, edgecolors="none")


def rgba(color, alpha=1.0):
    return np.array(matplotlib.colors.to_rgba(color, alpha))


def draw_point_mix(ax, layers):
    """Draw several point sets as ONE scatter so mplot3d sorts every point
    by depth and the occlusion between sets (e.g. cloud vs. centers) is
    correct. `layers` is a list of (points, Nx4 colors, sizes) tuples.
    """
    pts = np.concatenate([layer[0] for layer in layers])
    colors = np.concatenate([layer[1] for layer in layers])
    sizes = np.concatenate([np.broadcast_to(np.atleast_1d(layer[2]),
                                            (len(layer[0]),))
                            for layer in layers])
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=sizes, c=colors,
               depthshade=False, edgecolors="none")


def view_frame(elev=ELEV, azim=AZIM):
    """Orthonormal in-plane basis (right, up) of the camera."""
    forward = view_dir(elev, azim)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return right, up


def draw_circle(ax, center, radius, elev=ELEV, azim=AZIM, **kwargs):
    """Circle of `radius` around `center`, facing the camera."""
    right, up = view_frame(elev, azim)
    t = np.linspace(0, 2 * np.pi, 48)
    ring = center[None, :] + radius * (
        np.cos(t)[:, None] * right[None, :] + np.sin(t)[:, None] * up[None, :])
    ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], **kwargs)


def farthest_point_sampling(pc, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(len(pc)))]
    min_dist = np.full(len(pc), np.inf)
    for _ in range(n_samples - 1):
        last = pc[selected[-1]]
        min_dist = np.minimum(min_dist, np.sum((pc - last) ** 2, axis=1))
        selected.append(int(np.argmax(min_dist)))
    return np.array(selected)


def covering_radius(pc, centers, quantile=0.9):
    dist = np.sqrt(np.sum((pc[:, None, :] - centers[None, :, :]) ** 2, axis=-1))
    return float(np.quantile(dist.min(axis=1), quantile))


def paper_rc():
    """Unified scientific-chart style for the 2D figures (line / hist / scatter)."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"
    plt.rcParams["xtick.major.size"] = 3.5
    plt.rcParams["ytick.major.size"] = 3.5
    plt.rcParams["xtick.major.width"] = 0.9
    plt.rcParams["ytick.major.width"] = 0.9
    plt.rcParams["font.size"] = 9.5
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["xtick.labelsize"] = 8.5
    plt.rcParams["ytick.labelsize"] = 8.5
    plt.rcParams["legend.fontsize"] = 8


# 8-color category palette (colorblind-distinguishable).
PALETTE8 = ["#4C72B0", "#DD8452", "#55A868", "#C44E52",
            "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]

C_MAIN = "#C44E52"    # primary curve / within-object
C_MID = "#4C72B0"     # secondary / same-category
C_CTRL = "#817E7A"    # controls / diff-category


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def save(fig, name, outdir=OUTPUT_DIR):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02,
                transparent=True)
    plt.close(fig)
    print(f"saved {path}")
    return path
