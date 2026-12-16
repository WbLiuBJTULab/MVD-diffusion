"""V2: view-combination consistency of mu.

Reads visualization/output/data/v2_mu_combos.pth (produced by
tools/export_mdm_latent.py): mu [n_obj, n_combos, D], labels [n_obj].

Figures: consistency_hist (cosine-similarity distributions), consistency_heatmap
(object-level mean mu similarity), consistency_stats.csv.
Use --simulate to render the layout with synthetic data.
"""
import argparse
import csv
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import C_CTRL, C_MAIN, C_MID, despine, paper_rc

paper_rc()

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(VIS_ROOT, "output", "data", "mdm_export", "v2_mu_combos.pth")
OUTDIR = os.path.join(VIS_ROOT, "output", "ch3_v2_consistency")


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    n_cat, per, combos, dim = 16, 12, 4, 240
    centers = rng.normal(0, 3.0, (n_cat, dim))
    labels = np.repeat(np.arange(n_cat), per)
    obj = centers[labels] + rng.normal(0, 1.0, (len(labels), dim))
    mu = obj[:, None, :] + rng.normal(0, 0.15, (len(labels), combos, dim))
    return {"mu": torch.from_numpy(mu).float(),
            "labels": torch.from_numpy(labels),
            "obj_ids": torch.from_numpy(np.arange(len(labels)))}


def cos_sim(a, b):
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (a * b).sum(-1)


def distributions(mu, labels, n_between=20000, seed=0):
    """within-object / between-object(same cat) / between-object(diff cat)."""
    n_obj, k, _ = mu.shape
    within = torch.cat([cos_sim(mu[:, i], mu[:, j])
                        for i, j in itertools.combinations(range(k), 2)])
    rng = np.random.default_rng(seed)
    mean_mu = mu.mean(dim=1)
    i = rng.integers(0, n_obj, n_between)
    j = rng.integers(0, n_obj, n_between)
    keep = i != j
    i, j = i[keep], j[keep]
    sim = cos_sim(mean_mu[i], mean_mu[j])
    same_cat = labels[i] == labels[j]
    return (within.numpy(), sim[same_cat].numpy(), sim[~same_cat].numpy())


def plot_hist(within, same, diff):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    bins = np.linspace(-1, 1, 121)
    for vals, color, label, lw in (
            (diff, C_CTRL, f"异物体异类 ({len(diff)})", 1.3),
            (same, C_MID, f"异物体同类 ({len(same)})", 1.3),
            (within, C_MAIN, f"同物体不同视角组合 ({len(within)})", 1.5)):
        ax.hist(vals, bins=bins, density=True, histtype="step", lw=lw,
                color=color, label=label)
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled",
                color=color, alpha=0.12)
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("概率密度")
    ax.set_xlim(-1, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    despine(ax)
    save(fig, "consistency_hist")


def plot_heatmap(mu, labels):
    order = np.argsort(labels.numpy(), kind="stable")
    mean_mu = mu.mean(dim=1)[order]
    sim = cos_sim(mean_mu[:, None, :], mean_mu[None, :, :]).numpy()
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    im = ax.imshow(sim, cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    # category boundaries
    sorted_labels = labels.numpy()[order]
    bounds = np.flatnonzero(np.diff(sorted_labels)) + 1
    for b in bounds:
        ax.axhline(b - 0.5, color="k", lw=0.4, alpha=0.6)
        ax.axvline(b - 0.5, color="k", lw=0.4, alpha=0.6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="余弦相似度")
    save(fig, "consistency_heatmap")


def save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in (".png", ".pdf"):
        path = os.path.join(OUTDIR, name + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    d = simulate() if args.simulate else torch.load(args.data,
                                                    map_location="cpu")
    mu, labels = d["mu"].float(), d["labels"].long()
    print(f"mu {tuple(mu.shape)}, objects per category: "
          f"{np.bincount(labels.numpy()).tolist()}")

    within, same, diff = distributions(mu, labels)
    plot_hist(within, same, diff)
    plot_heatmap(mu, labels)

    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "consistency_stats.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["distribution", "n", "mean", "std"])
        for name, v in (("within_object", within),
                        ("between_same_category", same),
                        ("between_diff_category", diff)):
            w.writerow([name, len(v), f"{v.mean():.4f}", f"{v.std():.4f}"])
            print(f"{name:26s} n={len(v):6d} mean={v.mean():.4f} "
                  f"std={v.std():.4f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
