"""V1: latent-space structure of the MDM encoder.

Reads visualization/output/data/v1_mu_test.pth (produced by
tools/export_mdm_latent.py) and draws one t-SNE scatter per model state:
tsne_trained (trained v3 encoder) and tsne_random (random-init control),
colored by MVP category, with the silhouette score annotated.

Use --simulate to render the layout with synthetic data.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import PALETTE8, paper_rc

paper_rc()

VIS_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(VIS_ROOT, "output", "data", "mdm_export", "v1_mu_test.pth")
OUTDIR = os.path.join(VIS_ROOT, "output", "ch3_v1_latent")

CATEGORIES = ["airplane", "cabinet", "car", "chair", "lamp", "sofa", "table",
              "vessel", "bus", "bed", "bookshelf", "bench", "guitar",
              "motorbike", "skateboard", "pistol"]


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    n_cat, per = 16, 75
    centers = rng.normal(0, 4.0, (n_cat, 240))
    labels = np.repeat(np.arange(n_cat), per)
    mu_trained = centers[labels] + rng.normal(0, 1.0, (len(labels), 240))
    mu_random = rng.normal(0, 1.0, (len(labels), 240))
    return {"mu_trained": torch.from_numpy(mu_trained).float(),
            "mu_random": torch.from_numpy(mu_random).float(),
            "labels": torch.from_numpy(labels),
            "categories": CATEGORIES}


def tsne(mu, seed=0):
    from sklearn.manifold import TSNE
    emb = TSNE(n_components=2, perplexity=30, init="pca",
               random_state=seed, learning_rate="auto").fit_transform(
        mu.numpy().astype(np.float64))
    return emb


def metrics(mu, labels):
    """silhouette (cosine), 1-NN (cosine) and linear-probe accuracies,
    all 5-fold CV where applicable, computed in the ORIGINAL mu space."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    X = mu.numpy().astype(np.float64)
    y = labels.numpy()
    sil = silhouette_score(X, y, metric="cosine")
    knn = KNeighborsClassifier(n_neighbors=1, metric="cosine")
    acc_knn = (cross_val_predict(knn, X, y, cv=5) == y).mean()
    lr = LogisticRegression(max_iter=2000)
    acc_lin = (cross_val_predict(lr, X, y, cv=5) == y).mean()
    return {"silhouette_cos": sil, "knn1_cos": acc_knn,
            "linear_probe": acc_lin}


def plot(emb, labels, categories, acc_lin, name):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(emb[m, 0], emb[m, 1], s=5, alpha=0.75,
                   color=PALETTE8[c % len(PALETTE8)], label=categories[c],
                   edgecolors="none")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.02, 0.98, f"线性分类准确率 = {acc_lin:.1%}",
            transform=ax.transAxes, fontsize=9, color="#333333",
            va="top")
    handles, texts = ax.get_legend_handles_labels()
    fig.legend(handles, texts, loc="lower center", ncol=4, fontsize=7.5,
               frameon=False, markerscale=2.0, handletextpad=0.1,
               columnspacing=0.9, bbox_to_anchor=(0.5, -0.02))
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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    d = simulate(args.seed) if args.simulate else torch.load(
        args.data, map_location="cpu")
    labels = d["labels"].long()
    categories = d.get("categories", CATEGORIES)

    import csv
    rows = []
    for key, name in (("mu_trained", "tsne_trained"),
                      ("mu_random", "tsne_random")):
        mu = d[key].float()
        m = metrics(mu, labels)
        print(f"{name}: " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
        rows.append({"model": key, **m})
        plot(tsne(mu, args.seed), labels.numpy(), categories,
             m["linear_probe"], name)

    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, "latent_metrics.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model"] + list(rows[0].keys())[1:])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
