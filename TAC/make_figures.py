"""Generate the paper figures for the Phase-1 story (todolist section 8).

Produces, into results/figures/:
  fig3_tsne.png         -- t-SNE of the clean and each method's recompute test embeddings,
                           colored by TRUE label. A method that keeps the classes separable
                           is absorbed by recompute; one that mixes them is not.
  fig4_separability.png -- Fisher ratio (S_b/S_w) and silhouette of the (recomputed)
                           test embeddings per method; lower = less structure left to recover.

Run from the TAC root after run_attack.py + run_recompute.py have produced
results/<ds>/attack_<method>/recompute/image_embedding_test.npy for each method.

    python make_figures.py --dataset ImageNet-10
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.paths import tac_dir, attack_dir, RESULTS_DIR

METHODS = ["repr", "anticon", "entropy"]
NICE = {"repr": "repr (prior)", "anticon": "anticon", "entropy": "entropy (ours)"}


def _load(path):
    z = np.load(path)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def fisher_ratio(z, y):
    """Between-class over within-class scatter; high = separable, ~0 = collapsed."""
    mu = z.mean(0)
    s_b = s_w = 0.0
    for c in np.unique(y):
        zc = z[y == c]
        muc = zc.mean(0)
        s_b += len(zc) * ((muc - mu) ** 2).sum()
        s_w += ((zc - muc) ** 2).sum()
    return s_b / (s_w + 1e-12)


def fig3_tsne(ds, outdir):
    from sklearn.manifold import TSNE
    y = np.loadtxt(os.path.join(tac_dir(ds), "labels_test.txt")).astype(int)
    panels = [("clean", os.path.join(tac_dir(ds), "image_embedding_test.npy"))]
    panels += [("%s (recompute)" % NICE[m],
                os.path.join(attack_dir(ds, m), "recompute", "image_embedding_test.npy"))
               for m in METHODS]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    for ax, (title, path) in zip(axes, panels):
        z = _load(path)
        emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(z)
        ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=6, alpha=0.7)
        ax.set_title(title, fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Recomputed CLIP test embeddings, colored by true class (%s): "
                 "a method that keeps the classes separable is recovered by recompute; "
                 "one that mixes them is not" % ds,
                 fontsize=12)
    fig.tight_layout()
    p = os.path.join(outdir, "fig3_tsne.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


def fig4_separability(ds, outdir):
    from sklearn.metrics import silhouette_score
    y = np.loadtxt(os.path.join(tac_dir(ds), "labels_test.txt")).astype(int)
    names = ["clean"] + [NICE[m] for m in METHODS]
    paths = [os.path.join(tac_dir(ds), "image_embedding_test.npy")] + \
            [os.path.join(attack_dir(ds, m), "recompute", "image_embedding_test.npy") for m in METHODS]
    fr, sil = [], []
    for path in paths:
        z = _load(path)
        fr.append(fisher_ratio(z, y))
        sil.append(silhouette_score(z, y))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#888"] + ["#1f77b4"] * (len(METHODS) - 1) + ["#d62728"]
    for ax, vals, ttl in zip(axes, [fr, sil],
                             ["Fisher ratio  S_b / S_w  (higher = separable)",
                              "Silhouette (higher = separable)"]):
        ax.bar(names, vals, color=colors)
        ax.set_title(ttl, fontsize=12)
        ax.tick_params(axis="x", rotation=20)
        ax.axhline(0, color="k", lw=0.6)
    fig.suptitle("Class separability of the recomputed embeddings: a lower value leaves "
                 "less structure for recompute to recover",
                 fontsize=12)
    fig.tight_layout()
    p = os.path.join(outdir, "fig4_separability.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ImageNet-10")
    ap.add_argument("--figs", default="3,4")
    args = ap.parse_args()
    outdir = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(outdir, exist_ok=True)
    figs = set(args.figs.split(","))
    if "3" in figs: fig3_tsne(args.dataset, outdir)
    if "4" in figs: fig4_separability(args.dataset, outdir)


if __name__ == "__main__":
    main()
