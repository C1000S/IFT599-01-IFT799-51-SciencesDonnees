"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Visualisation de la separation des donnees.

Projection ACP (2D) des 5 attributs standardises, coloree :
  - a gauche  : par sentiment reel (-1, 0, 1)
  - a droite  : par cluster K-means (K=3)
Permet de juger visuellement la correspondance clusters <-> sentiments.
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from common import (
    load_data, scale, SENTIMENT_NAMES, FIG_DIR, RANDOM_STATE, ensure_dirs,
)


def main():
    ensure_dirs()
    _, X, y = load_data()
    Xs, _ = scale(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(Xs)
    var = pca.explained_variance_ratio_

    km = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
    clusters = km.fit_predict(Xs)

    # sous-echantillon pour un nuage lisible
    rng = np.random.default_rng(RANDOM_STATE)
    sel = rng.choice(len(y), size=6000, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for s in (-1, 0, 1):
        m = (y[sel] == s)
        axes[0].scatter(Z[sel][m, 0], Z[sel][m, 1], s=6, alpha=0.5,
                        label=SENTIMENT_NAMES[s])
    axes[0].set_title("Projection ACP coloree par sentiment reel")
    axes[0].legend(title="Sentiment", markerscale=2)

    for c in np.unique(clusters):
        m = (clusters[sel] == c)
        axes[1].scatter(Z[sel][m, 0], Z[sel][m, 1], s=6, alpha=0.5,
                        label=f"Cluster {c}")
    axes[1].set_title("Projection ACP coloree par cluster K-means (K=3)")
    axes[1].legend(title="Cluster", markerscale=2)

    for ax in axes:
        ax.set_xlabel(f"Composante 1 ({var[0]*100:.1f}% var.)")
        ax.set_ylabel(f"Composante 2 ({var[1]*100:.1f}% var.)")
        ax.grid(alpha=0.3)

    fig.suptitle("Separation des donnees : sentiments reels vs clusters K-means", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pca_sentiments_vs_clusters.png"), dpi=130)
    plt.close(fig)
    print(f"ACP : variance expliquee 2D = {var.sum()*100:.1f}%  -> figures/pca_sentiments_vs_clusters.png")


if __name__ == "__main__":
    main()
