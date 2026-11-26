"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Section 2.3 : Algorithme avance -> Clustering Spectral.

Le clustering spectral construit un graphe de similarite (ici k plus
proches voisins) puis partitionne dans l'espace propre du Laplacien ;
il capte des structures non convexes, contrairement a K-means.

Cout en O(n^2) : on travaille sur un sous-echantillon stratifie
(meme proportion des 3 sentiments). Pour une comparaison equitable,
K-means est relance sur exactement le meme sous-echantillon.
Evaluation : Precision / Rappel / F1 (macro) + ARI / NMI, pour K=3
(nombre optimal determine en 2.2) ainsi que K=4 et 5 a titre indicatif.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from sklearn.cluster import SpectralClustering, KMeans
from sklearn.model_selection import train_test_split

from common import (
    load_data,
    scale,
    evaluate_clustering,
    RES_DIR,
    RANDOM_STATE,
    ensure_dirs,
)

SUBSAMPLE = 6000
K_LIST = [3, 4, 5]


def stratified_subsample(Xs, y, n, seed=RANDOM_STATE):
    idx = np.arange(len(y))
    keep, _ = train_test_split(
        idx, train_size=n, random_state=seed, stratify=y
    )
    return Xs[keep], np.asarray(y)[keep]


def run(Xs, y, k):
    out = {}

    spec = SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        n_neighbors=15,
        assign_labels="kmeans",
        random_state=RANDOM_STATE,
    )
    s_labels = spec.fit_predict(Xs)
    rs = evaluate_clustering(y, s_labels, mapping="majority")
    out["spectral"] = rs

    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    k_labels = km.fit_predict(Xs)
    rk = evaluate_clustering(y, k_labels, mapping="majority")
    out["kmeans"] = rk
    return out


def main():
    ensure_dirs()
    _, X, y = load_data()
    Xs, _ = scale(X)
    Xsub, ysub = stratified_subsample(Xs, y, SUBSAMPLE)
    print(f"Sous-echantillon stratifie : {len(ysub)} points "
          f"(repartition {np.bincount(ysub + 1).tolist()} pour [-1,0,1])")

    rows = []
    for k in K_LIST:
        res = run(Xsub, ysub, k)
        for algo in ("spectral", "kmeans"):
            r = res[algo]
            rows.append(
                {
                    "algorithme": "Spectral" if algo == "spectral" else "K-means",
                    "K": k,
                    "precision_macro": round(r["precision_macro"], 4),
                    "recall_macro": round(r["recall_macro"], 4),
                    "f1_macro": round(r["f1_macro"], 4),
                    "accuracy": round(r["accuracy"], 4),
                    "ARI": round(r["ari"], 4),
                    "NMI": round(r["nmi"], 4),
                }
            )
        print(f"[2.3] K={k}  "
              f"Spectral F1={res['spectral']['f1_macro']:.4f} ARI={res['spectral']['ari']:.4f} | "
              f"K-means F1={res['kmeans']['f1_macro']:.4f} ARI={res['kmeans']['ari']:.4f}")

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(RES_DIR, "spectral_vs_kmeans.csv"), index=False)
    print("\n--- Spectral vs K-means (meme sous-echantillon) ---")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
