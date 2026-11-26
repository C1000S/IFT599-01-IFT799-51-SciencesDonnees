"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Section 2.2 : Exploration par K-means.

1. Balaye K = {3,...,10}, evalue chaque partition par :
   - Silhouette (plus grand = mieux)
   - Davies-Bouldin  (plus petit = mieux)  <- critere de notre choix
   - Calinski-Harabasz (plus grand = mieux) <- indice complementaire
   - Inertie (methode du coude)
2. Determine le K optimal selon chaque indice (tableau results/).
3. Pour K = 3 et les K optimaux, confronte les clusters aux sentiments
   reels via Precision / Rappel / F1 (+ ARI, NMI).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from common import (
    load_data,
    scale,
    evaluate_clustering,
    FIG_DIR,
    RES_DIR,
    RANDOM_STATE,
    ensure_dirs,
)

K_VALUES = [3, 4, 5, 6, 7, 8, 9, 10]
SIL_SAMPLE = 5000  # echantillon pour la silhouette (cout O(n^2))


def run_kmeans(Xs, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(Xs)
    return km, labels


def sweep(Xs, y):
    rows = []
    label_store = {}
    for k in K_VALUES:
        km, labels = run_kmeans(Xs, k)
        sil = silhouette_score(
            Xs, labels, sample_size=SIL_SAMPLE, random_state=RANDOM_STATE
        )
        db = davies_bouldin_score(Xs, labels)
        ch = calinski_harabasz_score(Xs, labels)
        rows.append(
            {
                "K": k,
                "silhouette": sil,
                "davies_bouldin": db,
                "calinski_harabasz": ch,
                "inertie": km.inertia_,
            }
        )
        label_store[k] = labels
        print(f"[2.2] K={k:2d}  sil={sil:.4f}  DB={db:.4f}  CH={ch:.1f}  inertie={km.inertia_:.1f}")
    return pd.DataFrame(rows), label_store


def plot_indices(tab):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    specs = [
        ("silhouette", "Silhouette (max)", "o-"),
        ("davies_bouldin", "Davies-Bouldin (min)", "s-"),
        ("calinski_harabasz", "Calinski-Harabasz (max)", "^-"),
        ("inertie", "Inertie / coude (min)", "d-"),
    ]
    for ax, (col, title, style) in zip(axes.ravel(), specs):
        ax.plot(tab["K"], tab[col], style)
        ax.set_title(title)
        ax.set_xlabel("Nombre de clusters K")
        ax.set_ylabel(col)
        ax.grid(alpha=0.3)
    fig.suptitle("Indices de validite en fonction de K (K-means, 5 attributs)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "kmeans_validity_indices.png"), dpi=130)
    plt.close(fig)


def optimal_ks(tab):
    return {
        "silhouette": int(tab.loc[tab["silhouette"].idxmax(), "K"]),
        "davies_bouldin": int(tab.loc[tab["davies_bouldin"].idxmin(), "K"]),
        "calinski_harabasz": int(tab.loc[tab["calinski_harabasz"].idxmax(), "K"]),
    }


def eval_against_sentiments(Xs, y, label_store, k_list, tag="kmeans"):
    rows = []
    for k in k_list:
        if k in label_store:
            labels = label_store[k]
        else:
            _, labels = run_kmeans(Xs, k)
        for mapping in ("majority", "hungarian"):
            res = evaluate_clustering(y, labels, mapping=mapping)
            rows.append(
                {
                    "K": k,
                    "mapping": mapping,
                    "precision_macro": res["precision_macro"],
                    "recall_macro": res["recall_macro"],
                    "f1_macro": res["f1_macro"],
                    "accuracy": res["accuracy"],
                    "ARI": res["ari"],
                    "NMI": res["nmi"],
                }
            )
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    _, X, y = load_data()
    Xs, _ = scale(X)

    tab, label_store = sweep(Xs, y)
    tab_round = tab.copy()
    for c in ["silhouette", "davies_bouldin", "calinski_harabasz", "inertie"]:
        tab_round[c] = tab_round[c].round(4)
    tab_round.to_csv(os.path.join(RES_DIR, "kmeans_validity.csv"), index=False)
    plot_indices(tab)

    opt = optimal_ks(tab)
    print("\nK optimaux :", opt)

    # Requis : K=3 et les K optimaux. On evalue toutefois tous les K du
    # balayage pour illustrer l'evolution de la correspondance.
    k_required = sorted(set([3] + list(opt.values())))
    print("\nK requis pour l'evaluation P/R/F1 (K=3 + optimaux) :", k_required)
    ev = eval_against_sentiments(Xs, y, label_store, K_VALUES)
    ev_round = ev.copy()
    for c in ev_round.columns:
        if ev_round[c].dtype != object:
            ev_round[c] = ev_round[c].round(4)
    ev_round.to_csv(os.path.join(RES_DIR, "kmeans_vs_sentiments.csv"), index=False)

    print("\n--- Tableau des indices de validite ---")
    print(tab_round.to_string(index=False))
    print("\n--- Correspondance clusters <-> sentiments (P/R/F1) ---")
    print(ev_round.to_string(index=False))

    with open(os.path.join(RES_DIR, "kmeans_optimal_k.txt"), "w") as f:
        f.write(str(opt))


if __name__ == "__main__":
    main()
