"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Section 2.2 : Travaux d'amelioration.

Trois pistes (les trois sont implementees ; l'enonce n'en exige qu'une) :
  (A) Moins d'attributs : clustering K=3 sur tous les sous-ensembles de
      3 et 4 attributs, comparaison des F1.
  (B) Fuzzy C-means (FCM) : implementation numpy, K=3, 5 attributs.
  (C) Sous-ensemble de donnees : retrait des anomalies (points les plus
      eloignes de leur centroide) puis re-clustering K=3.

Toutes les evaluations utilisent Precision / Rappel / F1 (macro) + ARI.
"""
from __future__ import annotations

import itertools
import os
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from common import (
    load_data,
    scale,
    evaluate_clustering,
    FEATURES,
    FR_LABELS,
    RES_DIR,
    RANDOM_STATE,
    ensure_dirs,
)

K = 3


# ---------------------------------------------------------------------------
# (A) Moins d'attributs
# ---------------------------------------------------------------------------
def fewer_attributes(X, y):
    rows = []
    for r in (3, 4, 5):
        for combo in itertools.combinations(FEATURES, r):
            Xs = StandardScaler().fit_transform(X[list(combo)])
            km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
            labels = km.fit_predict(Xs)
            res = evaluate_clustering(y, labels, mapping="majority")
            rows.append(
                {
                    "nb_attributs": r,
                    "attributs": " + ".join(FR_LABELS[a] for a in combo),
                    "f1_macro": round(res["f1_macro"], 4),
                    "precision_macro": round(res["precision_macro"], 4),
                    "recall_macro": round(res["recall_macro"], 4),
                    "ARI": round(res["ari"], 4),
                }
            )
    tab = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    tab.to_csv(os.path.join(RES_DIR, "improve_fewer_attributes.csv"), index=False)
    return tab


# ---------------------------------------------------------------------------
# (B) Fuzzy C-means (implementation numpy)
# ---------------------------------------------------------------------------
def fuzzy_cmeans(X, c, m=2.0, max_iter=200, tol=1e-5, seed=RANDOM_STATE):
    """FCM standard. Retourne (centres, U, labels_durs).
    U est la matrice d'appartenance (n x c)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    U = rng.random((n, c))
    U /= U.sum(axis=1, keepdims=True)

    for _ in range(max_iter):
        Um = U ** m
        centers = (Um.T @ X) / Um.sum(axis=0)[:, None]
        # distances point-centre
        dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        dist = np.fmax(dist, 1e-10)
        # mise a jour des appartenances
        power = 2.0 / (m - 1.0)
        inv = dist ** (-power)
        U_new = inv / inv.sum(axis=1, keepdims=True)
        if np.linalg.norm(U_new - U) < tol:
            U = U_new
            break
        U = U_new

    labels = U.argmax(axis=1)
    return centers, U, labels


def run_fcm(Xs, y):
    _, U, labels = fuzzy_cmeans(Xs, K)
    res = evaluate_clustering(y, labels, mapping="majority")
    # Coefficient de partition de Bezdek (nettete du flou, max=1)
    pc = float(np.mean(np.sum(U ** 2, axis=1)))
    row = {
        "methode": "Fuzzy C-means (K=3, 5 attributs)",
        "f1_macro": round(res["f1_macro"], 4),
        "precision_macro": round(res["precision_macro"], 4),
        "recall_macro": round(res["recall_macro"], 4),
        "ARI": round(res["ari"], 4),
        "coeff_partition": round(pc, 4),
    }
    return row


# ---------------------------------------------------------------------------
# (C) Sous-ensemble sans anomalies
# ---------------------------------------------------------------------------
def remove_outliers(Xs, y, drop_frac=0.10):
    """K-means initial -> distance au centroide -> retrait des drop_frac %
    points les plus eloignes -> re-clustering sur le reste."""
    km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
    labels0 = km.fit_predict(Xs)
    d = np.linalg.norm(Xs - km.cluster_centers_[labels0], axis=1)
    thr = np.quantile(d, 1 - drop_frac)
    keep = d <= thr

    Xk, yk = Xs[keep], np.asarray(y)[keep]
    km2 = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
    labels2 = km2.fit_predict(Xk)
    res = evaluate_clustering(yk, labels2, mapping="majority")
    row = {
        "methode": f"K-means sans anomalies (retrait {int(drop_frac*100)}%)",
        "n_points": int(keep.sum()),
        "f1_macro": round(res["f1_macro"], 4),
        "precision_macro": round(res["precision_macro"], 4),
        "recall_macro": round(res["recall_macro"], 4),
        "ARI": round(res["ari"], 4),
    }
    return row


def main():
    ensure_dirs()
    _, X, y = load_data()
    Xs, _ = scale(X)

    print("=== (A) Moins d'attributs : top 8 ===")
    tabA = fewer_attributes(X, y)
    print(tabA.head(8).to_string(index=False))

    print("\n=== (B) Fuzzy C-means ===")
    rowB = run_fcm(Xs, y)
    print(rowB)

    print("\n=== (C) Retrait d'anomalies ===")
    rowsC = [remove_outliers(Xs, y, f) for f in (0.05, 0.10, 0.20)]
    tabC = pd.DataFrame(rowsC)
    tabC.to_csv(os.path.join(RES_DIR, "improve_outliers.csv"), index=False)
    print(tabC.to_string(index=False))

    pd.DataFrame([rowB]).to_csv(os.path.join(RES_DIR, "improve_fcm.csv"), index=False)


if __name__ == "__main__":
    main()
