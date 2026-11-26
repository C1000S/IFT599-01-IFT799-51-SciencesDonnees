"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Section 2.1 : Analyse par histogramme.

Produit les 10 figures de distributions conjointes (superposees) des
paires d'attributs (C(5,2) = 10), ainsi qu'une matrice de distance de
Bhattacharyya resumant le chevauchement entre chaque paire de
distributions. Chaque figure a un titre et des axes nommes.
"""
from __future__ import annotations

import itertools
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_data, FEATURES, FR_LABELS, FIG_DIR, RES_DIR, ensure_dirs

BINS = 40
# Palette proche de l'exemple de l'enonce (bleu / orange).
COLORS = ("#1f77b4", "#ff7f0e")


def bhattacharyya_overlap(a, b, bins=BINS):
    """Coefficient de Bhattacharyya (BC) entre deux echantillons 1D, estime
    sur une grille d'histogrammes commune. BC = 1 -> distributions
    identiques ; BC = 0 -> supports disjoints. Le chevauchement est donc
    directement interpretable."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=False)
    pb, _ = np.histogram(b, bins=edges, density=False)
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return float(np.sum(np.sqrt(pa * pb)))


def plot_pair(x, y, fa, fb, out_path):
    bc = bhattacharyya_overlap(x.values, y.values)
    la, lb = FR_LABELS[fa], FR_LABELS[fb]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    edges = np.linspace(lo, hi, BINS + 1)

    ax.hist(x, bins=edges, alpha=0.6, color=COLORS[0], label=la,
            edgecolor="white", linewidth=0.3)
    ax.hist(y, bins=edges, alpha=0.6, color=COLORS[1], label=lb,
            edgecolor="white", linewidth=0.3)

    ax.set_title(
        f"Distributions conjointes : {la} vs {lb}\n"
        f"(chevauchement de Bhattacharyya = {bc:.3f})",
        fontsize=12,
    )
    ax.set_xlabel("Intensite de l'attribut", fontsize=11)
    ax.set_ylabel("Frequence (nombre d'internautes)", fontsize=11)
    ax.legend(title="Attribut", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return bc


def main():
    ensure_dirs()
    _, X, _ = load_data()

    rows = []
    for fa, fb in itertools.combinations(FEATURES, 2):
        name = f"hist_{fa}__{fb}.png"
        out_path = os.path.join(FIG_DIR, name)
        bc = plot_pair(X[fa], X[fb], fa, fb, out_path)
        rows.append(
            {
                "attribut_1": FR_LABELS[fa],
                "attribut_2": FR_LABELS[fb],
                "chevauchement_BC": round(bc, 4),
                "figure": name,
            }
        )
        print(f"[2.1] {FR_LABELS[fa]:9s} vs {FR_LABELS[fb]:9s}  BC={bc:.3f}  -> {name}")

    tab = pd.DataFrame(rows).sort_values("chevauchement_BC").reset_index(drop=True)
    tab.to_csv(os.path.join(RES_DIR, "histograms_overlap.csv"), index=False)
    print("\nTableau de chevauchement (trie du plus separe au plus confondu) :")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
