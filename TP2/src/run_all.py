"""
IFT 599 / IFT 799 - Science de donnees - TP2
Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

TP2 - Orchestrateur : execute toutes les etapes dans l'ordre.

Usage :
    python src/run_all.py

Produit toutes les figures (figures/) et tous les tableaux de
resultats (results/) utilises dans le rapport.
"""
from __future__ import annotations

import histograms
import kmeans_exploration
import improvements
import advanced_spectral
import visualize


def main():
    print("\n########## 2.1 Analyse par histogramme ##########")
    histograms.main()
    print("\n########## Visualisation ACP ##########")
    visualize.main()
    print("\n########## 2.2 Exploration K-means ##########")
    kmeans_exploration.main()
    print("\n########## 2.2 Travaux d'amelioration ##########")
    improvements.main()
    print("\n########## 2.3 Clustering spectral ##########")
    advanced_spectral.main()
    print("\nTermine. Voir figures/ et results/.")


if __name__ == "__main__":
    main()
