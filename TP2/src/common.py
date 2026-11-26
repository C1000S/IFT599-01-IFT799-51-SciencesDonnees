"""
IFT 599 / IFT 799 - Science de donnees
TP2 : Clustering et visualisation des donnees

Equipe :
  - Cheikh Ahmadou Tidiane Ly (lyzc3821)
  - Godsoul Mael Harmony Hounkou (houg1304)
  - Mouhamadou Moustapha Gueye (guem8961)

Module commun : chargement des donnees, standardisation, mise en
correspondance clusters <-> classes, et metriques d'evaluation.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_PATH = os.path.join(ROOT, "dataTp2.csv")
FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")

# Les cinq attributs utilises pour le clustering (le sentiment est exclu).
FEATURES = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]

# Etiquettes lisibles (francais) pour les figures et tableaux.
FR_LABELS = {
    "valence_intensity": "Valence",
    "fear_intensity": "Peur",
    "anger_intensity": "Colere",
    "happiness_intensity": "Joie",
    "sadness_intensity": "Tristesse",
}

SENTIMENT_NAMES = {-1: "Negatif (-1)", 0: "Neutre (0)", 1: "Positif (1)"}

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_data():
    """Retourne (df, X, y) ou X est le DataFrame des 5 attributs et y le
    vecteur des sentiments {-1, 0, 1}."""
    df = pd.read_csv(DATA_PATH)
    # La premiere colonne anonyme est un identifiant d'origine, on l'ignore.
    if df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: "id"})
    X = df[FEATURES].copy()
    y = df["sentiment"].astype(int).values
    return df, X, y


def scale(X):
    """Standardisation z-score (moyenne 0, variance 1) des attributs."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, scaler


# ---------------------------------------------------------------------------
# Mise en correspondance clusters -> classes reelles
# ---------------------------------------------------------------------------
def majority_vote_mapping(y_true, labels):
    """Associe chaque cluster a la classe reelle majoritaire parmi ses membres.

    Retourne un vecteur y_pred de meme longueur que y_true, ou chaque point
    recoit l'etiquette de classe (sentiment) attribuee a son cluster.
    """
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    y_pred = np.empty_like(y_true)
    for c in np.unique(labels):
        mask = labels == c
        vals, counts = np.unique(y_true[mask], return_counts=True)
        y_pred[mask] = vals[np.argmax(counts)]
    return y_pred


def hungarian_mapping(y_true, labels):
    """Mise en correspondance optimale 1-a-1 (algorithme hongrois) entre
    clusters et classes. Valable surtout quand #clusters == #classes.

    Les clusters sans classe attribuee (si #clusters > #classes) recoivent
    la classe majoritaire en repli.
    """
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    classes = np.unique(y_true)
    clusters = np.unique(labels)

    # Matrice de contingence clusters x classes
    cont = np.zeros((len(clusters), len(classes)), dtype=int)
    for i, c in enumerate(clusters):
        for j, k in enumerate(classes):
            cont[i, j] = np.sum((labels == c) & (y_true == k))

    # On maximise le nombre de bonnes affectations -> cout = -contingence
    row_ind, col_ind = linear_sum_assignment(-cont)
    mapping = {clusters[r]: classes[c] for r, c in zip(row_ind, col_ind)}

    # Repli par vote majoritaire pour les clusters non apparies
    for i, c in enumerate(clusters):
        if c not in mapping:
            mapping[c] = classes[np.argmax(cont[i])]

    y_pred = np.array([mapping[c] for c in labels])
    return y_pred, mapping


def evaluate_clustering(y_true, labels, mapping="majority"):
    """Evalue un partitionnement par rapport aux sentiments reels.

    Retourne un dict contenant precision/rappel/F1 (par classe + moyennes),
    exactitude, ARI et NMI.
    """
    y_true = np.asarray(y_true)
    if mapping == "majority":
        y_pred = majority_vote_mapping(y_true, labels)
    elif mapping == "hungarian":
        y_pred, _ = hungarian_mapping(y_true, labels)
    else:
        raise ValueError(mapping)

    rep = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    out = {
        "accuracy": rep["accuracy"],
        "precision_macro": rep["macro avg"]["precision"],
        "recall_macro": rep["macro avg"]["recall"],
        "f1_macro": rep["macro avg"]["f1-score"],
        "precision_weighted": rep["weighted avg"]["precision"],
        "recall_weighted": rep["weighted avg"]["recall"],
        "f1_weighted": rep["weighted avg"]["f1-score"],
        "ari": adjusted_rand_score(y_true, labels),
        "nmi": normalized_mutual_info_score(y_true, labels),
        "per_class": {
            int(k): rep[str(k)]
            for k in (-1, 0, 1)
            if str(k) in rep
        },
        "y_pred": y_pred,
    }
    return out


def ensure_dirs():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
