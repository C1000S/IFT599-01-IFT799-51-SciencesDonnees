# TP2 — Clustering et visualisation des données

**Cours** : IFT 599 / IFT 799 — Science de données

**Classe** : IFT799-51

**Équipe** :

- Cheikh Ahmadou Tidiane Ly — CIP lyzc3821
- Godsoul Mael Harmony Hounkou — CIP houg1304
- Mouhamadou Moustapha Gueye — CIP guem8961

**Date** : 21 novembre 2026 — remise au plus tard le vendredi 4 décembre 2026

---

## 1. Introduction et jeu de données

Pendant la pandémie de COVID-19 (2020–2021), de nombreux internautes ont commenté sur
Twitter les décisions gouvernementales. À partir de ces commentaires, cinq caractéristiques
émotionnelles numériques ont été extraites :

| Attribut | Signification |
|---|---|
| `valence_intensity` | Valence (dimension émotionnelle globale) |
| `fear_intensity` | Peur |
| `anger_intensity` | Colère |
| `happiness_intensity` | Joie |
| `sadness_intensity` | Tristesse |

Chaque vecteur à 5 dimensions est associé à un **sentiment** ∈ {−1 (négatif), 0 (neutre),
1 (positif)}. **Objectif** : vérifier, par clustering non supervisé sur les 5 attributs
(sentiment mis de côté), si ces caractéristiques permettent de **retrouver les trois
tendances** de sentiment.

Le jeu de données `dataTp2.csv` contient **30 000 tweets** (lignes), **sans valeur
manquante**, et est **parfaitement équilibré** : 10 000 tweets par classe de sentiment.
**La première colonne est un identifiant de la personne** ayant publié le tweet : ces
30 000 tweets proviennent de seulement **3 785 personnes distinctes** (jusqu'à 23 tweets
pour une même personne, et 3 385 personnes expriment ≥ 2 sentiments différents selon le
tweet). Conformément à la consigne de l'enseignant, **cette première colonne est ignorée**
et le clustering est effectué uniquement sur les **vecteurs des colonnes 2 à 6** (les cinq
attributs émotionnels) ; le sentiment (dernière colonne) n'est utilisé que pour l'évaluation.
Les 5 attributs étant à des échelles légèrement différentes, ils ont été **standardisés**
(z-score, moyenne 0 / écart-type 1) avant tout clustering fondé sur une distance euclidienne.
La graine aléatoire est fixée à **42** partout, pour la reproductibilité.

---

## 2. Travail réalisé

### 2.1 Analyse par histogramme

Pour chacune des **10 paires** d'attributs (C(5,2) = 10), les deux distributions sont
superposées sur un histogramme commun (titre, axes nommés, légende). Afin de quantifier
objectivement le **chevauchement** de chaque paire, nous rapportons le **coefficient de
Bhattacharyya** (BC) : BC = 1 → distributions identiques ; BC = 0 → supports disjoints.
Plus BC est faible, plus les deux caractéristiques sont **antagonistes** et donc utiles pour
distinguer les sentiments.

| Paire | Chevauchement BC | Lecture |
|---|---|---|
| Valence vs **Joie** | **0.609** | Paire la plus séparée |
| Peur vs Joie | 0.739 | |
| Colère vs Joie | 0.745 | |
| Joie vs Tristesse | 0.812 | |
| Valence vs Tristesse | 0.839 | |
| Valence vs Colère | 0.907 | |
| Valence vs Peur | 0.951 | |
| Peur vs Tristesse | 0.959 | |
| Colère vs Tristesse | 0.985 | |
| **Peur vs Colère** | **0.989** | Paire la plus confondue |

*(Figures : `figures/hist_<attr1>__<attr2>.png` — une par paire. Exemple ci-dessous.)*

![Valence vs Joie](figures/hist_valence_intensity__happiness_intensity.png)

**Interprétations vis-à-vis des sentiments :**

- **La Joie est la caractéristique la plus discriminante.** Ses paires avec la Valence
  (BC = 0.61), la Peur (0.74) et la Colère (0.75) sont les moins superposées. La Joie est
  centrée sur de **faibles intensités** (~0.33) alors que la Valence est centrée plus haut
  (~0.49) : les deux sont nettement décalées. Comme dans l'exemple de l'énoncé (Joie vs
  Colère), ce faible recouvrement montre que **la Joie peut à elle seule servir de marqueur
  d'un sentiment positif** (joie élevée) versus négatif/neutre (joie faible).

- **Les trois émotions négatives (Peur, Colère, Tristesse) sont quasi interchangeables.**
  Leurs paires mutuelles ont un chevauchement très élevé (Peur–Colère 0.99, Colère–Tristesse
  0.985, Peur–Tristesse 0.96) : leurs distributions se superposent presque parfaitement.
  Elles co-varient et encodent essentiellement **le même signal d'« arousal négatif »**.
  Conserver les trois apporte donc **peu d'information supplémentaire** (redondance) — un
  constat exploité dans les travaux d'amélioration (section 2.2, piste A).

- **La Valence occupe une position intermédiaire.** Elle se distingue bien de la Joie, mais
  recouvre fortement les émotions négatives (0.91–0.95). Elle apporte une information surtout
  **complémentaire** à la Joie pour positionner un internaute sur l'axe négatif ↔ positif.

**Conclusion de 2.1 :** l'information discriminante est portée par un **petit nombre de
directions** (essentiellement Joie et, secondairement, Valence), tandis que les émotions
négatives sont redondantes. On s'attend donc à une structure de faible dimension effective —
ce que confirme l'ACP (90 % de variance sur 2 composantes, section 2.2).

---

### 2.2 Exploration en utilisant K-means

Le sentiment est **mis de côté**. On applique K-means (n_init = 10, graine = 42) sur les
5 attributs standardisés, pour K ∈ {3, 4, 5, 6, 7, 8, 9, 10}. Chaque partition est évaluée
par deux indices de validité **internes** :

- **Silhouette** (plus grand = mieux) — exigée par l'énoncé ; calculée sur un échantillon de
  5 000 points (coût O(n²)).
- **Davies–Bouldin** (plus petit = mieux) — *critère de notre choix*.

Nous ajoutons l'indice **Calinski–Harabasz** (plus grand = mieux) et l'**inertie** (méthode
du coude) comme appuis complémentaires.

#### Tableau des indices de validité

| K | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Inertie |
|---:|---:|---:|---:|---:|
| **3** | **0.3378** | **0.9571** | **27569.7** | 52851.7 |
| 4 | 0.3046 | 1.0235 | 24606.2 | 43341.3 |
| 5 | 0.2587 | 1.1425 | 22453.2 | 37554.1 |
| 6 | 0.2204 | 1.2697 | 19973.6 | 34645.4 |
| 7 | 0.2045 | 1.3227 | 18220.0 | 32294.2 |
| 8 | 0.1966 | 1.3361 | 16946.8 | 30270.9 |
| 9 | 0.1926 | 1.3533 | 15845.1 | 28699.4 |
| 10 | 0.1915 | 1.3555 | 14980.0 | 27295.3 |

![Indices de validité](figures/kmeans_validity_indices.png)

**Nombre optimal de clusters.** Les trois indices sont **monotones** et atteignent leur
meilleure valeur à **K = 3** :

| Indice | K optimal |
|---|---|
| Silhouette (max) | **3** |
| Davies–Bouldin (min) | **3** |
| Calinski–Harabasz (max) | **3** |

La convergence des trois critères vers K = 3 est **remarquable** : la structure naturelle des
données comporte bien **trois groupes**, ce qui coïncide avec le nombre de sentiments. (La
courbe d'inertie décroît sans coude marqué, cohérent avec une structure peu séparée.)

#### Correspondance clusters ↔ sentiments (K = 3)

Pour relier les clusters (non supervisés) aux classes réelles, chaque cluster est associé à
la **classe de sentiment majoritaire** parmi ses membres (le mapping hongrois optimal 1-à-1
donne ici le même résultat, les 3 clusters s'appariant naturellement aux 3 classes). On
calcule ensuite **Précision, Rappel et F1** par classe.

**Résultats par classe (K = 3) :**

| Sentiment | Précision | Rappel | F1 | Support |
|---|---:|---:|---:|---:|
| Négatif (−1) | 0.817 | 0.474 | 0.600 | 10 000 |
| Neutre (0) | 0.576 | 0.890 | 0.700 | 10 000 |
| Positif (1) | 0.868 | 0.759 | 0.810 | 10 000 |
| **Macro-moyenne** | **0.754** | **0.708** | **0.703** | 30 000 |

Indices externes : **exactitude = 0.708**, **ARI = 0.356**, **NMI = 0.398**.

**Matrice de contingence** (ligne = cluster, colonne = sentiment réel) :

| Cluster → classe | Négatif (−1) | Neutre (0) | Positif (1) |
|---|---:|---:|---:|
| Cluster 0 → **Neutre** | 5191 | 8899 | 1351 |
| Cluster 1 → **Positif** | 64 | 1095 | 7592 |
| Cluster 2 → **Négatif** | 4745 | 6 | 1057 |

**Interprétation.**
- Le **sentiment positif est le mieux retrouvé** (F1 = 0.81) : le cluster « positif » est
  pur (précision 0.87).
- Le **sentiment négatif est le plus difficile** (rappel 0.47) : près de la moitié des
  internautes négatifs (5191 sur 10 000) sont absorbés par le **cluster central neutre**.
- Le **neutre** a un fort rappel (0.89) mais une **faible précision** (0.58), car ce cluster
  central capte une partie des négatifs.

La **visualisation ACP** ci-dessous illustre ce phénomène : les sentiments s'ordonnent le
long de la 1ʳᵉ composante (81.8 % de variance), K-means découpe trois bandes verticales
nettes, mais la classe **neutre** forme une bande centrale **qui chevauche fortement** les
deux autres — d'où la confusion négatif/neutre.

![ACP sentiments vs clusters](figures/pca_sentiments_vs_clusters.png)

**Conclusion de l'exploration de base.** Les 5 caractéristiques permettent de retrouver les
3 tendances **de façon partielle mais réelle** (F1 macro ≈ 0.70, ARI ≈ 0.36, bien au-dessus
du hasard ARI ≈ 0). La principale limite est le **recouvrement intrinsèque** entre sentiments
voisins (surtout négatif/neutre), que K-means ne peut pas lever car les groupes ne sont pas
nettement séparés.

> *Remarque sur les grands K.* Si l'on augmente K, la correspondance par vote majoritaire
> **remonte artificiellement** (p. ex. F1 = 0.83 à K = 7), car des clusters plus fins
> deviennent plus purs. Mais l'**ARI diminue** (0.36 à K=3 → 0.20 à K=10) : sur-segmenter
> s'éloigne de la structure à 3 classes. **K = 3 reste donc le meilleur accord honnête** avec
> les sentiments. (Détails : `results/kmeans_vs_sentiments.csv`.)

#### Travaux d'amélioration

Les trois pistes proposées par l'énoncé ont été explorées (une seule était exigée).
Référence de base à battre : **F1 macro = 0.703, ARI = 0.356**.

**Piste A — Moins d'attributs.** K-means (K = 3) est relancé sur tous les sous-ensembles de
3 et 4 attributs. Les meilleurs :

| Attributs | F1 macro | Précision | Rappel | ARI |
|---|---:|---:|---:|---:|
| Valence + Colère + Joie | **0.720** | 0.768 | 0.723 | 0.379 |
| Valence + Joie + Tristesse | 0.718 | 0.770 | 0.723 | 0.382 |
| Valence + Peur + Colère + Joie | 0.718 | 0.769 | 0.720 | 0.357 |
| *Les 5 attributs (base)* | *0.703* | *0.754* | *0.708* | *0.356* |

→ Retirer des émotions négatives redondantes (en ne gardant qu'**une** d'entre elles avec
Valence et Joie) **améliore** légèrement le résultat. Cela **confirme l'analyse 2.1** : Peur,
Colère et Tristesse sont redondantes, et leur multiplicité ajoute du bruit.

**Piste B — Fuzzy C-means (FCM).** Implémenté en NumPy (m = 2, 5 attributs, K = 3), étiquettes
dures = argmax d'appartenance.

| Méthode | F1 macro | Précision | Rappel | ARI | Coeff. de partition |
|---|---:|---:|---:|---:|---:|
| Fuzzy C-means (K=3) | 0.718 | 0.757 | 0.722 | **0.383** | 0.618 |

→ Le FCM fait **légèrement mieux** que K-means (ARI 0.383 vs 0.356). L'amélioration restant
modeste, on en conclut que **ce n'est pas l'algorithme K-means qui est principalement en
cause**, mais le **chevauchement des classes** lui-même. Le coefficient de partition modéré
(0.62, < 1) traduit d'ailleurs des frontières **floues** entre groupes.

**Piste C — Sous-ensemble sans anomalies.** On retire les points les plus éloignés de leur
centroïde (distance résiduelle élevée), puis on recommence le clustering K = 3.

| Données | #points | F1 macro | Précision | Rappel | ARI |
|---|---:|---:|---:|---:|---:|
| Retrait 5 % | 28 500 | 0.753 | 0.794 | 0.753 | 0.415 |
| **Retrait 10 %** | **27 000** | **0.754** | 0.798 | 0.755 | **0.428** |
| Retrait 20 % | 24 000 | 0.740 | 0.804 | 0.740 | 0.424 |

→ **Piste la plus efficace** : retirer ~10 % de points atypiques fait passer l'ARI de 0.356
à **0.428** et le F1 de 0.70 à **0.75**. Les anomalies (commentaires émotionnellement
ambigus, aux frontières) brouillaient les centroïdes ; les écarter rend les 3 groupes plus
nets. Au-delà (20 %), on commence à retirer des points utiles et le gain plafonne.

**Synthèse des améliorations :** chaque piste apporte un gain modéré et **convergent** ; la
plus rentable est le nettoyage des anomalies. Aucune ne dépasse franchement F1 ≈ 0.75, ce qui
confirme que la limite provient du **recouvrement réel entre sentiments**, pas d'un défaut de
méthode.

---

### 2.3 Exploration en utilisant un algorithme avancé : Clustering Spectral

Nous retenons le **clustering spectral**. Il construit un graphe de similarité (ici
**k plus proches voisins**, n_neighbors = 15), puis partitionne dans l'espace propre du
Laplacien du graphe ; il peut ainsi capturer des structures **non convexes**, contrairement
à K-means.

**Contrainte de passage à l'échelle.** Le spectral est en O(n²) ; il est inapplicable
directement sur 30 000 points. On travaille sur un **sous-échantillon stratifié de 6 000
points** (2000 par sentiment, mêmes proportions). Pour une comparaison **équitable**, K-means
est relancé sur **exactement le même sous-échantillon**. Évaluation par Précision / Rappel /
F1 (macro) + ARI / NMI, pour **K = 3** (optimum de 2.2) ainsi que K = 4 et 5 à titre indicatif.

| Algorithme | K | Précision | Rappel | F1 macro | Exactitude | ARI | NMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Spectral** | **3** | 0.740 | 0.639 | **0.629** | 0.639 | 0.223 | 0.321 |
| **K-means** | **3** | 0.750 | 0.703 | **0.697** | 0.703 | 0.357 | 0.403 |
| Spectral | 4 | 0.759 | 0.666 | 0.636 | 0.666 | 0.316 | 0.382 |
| K-means | 4 | 0.811 | 0.774 | 0.768 | 0.774 | 0.407 | 0.443 |
| Spectral | 5 | 0.824 | 0.799 | 0.799 | 0.799 | 0.453 | 0.468 |
| K-means | 5 | 0.730 | 0.717 | 0.715 | 0.717 | 0.311 | 0.418 |

**Interprétation.**
- **À K = 3 (la configuration exigée), le clustering spectral n'améliore pas K-means** :
  F1 = 0.63 vs 0.70, ARI = 0.22 vs 0.36. C'est **attendu** : la visualisation ACP a montré
  que les sentiments forment des **nuages compacts quasi convexes** ordonnés le long d'un axe,
  sans structure en « manifold » courbe. L'atout du spectral (capter des formes non convexes)
  **n'est pas utile ici**, et la construction du graphe k-NN introduit même du bruit de
  voisinage qui dégrade la correspondance à 3 classes.
- Le spectral ne devient compétitif qu'en **sur-segmentant** (K = 5, ARI 0.45), où il isole
  des sous-structures fines — mais cela s'éloigne de l'objectif à 3 sentiments.

**Conclusion de 2.3 :** pour ce jeu de données, **K-means (simple, convexe) est mieux adapté
que le clustering spectral** au problème à 3 classes. L'approche avancée confirme, plutôt
qu'elle ne résout, la difficulté : le facteur limitant est le **recouvrement des sentiments**.

---

## 3. Conclusion générale

1. **Les 5 caractéristiques permettent de retrouver partiellement les 3 sentiments.** La
   meilleure configuration honnête (K-means K = 3) atteint **F1 macro ≈ 0.70** et après
   nettoyage des anomalies **≈ 0.75** (ARI 0.43), très au-dessus du hasard.
2. **L'information est concentrée** sur peu de dimensions : la **Joie** (et secondairement la
   **Valence**) discrimine, tandis que **Peur/Colère/Tristesse** sont redondantes (histogrammes
   + ACP à 90 % de variance sur 2 axes).
3. **Le sentiment positif est le mieux séparé** ; **négatif et neutre se recouvrent**
   fortement, source principale d'erreur.
4. **K = 3 est confirmé** comme nombre optimal par les trois indices de validité internes,
   en accord avec le nombre réel de classes.
5. Ni le FCM ni le clustering spectral ne lèvent la difficulté : elle est **intrinsèque aux
   données** (frontières floues entre sentiments), non imputable à l'algorithme. Le levier le
   plus efficace est le **prétraitement** (retrait d'anomalies, réduction d'attributs
   redondants).

---

## Annexe — Reproductibilité

**Structure du code (dossier `src/`)** :

| Fichier | Rôle |
|---|---|
| `common.py` | Chargement, standardisation, mapping clusters↔classes, métriques (P/R/F1, ARI, NMI) |
| `histograms.py` | §2.1 — 10 histogrammes de paires + chevauchement de Bhattacharyya |
| `visualize.py` | Visualisation ACP 2D (sentiments vs clusters) |
| `kmeans_exploration.py` | §2.2 — balayage K, indices de validité, P/R/F1 |
| `improvements.py` | §2.2 — travaux d'amélioration (moins d'attributs, FCM, anomalies) |
| `advanced_spectral.py` | §2.3 — clustering spectral vs K-means |
| `run_all.py` | Exécute tout le pipeline |

**Exécution** :

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/run_all.py        # régénère figures/ et results/
```

Toutes les sorties chiffrées se trouvent dans `results/*.csv` et les figures dans `figures/`.
Graine aléatoire fixée à 42 pour la reproductibilité.
