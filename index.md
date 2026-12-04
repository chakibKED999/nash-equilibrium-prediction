# index.md : cahier des charges de l'agent

**Projet TP, Théorie des jeux, Master 2 Informatique Visuelle 2026/2027**
**Sujet : prédiction de l'équilibre de Nash en stratégies mixtes (jeux à 2 joueurs)**

> Destinataire : agent de code autonome. Ce fichier est la source de vérité.
> Lis-le en entier avant toute action. En cas de conflit entre ce fichier et une
> idée de ta part, ce fichier gagne. Si une consigne est impossible à respecter,
> écris-le dans `BLOCKED.md` au lieu de la contourner.

---

## 0. Paramètres

| Paramètre | Valeur |
|---|---|
| `MODE` | `AUTO` (enchaîner les phases si les gates passent) |
| `HUMAN_GATES` | `false` (mettre `true` pour s'arrêter aux gates G1 et G2 et attendre l'humain) |
| Dossier de travail | `./projet_nash/` uniquement |
| Fin des expériences | 2026-12-13 |
| Rapport finalisé | 2026-12-15 |
| Date de rendu | 2026-12-17 |
| GPU | RTX 2060, 6 Go de VRAM (pas de bf16 : fp32, ou fp16 avec `torch.autocast` + `GradScaler`) |
| Langue | Français pour les documents et commentaires, anglais pour les identifiants de code |

---

## 1. Objectif et définition du « meilleur résultat »

Déterminer un équilibre de Nash en stratégies mixtes pour des jeux à deux joueurs
(matrices de gains `A`, `B` de taille `m x n`), de deux façons.

- **Partie I** : résolution par optimisation du système d'équations (condition
  d'indifférence au support), avec une méthode et une fonction objectif justifiées.
  Validation sur des petits jeux (2 ou 3 stratégies), puis sur des tailles quelconques.
- **Partie II** : réseau de neurones qui prédit un équilibre directement à partir des
  matrices de gains, sans résoudre le système. Points d'attention de l'énoncé :
  fonction de perte adaptée, représentation d'entrée à taille variable, généralisation
  à des tailles non vues.

**Le meilleur résultat, c'est le modèle qui minimise le score de sélection `S` (section 8.5)
sur la validation, puis dont les performances sur le test sont rapportées honnêtement.**
Il n'y a pas de cible chiffrée imposée. L'objectif est de minimiser l'exploitabilité
(section 3.3), en particulier sur les tailles jamais vues à l'entraînement.

---

## 2. Règles non négociables

### 2.1 Sécurité (tu as les permissions complètes, donc tu t'autolimites)

- Ne lis, n'écris et ne supprime que dans `./projet_nash/`.
- Pas de `sudo`, pas de `rm -rf` hors du projet, pas d'installation globale.
  `pip install` uniquement dans le venv du projet, depuis `requirements.txt`.
- Pas de téléchargement de jeux de données externes. Les jeux « existants » sont
  recodés dans `src/games.py` (section 7.1).
- Un commit Git après chaque étape validée. Pas de `git push`, pas de `git reset --hard`
  sur des fichiers non commités.
- Ne supprime jamais `data/test_*` ni les résultats déjà produits.

### 2.2 Bibliothèques

| Zone | Autorisé | Interdit |
|---|---|---|
| Partie I, Lemke-Howson, générateur de labels | stdlib, `numpy` (tableaux et opérations de base : `@`, `sum`, `max`, `exp`, `sort`…) | `scipy` (tout), `sympy`, `cvxpy`, `nashpy`, `gambit`, `numpy.linalg.solve/lstsq/inv/eig/svd`, `torch`, autograd |
| Partie II | `torch` (autograd autorisé), `numpy` | solveurs d'équilibres externes |
| Rapport et figures | `matplotlib`, `pandas`, `tqdm` | |

- Les gradients de la Partie I sont écrits à la main et vérifiés par différences finies.
- Les routines d'algèbre linéaire nécessaires (élimination de Gauss avec pivot partiel,
  gradient conjugué, projection sur le simplexe, Adam) sont codées dans `src/manual/`.
- `numpy.linalg` est toléré **uniquement dans `tests/`** comme vérification croisée,
  jamais dans le code livré.

### 2.3 Intégrité de l'évaluation

1. `src/metrics.py` est écrit en Phase 0 d'après la section 3, testé, puis **gelé**.
   Son hash SHA-256 est stocké dans `FROZEN.sha256`. `python tools/check_frozen.py`
   doit réussir avant tout entraînement ou toute évaluation. S'il échoue, arrête-toi.
2. Les jeux de test (`data/test_in/`, `data/test_ood/`) sont générés **une seule fois**
   (Phase 2), avec des seeds fixes, puis gelés (hash dans `FROZEN.sha256`).
3. Le choix des modèles et hyperparamètres se fait **uniquement sur `val_in` et `val_ood`**.
4. Le test est évalué **une seule fois par modèle final** (Phase 6). Chaque évaluation de
   test est ajoutée à `results/test_runs.log` (append-only, avec hash du checkpoint).
5. Interdit : modifier la métrique, les seuils ou les jeux de données après avoir vu
   des résultats.

### 2.4 Honnêteté des résultats

- Tous les chiffres du rapport proviennent de `results/results.csv` via
  `src/make_report.py`. Aucun chiffre n'est écrit à la main.
- Résultats finaux : au moins 3 seeds, moyenne ± écart-type. Toujours rapporter la moyenne,
  la médiane et le 95e centile de l'exploitabilité, pas la moyenne seule.
- Les échecs et les approches abandonnées sont conservés dans `results.csv` et `LOG.md`.
- N'affirme jamais « ça généralise » sans les chiffres de `test_ood`.

### 2.5 Méthode de travail

- Écris le test avant le code. Petites tâches vérifiables. Relis ton diff avant de commiter.
- Ne déclare jamais une étape réussie sans avoir exécuté sa commande de vérification.
- À chaque instant, le dépôt contient un état livrable (même partiel).
- Erreurs : NaN ou divergence, réduis le learning rate x0.3, clip des gradients à 1.0,
  2 essais maximum. OOM, divise `batch_cells` par 2. Même échec 2 fois, écris `BLOCKED.md`
  et passe à une tâche indépendante.

---

## 3. Définitions mathématiques (référence unique)

### 3.1 Notation

- Joueur 1 choisit une ligne (gains `A`), joueur 2 une colonne (gains `B`),
  `A, B` dans `R^{m x n}`.
- Stratégies mixtes : `x` dans le simplexe `Δ^m`, `y` dans `Δ^n`.
- Gains espérés : `x^T A y` et `x^T B y`.
- `(x, y)` est un équilibre de Nash ssi `(Ay)_i <= x^T A y` pour tout `i`
  et `(B^T x)_j <= x^T B y` pour tout `j`.

### 3.2 Normalisation (obligatoire avant tout modèle et toute évaluation)

Les équilibres sont invariants par transformation affine positive des gains de chaque
joueur. On normalise chaque matrice séparément dans `[0, 1]` :

```python
def normalize(M):
    lo, hi = M.min(), M.max()
    return np.zeros_like(M) if hi - lo < 1e-12 else (M - lo) / (hi - lo)
```

Toutes les exploitabilités sont calculées sur les jeux normalisés, pour que les seuils
soient comparables entre jeux.

### 3.3 Exploitabilité (métrique principale, à geler dans `src/metrics.py`)

```python
def exploitability(A, B, x, y):          # NumPy, un jeu
    u = A @ y                             # gains des lignes pures contre y
    w = B.T @ x                           # gains des colonnes pures contre x
    return (u.max() - x @ u) + (w.max() - y @ w)

def exploitability_torch(A, B, x, y):     # PyTorch, batch : A,B (b,m,n), x (b,m), y (b,n)
    u = torch.einsum('bmn,bn->bm', A, y)
    w = torch.einsum('bmn,bm->bn', B, x)
    return (u.max(1).values - (x * u).sum(1)) + (w.max(1).values - (y * w).sum(1))
```

Propriétés : `ε >= 0`, et `ε = 0` si et seulement si `(x, y)` est un équilibre de Nash.
C'est un **certificat** : il vérifie un équilibre sans solveur de référence.

Seuils de succès :

| Contexte | Seuil |
|---|---|
| Réseau de neurones | `ε < 1e-2` (aussi rapporter `< 5e-2`) |
| Solveurs de la Partie I | `ε < 1e-6` |
| Labels Lemke-Howson du dataset | `ε < 1e-8` (sinon le jeu est rejeté et compté) |

`metrics.py` contient aussi : `normalize`, `regrets` (les deux termes séparés),
et les agrégats (moyenne, médiane, p95, % sous les seuils, par taille et par famille).

### 3.4 Indifférence au support (Partie I, supports connus)

Pour des supports `S1` (lignes) et `S2` (colonnes) de même taille `k` (jeux non dégénérés),
l'équilibre vérifie deux systèmes linéaires **indépendants** de taille `(k+1) x (k+1)` :

- Pour `y` et `v1` : `(Ay)_i = v1` pour `i` dans `S1`, `sum(y_S2) = 1`, `y_j = 0` hors `S2`.
  Matrice `M_y = [[A[S1][:,S2], -1], [1 ... 1, 0]]`, inconnues `z = (y_S2, v1)`,
  second membre `(0, ..., 0, 1)`.
- Pour `x` et `v2` : `(B^T x)_j = v2` pour `j` dans `S2`, `sum(x_S1) = 1`.
  Matrice `M_x = [[B[S1][:,S2]^T, -1], [1 ... 1, 0]]`, inconnues `(x_S1, v2)`.

**Validité à vérifier** : `x_i >= -tol`, `y_j >= -tol`, et aucune déviation rentable hors
support : `(Ay)_i <= v1 + tol` pour `i` hors `S1`, `(B^T x)_j <= v2 + tol` pour `j` hors `S2`.

Le nombre de couples de supports de même taille est
`sum_{k>=1} C(m,k) C(n,k) = C(m+n, m) - 1` (identité de Vandermonde), bien plus petit
que `2^m * 2^n`. Pour 8x8 : 12 869 couples. Pour les jeux dégénérés, prévoir un repli sur
des supports de tailles différentes.

Pour chaque système, la fonction objectif est `||M z - b||^2` : un moindre carré
**convexe**. La descente de gradient converge vers l'optimum global, à vitesse dépendant du
conditionnement de `M^T M`. Cette convexité est un argument à écrire dans la justification.

### 3.5 Perte sans support et gradients à la main

Paramétrage `x = softmax(θ)`, `y = softmax(φ)`. Perte (hinge au carré, de classe C¹) :

```
r_i = max(0, (Ay)_i - x^T A y)        s_j = max(0, (B^T x)_j - x^T B y)
L(x, y) = sum_i r_i^2 + sum_j s_j^2          (L = 0  <=>  équilibre de Nash)
```

Gradients par rapport à `x` et `y` (vérifiés numériquement, erreur de l'ordre de 1e-10) :

```
g_x = -2 (sum r) A y + 2 ( B s - (sum s) B y )
g_y =  2 ( A^T r - (sum r) A^T x ) - 2 (sum s) B^T x
dL/dθ = x * (g_x - (x . g_x))          # jacobien du softmax
dL/dφ = y * (g_y - (y . g_y))
```

`L` n'est pas convexe : prévoir plusieurs redémarrages aléatoires et les compter dans le
taux de succès.

---

## 4. Structure du dépôt (à créer en Phase 0)

```
projet_nash/
  index.md                 # ce fichier (ne pas modifier)
  STATUS.md                # état courant, mis à jour à chaque fin de phase
  LOG.md                   # journal horodaté de chaque lot d'expériences et décision prise
  DECISIONS.md             # chaque choix technique : option, raison, preuve (exp_id)
  BLOCKED.md               # seulement si bloqué
  FROZEN.sha256            # hashs de metrics.py et des jeux de test
  requirements.txt         # versions figées
  src/
    metrics.py             # GELÉ (section 3)
    games.py               # jeux classiques + générateurs de familles
    manual/                # gauss.py, cg.py, simplex_proj.py, adam.py (NumPy)
    lemke_howson.py        # oracle des labels (NumPy)
    support_enum.py        # énumération de supports (Partie I et ensemble complet d'équilibres)
    part1/                 # solveurs P1 à P7 (section 5)
    data/gen_dataset.py
    models/                # mlp.py, gnn.py, axial.py, axial_refine.py
    train.py  eval.py  make_report.py
  tools/check_frozen.py
  tests/                   # tests unitaires, gradients, jeux classiques
  data/{train,val_in,val_ood,test_in,test_ood}/
  results/{results.csv,test_runs.log,checkpoints/}
  report/{rapport.md,figures/,tables/,REPRODUCE.md,ORAL.md}
```

---

## 5. Phase 0 (mise en place) et Phase 1 (Partie I)

### 5.1 Phase 0 : mise en place

1. Créer la structure (section 4), un venv, `requirements.txt` figé, `git init`.
2. Vérifier le GPU : `python -c "import torch; print(torch.cuda.is_available())"` doit afficher `True`.
3. Écrire `src/metrics.py` d'après la section 3, avec ses tests, puis le geler
   (`tools/check_frozen.py` + `FROZEN.sha256`).
4. Écrire `src/games.py` avec les jeux classiques de la section 7.1 et tester que chaque
   équilibre listé a une exploitabilité < 1e-12.
5. Initialiser `STATUS.md`, `LOG.md`, `DECISIONS.md`.

### 5.2 Phase 1 : solveurs de la Partie I

Implémenter, avec NumPy seul et gradients à la main, puis comparer :

| Id | Méthode | Rôle |
|---|---|---|
| P1 | Élimination de Gauss manuelle (pivot partiel) sur `M_y`, `M_x` pour des supports donnés | Référence exacte (résolution linéaire, pas une optimisation) |
| P2 | Descente de gradient sur `||Mz-b||^2`, pas `1/L` (L estimée par itération de puissance manuelle) | Méthode d'optimisation, supports connus |
| P3 | Gradient conjugué (ou Gauss-Newton / Levenberg-Marquardt) sur le même moindre carré | Variante plus rapide |
| P4 | Énumération de supports de même taille + P1/P2/P3 + test de validité (3.4) | Méthode complète exacte, exponentielle |
| P5 | Sans support : softmax + perte hinge² (3.5) + descente de gradient, redémarrages aléatoires | Méthode générale |
| P6 | Même chose avec Adam (écrit à la main) et décroissance du learning rate | Variante de P5 |
| P7 | Descente de gradient projetée sur le simplexe (projection par tri, écrite à la main) | Alternative sans softmax |

Protocole de comparaison :

- Tailles `n` x `n` pour `n` dans `{2, 3, 4, 5, 6, 8, 10, 15, 20}` (P4 limité à `n <= 8`
  ou à un temps maximum par jeu), 200 jeux aléatoires par taille, graine fixe.
- Mesurer : taux de succès (`ε < 1e-6`), nombre d'itérations, temps, et pour P5 à P7
  le nombre de redémarrages nécessaires.
- Tracer : courbes de convergence (`ε` en fonction des itérations) pour P2, P5, P6, P7,
  et temps en fonction de la taille (échelle log).
- Choisir la méthode finale de la Partie I par : taux de succès, puis temps médian.
  Justifier dans `DECISIONS.md` : convexité des moindres carrés à supports connus,
  non-convexité de la perte sans support, équivalence `L = 0 <=> Nash`,
  coût exponentiel de l'énumération.

### 5.3 Gate G1 (automatique)

- [ ] `tests/test_gradients.py` : erreur relative < 1e-6 sur 20 jeux aléatoires.
- [ ] Jeux classiques : P4 retrouve **tous** les équilibres listés en 7.1 (nombre correct),
  chacun avec `ε < 1e-6`.
- [ ] Les P5 à P7 trouvent au moins un équilibre à `ε < 1e-6` sur tous les classiques
  (avec redémarrages). Si ce n'est pas le cas, le rapporter tel quel.
- [ ] Table de comparaison P1 à P7 produite dans `results.csv`.
- [ ] `STATUS.md` à jour. Si `HUMAN_GATES=true`, s'arrêter ici.

---

## 6. Lemke-Howson (oracle pour les labels, Phase 1b)

- Si un fichier `./reference/lemke_howson.py` (le devoir maison) existe, le relire,
  le tester, puis l'adopter. Sinon, l'implémenter en NumPy : tableaux, pivots,
  chemin complémentaire.
- Gains rendus strictement positifs avant la résolution (décalage affine, qui ne change pas
  les équilibres). Traiter la dégénérescence par règle lexicographique ou par une
  perturbation de l'ordre de 1e-9, documentée.
- **Équilibre canonique** : label initial fixé à 1. L'option « tous les labels `1..m+n` »
  sert à constituer un ensemble d'équilibres.
- Tests : (a) classiques de 7.1, (b) 10 000 jeux aléatoires de taille `<= 8` avec
  `ε < 1e-8`, taux d'échec < 1 %, (c) pour les jeux non dégénérés de taille `<= 5`,
  l'énumération complète par `support_enum.py` donne un nombre **impair** d'équilibres
  (théorème de Wilson), ce qui valide l'exhaustivité.
- Timeout par jeu (5 s). Les jeux en échec sont comptés, jamais ignorés en silence.

---

## 7. Phase 2 : jeux et dataset

### 7.1 Jeux classiques à équilibres connus (tous vérifiés)

Format `(A, B)`, ligne = joueur 1. Équilibres attendus entre parenthèses.

| Jeu | A | B | Équilibres |
|---|---|---|---|
| Matching pennies | `[[1,-1],[-1,1]]` | `-A` | un seul : `x=y=(1/2,1/2)` |
| Dilemme du prisonnier | `[[3,0],[5,1]]` | `A^T` | un seul, pur : `x=(0,1)`, `y=(0,1)` |
| Bataille des sexes | `[[2,0],[0,1]]` | `[[1,0],[0,2]]` | 3 : `(e1,e1)`, `(e2,e2)`, mixte `x=(2/3,1/3)`, `y=(1/3,2/3)` |
| Pierre-feuille-ciseaux | `[[0,-1,1],[1,0,-1],[-1,1,0]]` | `-A` | un seul : uniforme `(1/3,1/3,1/3)` des deux côtés |
| Chasse au cerf | `[[4,0],[3,3]]` | `A^T` | 3 : `(e1,e1)`, `(e2,e2)`, mixte `x=y=(3/4,1/4)` |
| Poulet (chicken) | `[[0,-1],[1,-10]]` | `A^T` | 3 : `(e1,e2)`, `(e2,e1)`, mixte `x=y=(9/10,1/10)` |
| Shapley | `[[0,0,1],[1,0,0],[0,1,0]]` | `[[0,1,0],[0,0,1],[1,0,0]]` | uniforme `(1/3,1/3,1/3)` est un équilibre |
| Coordination pure | `I2` | `I2` | 3 : `(e1,e1)`, `(e2,e2)`, `(1/2,1/2)` des deux côtés |
| Point selle (somme nulle) | `[[3,1],[2,0]]` | `-A` | un seul, pur : `x=(1,0)`, `y=(0,1)` |

Chaque classique est démultiplié par permutations aléatoires de lignes et de colonnes et
transformations affines positives (les équilibres exacts se déduisent par permutation des
labels connus). Ajouter au moins 5 autres jeux de manuel dont tu calcules l'équilibre
avec P4, en les marquant `source = "textbook_computed"`.

### 7.2 Familles de jeux générés (`src/games.py`)

| id | Famille | Proportion (train) |
|---|---|---|
| 0 | Uniforme `U[0,1]` indépendant pour A et B | 30 % |
| 1 | Gaussien `N(0,1)` | 10 % |
| 2 | Somme nulle (`B = -A`) | 15 % |
| 3 | Intérêt commun (`B = A`) | 10 % |
| 4 | Covariant : `B = ρ A + sqrt(1-ρ²) N`, `ρ` dans `{-0.5, 0, 0.5, 0.9}` | 15 % |
| 5 | Gains entiers dans `{0,1,2,3}` (dégénérescences fréquentes) | 10 % |
| 6 | Coordination / dispersion avec bruit | 5 % |
| 7 | Classiques démultipliés (7.1) | 5 % |

Les familles 0 à 6 s'inspirent de la suite GAMUT, recodée en Python.

### 7.3 Découpes (seeds fixes et distinctes : train 1000+, val 2000+, test 3000+)

| Split | Tailles `(m, n)` | Jeux |
|---|---|---|
| `train` | tous les couples `2 <= m,n <= 8` (49 tailles) | 4 000 par taille |
| `val_in` | idem | 300 par taille |
| `test_in` | idem | 300 par taille |
| `val_ood` | `(9,9)`, `(10,10)`, `(7,10)`, `(10,7)` | 500 par taille |
| `test_ood` | `(11,11)`, `(12,12)`, `(15,15)`, `(20,20)`, `(8,12)`, `(12,8)`, `(5,15)`, `(15,5)` | 500 par taille |

Les jeux `*_ood` n'ont pas besoin de labels : l'exploitabilité suffit comme métrique.

### 7.4 Format et labels

Un fichier `data/<split>/m{m}_n{n}.npz` par taille, contenant :

- `A`, `B` bruts (non normalisés), `family`, `source`.
- `x_lh`, `y_lh` : équilibre canonique de Lemke-Howson (label initial 1), `ε < 1e-8`.
- Pour `m, n <= 5` : `eq_x`, `eq_y` (jusqu'à 16 équilibres, rembourrés) et `eq_count`
  issus de l'énumération complète, utiles pour la perte « meilleur équilibre » et la métrique
  « distance à l'équilibre le plus proche ».
- `meta.json` : seeds, versions, hash des fichiers.

Génération en `multiprocessing`, sauvegarde `.npz`, reprise possible après interruption.

### 7.5 Gate G2 (automatique)

- [ ] Tous les labels vérifiés par le certificat. Taux de rejet < 1 %, rapporté.
- [ ] Histogrammes : tailles, familles, taille des supports, % d'équilibres purs,
  nombre d'équilibres pour `m, n <= 5`.
- [ ] Aucune fuite : `train`, `val_*` et `test_*` n'ont aucun jeu en commun (hash des matrices).
- [ ] Hashs des jeux de test écrits dans `FROZEN.sha256`.
- [ ] Si `HUMAN_GATES=true`, s'arrêter ici.
