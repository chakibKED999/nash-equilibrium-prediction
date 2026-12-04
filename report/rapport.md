# Prédiction de l'équilibre de Nash en stratégies mixtes (jeux bimatriciels à 2 joueurs)

**Module** : Théorie des jeux — Master 2 Informatique Visuelle (2026/2027)  
**Référentiel des chiffres** : toutes les valeurs numériques ci-dessous sont extraites directement de [results/results.csv](../results/results.csv), [results/dataset_stats.json](../results/dataset_stats.json) et des évaluations [results/eval_test_*.json](../results/) via [src/make_report.py](../src/make_report.py).

---

## 1. Cadre mathématique et protocole d'évaluation

Soit un jeu bimatriciel à deux joueurs représenté par deux matrices de gains $A, B \in \mathbb{R}^{m \times n}$. Un couple de stratégies mixtes $(x, y) \in \Delta^m \times \Delta^n$ est un équilibre de Nash si et seulement si :
$$(A y)_i \le x^T A y \quad \forall i \in \{1,\dots,m\}, \qquad (B^T x)_j \le x^T B y \quad \forall j \in \{1,\dots,n\}.$$

### Normalisation et certificat d'exploitabilité
Les équilibres de Nash étant invariants par transformation affine positive de chaque matrice de gains, chaque jeu $(A, B)$ est normalisé indépendamment dans $[0, 1]$ avant tout entraînement ou évaluation :
$$\tilde{M} = \frac{M - \min(M)}{\max(M) - \min(M)} \quad (\text{ou } 0 \text{ si } \max(M)-\min(M) < 10^{-12}).$$

Sur un jeu normalisé, nous utilisons comme métrique principale **l'exploitabilité** $\varepsilon(x, y)$ (somme des regrets maximaux des deux joueurs), implémentée dans le module gelé [src/metrics.py](../src/metrics.py) :
$$\varepsilon(x, y) = \bigl(\max_i (\tilde{A} y)_i - x^T \tilde{A} y\bigr) + \bigl(\max_j (\tilde{B}^T x)_j - y^T \tilde{B}^T x\bigr) \ge 0.$$
Cette grandeur constitue un **certificat exact sans solveur de référence** : $\varepsilon(x, y) = 0$ si et seulement si $(x, y)$ est un équilibre de Nash. Les seuils retenus sont : $\varepsilon < 10^{-8}$ pour les labels Lemke–Howson, $\varepsilon < 10^{-6}$ pour les solveurs de la Partie I, et $\varepsilon < 10^{-2}$ (complété de $< 5\times 10^{-2}$) pour les réseaux de neurones de la Partie II.

### Intégrité expérimentale
- `src/metrics.py` et les 57 fichiers de test (`data/test_in/` et `data/test_ood/`) sont gelés par empreinte SHA-256 dans [FROZEN.sha256](../FROZEN.sha256) et vérifiés automatiquement avant chaque entraînement et chaque évaluation (`tools/check_frozen.py`).
- Tous les choix d'architecture, de perte et d'hyperparamètres ont été effectués exclusivement sur `val_in` et `val_ood` via le score de sélection :
  $$S = 0.35 \, S_{\text{val\_in}} + 0.65 \, S_{\text{val\_ood}}, \qquad S_s = 0.40\,\overline{\varepsilon}_s + 0.30\,\text{med}(\varepsilon_s) + 0.30\,p_{95}(\varepsilon_s).$$
- Chaque checkpoint final n'a été évalué **qu'une seule fois** sur `test_in` et `test_ood`, avec journalisation append-only dans [results/test_runs.log](../results/test_runs.log).

---

## 2. Partie I — Résolution par optimisation du système d'équations

### 2.1 Formulation théorique et implémentations manuelles
Toutes les routines de la Partie I sont codées en NumPy pur dans [src/manual/](../src/manual/) (élimination de Gauss avec pivot partiel, gradient conjugué CGLS, itération de puissance, projection euclidienne sur le simplexe par tri et optimiseur Adam) sans appel à `scipy`, `torch` ou `numpy.linalg` (vérifié statiquement par [tests/test_forbidden_imports.py](../tests/test_forbidden_imports.py)).

1. **À supports connus $(S_1, S_2)$ (`P1`–`P3`)** : la condition d'indifférence au support définit deux systèmes linéaires indépendants $M_y z_y = b_y$ et $M_x z_x = b_x$ de taille $(k+1)\times(k+1)$. La fonction objectif $f(z) = \|Mz - b\|_2^2$ a pour hessienne $2 M^T M \succeq 0$ : elle est **convexe**, ce qui garantit la convergence globale de la descente de gradient (`P2`, pas $1/L$ estimé par itération de puissance) et du gradient conjugué (`P3`), à une vitesse dictée par le conditionnement $\kappa(M^T M)$.
2. **Énumération complète (`P4`)** : pour un jeu $m \times n$ non dégénéré, le nombre de couples de supports de même taille vaut $\sum_{k \ge 1} \binom{m}{k}\binom{n}{k} = \binom{m+n}{m} - 1$ (identité de Vandermonde), soit 12 869 couples pour $8\times 8$, mais une croissance exponentielle en $\Theta(4^n / \sqrt{n})$ rendant l'énumération impraticable pour $n > 8$.
3. **Sans support (`P5`–`P7`)** : on minimise la perte hinge au carré de classe $C^1$ :
   $$r_i = \max\bigl(0, (\tilde{A}y)_i - x^T\tilde{A}y\bigr), \quad s_j = \max\bigl(0, (\tilde{B}^T x)_j - x^T\tilde{B}y\bigr), \quad L(x, y) = \sum_i r_i^2 + \sum_j s_j^2.$$
   On a bien $L(x, y) = 0 \Leftrightarrow (x, y)$ est un équilibre de Nash. Cependant, en raison des termes bilinéaires $x^T \tilde{A} y$ et $x^T \tilde{B} y$ et de la multiplicité des équilibres, $L$ est **non convexe**, ce qui nécessite des redémarrages aléatoires. Les gradients analytiques par rapport à $(x, y)$ et aux logits softmax $(\theta, \phi)$ ont été vérifiés par différences finies centrées avec une erreur relative $< 10^{-6}$ sur 20 jeux aléatoires (`tests/test_gradients.py`).

### 2.2 Validation sur jeux classiques et jeux de manuel
Sur les 9 jeux classiques (`src/games.py`), `P4` retrouve l'ensemble exact des équilibres listés ($\varepsilon < 10^{-6}$), et calcule les équilibres de 7 jeux de manuel supplémentaires (`source = "textbook_computed"`, $\varepsilon < 10^{-10}$, [src/part1/textbook_games.py](../src/part1/textbook_games.py)). Sans support, **`P7`** (GD projetée sur le simplexe) atteint $\varepsilon < 10^{-6}$ sur **9/9** classiques ; **`P6`** (Softmax + Adam) atteint $< 10^{-6}$ sur 7/9 jeux (plafonnant à $2.42 \times 10^{-4}$ sur le dilemme du prisonnier et $1.23 \times 10^{-4}$ sur le point selle) et **`P5`** (Softmax + GD) sur 6/9 jeux ($5.95 \times 10^{-3}$ sur le dilemme du prisonnier, $7.57 \times 10^{-3}$ sur le point selle, $3.24 \times 10^{-4}$ sur Chicken). Ce plafonnement s'explique analytiquement : lorsque l'équilibre est pur (sur un sommet du simplexe), le facteur jacobien softmax $x_i(1-x_i) \to 0$ annule le gradient près de la frontière, alors que la projection euclidienne de `P7` atteint exactement la face frontière en un nombre fini d'itérations.

### 2.3 Benchmark comparatif (`P1` à `P7`)
Évaluation sur 200 jeux aléatoires par taille pour $n \in \{2, 3, 4, 5, 6, 8, 10, 15, 20\}$ (1 800 jeux au total ; `P4` limité à $n \le 8$, soit 1 200 jeux, timeout $2\text{ s}$/jeu) :

| Méthode | Jeux | Succès (`ε < 1e-6`, %) | ε moyenne | ε médiane | ε p95 | Itér. méd. | Temps méd. (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **P1** (Gauss manuel, support connu) | 1800 | 97.2 | 5.88e-17 | 0.00e+00 | 4.47e-16 | 1 | 0.34 |
| **P2** (GD `1/L`, support connu) | 1800 | 92.2 | 6.73e-08 | 0.00e+00 | inf | 120 | 4.92 |
| **P3** (CGLS, support connu) | 1800 | **97.9** | 3.49e-14 | 0.00e+00 | 2.94e-13 | 2 | **0.30** |
| **P4** (Énumération `n <= 8`) | 1200 | **98.4** | 1.98e-17 | 0.00e+00 | 1.67e-16 | 8 | 1.83 |
| **P5** (Softmax + GD) | 1800 | 5.3 (`26.1% < 1e-2`) | 1.47e-02 | 1.34e-02 | 2.96e-02 | 9000 | 813.43 |
| **P6** (Softmax + Adam) | 1800 | 5.8 (`98.3% < 1e-2`) | **2.64e-03** | 1.87e-03 | **5.40e-03** | 9000 | 1110.87 |
| **P7** (GD projetée simplexe) | 1800 | **35.1** (`97.0% < 1e-2`) | 3.13e-03 | **2.23e-04** | 7.51e-03 | 9000 | 953.65 |

![Courbes de convergence Partie I](figures/fig1_part1_convergence.png)
![Passage à l'échelle Partie I](figures/fig2_part1_scaling.png)

**Choix retenu pour la Partie I** : à supports connus, **`P3` (CGLS)** s'impose par le meilleur taux de succès (97.9 %) et le meilleur temps médian (0.30 ms) ; pour la résolution complète exacte à petite taille ($n \le 8$), **`P4`** atteint 98.4 % (100 % jusqu'à $6\times 6$) ; enfin, comme méthode générale d'optimisation sans support à toute taille, **`P7` (descente de gradient projetée)** est retenue devant `P6` et `P5` grâce à son taux de succès à $\varepsilon < 10^{-6}$ six fois supérieur (35.1 % contre 5.8 % et 5.3 %).

---

## 3. Jeu de données et oracle Lemke–Howson

L'oracle [src/lemke_howson.py](../src/lemke_howson.py) (tableaux en NumPy pur, décalage strictement positif $+1$ après normalisation et règle lexicographique sur la matrice inverse de base) obtient **0 échec sur 10 000 jeux aléatoires** de taille $2..8$ ($\varepsilon_{\max} = 1.665 \times 10^{-15}$) et respecte la parité impaire de Wilson sur les jeux non dégénérés $n \le 5$.

Le dataset généré ([src/data/gen_dataset.py](../src/data/gen_dataset.py)) couvre 8 familles inspirées de GAMUT (uniforme 30 %, gaussienne 10 %, somme nulle 15 %, intérêt commun 10 %, covariante 15 %, entiers $\{0,1,2,3\}$ 10 %, coordination/dispersion bruitée 5 %, classiques démultipliés 5 %) :
- `train` (`196 000` jeux, $2 \le m,n \le 8$), `val_in` (`14 700`), `test_in` (`14 700`) — tous étiquetés par Lemke–Howson (taux de rejet `0.0 %`, $\varepsilon_{\max} = 2.65 \times 10^{-14}$), plus énumération complète jusqu'à 16 équilibres pour $m,n \le 5$ ;
- `val_ood` (`2 000` jeux : `9x9, 10x10, 7x10, 10x7`) et `test_ood` (`4 000` jeux : `11x11, 12x12, 15x15, 20x20, 8x12, 12x8, 5x15, 15x5`).
- Gate G2 validée : `0` collision inter-splits et `61.46 %` d'équilibres purs (`138 538 / 225 400`).

![Histogrammes du dataset](figures/fig3_dataset_histograms.png)

---

## 4. Partie II — Prédiction directe par réseau de neurones

### 4.1 Représentation à taille variable et architectures comparées
Pour respecter l'invariance affine, chaque matrice est normalisée dans $[0, 1]$, puis encodée en 12 primitives géométriques par cellule $(i, j)$ (`extract_cell_features` dans [src/models/common.py](../src/models/common.py)) : gains normalisés $\tilde{A}_{ij}, \tilde{B}_{ij}$, regrets locaux $\tilde{A}_{ij} - \max_{i'} \tilde{A}_{i'j}$ et $\tilde{B}_{ij} - \max_{j'} \tilde{B}_{ij'}$, écarts à la moyenne ligne/colonne, indicateurs de meilleure réponse pure et composantes coopération/conflit ($\tilde{A} \pm \tilde{B}$).

Quatre architectures sont comparées sur GPU RTX 2060 (lotage dynamique par `batch_cells = 16384` en `--amp` `fp16` avec calculs softmax/gradients en `fp32`) :
1. **`MLPNashBaseline`** ([mlp.py](../src/models/mlp.py)) : baseline non équivariante aplatissant $(\tilde{A}, \tilde{B})$ rembourrées jusqu'à $24 \times 24$ (entraînée avec augmentation par permutations aléatoires).
2. **`BipartiteGNNNash`** ([gnn.py](../src/models/gnn.py)) : réseau sur graphe biparti (6 couches de passage de messages entre nœuds lignes et nœuds colonnes, agrégations `mean + max + attention` invariantes à la taille).
3. **`AxialNashTransformer`** ([axial.py](../src/models/axial.py)) : Transformer 2D à attention axiale alternant attention multi-têtes sur les lignes et sur les colonnes sans encodage positionnel (strictement équivariant aux permutations de lignes et de colonnes et invariant au rembourrage).
4. **`AxialRefineNash`** ([axial_refine.py](../src/models/axial_refine.py)) : backbone `AxialNashTransformer` suivi de $K = 6$ blocs neuronaux itératifs de raffinement différentiable combinant le signal de gradient hinge² et des MLP partagés conditionnés par les regrets courants (sans résolution de système linéaire).

### 4.2 Étude de la fonction de perte et sélection sur validation
L'ablation sur `AxialNashTransformer` (12 époques, seed 42) démontre le rôle critique de la fonction de perte face à la non-unicité des équilibres :

| Expérience | Perte | Score `S` | `val_in` (moy. / méd. / p95) | `val_ood` (moy. / méd. / p95) | `val_ood < 1e-2` |
|---|---|---:|---:|---:|---:|
| `p4_ablation_axial_sup` | `supervised` (CE seule) | 0.17196 | 0.07462 / 0.04372 / 0.24710 | 0.15370 / 0.14003 / 0.32673 | 1.15 % |
| `p4_axial_hybrid` | `hybrid` (`0.05` CE + phys.) | 0.05120 | 0.01839 / 0.01263 / 0.05612 | 0.05055 / 0.04633 / 0.09863 | 4.30 % |
| `p4_ablation_axial_expl` | `exploitability` + `hinge²` | **0.02344** | **0.00774 / 0.00000 / 0.04417** | **0.01677 / 0.00000 / 0.06849** | **65.65 %** |

Une supervision directe par entropie croisée pénalise des équilibres valides alternatifs et pousse vers des moyennes hors équilibre. L'optimisation directe du certificat différentiable `exploitability + hinge²` abaisse `S` d'un facteur `7.3x` par rapport au supervisé pur et porte la médiane à `0.00000` y compris sur les tailles non vues.

Sur validation multi-seeds (3 seeds `42, 101, 202`), le tuning retient `n_refine = 6, lr = 5e-4, 12 époques` pour **`AxialRefineNash`** (plus précis `S = 0.01679` vs `0.01694` pour `n_refine = 10` et près de 2× plus rapide) : `axial_refine` obtient **`S = 0.0195 ± 0.0029`**, devant `gnn` (`0.0201 ± 0.0017`), `axial` (`0.0238 ± 0.0018`) et `mlp` (`0.2033 ± 0.0021`).

![Comparaison validation et ablations](figures/fig4_part2_validation_comparison.png)

### 4.3 Résultats finaux sur `test_in` et `test_ood` (3 seeds)

| Modèle | Split | ε moyenne (± std) | ε médiane (± std) | ε p95 (± std) | `< 1e-2` (%) | `< 5e-2` (%) | Dist. éq. (`m,n<=5`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`axial_refine`** | `test_in` | 0.00656 ± 0.00149 | 0.00000 ± 0.00000 | **0.03460 ± 0.00699** | 79.17 ± 2.76 | **97.76 ± 0.97** | 0.0539 ± 0.0107 |
| **`axial_refine`** | `test_ood` | **0.01584 ± 0.00213** | 0.00001 ± 0.00002 | **0.06928 ± 0.00758** | 66.64 ± 1.60 | **87.50 ± 3.38** | — |
| **`gnn`** | `test_in` | **0.00652 ± 0.00081** | 0.00000 ± 0.00000 | 0.03769 ± 0.00443 | **80.64 ± 1.45** | 97.55 ± 0.92 | 0.0584 ± 0.0051 |
| **`gnn`** | `test_ood` | 0.01660 ± 0.00237 | **0.00000 ± 0.00000** | 0.07454 ± 0.00889 | **67.33 ± 1.55** | 85.41 ± 3.02 | — |
| **`axial`** | `test_in` | 0.00794 ± 0.00074 | 0.00000 ± 0.00000 | 0.04447 ± 0.00287 | 77.77 ± 1.58 | 96.19 ± 0.53 | **0.0529 ± 0.0020** |
| **`axial`** | `test_ood` | 0.02025 ± 0.00233 | 0.00001 ± 0.00001 | 0.08383 ± 0.00319 | 62.88 ± 4.15 | 81.18 ± 2.14 | — |
| **`mlp`** | `test_in` | 0.09007 ± 0.00089 | 0.06761 ± 0.00155 | 0.26468 ± 0.00059 | 29.01 ± 0.34 | 44.16 ± 0.37 | 0.3702 ± 0.0011 |
| **`mlp`** | `test_ood` | 0.22576 ± 0.00493 | 0.22495 ± 0.00523 | 0.40973 ± 0.00347 | 3.51 ± 0.29 | 7.05 ± 0.69 | — |

![Généralisation Test OOD par taille](figures/fig5_part2_test_generalization.png)
![Analyse par famille sur Test OOD](figures/fig6_part2_family_breakdown.png)

### 4.4 Analyse critique : généralisation OOD par taille et par famille
1. **Généralisation aux tailles jamais vues (`table4_part2_test_by_size.md`)** : alors que `mlp` s'effondre hors distribution (`0.22576` en moyenne, `0.27 % < 1e-2` en $20 \times 20$), `axial_refine` et `gnn` généralisent jusqu'à **$20 \times 20$** (2.5× la dimension maximale vue à l'entraînement) avec respectivement `0.02367` et `0.02588` en moyenne (`61.07 %` et `62.53 % < 1e-2`), et atteignent `0.01156` (`69.80 % < 1e-2`, médiane `0.00000`) sur $5 \times 15$.
2. **Analyse par famille (`table5_part2_test_by_family.md`)** : sur `test_ood`, les modèles équivariants résolvent quasi exactement `integer_0_3` (`99.12 % < 1e-2` pour `gnn`, `97.54 %` pour `axial_refine`), `common_interest` (`99.58 %` pour `axial`, `96.35 %` pour `axial_refine`), `classical_aug` (`87.15 %` pour `axial_refine`) et `coord_disp_noise` (`84.60 %` pour `axial`). En revanche, la famille **`zero_sum`** reste nettement plus difficile en grande dimension OOD (`0.04689` en moyenne et `0.22 % < 1e-2` pour `axial_refine`, contre `0.05521` pour `gnn` et `0.06104` pour `axial`). Cela reflète une réalité structurelle : un grand jeu aléatoire à somme nulle possède génériquement un unique équilibre mixte à grand support ($\sim n/2$ stratégies actives) nécessitant un équilibrage précis des gains en une seule passe avant, domaine où les $K=6$ couches de raffinement d'`AxialRefineNash` apportent tout de même un gain mesurable sur l'exploitabilité moyenne et le `p95` OOD (`0.06928` vs `0.07454` `gnn` et `0.08383` `axial`).

---

## 5. Conclusion et reproductibilité
Ce projet valide la complémentarité des deux approches : en Partie I, la résolution linéaire par gradient conjugué (`P3`, 97.9 % / 0.30 ms) sur supports connus et l'énumération (`P4`, 98.4 % pour $n \le 8$) fournissent des solutions exactes, tandis que la descente projetée sur le simplexe (`P7`, 35.1 % `< 1e-6`, 97.0 % `< 1e-2`) évite le blocage aux frontières des paramétrages softmax. En Partie II, la combinaison d'une représentation équivariante (`AxialRefineNash` / `BipartiteGNNNash`) et d'une perte physique auto-certifiante (`exploitability + hinge²`) permet une généralisation hors distribution robuste jusqu'en $20 \times 20$ en un passage avant GPU. L'ensemble des commandes de reproduction figure dans [REPRODUCE.md](REPRODUCE.md).
