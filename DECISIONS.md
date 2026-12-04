# DECISIONS.md — Registre des choix techniques

## D0.1 — Environnement matériel et précision numérique
- **Contexte** : GPU RTX 2060 (6 Go VRAM, architecture Turing SM 7.5).
- **Décision** : PyTorch `2.11.0+cu128` en Python 3.13. Entraînement en `fp32` par défaut (ou `fp16` avec `torch.amp.autocast` + `GradScaler`, jamais `bf16`), avec regroupement par taille et budget `batch_cells` auto-réductible en cas d'OOM.
- **Justification** : La RTX 2060 ne supporte pas nativement `bf16` ; les calculs de softmax d'attention et de gradient hinge² restent en `fp32` pour préserver la précision de l'exploitabilité.

## D0.2 — Intégrité des bibliothèques (Section 2.2)
- **Décision** : Aucun solveur externe (`scipy`, `sympy`, `cvxpy`, `nashpy`, `gambit`) ni `numpy.linalg` dans `src/manual/`, `src/part1/`, `src/support_enum.py`, `src/lemke_howson.py`, `src/games.py` et `src/data/`. Un test statique AST (`tests/test_forbidden_imports.py`) vérifie ce périmètre.
- **Note** : `src/metrics.py` importe `torch` de manière paresseuse uniquement dans `*_torch` afin que la Partie I n'importe jamais `torch`.

## D0.3 — Définition figée du score de sélection `S` (Section 8.5)
- **Contexte** : `index.md` s'arrêtant à la section 7.5, le score `S` référencé en section 1 (section 8.5) est défini et figé **avant** tout entraînement de la Partie II :
  $$S = 0.35 \, S_{\text{val\_in}} + 0.65 \, S_{\text{val\_ood}}$$
  où pour chaque split $s \in \{\text{val\_in}, \text{val\_ood}\}$ :
  $$S_s = 0.40 \, \overline{\varepsilon}_s + 0.30 \, \text{median}(\varepsilon_s) + 0.30 \, p_{95}(\varepsilon_s)$$
- **Justification** : Combine moyenne, médiane et 95e centile (conformément à la section 2.4) et accorde un poids majoritaire (65 %) à la généralisation vers les tailles non vues (`val_ood`).

## D1.1 — Choix de la méthode finale de la Partie I et justifications théoriques
- **Justification mathématique** :
  1. **Convexité à supports connus (P1–P3)** : Pour un couple $(S_1, S_2)$ fixé, $f(z) = \|M z - b\|_2^2$ a pour hessienne $2 M^T M \succeq 0$, donc le problème est **convexe** et toute descente converge vers l'optimum global à une vitesse gouvernée par $\kappa(M^T M)$.
  2. **Équivalence $L = 0 \Leftrightarrow$ Nash et non-convexité sans support (P5–P7)** : $L(x, y) = \sum_i r_i^2 + \sum_j s_j^2 \ge 0$ s'annule ssi tous les regrets $r_i, s_j$ sont nuls, ce qui équivaut exactement à la condition d'équilibre de Nash. Toutefois $L(x, y)$ est **non convexe** (produits bilinéaires couplés $x^T A y$ et $x^T B y$, multiples équilibres et points selles), d'où la nécessité de redémarrages aléatoires.
  3. **Coût exponentiel de l'énumération (P4)** : Par l'identité de Vandermonde, le nombre de couples de supports de même taille vaut $\sum_{k \ge 1} \binom{m}{k}\binom{n}{k} = \binom{m+n}{m} - 1 \sim \frac{4^n}{\sqrt{\pi n}}$ (12 869 couples en $8\times 8$, $1.38 \times 10^{11}$ en $20\times 20$).
- **Choix retenu (critère : taux de succès puis temps médian)** :
  - **Supports connus** : **`P3` (CGLS)** — 97.9% de succès, temps médian `0.30 ms` (devant `P1` 97.2% / `0.34 ms` et `P2` 92.2% / `4.92 ms`).
  - **Méthode exacte complète (`n <= 8`)** : **`P4` (énumération + `P1`/`P3`)** — 98.4% de succès (`100%` pour `n <= 6`), temps médian `1.83 ms`.
  - **Méthode d'optimisation générale sans support (toutes tailles)** : **`P7` (GD projetée sur le simplexe)** — **35.1%** de succès à `ε < 1e-6` (contre 5.8% pour `P6` et 5.3% pour `P5`) et temps médian `953.7 ms` (contre `1110.9 ms` pour `P6`), car la projection euclidienne atteint exactement les faces frontières du simplexe sans blocage du facteur softmax $x_i(1-x_i) \to 0$. (`P6` reste pertinent si l'on tolère `ε < 1e-2` : 98.3% sous `1e-2`, p95 `5.40e-3`).
- **Preuve** : `results/results.csv` (`part1_*`), `report/tables/table1_part1_summary.md`, `report/figures/fig1_part1_convergence.png`, `report/figures/fig2_part1_scaling.png`.
