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

## D4.1 — Choix de la fonction de perte pour la Partie II (`exploitability` + `hinge²`)
- **Options testées sur `AxialNashTransformer` (seed 42, 12 époques)** :
  1. `supervised` (entropie croisée sur meilleur équilibre / label LH) : `S = 0.171964`.
  2. `hybrid` (`exploitability` + `hinge²` + `0.05 * sup_ce`) : `S = 0.051204`.
  3. `exploitability` pure (`eps + 2*(r1² + r2²) + 0.5 * mean_hinge²`) : **`S = 0.023436`** (`val_in` médiane `0.0000`, `val_ood` médiane `0.0000`).
- **Décision** : Adopter `loss_mode = "exploitability"` pour les architectures finales et la Phase 5 multi-seeds.
- **Justification** : La non-unicité des équilibres (38.5 % de jeux non purs et jusqu'à 16+ équilibres) fait qu'une perte supervisée contre un label Lemke–Howson arbitraire induit des gradients contradictoires (moyennage hors équilibre) et dégrade la généralisation OOD. La perte auto-certifiante combinant exploitabilité (gradient fort loin de l'équilibre) et hinge² normalisé par la taille (régularité $C^1$ près de $\varepsilon=0$) est invariante aux permutations et à la taille.
- **Preuve** : `results/results.csv` (`p4_ablation_axial_sup`, `p4_axial_hybrid`, `p4_ablation_axial_expl`).

## D4.2 — Sélection d'architecture et d'hyperparamètres pour la Phase 5 multi-seeds
- **Comparaison `n_refine=6` vs `n_refine=10`** :
  - `p4_ablation_refine_expl` (`n_refine=6`, `lr=5e-4`, 12 époques) : `S = 0.016790`, `775.6 s`, `68.75% < 1e-2` sur `val_ood`.
  - `p4_refine_k10` (`n_refine=10`, `lr=4e-4`, 16 époques) : `S = 0.016944`, `1463.1 s`.
- **Décision** : Retenir `n_refine=6, lr=5e-4, epochs=12` pour `AxialRefineNash`, et entraîner 3 seeds (`42, 101, 202`) pour chacune des 4 architectures (`mlp`, `gnn`, `axial`, `axial_refine`) sous la perte `exploitability` avant l'évaluation finale unique sur le test (Phase 6).
- **Preuve** : `report/tables/table2_part2_val_selection.md`, `report/figures/fig4_part2_validation_comparison.png`.


