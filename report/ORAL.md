# ORAL.md — Support de présentation (10 minutes)

## Slide 1 — Problématique et objectifs du projet
- **Sujet** : détermination d'un équilibre de Nash en stratégies mixtes pour des jeux bimatriciels $A, B \in \mathbb{R}^{m \times n}$.
- **Certificat sans solveur** : exploitabilité $\varepsilon(x, y) = (\max_i (\tilde{A}y)_i - x^T\tilde{A}y) + (\max_j (\tilde{B}^T x)_j - y^T\tilde{B}^T x) \ge 0$ après normalisation affine dans $[0, 1]$.
- **Deux approches complémentaires** :
  - **Partie I** : résolution par optimisation (supports connus convexes vs perte sans support non convexe), NumPy pur.
  - **Partie II** : prédiction neurale directe à taille variable et généralisation hors distribution (`test_ood` jusqu'à $20 \times 20$).

## Slide 2 — Partie I : Résolution par optimisation (`P1` à `P7`)
- **Supports connus (`P1` Gauss, `P2` GD $1/L$, `P3` CGLS)** : problème aux moindres carrés convexe $\|Mz-b\|^2$ ($\nabla^2 f = 2 M^T M \succeq 0$). **`P3` (CGLS)** gagne : **97.9 %** de succès ($\varepsilon < 10^{-6}$) en **0.30 ms** médian (2 itérations).
- **Énumération (`P4`)** : exacte à **98.4 %** pour $n \le 8$ (100 % pour $n \le 6$), mais coût exponentiel $\binom{m+n}{m} - 1$ (Vandermonde).
- **Sans support (`P5`–`P7`, perte hinge² $C^1$)** : **`P7`** (GD projetée simplexe) atteint **35.1 %** $< 10^{-6}$ (**9/9** classiques) contre 5.8 % (`P6`) et 5.3 % (`P5`), car la projection atteint les faces frontières sans atténuation softmax $x_i(1-x_i) \to 0$.
- **Visuels** : `fig1_part1_convergence.png`, `fig2_part1_scaling.png`, `table1_part1_summary.md`.

## Slide 3 — Oracle Lemke–Howson et intégrité du dataset
- **Lemke–Howson (NumPy pur + règle lexicographique)** : **0 / 10 000 échecs** ($\varepsilon_{\max} = 1.665 \times 10^{-15}$), parité de Wilson vérifiée.
- **Dataset (231 400 jeux, 8 familles GAMUT)** : `train` (196k, $2..8$), `val_in` (14.7k), `val_ood` (2k), `test_in` (14.7k), `test_ood` (4k).
- **Gate G2** : `0 %` de rejet, `0` fuite inter-splits, 58 empreintes SHA-256 gelées (`FROZEN.sha256`), `test_runs.log` append-only.
- **Visuel** : `fig3_dataset_histograms.png`.

## Slide 4 — Partie II : Représentation invariante et architectures
- **12 primitives cellulaires équivariantes** : gains normalisés, regrets locaux par rapport aux meilleures réponses pures, indicateurs de meilleure réponse et composantes $\tilde{A} \pm \tilde{B}$.
- **4 architectures comparées** :
  - `MLPNashBaseline` (aplatissement rembourré $24 \times 24$, baseline non équivariante),
  - `BipartiteGNNNash` (graphe biparti, agrégations `mean + max + attention`),
  - `AxialNashTransformer` (attention axiale 2D lignes/colonnes sans encodage positionnel),
  - `AxialRefineNash` (`Axial` + 6 blocs neuronaux de raffinement différentiable).

## Slide 5 — Rôle clé de la fonction de perte (ablation Phase 4)
- **Pourquoi `supervised` échoue ($S = 0.17196$, `1.15% < 1e-2` OOD)** : non-unicité des équilibres et choix arbitraire du label canonique Lemke–Howson.
- **`hybrid` (`0.05` CE + physique)** : $S = 0.05120$ (`4.30% < 1e-2` OOD) — la supervision résiduelle tire hors des équilibres exacts.
- **`exploitability + hinge²` pure** : **$S = 0.02344$** sur `Axial` (`65.65% < 1e-2` OOD) et **$S = 0.01679$** sur `AxialRefine` (`68.75% < 1e-2` OOD, médiane `0.00000`).
- **Visuel** : `fig4_part2_validation_comparison.png`, `table2_part2_val_selection.md`.

## Slide 6 — Résultats finaux sur `test_in` et `test_ood` (3 seeds)
- **`axial_refine`** : `test_in` `0.00656 ± 0.00149` (`97.76% < 5e-2`), `test_ood` **`0.01584 ± 0.00213`** (`p95 = 0.06928`, **`87.50% < 5e-2`**).
- **`gnn`** : `test_in` `0.00652 ± 0.00081` (`80.64% < 1e-2`), `test_ood` `0.01660 ± 0.00237` (`67.33% < 1e-2`).
- **`axial`** : `test_in` `0.00794 ± 0.00074`, `test_ood` `0.02025 ± 0.00233`.
- **`mlp`** : s'effondre à `0.22576 ± 0.00493` (`3.51% < 1e-2`) sur `test_ood` (`0.27 %` en $20 \times 20$).
- **Visuels** : `fig5_part2_test_generalization.png`, `fig6_part2_family_breakdown.png`, `table3_part2_test_final.md`.

## Slide 7 — Limites observées et perspectives
- **Points forts** : médianes à `0.00000` même sur $5 \times 15$ et $15 \times 5$, généralisation validée jusqu'en $20 \times 20$ (`61.07 % < 1e-2` pour `axial_refine`).
- **Limite honnête** : la famille `zero_sum` OOD reste exigeante (`0.04689` en moyenne) car les équilibres mixtes à large support ($\sim n/2$) demandent un couplage linéaire fin en une seule passe.
- **Perspectives** : coupler la prédiction neurale (`AxialRefineNash`) comme initialisation chaude à quelques itérations de `P7` ou à un polissage linéaire `P3` sur le support prédit pour atteindre $\varepsilon < 10^{-6}$ à très faible coût.
