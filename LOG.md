# LOG.md — Journal des expériences et décisions

## 2026-12-04 — Phase 0 : Mise en place
- Création du dépôt `./projet_nash/` selon la section 4 de `index.md`.
- Création de l'environnement virtuel `.venv` avec PyTorch `2.11.0+cu128` et vérification CUDA sur GPU `NVIDIA GeForce RTX 2060` (`torch.cuda.is_available() == True`).
- Implémentation et tests de `src/metrics.py` (normalisation affine, regrets, exploitabilité NumPy et PyTorch avec masques, agrégats par taille et famille).
- Gel de `src/metrics.py` dans `FROZEN.sha256` via `tools/check_frozen.py`.
- Implémentation et validation de `src/games.py` : 9 jeux classiques vérifiés à `ε < 1e-12` et générateurs GAMUT-inspirés (familles 0 à 7).

## 2026-12-04 — Phase 1 : Solveurs Partie I (P1–P7) et Gate G1
- `tests/test_gradients.py` : erreur relative `< 1e-6` vérifiée sur 20 jeux aléatoires contre différences finies centrées.
- `tests/test_part1.py` :
  - `P4` retrouve l'ensemble exact des équilibres listés sur les 9 jeux classiques (`ε < 1e-6`) et calcule les équilibres de 7 jeux de manuel supplémentaires (`source = "textbook_computed"`, `ε < 1e-10`).
  - Sur les jeux classiques, `P7` (GD projetée sur le simplexe) atteint `ε < 1e-6` sur **9/9** jeux classiques ; `P6` (Softmax + Adam) atteint `< 1e-6` sur **7/9** jeux (plafonne à `2.42e-4` sur `prisoners_dilemma` et `1.23e-4` sur `saddle_point`) et `P5` (Softmax + GD) sur **6/9** jeux (plafonne à `5.95e-3` sur `prisoners_dilemma`, `7.57e-3` sur `saddle_point`, `3.24e-4` sur `chicken`) à cause de l'atténuation du jacobien softmax `x*(1-x)` aux frontières du simplexe.
- `tests/test_forbidden_imports.py` : aucune bibliothèque interdite (`scipy`, `sympy`, `cvxpy`, `nashpy`, `gambit`, `torch`, `numpy.linalg`) détectée dans la Partie I ni Lemke–Howson.
- Benchmark `src/part1/benchmark.py` (`n ∈ {2,3,4,5,6,8,10,15,20}`, 200 jeux/taille, `n_restarts=6`, `max_iter=1500`, `P4` limité à `n <= 8` et `2s`/jeu) :
  - `P1` (Gauss manuel) : 97.2% de succès (`ε < 1e-6`), médiane `0.0`, temps médian `0.34 ms`.
  - `P2` (GD `||Mz-b||²`, pas `1/L`) : 92.2% de succès, médiane `0.0`, temps médian `4.92 ms` (ralentit à `51.0 ms` et 73.0% en `20x20`).
  - `P3` (CGLS) : **97.9%** de succès, médiane `0.0`, **2 itérations médianes**, temps médian **`0.30 ms`**.
  - `P4` (énumération `n <= 8`, 1 200 jeux) : **98.4%** de succès (`100%` pour `n <= 6`, `90.5%` à `8x8`), temps médian `1.83 ms`, coût exponentiel.
  - `P5` (Softmax + GD) : 5.3% à `< 1e-6` (`26.1% < 1e-2`, `99.4% < 5e-2`), médiane `1.34e-2`, temps médian `813.4 ms`.
  - `P6` (Softmax + Adam) : 5.8% à `< 1e-6` (`98.3% < 1e-2`, `99.7% < 5e-2`), médiane `1.87e-3`, p95 `5.40e-3`, temps médian `1110.9 ms`.
  - `P7` (GD projetée simplexe) : **35.1%** à `< 1e-6` (`97.0% < 1e-2`, `99.2% < 5e-2`), médiane **`2.23e-4`**, temps médian `953.7 ms`.
- Génération de `report/tables/table1_part1_summary.{csv,md}` et `report/figures/fig1_part1_convergence.png`, `fig2_part1_scaling.png`.

## 2026-12-04 — Phase 1b & Phase 2 : Lemke–Howson, Dataset et Gate G2
- `tests/test_lemke_howson.py` : 3/3 passés en 3.02 s (jeux classiques, nombre impair d'équilibres de Wilson pour `n <= 5`, et `0/10 000` échecs sur jeux aléatoires avec règle lexicographique sans repli de perturbation, `ε_max = 1.665e-15`).
- Génération du dataset (`src/data/gen_dataset.py --workers 8`) :
  - `train` : 196 000 jeux (49 tailles `2..8`, 4 000/taille, seeds `1000+`), 0 rejet.
  - `val_in` : 14 700 jeux (49 tailles `2..8`, 300/taille, seeds `2000+`), 0 rejet.
  - `val_ood` : 2 000 jeux (`9x9, 10x10, 7x10, 10x7`, 500/taille, seeds `2900+`).
  - `test_in` : 14 700 jeux (49 tailles `2..8`, 300/taille, seeds `3000+`), 0 rejet.
  - `test_ood` : 4 000 jeux (`11x11, 12x12, 15x15, 20x20, 8x12, 12x8, 5x15, 15x5`, 500/taille, seeds `3900+`).
- Vérification Gate G2 (`src/data/gate_g2.py`) :
  - `label_failures = 0` sur 225 400 jeux étiquetés (`max_label_eps = 2.65e-14 < 1e-8`), taux de rejet `0.0 %`.
  - `leakage_collisions = 0` entre tous les splits (vérification de signature normalisée + brute).
  - Équilibres purs : `61.46 %` (`138 538 / 225 400`).
  - 57 fichiers de test + `src/metrics.py` = 58 empreintes SHA-256 gelées dans `FROZEN.sha256`.
  - Histogrammes générés dans `report/figures/fig3_dataset_histograms.png`.

## 2026-12-04 — Phase 4 : Comparaison des 4 architectures (loss `hybrid`, seed 42, 12 époques)
- `p4_mlp_hybrid` (`mlp`, `--amp`, 86.2 s) : **`S = 0.219716`** — `val_in` (mean `0.1114`, med `0.1038`, p95 `0.2567`), `val_ood` (mean `0.2197`, med `0.2097`, p95 `0.3500`).
- `p4_axial_hybrid` (`axial`, `--amp`, 401.5 s) : **`S = 0.051204`** (ép. 10) — `val_in` (mean `0.0184`, med `0.0126`, p95 `0.0561`), `val_ood` (mean `0.0506`, med `0.0463`, p95 `0.0986`).
- `p4_gnn_hybrid` (`gnn`, `--amp`, 467.8 s) : **`S = 0.050973`** (ép. 9) — `val_in` (mean `0.0178`, med `0.0110`, p95 `0.0588`), `val_ood` (mean `0.0487`, med `0.0436`, p95 `0.1024`).
- `p4_axial_refine_hybrid` (`axial_refine`, `fp32`, ~680 s) : **`S = 0.046277`** (ép. 10) — `val_in` (mean `0.0153`, med `0.0087`, p95 `0.0557`), `val_ood` (mean `0.0428`, med `0.0375`, p95 `0.0972`).
- Observation : toutes les architectures équivariantes à taille variable surclassent la baseline `mlp` d'un facteur `> 4x`, et l'ajout de `6` couches de raffinement différentiable (`axial_refine`) améliore encore `val_in` et `val_ood`.

## 2026-12-04 — Phase 4 : Ablation de la fonction de perte (`AxialNashTransformer`, seed 42, 12 époques)
- `p4_ablation_axial_sup` (`supervised` CE seul, 385.5 s) : **`S = 0.171964`** (ép. 2) — `val_in` (mean `0.0746`, med `0.0437`, p95 `0.2471`), `val_ood` (mean `0.1537`, med `0.1400`, p95 `0.3267`).
- `p4_axial_hybrid` (`hybrid`, `sup_weight=0.05`, 401.5 s) : **`S = 0.051204`** (ép. 10) — `val_in` (mean `0.0184`, med `0.0126`, p95 `0.0561`), `val_ood` (mean `0.0506`, med `0.0463`, p95 `0.0986`).
- `p4_ablation_axial_expl` (`exploitability` + `hinge²` pure sans labels, 411.6 s) : **`S = 0.023436`** (ép. 12) — `val_in` (mean `0.0077`, med `0.0000`, p95 `0.0442`), `val_ood` (mean `0.0168`, med `0.0000`, p95 `0.0685`).
- Découverte majeure : la perte `exploitability` pure réduit `S` d'un facteur `2.2x` par rapport à `hybrid` et `7.3x` par rapport à `supervised`, en portant la médiane à `0.0000` sur `val_in` comme sur `val_ood` (non-unicité des équilibres et biais du label canonique éliminés).
- `p4_ablation_refine_expl` (`axial_refine`, `exploitability`, `--amp`, 775.6 s) : **`S = 0.016790`** (ép. 12) — `val_in` (mean `0.0054`, med `0.0000`, p95 `0.0290`), `val_ood` (mean `0.0117`, med `0.0000`, p95 `0.0511`).
- `p4_mlp_expl` (`mlp`, `exploitability`, `--amp`, 79.3 s) : **`S = 0.200986`** (ép. 12) — `val_in` (mean `0.0893`, med `0.0643`, p95 `0.2667`), `val_ood` (mean `0.1811`, med `0.1794`, p95 `0.3675`).
- `p4_gnn_expl` (`gnn`, `exploitability`, `--amp`, 463.8 s) : **`S = 0.022079`** (ép. 12) — `val_in` (mean `0.0074`, med `0.0000`, p95 `0.0420`), `val_ood` (mean `0.0154`, med `0.0000`, p95 `0.0647`).
- `p4_refine_k10` (`axial_refine`, `n_refine=10`, `lr=4e-4`, 16 époques, `--amp`, 1463.1 s) : **`S = 0.016944`** (ép. 16) — `val_in` (mean `0.0056`, med `0.0000`, p95 `0.0275`), `val_ood` (mean `0.0126`, med `0.0001`, p95 `0.0512`).
- Synthèse Phase 4 sur validation (`table2_part2_val_selection.md`) : la configuration `AxialRefineNash` (`n_refine=6, lr=5e-4, loss=exploitability`) obtient le meilleur score **`S = 0.016790`** en étant `1.9x` plus rapide que `n_refine=10`.

## 2026-12-04 — Phase 5 : Entraînements multi-seeds (perte `exploitability`, 12 époques, `--amp`)
- `mlp` (seeds `42, 101, 202`) : `S = 0.200986`, `0.205176`, `0.203849` (moyenne `0.2033 ± 0.0021`).
- `axial` (seeds `42, 101, 202`) : `S = 0.023436`, `0.022104`, `0.025737` (moyenne `0.0238 ± 0.0018`).
- `gnn` (seeds `42, 101, 202`) : `S = 0.022079`, `0.019375`, `0.018975` (moyenne `0.0201 ± 0.0017`).
- `axial_refine` (seeds `42, 101, 202`) : `S = 0.016790`, `0.022517`, `0.019206` (moyenne `0.0195 ± 0.0029`).
- Classement final sur la validation (`val_in` + `val_ood`, 3 seeds) : `axial_refine` (`0.0195 ± 0.0029`) > `gnn` (`0.0201 ± 0.0017`) > `axial` (`0.0238 ± 0.0018`) >> `mlp` (`0.2033 ± 0.0021`).

## 2026-12-04 — Phase 6 : Évaluation unique sur test_in / test_ood et Rapport final
- Exécution unique (`src/run_phase6_test.py`) des 12 checkpoints finaux (4 architectures × 3 seeds `42, 101, 202`), journalisée dans `results/test_runs.log` (24 entrées avec SHA-256) :
  - `axial_refine` : `test_in` `0.00656 ± 0.00149` (`79.17% < 1e-2`, `97.76% < 5e-2`), `test_ood` **`0.01584 ± 0.00213`** (`p95 = 0.06928 ± 0.00758`, `66.64% < 1e-2`, `87.50% < 5e-2`).
  - `gnn` : `test_in` **`0.00652 ± 0.00081`** (`80.64% < 1e-2`, `97.55% < 5e-2`), `test_ood` `0.01660 ± 0.00237` (`p95 = 0.07454 ± 0.00889`, `67.33% < 1e-2`, `85.41% < 5e-2`).
  - `axial` : `test_in` `0.00794 ± 0.00074` (`77.77% < 1e-2`), `test_ood` `0.02025 ± 0.00233` (`p95 = 0.08383 ± 0.00319`, `62.88% < 1e-2`).
  - `mlp` : `test_in` `0.09007 ± 0.00089` (`29.01% < 1e-2`), `test_ood` `0.22576 ± 0.00493` (`3.51% < 1e-2`).
- Génération finale via `src/make_report.py` : 6 figures (`fig1` à `fig6`), 5 tableaux (`table1` à `table5`), rédaction de `report/rapport.md`, `report/REPRODUCE.md` et `report/ORAL.md`.









