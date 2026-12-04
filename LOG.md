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
