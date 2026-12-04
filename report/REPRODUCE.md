# REPRODUCE.md — Guide de reproductibilité complète

Toutes les expériences ont été exécutées depuis le dossier `./projet_nash/` sous Windows 11 avec Python 3.13.14 et GPU NVIDIA GeForce RTX 2060 (6 Go VRAM, CUDA 12.8).

## 1. Environnement et dépendances
```powershell
Set-Location projet_nash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

## 2. Vérification des fichiers gelés et tests unitaires
```powershell
.\.venv\Scripts\python.exe tools/check_frozen.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
- `tests/test_forbidden_imports.py` garantit l'absence d'import interdit (`scipy`, `sympy`, `cvxpy`, `nashpy`, `gambit`, `torch`, `numpy.linalg`) dans la Partie I, Lemke–Howson et la génération de données.
- `tests/test_gradients.py` vérifie l'erreur relative (`< 1e-6`) des gradients manuels contre différences finies.
- `tests/test_lemke_howson.py` valide Lemke–Howson sur les classiques, la parité de Wilson (`n <= 5`) et 10 000 jeux aléatoires (`< 1%` d'échecs).

## 3. Partie I : Solveurs P1 à P7
```powershell
.\.venv\Scripts\python.exe -u -m src.part1.benchmark --n-games 200 --workers 8
```
Produit les métriques `phase1` dans `results/results.csv` et les trajectoires de convergence dans `results/part1_convergence.npz`.

## 4. Génération du dataset et Gate G2
```powershell
.\.venv\Scripts\python.exe -u -m src.data.gen_dataset --workers 8
.\.venv\Scripts\python.exe -u -m src.data.gate_g2
.\.venv\Scripts\python.exe tools/check_frozen.py
```
- Seeds fixes : `train` (`1000+`), `val_in` (`2000+`), `val_ood` (`2900+`), `test_in` (`3000+`), `test_ood` (`3900+`).
- `gate_g2.py` vérifie `ε < 1e-8` sur tous les labels, l'absence de fuite entre splits, écrit `results/dataset_stats.json` et gèle les 57 fichiers de test dans `FROZEN.sha256`.

## 5. Partie II : Phase 4 (comparaisons & ablations) et Phase 5 (multi-seeds)
```powershell
# Phase 4 (validation uniquement : val_in, val_ood)
.\.venv\Scripts\python.exe -u -m src.run_part2_suite --suite phase4 --amp

# Phase 5 (seeds 101 et 202 complétant la seed 42)
.\.venv\Scripts\python.exe -u -m src.run_part2_suite --suite phase5 --amp
```

## 6. Phase 6 : Évaluation unique sur test_in et test_ood
```powershell
.\.venv\Scripts\python.exe -u -m src.run_phase6_test
```
Chaque checkpoint final n'est évalué **qu'une seule fois** sur `test_in` et `test_ood` ; chaque exécution est consignée de façon append-only dans `results/test_runs.log` avec l'empreinte SHA-256 du checkpoint.

## 7. Génération des figures et tableaux du rapport
```powershell
.\.venv\Scripts\python.exe -m src.make_report
```
Les sorties sont générées automatiquement dans `report/figures/`, `report/tables/` et `report/report_summary.json` à partir de `results/results.csv`, `results/dataset_stats.json` et `results/eval_test_*.json`.
