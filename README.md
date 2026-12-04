# Prédiction de l'équilibre de Nash en stratégies mixtes (jeux à 2 joueurs)

Projet TP du module **Théorie des jeux** — Master 2 Informatique Visuelle (2026/2027).

Ce projet aborde la détermination d'équilibres de Nash en stratégies mixtes pour des jeux bimatriciels $(A, B) \in \mathbb{R}^{m \times n}$ selon deux approches complémentaires :
1. **Partie I (Optimisation numérique en NumPy pur)** : résolution du système d'indifférence au support (`P1`–`P4`) et minimisation sans support de la perte $C^1$ hinge² (`P5`–`P7`) avec routines d'algèbre linéaire écrites à la main ([`src/manual/`](src/manual/)).
2. **Partie II (Apprentissage profond à taille variable en PyTorch)** : prédiction directe d'équilibres sans résolution explicite du système, avec architectures équivariantes aux permutations (`BipartiteGNNNash`, `AxialNashTransformer`, `AxialRefineNash`), perte auto-certifiante et évaluation hors distribution jusqu'aux tailles $20 \times 20$ et $5 \times 15$.

---

## Résultats principaux

### Partie I — Solveurs par optimisation (`n ∈ {2,3,4,5,6,8,10,15,20}`, 1 800 jeux)

| Méthode | Rôle | Succès (`ε < 1e-6`) | ε médiane | Temps médian |
|---|---|---:|---:|---:|
| `P3` (`CGLS`) | Supports connus (moindre carré convexe) | **97.9 %** | `0.00e+00` | **0.30 ms** |
| `P1` (Gauss manuel) | Supports connus (référence linéaire) | 97.2 % | `0.00e+00` | 0.34 ms |
| `P2` (GD pas `1/L`) | Supports connus (descente de gradient) | 92.2 % | `0.00e+00` | 4.92 ms |
| `P4` (Énumération, `n <= 8`) | Résolution complète exacte (1 200 jeux) | **98.4 %** | `0.00e+00` | 1.83 ms |
| `P7` (GD projetée simplexe) | Optimisation générale sans support | **35.1 %** (`97.0 % < 1e-2`) | `2.23e-04` | 953.65 ms |
| `P6` (Softmax + Adam) | Optimisation générale sans support | 5.8 % (`98.3 % < 1e-2`) | `1.87e-03` | 1110.87 ms |
| `P5` (Softmax + GD) | Optimisation générale sans support | 5.3 % (`26.1 % < 1e-2`) | `1.34e-02` | 813.43 ms |

### Partie II — Évaluation finale sur `test_in` (14 700 jeux) et `test_ood` (4 000 jeux), 3 seeds

| Architecture | Split | ε moyenne (± std) | ε médiane (± std) | ε p95 (± std) | `< 1e-2` (%) | `< 5e-2` (%) |
|---|---|---:|---:|---:|---:|---:|
| **`AxialRefineNash`** | `test_in` | 0.00656 ± 0.00149 | 0.00000 ± 0.00000 | **0.03460 ± 0.00699** | 79.17 ± 2.76 | **97.76 ± 0.97** |
| **`AxialRefineNash`** | `test_ood` | **0.01584 ± 0.00213** | 0.00001 ± 0.00002 | **0.06928 ± 0.00758** | 66.64 ± 1.60 | **87.50 ± 3.38** |
| **`BipartiteGNNNash`** | `test_in` | **0.00652 ± 0.00081** | 0.00000 ± 0.00000 | 0.03769 ± 0.00443 | **80.64 ± 1.45** | 97.55 ± 0.92 |
| **`BipartiteGNNNash`** | `test_ood` | 0.01660 ± 0.00237 | **0.00000 ± 0.00000** | 0.07454 ± 0.00889 | **67.33 ± 1.55** | 85.41 ± 3.02 |
| **`AxialNashTransformer`** | `test_in` | 0.00794 ± 0.00074 | 0.00000 ± 0.00000 | 0.04447 ± 0.00287 | 77.77 ± 1.58 | 96.19 ± 0.53 |
| **`AxialNashTransformer`** | `test_ood` | 0.02025 ± 0.00233 | 0.00001 ± 0.00001 | 0.08383 ± 0.00319 | 62.88 ± 4.15 | 81.18 ± 2.14 |
| **`MLPNashBaseline`** | `test_in` | 0.09007 ± 0.00089 | 0.06761 ± 0.00155 | 0.26468 ± 0.00059 | 29.01 ± 0.34 | 44.16 ± 0.37 |
| **`MLPNashBaseline`** | `test_ood` | 0.22576 ± 0.00493 | 0.22495 ± 0.00523 | 0.40973 ± 0.00347 | 3.51 ± 0.29 | 7.05 ± 0.69 |

---

## Structure du dépôt

```text
projet_nash/
├── index.md                # Cahier des charges source
├── STATUS.md               # État d'avancement des phases
├── LOG.md                  # Journal horodaté des expériences
├── DECISIONS.md            # Choix techniques et justifications
├── FROZEN.sha256           # Empreintes de src/metrics.py et des splits de test
├── requirements.txt        # Dépendances figées (Python 3.13, PyTorch CUDA)
├── tools/check_frozen.py   # Contrôle d'intégrité SHA-256
├── src/
│   ├── metrics.py          # Normalisation [0,1], regrets et exploitabilité (gelé)
│   ├── games.py            # 9 jeux classiques + 8 familles GAMUT-inspirées
│   ├── manual/             # gauss.py, cg.py, simplex_proj.py, adam.py (NumPy pur)
│   ├── lemke_howson.py     # Oracle Lemke-Howson lexicographique (0/10 000 échecs)
│   ├── support_enum.py     # Énumération complète de supports
│   ├── part1/              # Solveurs P1..P7, jeux de manuel et benchmark
│   ├── data/               # Générateur multiprocessing et vérification Gate G2
│   ├── models/             # mlp.py, gnn.py, axial.py, axial_refine.py
│   ├── train.py            # Entraînement GPU (RTX 2060, fp32 / fp16 AMP)
│   ├── eval.py             # Évaluation validation et test unique journalisé
│   ├── run_part2_suite.py  # Suites Phase 4 (ablations) et Phase 5 (multi-seeds)
│   ├── run_phase6_test.py  # Évaluation finale unique sur test_in / test_ood
│   └── make_report.py      # Génération automatique des figures et tableaux
├── tests/                  # 37 tests unitaires, gradients, Lemke-Howson, modèles
├── data/                   # Splits train, val_in, val_ood, test_in, test_ood
├── results/                # results.csv, test_runs.log, checkpoints, eval_test_*.json
└── report/                 # rapport.md, REPRODUCE.md, ORAL.md, figures/, tables/
```

---

## Matériel et environnement d'exécution

Les expériences, la génération des jeux de données et les entraînements ont été réalisés sur la configuration suivante :

| Composant | Spécification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2060 — 6144 MiB VRAM (pilote `616.64`, CUDA `12.8`) |
| **CPU** | AMD Ryzen 5 5500 — 6 cœurs physiques / 12 threads logiques |
| **RAM** | 16 Go (`15.88 GiB` utilisables) |
| **OS** | Microsoft Windows 11 Pro (`10.0.26300`) |
| **Logiciels** | Python `3.13.14` · PyTorch `2.11.0+cu128` · NumPy `2.5.5` |

### Contraintes GPU et gestion mémoire
- **Précision mixte** : utilisation de `fp16` (`torch.amp.autocast` + `GradScaler`) plutôt que `bf16` (non supporté matériellement sur RTX 2060), avec calcul des softmax, gradients de raffinement et métriques d'évaluation en `fp32` / `float64`.
- **Contrôle de la VRAM** : batching regroupé par dimension $(m, n)$ sous plafond de cellules (`batch_cells = 16384`) et division automatique par 2 de la taille de lot en cas d'OOM.
- **Pics VRAM mesurés à l'entraînement** : `MLPBaseline` (`33.3 Mo`), `BipartiteGNNNash` (`774.0 Mo`), `AxialNashTransformer` (`1031.1 Mo`) et `AxialRefineNash` (`1051.3 Mo`).

---

## Démarrage rapide (VS Code / PowerShell)

Depuis le dossier `projet_nash/` :

```powershell
# 1. Vérifier les fichiers gelés et le GPU
.\.venv\Scripts\python.exe tools/check_frozen.py
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. Exécuter toute la suite de tests (37 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Évaluer le meilleur modèle sur la validation (val_in et val_ood)
.\.venv\Scripts\python.exe -m src.eval --ckpt results/checkpoints/p4_ablation_refine_expl_seed42.pt --splits val_in val_ood

# 4. Régénérer les tableaux et figures du rapport
.\.venv\Scripts\python.exe -m src.make_report
```

## Documentation complète
- [Rapport technique complet](report/rapport.md)
- [Guide de reproductibilité](report/REPRODUCE.md)
- [Support de soutenance orale](report/ORAL.md)
