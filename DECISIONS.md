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
