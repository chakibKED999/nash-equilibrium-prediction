# LOG.md — Journal des expériences et décisions

## 2026-12-04 — Phase 0 : Mise en place
- Création du dépôt `./projet_nash/` selon la section 4 de `index.md`.
- Création de l'environnement virtuel `.venv` avec PyTorch `2.11.0+cu128` et vérification CUDA sur GPU `NVIDIA GeForce RTX 2060` (`torch.cuda.is_available() == True`).
- Implémentation et tests de `src/metrics.py` (normalisation affine, regrets, exploitabilité NumPy et PyTorch avec masques, agrégats par taille et famille).
- Gel de `src/metrics.py` dans `FROZEN.sha256` via `tools/check_frozen.py`.
- Implémentation et validation de `src/games.py` : 9 jeux classiques vérifiés à `ε < 1e-12` et générateurs GAMUT-inspirés (familles 0 à 7).
