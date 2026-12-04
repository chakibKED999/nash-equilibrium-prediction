# STATUS.md — État d'avancement du projet

Dernière mise à jour : 2026-12-04

| Phase | Statut | Détails |
|---|---|---|
| Phase 0 : Mise en place | TERMINÉE | Structure `./projet_nash/`, venv CUDA (RTX 2060), `src/metrics.py` gelé dans `FROZEN.sha256`, `src/games.py` validé (`ε < 1e-12`). |
| Phase 1 : Partie I (P1–P7) & Gate G1 | TERMINÉE | 11/11 tests unitaires/gradients passés, benchmark 1 800 jeux (P1–P7, `n ∈ {2..20}`) exécuté, courbes & tableau 1 générés. Méthode retenue : `P3` (supports connus) / `P4` (`n <= 8`) / `P7` (sans support). |
| Phase 1b : Oracle Lemke–Howson | EN COURS | Implémentation prête (`src/lemke_howson.py`), validation 10 000 jeux à lancer. |
| Phase 2 : Dataset & Gate G2 | EN ATTENTE | Générateur prêt (`src/data/gen_dataset.py`). |
| Phase 3 : Architectures Partie II | TERMINÉE (code & tests) | `mlp`, `gnn`, `axial`, `axial_refine` implémentés, 11/11 tests unitaires passés (équivariance, masques, rétropropagation). |
| Phase 4–5 : Entraînement & Ablations | EN ATTENTE | — |
| Phase 6 : Évaluation Test unique | EN ATTENTE | — |
| Rapport & Figures | EN COURS | Figures 1–2 et Tableau 1 générés. |
