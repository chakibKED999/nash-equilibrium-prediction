# STATUS.md — État d'avancement du projet

Dernière mise à jour : 2026-12-04

| Phase | Statut | Détails |
|---|---|---|
| Phase 0 : Mise en place | TERMINÉE | Structure `./projet_nash/`, venv CUDA (RTX 2060), `src/metrics.py` gelé dans `FROZEN.sha256`, `src/games.py` validé (`ε < 1e-12`). |
| Phase 1 : Partie I (P1–P7) | EN COURS | Implémentations et tests unitaires prêts, benchmark comparatif P1–P7 à exécuter. |
| Phase 1b : Oracle Lemke–Howson | EN ATTENTE | Code prêt (`src/lemke_howson.py`), test 10 000 jeux à valider. |
| Phase 2 : Dataset & Gate G2 | EN ATTENTE | Générateur prêt (`src/data/gen_dataset.py`). |
| Phase 3 : Architectures Partie II | EN ATTENTE | Spécifications conçues (`mlp`, `gnn`, `axial`, `axial_refine`, score `S`). |
| Phase 4–5 : Entraînement & Ablations | EN ATTENTE | — |
| Phase 6 : Évaluation Test unique | EN ATTENTE | — |
| Rapport & Figures | EN ATTENTE | — |
