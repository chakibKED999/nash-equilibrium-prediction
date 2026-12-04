# STATUS.md — État d'avancement du projet

Dernière mise à jour : 2026-12-04

| Phase | Statut | Détails |
|---|---|---|
| Phase 0 : Mise en place | TERMINÉE | Structure `./projet_nash/`, venv CUDA (RTX 2060), `src/metrics.py` gelé dans `FROZEN.sha256`, `src/games.py` validé (`ε < 1e-12`). |
| Phase 1 : Partie I (P1–P7) & Gate G1 | TERMINÉE | 11/11 tests passés, benchmark 1 800 jeux exécuté. Choix final : `P3` (supports connus) / `P4` (`n <= 8`) / `P7` (sans support). |
| Phase 1b : Oracle Lemke–Howson | TERMINÉE | 3/3 tests passés (classiques, parité de Wilson, 0/10 000 échecs sur jeux aléatoires, `ε_max = 1.665e-15`). |
| Phase 2 : Dataset & Gate G2 | TERMINÉE | 231 400 jeux générés (`train` 196k, `val_in` 14.7k, `val_ood` 2k, `test_in` 14.7k, `test_ood` 4k). 0 rejet, 0 fuite, `ε_max = 2.65e-14`, 58 hashs gelés dans `FROZEN.sha256`. |
| Phase 3 : Architectures Partie II | TERMINÉE | `mlp`, `gnn`, `axial`, `axial_refine`, pertes et `train.py`/`eval.py` implémentés et validés (15/15 tests unitaires dont CUDA `fp16`). |
| Phase 4–5 : Entraînement & Ablations | TERMINÉE | Ablations de perte (`supervised` `0.1720`, `hybrid` `0.0512`, `exploitability` `0.0234`), tuning (`n_refine=6` vs `10`) et 3 seeds (`42, 101, 202`) pour chacune des 4 architectures. |
| Phase 6 : Évaluation Test unique | EN COURS | Évaluation unique des 12 checkpoints finaux sur `test_in` et `test_ood` avec journalisation `results/test_runs.log`. |
| Rapport & Figures | EN COURS | `REPRODUCE.md` rédigé ; rapport final, tableau test et figures 5–6 générés après Phase 6. |
