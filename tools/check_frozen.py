"""Vérification et enregistrement des empreintes SHA-256 des fichiers gelés."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
FROZEN_FILE = ROOT_DIR / "FROZEN.sha256"


def compute_sha256(path: Path) -> str:
    """Calcule le digest SHA-256 hexadécimal d'un fichier."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_frozen(frozen_path: Path) -> dict[str, str]:
    """Lit FROZEN.sha256 et retourne un dictionnaire {chemin_relatif_posix: sha256}."""
    if not frozen_path.exists():
        return {}
    entries: dict[str, str] = {}
    for raw_line in frozen_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Ligne invalide dans {frozen_path}: {raw_line!r}")
        digest, rel_path = parts[0].strip(), parts[1].strip().lstrip("*")
        entries[rel_path] = digest
    return entries


def register_paths(paths: list[str]) -> int:
    """Ajoute de nouveaux fichiers à FROZEN.sha256 sans jamais écraser un hash existant."""
    entries = parse_frozen(FROZEN_FILE)
    added = 0
    for raw_path in paths:
        p = Path(raw_path)
        abs_path = p if p.is_absolute() else (ROOT_DIR / p)
        if not abs_path.is_file():
            print(f"[ERREUR] Fichier introuvable pour gel : {abs_path}", file=sys.stderr)
            return 1
        rel = abs_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
        digest = compute_sha256(abs_path)
        if rel in entries:
            if entries[rel] != digest:
                print(
                    f"[ERREUR] Refus d'écraser le hash déjà gelé de {rel} "
                    f"(attendu {entries[rel]}, actuel {digest}).",
                    file=sys.stderr,
                )
                return 1
            print(f"[OK] Déjà gelé (inchangé) : {rel}")
        else:
            entries[rel] = digest
            added += 1
            print(f"[GELÉ] {rel} -> {digest}")

    lines = [f"{entries[k]}  {k}" for k in sorted(entries)]
    FROZEN_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"FROZEN.sha256 mis à jour ({added} ajout(s), {len(entries)} total).")
    return 0


def check_frozen() -> int:
    """Vérifie tous les fichiers listés dans FROZEN.sha256."""
    if not FROZEN_FILE.exists():
        print(f"[ERREUR] {FROZEN_FILE} introuvable.", file=sys.stderr)
        return 1
    entries = parse_frozen(FROZEN_FILE)
    if not entries:
        print(f"[ERREUR] {FROZEN_FILE} ne contient aucune entrée.", file=sys.stderr)
        return 1

    failures = 0
    for rel, expected in sorted(entries.items()):
        target = ROOT_DIR / rel
        if not target.is_file():
            print(f"[ÉCHEC] Fichier manquant : {rel}", file=sys.stderr)
            failures += 1
            continue
        actual = compute_sha256(target)
        if actual != expected:
            print(
                f"[ÉCHEC] Hash modifié pour {rel} : attendu {expected}, obtenu {actual}",
                file=sys.stderr,
            )
            failures += 1

    if failures > 0:
        print(f"Vérification échouée ({failures} anomalie(s)).", file=sys.stderr)
        return 1

    print(f"[OK] {len(entries)} fichier(s) gelé(s) vérifié(s) avec succès.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gestion et vérification de FROZEN.sha256.")
    parser.add_argument(
        "--register",
        nargs="+",
        metavar="PATH",
        help="Ajoute de nouveaux fichiers à FROZEN.sha256 (sans écraser les existants).",
    )
    args = parser.parse_args()
    if args.register:
        return register_paths(args.register)
    return check_frozen()


if __name__ == "__main__":
    raise SystemExit(main())
