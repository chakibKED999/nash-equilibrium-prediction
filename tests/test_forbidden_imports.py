"""Vérification statique qu'aucune bibliothèque interdite n'est utilisée en Partie I / LH."""

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {"scipy", "sympy", "cvxpy", "nashpy", "gambit", "torch"}
ROOT = Path(__file__).resolve().parents[1]


def _check_file(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in FORBIDDEN_ROOTS, f"{path}: import interdit {alias.name}"
                assert not alias.name.startswith("numpy.linalg"), (
                    f"{path}: numpy.linalg interdit"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            assert top not in FORBIDDEN_ROOTS, f"{path}: from {mod} interdit"
            assert not mod.startswith("numpy.linalg"), f"{path}: numpy.linalg interdit"
        elif isinstance(node, ast.Attribute):
            # Empêcher np.linalg.*
            if (
                node.attr == "linalg"
                and isinstance(node.value, ast.Name)
                and node.value.id in {"np", "numpy"}
            ):
                raise AssertionError(f"{path}: utilisation interdite de {node.value.id}.linalg")


def test_no_forbidden_imports_in_part1_and_oracle():
    targets: list[Path] = []
    for sub in ["src/manual", "src/part1", "src/data"]:
        d = ROOT / sub
        if d.exists():
            targets.extend(d.glob("*.py"))
    for single in ["src/games.py", "src/support_enum.py", "src/lemke_howson.py"]:
        p = ROOT / single
        if p.exists():
            targets.append(p)
    assert len(targets) > 0
    for p in targets:
        _check_file(p)
