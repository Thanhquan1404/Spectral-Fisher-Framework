"""Static AST architecture tests enforcing Clean Architecture boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
DOMAIN_DIR = SRC_DIR / "domain"

FORBIDDEN_DOMAIN_ROOT_IMPORTS: frozenset[str] = frozenset(
    {
        "yaml",
        "pydantic",
        "torch",
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "pyod",
        "optuna",
        "rich",
        "matplotlib",
        "seaborn",
        "psutil",
        "os",
        "io",
        "pathlib",
    }
)


def _collect_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def test_domain_layer_is_pure_and_has_no_outer_imports() -> None:
    domain_files = list(DOMAIN_DIR.rglob("*.py"))
    assert domain_files, "Expected at least one module in src/domain/"
    for py_file in domain_files:
        imported = _collect_imported_modules(py_file)
        for mod in imported:
            top_level = mod.split(".")[0]
            assert top_level not in FORBIDDEN_DOMAIN_ROOT_IMPORTS, (
                f"Domain purity violation in {py_file}: forbidden import {mod!r}"
            )
            assert not mod.startswith(("src.application", "src.infrastructure", "src.external", "src.shared_helpers")), (
                f"Dependency rule violation in {py_file}: domain imports outer layer {mod!r}"
            )


def test_application_and_external_layer_boundaries() -> None:
    app_files = list((SRC_DIR / "application").rglob("*.py"))
    for py_file in app_files:
        for mod in _collect_imported_modules(py_file):
            assert not mod.startswith(("src.infrastructure", "src.external")), (
                f"Application boundary violation in {py_file}: imports {mod!r}"
            )

    ext_files = list((SRC_DIR / "external").rglob("*.py"))
    for py_file in ext_files:
        for mod in _collect_imported_modules(py_file):
            assert not mod.startswith(("src.application", "src.infrastructure")), (
                f"External boundary violation in {py_file}: imports {mod!r}"
            )


def test_no_catch_all_utility_modules_in_src() -> None:
    forbidden_names = {"utils.py", "helpers.py", "common.py"}
    for py_file in SRC_DIR.rglob("*.py"):
        assert py_file.name not in forbidden_names, (
            f"Single-responsibility rule violated: {py_file} uses catch-all filename."
        )


def test_external_models_folder_rules_and_decoupling() -> None:
    models_dir = REPO_ROOT / "models"
    sff_dir = REPO_ROOT / "SFF-OD"
    assert models_dir.is_dir()
    assert (models_dir / "sff_od.py").is_file(), "sff_od.py must be stored in models/"

    # Strictly no YAML configs or checkpoints directory/files inside /models
    yaml_files = list(models_dir.rglob("*.yaml")) + list(models_dir.rglob("*.yml"))
    assert not yaml_files, f"Prohibited YAML files found in /models: {yaml_files}"
    checkpoint_artifacts = [
        p
        for p in models_dir.rglob("*")
        if p.name == "checkpoints" or p.suffix in {".pt", ".pth", ".ckpt", ".pkl", ".joblib"}
    ]
    assert not checkpoint_artifacts, f"Prohibited checkpoint artifacts in /models: {checkpoint_artifacts}"

    # External model definitions must never depend on src/
    checked_folders = [models_dir]
    if sff_dir.is_dir():
        checked_folders.append(sff_dir)

    for folder in checked_folders:
        for py_file in folder.rglob("*.py"):
            for mod in _collect_imported_modules(py_file):
                assert not mod.startswith(("src", "domain.")), (
                    f"External model {py_file} must not import src/ or legacy domain: {mod!r}"
                )
