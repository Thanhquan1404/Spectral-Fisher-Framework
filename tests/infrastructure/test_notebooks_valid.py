"""Validation tests for Google Colab / Drive notebooks under notebooks/."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from scripts.run_rq1 import build_parser as build_rq1_parser
from scripts.run_rq2 import build_parser as build_rq2_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def _load_notebook(filename: str) -> dict:
    path = NOTEBOOKS_DIR / filename
    assert path.is_file(), f"Missing notebook: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4
    assert isinstance(data.get("cells"), list) and len(data["cells"]) >= 5
    return data


def _extract_code_cells(nb: dict) -> list[str]:
    sources: list[str] = []
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            raw = cell.get("source", [])
            src = "".join(raw) if isinstance(raw, list) else str(raw)
            sources.append(src)
    return sources


def test_notebooks_readme_and_schema_valid() -> None:
    assert (NOTEBOOKS_DIR / "README.md").is_file()
    for fname in ("rq1_experiment.ipynb", "rq2_experiment.ipynb"):
        nb = _load_notebook(fname)
        code_cells = _extract_code_cells(nb)
        assert len(code_cells) >= 5
        for idx, code in enumerate(code_cells):
            ast.parse(code, filename=f"{fname}#cell{idx}")


def test_rq1_notebook_cli_builder_produces_valid_args() -> None:
    nb = _load_notebook("rq1_experiment.ipynb")
    cfg_cell = next(src for src in _extract_code_cells(nb) if "def build_rq1_command" in src)
    ns: dict = {}
    exec(compile(cfg_cell, "rq1_experiment.ipynb", "exec"), ns)
    cmd = ns["build_rq1_command"]()
    assert cmd[1] == "scripts/run_rq1.py"
    parsed = build_rq1_parser().parse_args(cmd[2:])
    assert parsed.run_name == "rq1_selected_19"
    assert parsed.models == ["DRLAD", "NeuTraL_AD", "DeepSVDD", "AutoEncoder"]


def test_rq2_notebook_cli_builder_produces_valid_args() -> None:
    nb = _load_notebook("rq2_experiment.ipynb")
    cfg_cell = next(src for src in _extract_code_cells(nb) if "def build_rq2_command" in src)
    ns: dict = {}
    exec(compile(cfg_cell, "rq2_experiment.ipynb", "exec"), ns)
    cmd = ns["build_rq2_command"]()
    assert cmd[1] == "scripts/run_rq2.py"
    parsed = build_rq2_parser().parse_args(cmd[2:])
    assert parsed.run_name == "rq2_selected_19"
    assert parsed.resume is True
    assert parsed.order == "sjf"
    assert parsed.models == ["DRLAD", "NeuTraL_AD", "DeepSVDD", "AutoEncoder", "LUNAR", "DIF"]
