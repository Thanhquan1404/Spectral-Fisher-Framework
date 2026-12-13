"""Validation tests for Google Colab / Drive notebooks under notebooks/."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from scripts.run_rq1 import build_parser as build_rq1_parser
from scripts.run_rq2 import build_parser as build_rq2_parser
from scripts.run_rq3 import build_parser as build_rq3_parser
from scripts.run_rq4 import build_parser as build_rq4_parser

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
    for fname in (
        "rq1_experiment.ipynb",
        "rq2_experiment.ipynb",
        "rq3_experiment.ipynb",
        "rq4_experiment.ipynb",
    ):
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
    assert parsed.preset in ("experiment/paper_rq1_to_rq6.yaml", "experiment/quick_smoke.yaml")
    assert len(parsed.models) >= 2


def test_rq2_notebook_cli_builder_produces_valid_args() -> None:
    nb = _load_notebook("rq2_experiment.ipynb")
    cfg_cell = next(src for src in _extract_code_cells(nb) if "def build_rq2_command" in src)
    ns: dict = {}
    exec(compile(cfg_cell, "rq2_experiment.ipynb", "exec"), ns)
    cmd = ns["build_rq2_command"]()
    assert cmd[1] == "scripts/run_rq2.py"
    parsed = build_rq2_parser().parse_args(cmd[2:])
    assert parsed.run_name in ("rq2_selected_19", "rq2_all_47")
    assert parsed.resume is True
    assert parsed.order == "sjf"
    assert parsed.models == ["DRLAD", "NeuTraL_AD", "DeepSVDD", "AutoEncoder", "LUNAR", "DIF"]


def test_rq3_notebook_cli_builder_produces_valid_args() -> None:
    nb = _load_notebook("rq3_experiment.ipynb")
    cfg_cell = next(src for src in _extract_code_cells(nb) if "def build_rq3_command" in src)
    ns: dict = {}
    exec(compile(cfg_cell, "rq3_experiment.ipynb", "exec"), ns)
    cmd = ns["build_rq3_command"]()
    assert cmd[1] == "scripts/run_rq3.py"
    parsed = build_rq3_parser().parse_args(cmd[2:])
    assert parsed.run_name == "rq3_all_47"
    assert parsed.archetype == ["global", "cluster", "local", "dependency"]
    assert parsed.resume is True
    assert parsed.order == "sjf"
    assert parsed.processors == 0
    assert parsed.models == ["DRLAD", "NeuTraL_AD", "DeepSVDD", "AutoEncoder", "LUNAR", "DIF"]


def test_rq4_notebook_cli_builder_produces_valid_args() -> None:
    nb = _load_notebook("rq4_experiment.ipynb")
    cfg_cell = next(src for src in _extract_code_cells(nb) if "def build_rq4_command" in src)
    ns: dict = {}
    exec(compile(cfg_cell, "rq4_experiment.ipynb", "exec"), ns)
    cmd = ns["build_rq4_command"]()
    assert cmd[1] == "scripts/run_rq4.py"
    parsed = build_rq4_parser().parse_args(cmd[2:])
    assert parsed.run_name == "rq4_scalability_donors"
    assert parsed.timing_repeats == 5
    assert parsed.warmup_runs == 1
    assert parsed.n_splits == 5
    assert parsed.resume is True
    assert parsed.host_tag == "gcp_t4_highram"
    assert len(parsed.sample_sizes) == 12
    assert parsed.sample_sizes[0] == 10000 and parsed.sample_sizes[1] == 25000 and parsed.sample_sizes[-1] == 500000
