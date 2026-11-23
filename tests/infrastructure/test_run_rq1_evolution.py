"""Unit tests for --evolution CLI flag in scripts/run_rq1.py."""

from __future__ import annotations

from pathlib import Path

from scripts.run_rq1 import _apply_cli_overrides, build_parser
from src.shared_helpers.config_loader import load_experiment_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_parser_evolution_flag() -> None:
    parser = build_parser()
    args_v1_2 = parser.parse_args(["--evolution", "sff_v1_2"])
    assert args_v1_2.evolution == "sff_v1_2"

    args_v2 = parser.parse_args(["--evolution", "sff_v2"])
    assert args_v2.evolution == "sff_v2"

    args_v2_2 = parser.parse_args(["--evolution", "sff_v2_2"])
    assert args_v2_2.evolution == "sff_v2_2"

    args_all = parser.parse_args(["--evolution", "all"])
    assert args_all.evolution == "all"


def test_apply_cli_overrides_injects_sff_od_v1_2() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/quick_smoke.yaml",
    )
    assert "SFF_OD" in bundle.models
    assert "SFF_OD_v1_2" not in bundle.models

    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--evolution", "sff_v1_2",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert "SFF_OD" in overridden.models
    assert "SFF_OD_v1_2" in overridden.models
    assert "SFF_OD_v2" not in overridden.models

    evo_spec = overridden.models["SFF_OD_v1_2"]
    assert evo_spec.name == "SFF_OD_v1_2"
    assert evo_spec.family == "spectral"
    assert evo_spec.adapter == "sff_od_v1_2"
    assert evo_spec.group == "sff_od_v1_2"
    assert evo_spec.params["k_neighbors"] == 10
    assert evo_spec.params["variance_ratio"] == 0.90


def test_apply_cli_overrides_injects_sff_od_v2() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/quick_smoke.yaml",
    )
    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--evolution", "sff_v2",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert "SFF_OD" in overridden.models
    assert "SFF_OD_v2" in overridden.models
    assert "SFF_OD_v1_2" not in overridden.models


def test_apply_cli_overrides_injects_sff_od_v2_2() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/quick_smoke.yaml",
    )
    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--evolution", "sff_v2_2",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert "SFF_OD" in overridden.models
    assert "SFF_OD_v2_2" in overridden.models
    assert "SFF_OD_v1_2" not in overridden.models
    assert "SFF_OD_v2" not in overridden.models

    evo_spec = overridden.models["SFF_OD_v2_2"]
    assert evo_spec.name == "SFF_OD_v2_2"
    assert evo_spec.family == "spectral"
    assert evo_spec.adapter == "sff_od_v2_2"
    assert evo_spec.group == "sff_od_v2_2"
    assert evo_spec.params["k_neighbors"] == 10
    assert evo_spec.params["contamination"] == 0.01


def test_apply_cli_overrides_injects_all_evolutions() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/quick_smoke.yaml",
    )
    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--evolution", "all",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert "SFF_OD" in overridden.models
    assert "SFF_OD_v1_2" in overridden.models
    assert "SFF_OD_v2" in overridden.models
    assert "SFF_OD_v2_2" in overridden.models


def test_apply_cli_overrides_evolution_with_model_filter() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/quick_smoke.yaml",
    )
    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--evolution", "all",
        "--models", "SFF_OD", "SFF_OD_v1_2", "SFF_OD_v2", "SFF_OD_v2_2",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert set(overridden.models.keys()) == {"SFF_OD", "SFF_OD_v1_2", "SFF_OD_v2", "SFF_OD_v2_2"}
