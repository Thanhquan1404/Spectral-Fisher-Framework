"""Unit tests for CLI parser and overrides in scripts/run_rq2.py."""

from __future__ import annotations

from pathlib import Path

from scripts.run_rq2 import _apply_cli_overrides, build_parser
from src.shared_helpers.config_loader import load_experiment_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_parser_rq2_options() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "--stressor", "irrelevant_features",
        "--noise-levels", "0.0", "0.10", "0.50",
        "--evolution", "sff_v2",
    ])
    assert args.stressor == "irrelevant_features"
    assert args.noise_levels == [0.0, 0.10, 0.50]
    assert args.evolution == "sff_v2"


def test_apply_cli_overrides_rq2_stressors() -> None:
    bundle = load_experiment_bundle(
        config_root=REPO_ROOT / "configs",
        preset_config="experiment/paper_rq1_to_rq6.yaml",
        run_name="rq2_robustness",
    )
    assert bundle.scenario.rq_id == "RQ2"
    assert "irrelevant_features" in bundle.scenario.stressors

    parser = build_parser()
    args = parser.parse_args([
        "--config-root", str(REPO_ROOT / "configs"),
        "--stressor", "irrelevant_features",
        "--noise-levels", "0.0", "0.33",
        "--evolution", "sff_v2_2",
    ])

    overridden = _apply_cli_overrides(bundle, args)
    assert overridden.scenario.stressors["irrelevant_features"]["ratios"] == [0.0, 0.33]
    assert "SFF_OD_v2_2" in overridden.models
