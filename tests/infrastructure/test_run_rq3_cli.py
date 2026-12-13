"""CLI parser and override tests for scripts/run_rq3.py."""

from __future__ import annotations

from pathlib import Path

from scripts.run_rq3 import _apply_cli_overrides, build_parser
from src.shared_helpers.config_loader import load_experiment_bundle

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_run_rq3_parser_and_overrides() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--run-name",
            "rq3_selected_19",
            "--archetype",
            "global",
            "local",
            "--models",
            "SFF_OD",
            "IForest",
            "--evolution",
            "sff_v2_2",
            "--hardware",
            "nvidia_cuda_a100",
            "--processors",
            "0",
            "--max-samples",
            "0",
            "--order",
            "sjf",
            "--resume",
        ]
    )
    assert args.archetype == ["global", "local"]
    assert args.resume is True
    assert args.order == "sjf"

    bundle = load_experiment_bundle(
        config_root=CONFIGS_DIR,
        preset_config="experiment/paper_rq1_to_rq6.yaml",
        run_name=args.run_name,
        hardware_profile=args.hardware,
    )
    # Remove --models filter before testing evolution injection separately
    args_evo = parser.parse_args(["--evolution", "sff_v2_2", "--hardware", "nvidia_cuda_a100", "--processors", "0"])
    updated = _apply_cli_overrides(bundle, args_evo)
    assert "SFF_OD_v2_2" in updated.models
    assert updated.hardware.name == "nvidia_cuda_a100"
    assert updated.hardware.allow_tf32 is True
    assert updated.hardware.num_workers >= 1
