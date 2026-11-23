"""Unit tests for hardware auto-resolution and hierarchical config composition."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared_helpers.config_loader import load_experiment_bundle, load_hpo_bundle, load_yaml_file
from src.shared_helpers.hardware_resolver import probe_runtime_hardware, resolve_hardware_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


@pytest.mark.parametrize(
    ("probe", "expected_name", "expected_device", "expected_amp"),
    [
        (
            {"os_name": "Darwin", "cuda_available": False, "mps_available": True, "cpu_count": 8},
            "apple_silicon_mps",
            "mps",
            False,
        ),
        (
            {"os_name": "Darwin", "cuda_available": False, "mps_available": False, "cpu_count": 8},
            "cpu_only",
            "cpu",
            False,
        ),
        (
            {"os_name": "Windows", "cuda_available": True, "mps_available": False, "cpu_count": 12},
            "nvidia_cuda",
            "cuda:0",
            True,
        ),
        (
            {"os_name": "Linux", "cuda_available": True, "mps_available": False, "cpu_count": 16},
            "nvidia_cuda",
            "cuda:0",
            True,
        ),
        (
            {"os_name": "Linux", "cuda_available": False, "mps_available": False, "cpu_count": 16},
            "cpu_only",
            "cpu",
            False,
        ),
    ],
)
def test_auto_hardware_resolution_across_platforms(
    monkeypatch: pytest.MonkeyPatch,
    probe: dict,
    expected_name: str,
    expected_device: str,
    expected_amp: bool,
) -> None:
    monkeypatch.delenv("SFF_HARDWARE_PROFILE", raising=False)
    hardware_cfg = load_yaml_file(CONFIGS_DIR / "default.yaml")["hardware"]

    resolved = resolve_hardware_profile(hardware_cfg, probe=probe)
    assert resolved.name == expected_name
    assert resolved.device == expected_device
    assert resolved.amp_enabled is expected_amp
    assert resolved.classical_models_force_cpu is True


def test_hardware_env_override_and_probe_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SFF_HARDWARE_PROFILE", "cpu_only")
    hardware_cfg = load_yaml_file(CONFIGS_DIR / "default.yaml")["hardware"]
    resolved = resolve_hardware_profile(
        hardware_cfg,
        probe=probe_runtime_hardware(os_name="Windows", cuda_available=True, mps_available=False),
    )
    assert resolved.name == "cpu_only"
    assert resolved.device == "cpu"


def test_load_quick_smoke_preset_applies_overrides() -> None:
    bundle = load_experiment_bundle(
        config_root=CONFIGS_DIR,
        preset_config="experiment/quick_smoke.yaml",
        hardware_probe={"os_name": "Linux", "cuda_available": False, "mps_available": False},
    )
    assert bundle.preset_name == "quick_smoke"
    assert bundle.hardware.name == "cpu_only"
    assert bundle.protocol.n_splits == 2
    assert bundle.protocol.stochastic_seeds == (42,)
    assert bundle.data_pool.max_samples == 2000
    assert bundle.data_pool.active_datasets() == ("2_annthyroid", "14_glass")
    assert "SFF_OD" in bundle.models
    assert len(bundle.models) == 7  # SFF_OD + 6 classical PyOD baselines
    assert bundle.scenario.rq_id == "RQ1"


def test_load_deep_baselines_gpu_preset() -> None:
    bundle = load_experiment_bundle(
        config_root=CONFIGS_DIR,
        preset_config="experiment/deep_baselines_gpu.yaml",
    )
    assert bundle.hardware.name == "nvidia_cuda"
    assert bundle.hardware.device == "cuda:0"
    assert bundle.hardware.vram_limit_gb == 8.0
    assert bundle.models["DRLAD"].device_policy == "profile"
    assert bundle.models["SFF_OD"].device_policy == "cpu"


@pytest.mark.parametrize(
    ("run_name", "expected_rq", "expected_models", "expected_datasets"),
    [
        ("rq1_selected_19", "RQ1", 16, 19),
        ("rq1_all_47", "RQ1", 16, 47),
        ("rq2_selected_19", "RQ2", 16, 19),
        ("rq2_all_47", "RQ2", 16, 47),
        ("rq2_robustness", "RQ2", 16, 19),
        ("rq3_synthetic", "RQ3", 16, 4),
        ("rq4_scalability", "RQ4", 16, 1),
        ("rq5_ablation_viz", "RQ5", 5, 47),
        ("rq6_metric_ablation", "RQ6", 5, 19),
    ],
)
def test_load_all_paper_suite_runs(
    run_name: str,
    expected_rq: str,
    expected_models: int,
    expected_datasets: int,
) -> None:
    bundle = load_experiment_bundle(
        config_root=CONFIGS_DIR,
        preset_config="experiment/paper_rq1_to_rq6.yaml",
        run_name=run_name,
        hardware_profile="cpu_only",
    )
    assert bundle.scenario.rq_id == expected_rq
    assert len(bundle.models) == expected_models
    assert len(bundle.data_pool.active_datasets()) == expected_datasets


def test_load_isolated_hpo_bundle() -> None:
    hpo = load_hpo_bundle(
        config_root=CONFIGS_DIR,
        hardware_profile="nvidia_cuda",
    )
    assert hpo.isolated is True
    assert hpo.output_dir == "outputs/hpo"
    assert hpo.split.train_ratio == pytest.approx(0.60)
    assert hpo.split.val_ratio == pytest.approx(0.20)
    assert hpo.split.test_ratio == pytest.approx(0.20)
    assert "SFF_OD" in hpo.search_spaces
    assert "DRLAD" in hpo.search_spaces
    assert "KNN" in hpo.search_spaces
