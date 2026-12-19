"""Schema, dataset existence, hygiene, and setup-verification checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
SETUP_DIR = REPO_ROOT / "set-up"
ADBENCH_CLASSICAL = REPO_ROOT / "adbench" / "Classical"

FORBIDDEN_TERMS: tuple[str, ...] = (
    "m3_air",
    "m3 air",
    "gtx1660",
    "1660 super",
    "1660s",
    "/users/",
    "c:\\users\\",
)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict), f"Expected dict in {path}"
    return data


def test_all_yaml_files_parse_cleanly() -> None:
    yaml_files = sorted(CONFIGS_DIR.rglob("*.yaml"))
    assert len(yaml_files) >= 20
    for path in yaml_files:
        _load_yaml(path)


def test_default_config_schema_and_generic_profiles() -> None:
    cfg = _load_yaml(CONFIGS_DIR / "default.yaml")
    assert cfg["paths"]["data_root"] == "adbench"
    assert cfg["protocol"]["n_splits"] == 5
    assert cfg["protocol"]["calibration_nu"] == 0.1
    assert cfg["protocol"]["preprocessing"]["fit_on_train_only"] is True

    profiles = cfg["hardware"]["profiles"]
    assert set(profiles.keys()) == {
        "cpu_only",
        "apple_silicon_mps",
        "nvidia_cuda",
        "nvidia_cuda_6gb",
        "nvidia_cuda_t4",
        "nvidia_cuda_l4",
        "nvidia_cuda_a100",
    }
    assert profiles["nvidia_cuda"]["device"] == "cuda:0"
    assert profiles["nvidia_cuda"]["amp_enabled"] is True
    assert profiles["nvidia_cuda"]["vram_limit_gb"] == 8.0
    assert profiles["nvidia_cuda_6gb"]["device"] == "cuda:0"
    assert profiles["nvidia_cuda_6gb"]["amp_enabled"] is True
    assert profiles["nvidia_cuda_6gb"]["vram_limit_gb"] == 5.2
    assert profiles["nvidia_cuda_6gb"]["max_deep_batch_size"] == 128


def test_classical_dataset_pools_match_adbench_on_disk() -> None:
    selected_19 = _load_yaml(CONFIGS_DIR / "adbench" / "classical_selected_19.yaml")
    all_47 = _load_yaml(CONFIGS_DIR / "adbench" / "classical_all_47.yaml")
    donors = _load_yaml(CONFIGS_DIR / "adbench" / "scalability_donors.yaml")
    cv = _load_yaml(CONFIGS_DIR / "adbench" / "cv_res18.yaml")
    nlp = _load_yaml(CONFIGS_DIR / "adbench" / "nlp_bert.yaml")

    assert len(selected_19["datasets"]) == 19
    assert len(all_47["datasets"]) == 47
    assert donors["subset_sizes"][-1] == 500000
    assert cv["enabled"] is False
    assert nlp["enabled"] is False

    for stem in all_47["datasets"]:
        if stem != "13_fraud":
            assert (ADBENCH_CLASSICAL / f"{stem}.npz").exists(), f"Missing dataset on disk: {stem}.npz"
    for stem in selected_19["datasets"]:
        assert stem in all_47["datasets"]


def test_all_paper_models_and_scenarios_registered() -> None:
    sff = _load_yaml(CONFIGS_DIR / "model" / "sff_od.yaml")["models"]
    spectral = _load_yaml(CONFIGS_DIR / "model" / "spectral_baselines.yaml")["models"]
    classical = _load_yaml(CONFIGS_DIR / "model" / "classical_baselines.yaml")["models"]
    deep = _load_yaml(CONFIGS_DIR / "model" / "deep_baselines.yaml")["models"]
    ablation = _load_yaml(CONFIGS_DIR / "model" / "metric_ablation.yaml")["models"]

    benchmark_models = set(sff) | set(spectral) | set(classical) | set(deep)
    assert len(benchmark_models) == 16
    assert "SFF_OD" in benchmark_models
    assert {"1NN_Euclidean", "1NN_Covariance", "1NN_GlobalScatter", "LDA_NoGraph"} <= set(ablation)

    for rq_idx, filename in enumerate(
        [
            "rq1_effectiveness.yaml",
            "rq2_robustness.yaml",
            "rq3_synthetic.yaml",
            "rq4_scalability.yaml",
            "rq5_ablation_viz.yaml",
            "rq6_metric_ablation.yaml",
        ],
        start=1,
    ):
        scenario = _load_yaml(CONFIGS_DIR / "scenario" / filename)
        assert scenario["rq_id"] == f"RQ{rq_idx}"

    rq4_cfg = _load_yaml(CONFIGS_DIR / "scenario" / "rq4_scalability.yaml")
    assert rq4_cfg["options"]["fit_timeout_sec"] >= 1800.0
    assert rq4_cfg["options"]["predict_timeout_sec"] >= 900.0


def test_no_machine_specific_or_personal_paths_in_configs_and_setup() -> None:
    target_files = list(CONFIGS_DIR.rglob("*.yaml")) + [CONFIGS_DIR / "README.md"] + list(SETUP_DIR.glob("*"))
    for path in target_files:
        if path.is_dir():
            continue
        lowered = path.read_text(encoding="utf-8").lower()
        for forbidden in FORBIDDEN_TERMS:
            assert forbidden not in lowered, f"Forbidden term {forbidden!r} found in {path}"


def test_verify_env_script_json_output() -> None:
    result = subprocess.run(
        [sys.executable, str(SETUP_DIR / "verify_env.py"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert payload["recommended_hardware_profile"] in {
        "cpu_only",
        "apple_silicon_mps",
        "nvidia_cuda",
    }
    assert "torch" in payload
