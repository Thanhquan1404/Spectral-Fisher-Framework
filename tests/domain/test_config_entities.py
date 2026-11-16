"""Unit tests for pure domain configuration entities and invariants."""

from __future__ import annotations

import pytest

from src.domain.entities.experiment_config import (
    DataPoolConfig,
    HardwareProfile,
    HPOBundle,
    HPOSplitConfig,
    HPOStudyConfig,
    HPOObjectiveConfig,
    ModelSpec,
    PreprocessingConfig,
    ProtocolConfig,
)


def test_hardware_profile_validation() -> None:
    profile = HardwareProfile(
        name="nvidia_cuda",
        device="cuda:0",
        vram_limit_gb=8.0,
        amp_enabled=True,
        max_deep_batch_size=256,
    )
    assert profile.device == "cuda:0"
    assert profile.vram_limit_gb == 8.0

    with pytest.raises(ValueError):
        HardwareProfile(name="bad", device="tpu:0")

    with pytest.raises(ValueError):
        HardwareProfile(name="bad", device="cpu", max_deep_batch_size=0)


def test_preprocessing_and_protocol_invariants() -> None:
    # Default is float32
    default_prep = PreprocessingConfig()
    assert default_prep.float_precision == "float32"

    with pytest.raises(ValueError, match="float_precision"):
        PreprocessingConfig(float_precision="float16")

    with pytest.raises(ValueError, match="fit_on_train_only"):
        PreprocessingConfig(scaler="StandardScaler", fit_on_train_only=False)

    with pytest.raises(ValueError, match="available_scalers"):
        PreprocessingConfig(
            scaler="UnknownScaler",
            fit_on_train_only=True,
            available_scalers=("StandardScaler",),
        )

    with pytest.raises(ValueError, match="calibration_nu"):
        ProtocolConfig(calibration_nu=0.0)

    with pytest.raises(ValueError, match="n_splits"):
        ProtocolConfig(n_splits=1)


def test_data_pool_active_datasets_and_subset_check() -> None:
    pool = DataPoolConfig(
        pool_name="classical_selected_19",
        subdir="Classical",
        datasets=("1_ALOI", "2_annthyroid", "14_glass"),
    )
    assert pool.active_datasets() == ("1_ALOI", "2_annthyroid", "14_glass")

    filtered = DataPoolConfig(
        pool_name="classical_selected_19",
        subdir="Classical",
        datasets=("1_ALOI", "2_annthyroid", "14_glass"),
        selected_datasets=("2_annthyroid", "14_glass"),
    )
    assert filtered.active_datasets() == ("2_annthyroid", "14_glass")

    with pytest.raises(ValueError, match="selected_datasets"):
        DataPoolConfig(
            pool_name="classical_selected_19",
            subdir="Classical",
            datasets=("1_ALOI",),
            selected_datasets=("99_missing",),
        )


def test_model_spec_and_hpo_invariants() -> None:
    spec = ModelSpec(
        name="SFF_OD",
        group="sff_od",
        family="spectral",
        adapter="sff_od",
        deterministic=True,
        device_policy="cpu",
        params={"k_neighbors": 10},
    )
    assert spec.deterministic is True

    with pytest.raises(ValueError, match="device_policy"):
        ModelSpec(
            name="BadModel",
            group="test",
            family="deep",
            adapter="bad",
            deterministic=False,
            device_policy="gpu_only",
        )

    with pytest.raises(ValueError, match="sum to 1.0"):
        HPOSplitConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    with pytest.raises(ValueError, match="isolated"):
        HPOBundle(
            isolated=False,
            study_prefix="test",
            output_dir="outputs/hpo",
            hardware=HardwareProfile(name="cpu_only", device="cpu"),
            split=HPOSplitConfig(),
            objective=HPOObjectiveConfig(),
            study=HPOStudyConfig(),
        )
