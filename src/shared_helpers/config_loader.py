"""Single-responsibility hierarchical YAML loader and config composer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from src.domain.entities.experiment_config import (
    DataPoolConfig,
    ExperimentBundle,
    HPOBundle,
    HPOObjectiveConfig,
    HPOSplitConfig,
    HPOStudyConfig,
    ModelSpec,
    MonitoringConfig,
    PathsConfig,
    PreprocessingConfig,
    ProtocolConfig,
    ScenarioConfig,
)
from src.shared_helpers.hardware_resolver import resolve_hardware_profile


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and ensure its top-level value is a mapping."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"YAML configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {resolved}, got {type(data).__name__}.")
    return data


def deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating the inputs."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, Mapping):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_config_path(config_root: Path, candidate: str | Path) -> Path:
    path = Path(candidate)
    return path if path.is_absolute() else (config_root / path)


def _build_protocol(raw: Mapping[str, Any]) -> ProtocolConfig:
    prep_raw = raw.get("preprocessing", {})
    preprocessing = PreprocessingConfig(
        scaler=str(prep_raw.get("scaler", "StandardScaler")),
        fit_on_train_only=bool(prep_raw.get("fit_on_train_only", True)),
        available_scalers=tuple(prep_raw.get("available_scalers", ["StandardScaler"])),
    )
    return ProtocolConfig(
        n_splits=int(raw.get("n_splits", 5)),
        stratified=bool(raw.get("stratified", True)),
        base_seed=int(raw.get("base_seed", 42)),
        stochastic_seeds=tuple(int(s) for s in raw.get("stochastic_seeds", [42, 43, 44, 45, 46])),
        timing_repeats=int(raw.get("timing_repeats", 5)),
        calibration_nu=float(raw.get("calibration_nu", 0.1)),
        threshold_mode=str(raw.get("threshold_mode", "quantile")),
        preprocessing=preprocessing,
    )


def _build_paths(raw: Mapping[str, Any]) -> PathsConfig:
    return PathsConfig(
        data_root=str(raw.get("data_root", "adbench")),
        models_dir=str(raw.get("models_dir", "models")),
        outputs_experiments_dir=str(raw.get("outputs_experiments_dir", "outputs/experiments")),
        outputs_hpo_dir=str(raw.get("outputs_hpo_dir", "outputs/hpo")),
        logs_dir=str(raw.get("logs_dir", "logs")),
    )


def _build_monitoring(raw: Mapping[str, Any]) -> MonitoringConfig:
    return MonitoringConfig(
        progress_state_filename=str(raw.get("progress_state_filename", "progress_state.json")),
        refresh_hz=float(raw.get("refresh_hz", 4.0)),
        log_level=str(raw.get("log_level", "INFO")),
    )


def _build_data_pool(raw: Mapping[str, Any]) -> DataPoolConfig:
    known_keys = {
        "pool_name",
        "subdir",
        "enabled",
        "max_samples",
        "datasets",
        "selected_datasets",
        "subset_sizes",
    }
    extra = {k: deepcopy(v) for k, v in raw.items() if k not in known_keys}
    return DataPoolConfig(
        pool_name=str(raw["pool_name"]),
        subdir=str(raw["subdir"]),
        enabled=bool(raw.get("enabled", True)),
        max_samples=int(raw["max_samples"]) if raw.get("max_samples") is not None else None,
        datasets=tuple(str(d) for d in raw.get("datasets", [])),
        selected_datasets=tuple(str(d) for d in raw.get("selected_datasets", [])),
        subset_sizes=tuple(int(n) for n in raw.get("subset_sizes", [])),
        extra=extra,
    )


def _build_models(model_paths: Sequence[Path]) -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for path in model_paths:
        raw = load_yaml_file(path)
        group = str(raw["group"])
        for model_name, cfg in raw.get("models", {}).items():
            if model_name in specs:
                raise ValueError(f"Duplicate model key {model_name!r} across model configs.")
            specs[model_name] = ModelSpec(
                name=model_name,
                group=group,
                family=str(cfg["family"]),
                adapter=str(cfg["adapter"]),
                deterministic=bool(cfg.get("deterministic", True)),
                device_policy=str(cfg.get("device_policy", "cpu")),
                params=deepcopy(dict(cfg.get("params", {}))),
            )
    return specs


def _build_scenario(raw: Mapping[str, Any]) -> ScenarioConfig:
    return ScenarioConfig(
        scenario_name=str(raw["scenario_name"]),
        rq_id=str(raw["rq_id"]),
        description=str(raw.get("description", "")),
        metrics=tuple(str(m) for m in raw.get("metrics", ["roc_auc", "pr_auc", "f1"])),
        statistical_tests=tuple(str(t) for t in raw.get("statistical_tests", [])),
        stressors=deepcopy(dict(raw.get("stressors", {}))),
        options=deepcopy(dict(raw.get("options", {}))),
    )


def load_experiment_bundle(
    *,
    config_root: str | Path = "configs",
    preset_config: str | Path | None = None,
    run_name: str | None = None,
    data_config: str | Path | None = None,
    model_configs: Sequence[str | Path] | None = None,
    scenario_config: str | Path | None = None,
    hardware_profile: str | None = None,
    hardware_probe: Mapping[str, Any] | None = None,
) -> ExperimentBundle:
    """Compose default + data + model + scenario (+ optional experiment preset) into ExperimentBundle."""
    root = Path(config_root)
    defaults = load_yaml_file(root / "default.yaml")

    preset_name: str | None = None
    overrides: dict[str, Any] = {}
    resolved_data_ref = data_config
    resolved_model_refs = list(model_configs) if model_configs is not None else []
    resolved_scenario_ref = scenario_config

    if preset_config is not None:
        preset_raw = load_yaml_file(_resolve_config_path(root, preset_config))
        preset_name = str(preset_raw.get("preset_name", Path(preset_config).stem))
        source_block: Mapping[str, Any] = preset_raw
        if "runs" in preset_raw:
            runs = preset_raw["runs"]
            if not run_name:
                available_runs = ", ".join(runs.keys())
                raise ValueError(
                    f"Multi-run preset {preset_name!r} requires run_name. Available: {available_runs}"
                )
            if run_name not in runs:
                raise KeyError(f"Run {run_name!r} not found in preset {preset_name!r}.")
            source_block = runs[run_name]
            preset_name = f"{preset_name}:{run_name}"

        resolved_data_ref = resolved_data_ref or source_block.get("data_config")
        if not resolved_model_refs:
            resolved_model_refs = list(source_block.get("model_configs", []))
        resolved_scenario_ref = resolved_scenario_ref or source_block.get("scenario_config")
        overrides = dict(source_block.get("overrides", preset_raw.get("overrides", {})))

    if not resolved_data_ref or not resolved_model_refs or not resolved_scenario_ref:
        raise ValueError("data_config, at least one model_config, and scenario_config are required.")

    merged_defaults = deep_merge_dicts(
        defaults,
        {k: v for k, v in overrides.items() if k in {"hardware", "protocol", "paths", "monitoring"}},
    )
    data_raw = deep_merge_dicts(
        load_yaml_file(_resolve_config_path(root, resolved_data_ref)),
        overrides.get("adbench", overrides.get("data", {})),
    )
    scenario_raw = deep_merge_dicts(
        load_yaml_file(_resolve_config_path(root, resolved_scenario_ref)),
        overrides.get("scenario", {}),
    )
    model_paths = [_resolve_config_path(root, ref) for ref in resolved_model_refs]

    hardware = resolve_hardware_profile(
        merged_defaults["hardware"],
        explicit_profile=hardware_profile,
        probe=hardware_probe,
    )
    return ExperimentBundle(
        preset_name=preset_name,
        hardware=hardware,
        protocol=_build_protocol(merged_defaults["protocol"]),
        paths=_build_paths(merged_defaults["paths"]),
        monitoring=_build_monitoring(merged_defaults["monitoring"]),
        data_pool=_build_data_pool(data_raw),
        models=_build_models(model_paths),
        scenario=_build_scenario(scenario_raw),
    )


def load_hpo_bundle(
    *,
    config_root: str | Path = "configs",
    hpo_config: str | Path = "hpo/default_hpo.yaml",
    space_configs: Sequence[str | Path] | None = None,
    hardware_profile: str | None = None,
    hardware_probe: Mapping[str, Any] | None = None,
) -> HPOBundle:
    """Load strictly isolated HPO settings and search spaces without mixing experiment presets."""
    root = Path(config_root)
    defaults = load_yaml_file(root / "default.yaml")
    hpo_raw = load_yaml_file(_resolve_config_path(root, hpo_config))

    spaces_dir = root.parent / hpo_raw.get("search_spaces_dir", "configs/hpo/spaces")
    if not spaces_dir.exists():
        spaces_dir = root / "hpo" / "spaces"

    target_space_paths: list[Path]
    if space_configs is not None:
        target_space_paths = [_resolve_config_path(root, ref) for ref in space_configs]
    else:
        target_space_paths = sorted(spaces_dir.glob("*.yaml"))

    merged_spaces: dict[str, dict[str, Any]] = {}
    for space_path in target_space_paths:
        raw_space = load_yaml_file(space_path)
        for model_name, space_def in raw_space.get("search_spaces", {}).items():
            merged_spaces[model_name] = deepcopy(dict(space_def))

    split_raw = hpo_raw.get("split", {})
    obj_raw = hpo_raw.get("objective", {})
    study_raw = hpo_raw.get("study", {})

    hardware = resolve_hardware_profile(
        defaults["hardware"],
        explicit_profile=hardware_profile,
        probe=hardware_probe,
    )
    return HPOBundle(
        isolated=bool(hpo_raw.get("isolated", False)),
        study_prefix=str(hpo_raw.get("study_prefix", "sff_od_hpo")),
        output_dir=str(hpo_raw.get("output_dir", "outputs/hpo")),
        hardware=hardware,
        split=HPOSplitConfig(
            train_ratio=float(split_raw.get("train_ratio", 0.60)),
            val_ratio=float(split_raw.get("val_ratio", 0.20)),
            test_ratio=float(split_raw.get("test_ratio", 0.20)),
            stratified=bool(split_raw.get("stratified", True)),
            random_state=int(split_raw.get("random_state", 42)),
        ),
        objective=HPOObjectiveConfig(
            primary_metric=str(obj_raw.get("primary_metric", "pr_auc")),
            fallback_metric=str(obj_raw.get("fallback_metric", "f1")),
            direction=str(obj_raw.get("direction", "maximize")),
        ),
        study=HPOStudyConfig(
            sampler=str(study_raw.get("sampler", "tpe")),
            n_trials=int(study_raw.get("n_trials", 30)),
            timeout_sec=int(study_raw["timeout_sec"]) if study_raw.get("timeout_sec") is not None else None,
            n_jobs=int(study_raw.get("n_jobs", 1)),
        ),
        search_spaces=merged_spaces,
    )
