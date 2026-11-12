"""Single-responsibility loader for Channel 2 dashboard configuration YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.domain.entities.observability import (
    DashboardComparisonConfig,
    DashboardConfig,
    DashboardThemeConfig,
)
from src.shared_helpers.config_loader import deep_merge_dicts, load_yaml_file


def _str_dict(defaults: Mapping[str, str], override: Any) -> dict[str, str]:
    merged = dict(defaults)
    if isinstance(override, Mapping):
        for key, value in override.items():
            merged[str(key)] = str(value)
    return merged


def load_dashboard_config(config_path: str | Path | None = None) -> DashboardConfig:
    """Load configs/external/dashboard.yaml into validated DashboardConfig."""
    default_cfg = DashboardConfig()
    if config_path is None:
        candidate = Path("configs/external/dashboard.yaml")
        if not candidate.exists():
            return default_cfg
        raw = load_yaml_file(candidate)
    else:
        raw = load_yaml_file(Path(config_path))

    runtime_raw = raw.get("runtime", {})
    comp_raw = raw.get("comparison_panel", {})
    theme_raw = raw.get("theme", {})

    default_comp = default_cfg.comparison_panel
    comparison_panel = DashboardComparisonConfig(
        title=str(comp_raw.get("title", default_comp.title)),
        ranking_metric=str(comp_raw.get("ranking_metric", default_comp.ranking_metric)),
        visible_metrics=tuple(
            str(m) for m in comp_raw.get("visible_metrics", default_comp.visible_metrics)
        ),
        score_as_percent=bool(comp_raw.get("score_as_percent", default_comp.score_as_percent)),
        max_datasets_shown=(
            int(comp_raw["max_datasets_shown"])
            if "max_datasets_shown" in comp_raw and comp_raw["max_datasets_shown"] is not None
            else (None if "max_datasets_shown" in comp_raw else default_comp.max_datasets_shown)
        ),
    )

    default_theme = default_cfg.theme
    theme = DashboardThemeConfig(
        borders=_str_dict(default_theme.borders, theme_raw.get("borders")),
        lifecycle_badges=_str_dict(
            default_theme.lifecycle_badges, theme_raw.get("lifecycle_badges")
        ),
        accents=_str_dict(default_theme.accents, theme_raw.get("accents")),
    )

    merged_runtime = deep_merge_dicts(
        {"refresh_hz": default_cfg.refresh_hz, "stale_after_sec": default_cfg.stale_after_sec},
        runtime_raw if isinstance(runtime_raw, Mapping) else {},
    )
    return DashboardConfig(
        refresh_hz=float(merged_runtime["refresh_hz"]),
        stale_after_sec=float(merged_runtime["stale_after_sec"]),
        comparison_panel=comparison_panel,
        theme=theme,
    )
