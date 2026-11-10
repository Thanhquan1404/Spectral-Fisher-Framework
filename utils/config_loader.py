"""
Hierarchical Configuration Loader for SFF-OD.

Loads and merges config.yaml, datasets.yaml, models.yaml, and noise.yaml.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(path: Path | str) -> Dict[str, Any]:
    """Safely loads a YAML file into a Python dictionary."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# Convenience alias
load_yaml_config = load_yaml



class ConfigManager:
    """Manages hierarchical project configurations."""

    def __init__(self, config_dir: Path | str = "configs"):
        self.config_dir = Path(config_dir)

    def load_all(self) -> Dict[str, Any]:
        """Loads and merges all configuration files."""
        master_cfg = load_yaml(self.config_dir / "config.yaml")
        datasets_cfg = load_yaml(self.config_dir / "datasets.yaml")
        models_cfg = load_yaml(self.config_dir / "models.yaml")
        noise_cfg = load_yaml(self.config_dir / "noise.yaml")

        merged = {
            "system": master_cfg.get("system", {}),
            "preprocessing": master_cfg.get("preprocessing", {}),
            "cross_validation": master_cfg.get("cross_validation", {}),
            "logging": master_cfg.get("logging", {}),
            "output": master_cfg.get("output", {}),
            "dashboard": master_cfg.get("dashboard", {}),
            "domains": datasets_cfg.get("domains", {}),
            "models": models_cfg.get("models", {}),
            "noise_experiment": noise_cfg.get("noise_experiment", {}),
        }
        return merged
