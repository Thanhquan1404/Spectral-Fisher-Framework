"""
Dataset Registry and Benchmark Discovery Engine.

Reads configs/datasets.yaml, filters enabled domains and selected datasets,
and provides unified access to DatasetItem instances.
"""

from __future__ import annotations
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional

import yaml
from domain.entities import DatasetItem
from data_loaders.npz_loader import NpzDatasetLoader
from data_loaders.csv_loader import CsvDatasetLoader


class DatasetRegistry:
    """Manages dataset discovery based on configuration toggles."""

    def __init__(
        self,
        datasets_config: Optional[Dict[str, Any]] = None,
        root_dir: Path | str = ".",
    ) -> None:
        self.root_dir = Path(root_dir)
        if datasets_config is None:
            cfg_path = self.root_dir / "configs" / "datasets.yaml"
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    raw = yaml.safe_load(f) or {}
                self.config = raw.get("domains", raw)
            else:
                self.config = {}
        else:
            self.config = datasets_config.get("domains", datasets_config)

    def list_available(self, domain: str = "Classical") -> List[str]:
        """Lists all available dataset identifiers for a given domain."""
        primary_domain = domain.split("/")[0]
        domain_cfg = self.config.get(primary_domain, {})
        dtype = domain_cfg.get("type", "npz")

        if dtype == "npz":
            target_dir = self.root_dir / domain_cfg.get("dir", f"data/{primary_domain}")
            if not target_dir.is_dir():
                return []
            return sorted([f.stem for f in target_dir.glob("*.npz")])

        elif dtype == "csv":
            base_dir = self.root_dir / domain_cfg.get("base_dir", "data/Synthetic_datasets")
            if "/" in domain:
                scenario = domain.split("/")[1]
                target_dir = base_dir / scenario
            else:
                target_dir = base_dir
            if not target_dir.is_dir():
                return []
            names = set()
            for f in target_dir.glob("*_X.csv"):
                names.add(f.name[:-6])
            return sorted(list(names))

        return []

    def get_configured_datasets(self) -> List[tuple[str, str]]:
        """
        Returns list of (domain, dataset_name) pairs according to configuration.
        Honors `enabled` and `selected_datasets` rules.
        """
        configured = []

        for domain_name, domain_cfg in self.config.items():
            if not domain_cfg.get("enabled", False):
                continue

            dtype = domain_cfg.get("type", "npz")
            selected = domain_cfg.get("selected_datasets", []) or []

            if dtype == "npz":
                target_dir = self.root_dir / domain_cfg.get("dir", f"data/{domain_name}")
                if not target_dir.is_dir():
                    continue

                if selected:
                    for s in selected:
                        name = s.replace(".npz", "")
                        configured.append((domain_name, name))
                else:
                    for f in sorted(target_dir.glob("*.npz")):
                        configured.append((domain_name, f.stem))

            elif dtype == "csv":
                base_dir = self.root_dir / domain_cfg.get("base_dir", "data/Synthetic_datasets")
                scenarios = domain_cfg.get("scenarios", [])
                for scenario in scenarios:
                    scenario_dir = base_dir / scenario
                    if not scenario_dir.is_dir():
                        continue

                    subdomain = f"{domain_name}/{scenario}"
                    if selected:
                        for s in selected:
                            configured.append((subdomain, s))
                    else:
                        for x_file in sorted(scenario_dir.glob("*_X.csv")):
                            ds_name = x_file.name[:-6]
                            configured.append((subdomain, ds_name))

        return configured

    def load_dataset(self, name_or_domain: str, name_or_domain_2: Optional[str] = None, domain: Optional[str] = None) -> DatasetItem | None:
        """
        Loads a specific dataset using the appropriate loader.
        Supports both signatures:
          - load_dataset('14_glass', domain='Classical')
          - load_dataset('Classical', '14_glass')
        """
        if domain is not None:
            dataset_name = name_or_domain
            target_domain = domain
        elif name_or_domain_2 is not None:
            # Check which is domain and which is dataset name
            if name_or_domain in self.config:
                target_domain = name_or_domain
                dataset_name = name_or_domain_2
            else:
                dataset_name = name_or_domain
                target_domain = name_or_domain_2
        else:
            dataset_name = name_or_domain
            target_domain = "Classical"

        primary_domain = target_domain.split("/")[0]
        domain_cfg = self.config.get(primary_domain, {})
        dtype = domain_cfg.get("type", "npz")

        if dtype == "npz":
            target_dir = self.root_dir / domain_cfg.get("dir", f"data/{primary_domain}")
            loader = NpzDatasetLoader(target_dir)
            return loader.load(dataset_name, target_domain)

        elif dtype == "csv":
            base_dir = self.root_dir / domain_cfg.get("base_dir", "data/Synthetic_datasets")
            if "/" in target_domain:
                scenario = target_domain.split("/")[1]
                target_dir = base_dir / scenario
            else:
                target_dir = base_dir
            loader = CsvDatasetLoader(target_dir)
            return loader.load(dataset_name, target_domain)

        return None

    def iterate_datasets(self) -> Iterator[DatasetItem]:
        """Generator yielding all enabled DatasetItem objects."""
        for domain, name in self.get_configured_datasets():
            item = self.load_dataset(name, domain=domain)
            if item is not None:
                yield item
