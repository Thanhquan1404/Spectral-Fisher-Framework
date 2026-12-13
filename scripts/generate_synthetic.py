#!/usr/bin/env python3
"""Clean Architecture CLI to generate ADBench 4-archetype synthetic outlier datasets (.npz)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.domain.entities.experiment_results import SyntheticGenerationSpec
from src.infrastructure.data.adbench_repository import AdbenchDataRepository
from src.infrastructure.data.synthetic_generator import AdbenchSyntheticGenerator
from src.shared_helpers.config_loader import load_yaml_file

ARCHETYPE_SUBDIRS: dict[str, str] = {
    "global": "global_outliers_datasets",
    "cluster": "cluster_outliers_datasets",
    "local": "local_outliers_datasets",
    "dependency": "dependency_outliers_datasets",
}


def _generate_one_task(
    source_root: str,
    source_subdir: str,
    output_dir: str,
    dataset_name: str,
    archetype: str,
    spec_dict: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    out_folder = Path(output_dir) / ARCHETYPE_SUBDIRS[archetype]
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / f"{dataset_name}.npz"

    if out_path.exists() and not overwrite:
        with np.load(out_path, allow_pickle=True) as existing:
            X_ex = existing["X"]
            y_ex = existing["y"]
            return {
                "dataset_name": dataset_name,
                "archetype": archetype,
                "output_path": out_path.as_posix(),
                "n_samples": int(len(y_ex)),
                "n_features": int(X_ex.shape[1]),
                "n_normal": int(np.sum(y_ex == 0)),
                "n_outliers": int(np.sum(y_ex != 0)),
                "generator_method": "skipped_existing",
                "seed": int(spec_dict["seed"]),
                "elapsed_sec": 0.0,
            }

    t0 = time.perf_counter()
    repo = AdbenchDataRepository(data_root=source_root)
    loaded = repo.load_dataset(source_subdir, dataset_name)
    spec = SyntheticGenerationSpec(**spec_dict)
    gen = AdbenchSyntheticGenerator()
    X_syn, y_syn, meta = gen.generate_archetype(
        loaded.X,
        loaded.y,
        dataset_name=dataset_name,
        archetype=archetype,
        spec=spec,
    )
    np.savez_compressed(out_path, X=X_syn, y=y_syn)
    meta["output_path"] = out_path.as_posix()
    meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 4 ADBench synthetic outlier scenarios (.npz) from Classical datasets."
    )
    parser.add_argument(
        "--config",
        default="configs/adbench/synthetic.yaml",
        help="Synthetic dataset pool & generation config YAML (default: configs/adbench/synthetic.yaml).",
    )
    parser.add_argument(
        "--source-root",
        default="adbench",
        help="Root directory containing source Classical/ datasets (default: adbench).",
    )
    parser.add_argument(
        "--source-subdir",
        default="Classical",
        help="Subdirectory under source-root containing .npz files (default: Classical).",
    )
    parser.add_argument(
        "--output-dir",
        default="adbench/Synthetic_datasets",
        help="Target base directory for synthetic datasets (default: adbench/Synthetic_datasets).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional subset of dataset stems (e.g. 14_glass 21_Lymphography).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        choices=list(ARCHETYPE_SUBDIRS.keys()),
        help="Archetype scenarios to generate (default: all 4).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all configured datasets across all selected scenarios.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (default: from config).")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional stratified sample cap per generated dataset (e.g. 10000); 0 disables cap.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel worker processes (0 = auto os.cpu_count() - 1; 1 = sequential).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npz files if present.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing synthetic scenario subdirectories before generating cleanly.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify every generated .npz file for finite values, shape, and non-zero labels.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_yaml_file(args.config)
    gen_cfg = cfg.get("generation", {})

    archetypes = tuple(args.scenarios or gen_cfg.get("archetypes") or list(ARCHETYPE_SUBDIRS.keys()))
    datasets = list(args.datasets or cfg.get("datasets") or [])
    if not datasets:
        repo = AdbenchDataRepository(data_root=args.source_root)
        datasets = list(repo.list_available_datasets(args.source_subdir))

    seed = int(args.seed if args.seed is not None else gen_cfg.get("seed", 42))
    raw_cap = args.max_samples if args.max_samples is not None else gen_cfg.get("max_samples")
    max_samples = None if (raw_cap is None or int(raw_cap) <= 0) else int(raw_cap)

    spec = SyntheticGenerationSpec(
        archetypes=archetypes,
        seed=seed,
        gmm_max_components=int(gen_cfg.get("gmm_max_components", 5)),
        alpha_cluster=float(gen_cfg.get("alpha_cluster", 5.0)),
        alpha_local=float(gen_cfg.get("alpha_local", 5.0)),
        global_margin=float(gen_cfg.get("global_margin", 0.1)),
        max_fit_samples=int(gen_cfg.get("max_fit_samples", 50_000)),
        max_samples=max_samples,
        dependency_mode=str(gen_cfg.get("dependency_mode", "gaussian_copula")),
    )
    spec_dict = {
        "archetypes": spec.archetypes,
        "seed": spec.seed,
        "gmm_max_components": spec.gmm_max_components,
        "alpha_cluster": spec.alpha_cluster,
        "alpha_local": spec.alpha_local,
        "global_margin": spec.global_margin,
        "max_fit_samples": spec.max_fit_samples,
        "max_samples": spec.max_samples,
        "dependency_mode": spec.dependency_mode,
    }

    out_base = Path(args.output_dir)
    if args.clean:
        for arch in archetypes:
            target = out_base / ARCHETYPE_SUBDIRS[arch]
            if target.exists():
                shutil.rmtree(target)
                print(f"[CLEAN] Removed {target}")
    out_base.mkdir(parents=True, exist_ok=True)

    tasks = [(ds, arch) for arch in archetypes for ds in datasets]
    n_workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 2) - 1)
    overwrite = bool(args.overwrite or args.clean)
    print(
        f"[SYNTHETIC] Generating {len(tasks)} datasets ({len(datasets)} x {len(archetypes)} archetypes) "
        f"| seed={spec.seed} | max_samples={spec.max_samples} | workers={n_workers}"
    )

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    if n_workers == 1:
        for idx, (ds, arch) in enumerate(tasks, 1):
            meta = _generate_one_task(
                args.source_root,
                args.source_subdir,
                args.output_dir,
                ds,
                arch,
                spec_dict,
                overwrite,
            )
            results.append(meta)
            print(
                f"  [{idx}/{len(tasks)}] {arch:10s} | {ds:20s} -> "
                f"N={meta['n_samples']}, D={meta['n_features']}, anom={meta['n_outliers']} "
                f"({meta['generator_method']}, {meta['elapsed_sec']:.2f}s)"
            )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {
                pool.submit(
                    _generate_one_task,
                    args.source_root,
                    args.source_subdir,
                    args.output_dir,
                    ds,
                    arch,
                    spec_dict,
                    overwrite,
                ): (ds, arch)
                for ds, arch in tasks
            }
            for idx, fut in enumerate(as_completed(futs), 1):
                ds, arch = futs[fut]
                meta = fut.result()
                results.append(meta)
                print(
                    f"  [{idx}/{len(tasks)}] {arch:10s} | {ds:20s} -> "
                    f"N={meta['n_samples']}, D={meta['n_features']}, anom={meta['n_outliers']} "
                    f"({meta['generator_method']}, {meta['elapsed_sec']:.2f}s)"
                )

    results.sort(key=lambda r: (r["archetype"], r["dataset_name"]))

    if args.verify:
        for meta in results:
            p = Path(meta["output_path"])
            if not p.is_file():
                raise FileNotFoundError(f"Missing generated file: {p}")
            with np.load(p, allow_pickle=True) as arr:
                X_chk, y_chk = arr["X"], arr["y"]
                if not np.all(np.isfinite(X_chk)):
                    raise ValueError(f"Non-finite values in {p}")
                if len(X_chk) != len(y_chk) or len(y_chk) == 0:
                    raise ValueError(f"Invalid shape in {p}: X={X_chk.shape}, y={y_chk.shape}")
                if np.sum(y_chk == 0) == 0 or np.sum(y_chk == 1) == 0:
                    raise ValueError(f"Missing class 0 or 1 in {p}")
        print(f"[VERIFY] All {len(results)} .npz synthetic datasets verified cleanly.")

    manifest = {
        "seed": spec.seed,
        "max_samples": spec.max_samples,
        "archetypes": list(archetypes),
        "n_datasets_per_archetype": len(datasets),
        "total_artifacts": len(results),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "artifacts": results,
    }
    manifest_path = out_base / "generation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved manifest to {manifest_path} in {manifest['total_elapsed_sec']:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
