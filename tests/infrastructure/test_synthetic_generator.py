"""Unit tests for ADBench 4-archetype synthetic generator and dual .npz/.csv repository."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.domain.entities.experiment_results import SyntheticGenerationSpec
from src.infrastructure.data.adbench_repository import AdbenchDataRepository
from src.infrastructure.data.synthetic_generator import AdbenchSyntheticGenerator


def _make_correlated_base(n_norm: int = 240, n_anom: int = 20, d: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_norm, 2))
    X_norm = np.column_stack(
        [
            z[:, 0],
            0.9 * z[:, 0] + 0.1 * rng.standard_normal(n_norm),
            -0.85 * z[:, 0] + 0.15 * rng.standard_normal(n_norm),
            z[:, 1],
            0.8 * z[:, 1] + 0.2 * rng.standard_normal(n_norm),
            np.zeros(n_norm),  # constant feature edge case
        ]
    )
    X_anom = rng.uniform(-4.0, 4.0, size=(n_anom, d))
    X = np.vstack([X_norm, X_anom]).astype(np.float32)
    y = np.concatenate([np.zeros(n_norm, dtype=np.int32), np.ones(n_anom, dtype=np.int32)])
    return X, y


@pytest.mark.parametrize("archetype", ["global", "cluster", "local", "dependency"])
def test_synthetic_generator_all_archetypes_reproducible_and_valid(archetype: str) -> None:
    X, y = _make_correlated_base()
    gen = AdbenchSyntheticGenerator()
    spec = SyntheticGenerationSpec(seed=42)

    X1, y1, meta1 = gen.generate_archetype(X, y, dataset_name="toy", archetype=archetype, spec=spec)
    X2, y2, _ = gen.generate_archetype(X, y, dataset_name="toy", archetype=archetype, spec=spec)

    assert X1.shape == X.shape
    assert y1.shape == y.shape
    assert X1.dtype == np.float32
    assert y1.dtype == np.int32
    assert np.all(np.isfinite(X1))
    assert int(np.sum(y1 == 0)) == int(np.sum(y == 0))
    assert int(np.sum(y1 == 1)) == int(np.sum(y == 1))
    assert meta1["archetype"] == archetype
    np.testing.assert_allclose(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_synthetic_generator_archetype_statistical_properties() -> None:
    X, y = _make_correlated_base(n_norm=300, n_anom=30, d=6)
    gen = AdbenchSyntheticGenerator()
    spec = SyntheticGenerationSpec(seed=42, alpha_cluster=5.0, alpha_local=5.0)

    # Cluster outliers should have significantly shifted norm relative to normals
    X_c, y_c, _ = gen.generate_archetype(X, y, dataset_name="toy", archetype="cluster", spec=spec)
    # Shift base away from zero to test multiplicative mean shift
    X_shifted = X + 2.0
    X_cs, y_cs, _ = gen.generate_archetype(
        X_shifted, y, dataset_name="toy", archetype="cluster", spec=spec
    )
    assert np.linalg.norm(X_cs[y_cs == 1].mean(axis=0)) > 2.0 * np.linalg.norm(
        X_cs[y_cs == 0].mean(axis=0)
    )

    # Local outliers should have larger variance than normals
    X_l, y_l, _ = gen.generate_archetype(X, y, dataset_name="toy", archetype="local", spec=spec)
    assert float(np.var(X_l[y_l == 1])) > 2.0 * float(np.var(X_l[y_l == 0]))

    # Dependency normals preserve strong corr(f0, f1) while anomalies break it
    X_d, y_d, _ = gen.generate_archetype(X, y, dataset_name="toy", archetype="dependency", spec=spec)
    corr_norm = abs(float(np.corrcoef(X_d[y_d == 0, 0], X_d[y_d == 0, 1])[0, 1]))
    corr_anom = abs(float(np.corrcoef(X_d[y_d == 1, 0], X_d[y_d == 1, 1])[0, 1]))
    assert corr_norm > 0.7
    assert corr_anom < corr_norm

    assert X_c.shape == X.shape


def test_synthetic_generator_high_dimensional_and_max_samples_cap() -> None:
    rng = np.random.default_rng(11)
    # D > N_normal edge case (like 17_InternetAds)
    X = rng.standard_normal((40, 80)).astype(np.float32)
    y = np.array([0] * 34 + [1] * 6, dtype=np.int32)
    gen = AdbenchSyntheticGenerator()
    spec = SyntheticGenerationSpec(seed=42, max_samples=30)

    for arch in ("global", "cluster", "local", "dependency"):
        Xs, ys, meta = gen.generate_archetype(X, y, dataset_name="highd", archetype=arch, spec=spec)
        assert Xs.shape == (30, 80)
        assert len(ys) == 30
        assert meta["n_outliers"] >= 1


def test_adbench_repository_supports_npz_and_legacy_csv(tmp_path: Path) -> None:
    sub = tmp_path / "Synthetic_datasets" / "global_outliers_datasets"
    sub.mkdir(parents=True)

    X_npz = np.ones((10, 3), dtype=np.float32)
    y_npz = np.array([0] * 8 + [1] * 2, dtype=np.int32)
    np.savez_compressed(sub / "ds_npz.npz", X=X_npz, y=y_npz)

    X_csv = np.full((12, 4), 2.0, dtype=np.float32)
    y_csv = np.array([0] * 10 + [1] * 2, dtype=np.int32)
    pd.DataFrame(X_csv).to_csv(sub / "ds_csv_X.csv", index=False)
    pd.DataFrame(y_csv).to_csv(sub / "ds_csv_y.csv", index=False)

    repo = AdbenchDataRepository(data_root=tmp_path)
    stems = repo.list_available_datasets("Synthetic_datasets/global_outliers_datasets")
    assert stems == ("ds_csv", "ds_npz")

    loaded_npz = repo.load_dataset("Synthetic_datasets/global_outliers_datasets", "ds_npz")
    assert loaded_npz.n_samples == 10 and loaded_npz.n_features == 3 and loaded_npz.outlier_count == 2

    loaded_csv = repo.load_dataset("Synthetic_datasets/global_outliers_datasets", "ds_csv")
    assert loaded_csv.n_samples == 12 and loaded_csv.n_features == 4 and loaded_csv.outlier_count == 2
