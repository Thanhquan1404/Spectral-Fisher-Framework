"""ADBench-faithful 4-archetype synthetic outlier generator implementing SyntheticGeneratorPort."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from scipy.stats import gaussian_kde, norm, rankdata
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from sklearn.model_selection import train_test_split

from src.domain.entities.experiment_results import SyntheticGenerationSpec
from src.domain.ports.experiment_ports import SyntheticGeneratorPort


class AdbenchSyntheticGenerator(SyntheticGeneratorPort):
    """Generates Global, Cluster, Local, and Dependency synthetic outlier datasets."""

    @staticmethod
    def _clean_and_cap(
        X: Any,
        y: Any,
        *,
        max_samples: int | None,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32).ravel()
        if X_arr.ndim != 2:
            X_arr = X_arr.reshape(len(y_arr), -1)
        if len(X_arr) != len(y_arr):
            raise ValueError(f"Mismatched lengths: X={len(X_arr)}, y={len(y_arr)}.")
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        y_arr = (y_arr != 0).astype(np.int32)

        if max_samples is not None and len(y_arr) > max_samples:
            _, counts = np.unique(y_arr, return_counts=True)
            can_stratify = len(counts) >= 2 and int(np.min(counts)) >= 2
            if can_stratify:
                _, X_arr, _, y_arr = train_test_split(
                    X_arr,
                    y_arr,
                    test_size=int(max_samples),
                    stratify=y_arr,
                    random_state=int(seed),
                )
            else:
                rng = np.random.default_rng(int(seed))
                idx = rng.choice(len(y_arr), size=int(max_samples), replace=False)
                X_arr = X_arr[idx]
                y_arr = y_arr[idx]
        return X_arr, y_arr

    @staticmethod
    def _fit_bic_gmm(
        X_normal: np.ndarray,
        *,
        seed: int,
        max_components: int,
        max_fit_samples: int,
    ) -> tuple[GaussianMixture, str]:
        n_norm, n_features = X_normal.shape
        if n_norm > max_fit_samples:
            rng = np.random.default_rng(int(seed))
            idx = rng.choice(n_norm, size=int(max_fit_samples), replace=False)
            X_fit = X_normal[idx]
        else:
            X_fit = X_normal

        n_fit = len(X_fit)
        max_k = max(1, min(int(max_components), n_fit))

        # Prefer full covariance when sample count safely exceeds feature dimensionality;
        # fall back to tied or diag for high-D datasets (e.g. 17_InternetAds D=1555).
        cov_candidates = (
            ("full", "tied", "diag") if n_fit > n_features + 5 else ("tied", "diag")
        )

        last_exc: Exception | None = None
        for cov_type in cov_candidates:
            best_gmm: GaussianMixture | None = None
            best_bic = float("inf")
            for k in range(1, max_k + 1):
                try:
                    gmm = GaussianMixture(
                        n_components=k,
                        covariance_type=cov_type,
                        reg_covar=1e-4,
                        max_iter=100,
                        random_state=int(seed),
                    )
                    gmm.fit(X_fit)
                    bic = float(gmm.bic(X_fit))
                    if np.isfinite(bic) and bic < best_bic:
                        best_bic = bic
                        best_gmm = gmm
                except Exception as exc:
                    last_exc = exc
                    continue
            if best_gmm is not None:
                return best_gmm, f"gmm_{cov_type}_k{best_gmm.n_components}"

        raise RuntimeError(f"Failed to fit BIC GMM on normal data ({X_fit.shape}): {last_exc}")

    @staticmethod
    def _generate_global_outliers(
        X_normal_syn: np.ndarray,
        n_outliers: int,
        *,
        margin: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        n_features = X_normal_syn.shape[1]
        if n_outliers == 0:
            return np.empty((0, n_features), dtype=np.float64)
        col_min = np.min(X_normal_syn, axis=0)
        col_max = np.max(X_normal_syn, axis=0)
        span = col_max - col_min
        span = np.where(span > 1e-8, span, 1.0)
        low = col_min - float(margin) * span
        high = col_max + float(margin) * span
        return rng.uniform(low=low, high=high, size=(n_outliers, n_features))

    @staticmethod
    def _generate_cluster_outliers(
        gmm: GaussianMixture,
        n_outliers: int,
        *,
        alpha_cluster: float,
        seed: int,
    ) -> np.ndarray:
        n_features = gmm.means_.shape[1]
        if n_outliers == 0:
            return np.empty((0, n_features), dtype=np.float64)
        shifted = deepcopy(gmm)
        shifted.means_ = float(alpha_cluster) * shifted.means_
        shifted.random_state = int(seed) + 101
        X_out, _ = shifted.sample(n_samples=n_outliers)
        return np.asarray(X_out, dtype=np.float64)

    @staticmethod
    def _generate_local_outliers(
        gmm: GaussianMixture,
        n_outliers: int,
        *,
        alpha_local: float,
        seed: int,
    ) -> np.ndarray:
        n_features = gmm.means_.shape[1]
        if n_outliers == 0:
            return np.empty((0, n_features), dtype=np.float64)
        scaled = deepcopy(gmm)
        scaled.covariances_ = float(alpha_local) * scaled.covariances_
        scaled.precisions_cholesky_ = _compute_precision_cholesky(
            scaled.covariances_, scaled.covariance_type
        )
        scaled.random_state = int(seed) + 202
        X_out, _ = scaled.sample(n_samples=n_outliers)
        return np.asarray(X_out, dtype=np.float64)

    @staticmethod
    def _generate_dependency_pair(
        X_normal: np.ndarray,
        n_normal: int,
        n_outliers: int,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian Copula for normal dependency structure; independent 1D marginals for outliers."""
        n_orig, n_features = X_normal.shape

        # 1. Empirical rank-normal transform for each feature
        Z = np.empty((n_orig, n_features), dtype=np.float64)
        sorted_cols: list[np.ndarray] = []
        for j in range(n_features):
            col = X_normal[:, j]
            sorted_cols.append(np.sort(col))
            ranks = rankdata(col, method="average")
            u = np.clip((ranks - 0.5) / float(n_orig), 1e-6, 1.0 - 1e-6)
            Z[:, j] = norm.ppf(u)

        # 2. Regularized correlation matrix in Gaussian space
        if n_orig > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.corrcoef(Z, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            if corr.ndim == 0:
                corr = np.ones((1, 1), dtype=np.float64)
            np.fill_diagonal(corr, 1.0)
        else:
            corr = np.eye(n_features, dtype=np.float64)

        reg = 1e-4
        corr_reg = (1.0 - reg) * corr + reg * np.eye(n_features, dtype=np.float64)
        # Ensure exact symmetry
        corr_reg = 0.5 * (corr_reg + corr_reg.T)
        try:
            chol = np.linalg.cholesky(corr_reg)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(corr_reg)
            eigvals = np.maximum(eigvals, 1e-5)
            chol = eigvecs @ np.diag(np.sqrt(eigvals))

        # 3. Sample correlated normal instances and map back via inverse empirical CDF
        Z_syn = rng.standard_normal(size=(n_normal, n_features)) @ chol.T
        U_syn = norm.cdf(Z_syn)
        X_norm_syn = np.empty((n_normal, n_features), dtype=np.float64)
        grid = np.linspace(0.0, 1.0, n_orig)
        for j in range(n_features):
            X_norm_syn[:, j] = np.interp(U_syn[:, j], grid, sorted_cols[j])

        # 4. Sample independent 1D marginals via KDE (with empirical fallback for discrete/constant cols)
        X_out_syn = np.empty((n_outliers, n_features), dtype=np.float64)
        if n_outliers > 0:
            for j in range(n_features):
                col = X_normal[:, j]
                col_std = float(np.std(col))
                n_unique = len(np.unique(col))
                if col_std > 1e-8 and n_unique >= 10 and n_orig >= 10:
                    try:
                        # Subsample KDE fit if huge to keep generation fast
                        fit_col = (
                            rng.choice(col, size=min(10_000, n_orig), replace=False)
                            if n_orig > 10_000
                            else col
                        )
                        kde = gaussian_kde(fit_col)
                        X_out_syn[:, j] = kde.resample(n_outliers, seed=rng).ravel()
                        continue
                    except Exception:
                        pass
                X_out_syn[:, j] = rng.choice(col, size=n_outliers, replace=True)

        return X_norm_syn, X_out_syn

    def generate_archetype(
        self,
        X: Any,
        y: Any,
        *,
        dataset_name: str,
        archetype: str,
        spec: SyntheticGenerationSpec,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Generate (X_syn, y_syn, metadata) for one archetype from base dataset (X, y)."""
        if archetype not in ("global", "cluster", "local", "dependency"):
            raise ValueError(f"Unsupported synthetic archetype: {archetype!r}")

        X_clean, y_clean = self._clean_and_cap(
            X, y, max_samples=spec.max_samples, seed=spec.seed
        )
        X_normal = X_clean[y_clean == 0]
        n_normal = int(len(X_normal))
        n_outliers = int(np.sum(y_clean == 1))

        if n_normal < 2:
            raise ValueError(
                f"Dataset {dataset_name!r} has insufficient normal samples ({n_normal}) for synthetic generation."
            )

        rng = np.random.default_rng(int(spec.seed))

        if archetype == "dependency":
            X_norm_syn, X_out_syn = self._generate_dependency_pair(
                X_normal, n_normal, n_outliers, rng=rng
            )
            method = f"{spec.dependency_mode}_kde"
        else:
            gmm, gmm_tag = self._fit_bic_gmm(
                X_normal,
                seed=spec.seed,
                max_components=spec.gmm_max_components,
                max_fit_samples=spec.max_fit_samples,
            )
            gmm_norm = deepcopy(gmm)
            gmm_norm.random_state = int(spec.seed)
            X_norm_syn, _ = gmm_norm.sample(n_samples=n_normal)
            X_norm_syn = np.asarray(X_norm_syn, dtype=np.float64)

            if archetype == "global":
                X_out_syn = self._generate_global_outliers(
                    X_norm_syn, n_outliers, margin=spec.global_margin, rng=rng
                )
            elif archetype == "cluster":
                X_out_syn = self._generate_cluster_outliers(
                    gmm, n_outliers, alpha_cluster=spec.alpha_cluster, seed=spec.seed
                )
            else:  # local
                X_out_syn = self._generate_local_outliers(
                    gmm, n_outliers, alpha_local=spec.alpha_local, seed=spec.seed
                )
            method = gmm_tag

        X_syn = np.vstack([X_norm_syn, X_out_syn]).astype(np.float32)
        X_syn = np.nan_to_num(X_syn, nan=0.0, posinf=0.0, neginf=0.0)
        y_syn = np.concatenate(
            [np.zeros(n_normal, dtype=np.int32), np.ones(n_outliers, dtype=np.int32)]
        )

        # Deterministic permutation so normals and outliers are interleaved
        perm = rng.permutation(len(y_syn))
        X_syn = X_syn[perm]
        y_syn = y_syn[perm]

        meta: dict[str, Any] = {
            "dataset_name": dataset_name,
            "archetype": archetype,
            "n_samples": int(len(y_syn)),
            "n_features": int(X_syn.shape[1]),
            "n_normal": n_normal,
            "n_outliers": n_outliers,
            "generator_method": method,
            "seed": int(spec.seed),
        }
        return X_syn, y_syn, meta
