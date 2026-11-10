"""
Multi-Dimensional Spectral Distance Calculator.

Calculates geometric metrics relative to the normal distribution centroid in
multi-dimensional feature/subspace representations. Measures anomaly sensitivity
across relative percentage distance bands (5%-15% subtle, 15%-30% near,
30%-60% medium, >60% far).
"""

from __future__ import annotations
import numpy as np


def compute_spectral_centroid_metrics(
    Z_train_normal: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    y_predict: np.ndarray,
    X_test_orig: np.ndarray | None = None,
    X_train_orig: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute multi-dimensional centroid distance metrics and banded distance recall.

    Parameters
    ----------
    Z_train_normal : ndarray of shape (n_train_normal, d)
        Normal training instances in multi-dimensional feature or subspace.
    Z_test : ndarray of shape (n_test, d)
        Test instances in multi-dimensional space.
    y_test : ndarray of shape (n_test,)
        Ground truth labels (0 = inlier, 1 = outlier).
    y_predict : ndarray of shape (n_test,)
        Binary predicted labels.
    X_test_orig : ndarray of shape (n_test, D), optional
        Original feature space test points (for spectral amplification ratio).
    X_train_orig : ndarray of shape (n_train_normal, D), optional
        Original feature space train points.

    Returns
    -------
    metrics : dict[str, float]
        Dictionary of distance-to-centroid parameters and tiered recalls.
    """
    Z_train_normal = np.asarray(Z_train_normal, dtype=np.float64)
    Z_test = np.asarray(Z_test, dtype=np.float64)
    y_test = np.asarray(y_test).ravel()
    y_predict = np.asarray(y_predict).ravel()

    # 1. Compute Normal Centroid and Normal Dispersion Radius
    mu_normal = np.mean(Z_train_normal, axis=0)
    train_dists_to_centroid = np.linalg.norm(Z_train_normal - mu_normal, axis=1)
    R_normal = float(np.mean(train_dists_to_centroid))
    R_safe = max(R_normal, 1e-10)

    # 2. Test Distances to Normal Centroid
    test_dists_to_centroid = np.linalg.norm(Z_test - mu_normal, axis=1)

    idx_inliers = np.where(y_test == 0)[0]
    idx_anomalies = np.where(y_test == 1)[0]

    d_inlier_mean = float(np.mean(test_dists_to_centroid[idx_inliers])) if len(idx_inliers) > 0 else R_normal
    d_anomaly_mean = float(np.mean(test_dists_to_centroid[idx_anomalies])) if len(idx_anomalies) > 0 else R_normal

    # Contrast ratio and separation margin
    contrast_ratio = d_anomaly_mean / max(d_inlier_mean, 1e-10)
    separation_margin = d_anomaly_mean - d_inlier_mean

    # Relative percentage offset of anomalies: ((d - R)/R) * 100%
    if len(idx_anomalies) > 0:
        anom_dists = test_dists_to_centroid[idx_anomalies]
        anom_offsets_pct = ((anom_dists - R_normal) / R_safe) * 100.0
        mean_anom_offset_pct = float(np.mean(anom_offsets_pct))

        # Banded Recall Calculations
        def calc_band_recall(low_pct: float, high_pct: float) -> float:
            mask = (anom_offsets_pct >= low_pct) & (anom_offsets_pct < high_pct)
            total_in_band = np.sum(mask)
            if total_in_band == 0:
                return 1.0  # Perfect/vacuous recall if no anomaly lies in this band
            correct = np.sum(y_predict[idx_anomalies[mask]] == 1)
            return float(correct / total_in_band)

        recall_near_5_15 = calc_band_recall(5.0, 15.0)
        recall_near_15_30 = calc_band_recall(15.0, 30.0)
        recall_medium_30_60 = calc_band_recall(30.0, 60.0)
        # Far (> 60%)
        mask_far = anom_offsets_pct >= 60.0
        total_far = np.sum(mask_far)
        recall_far_60_plus = float(np.sum(y_predict[idx_anomalies[mask_far]] == 1) / total_far) if total_far > 0 else 1.0

    else:
        mean_anom_offset_pct = 0.0
        recall_near_5_15 = 1.0
        recall_near_15_30 = 1.0
        recall_medium_30_60 = 1.0
        recall_far_60_plus = 1.0

    # 3. Compute Spectral Amplification Factor (subspace vs original space)
    amplification = 1.0
    if X_test_orig is not None and X_train_orig is not None and len(idx_anomalies) > 0:
        mu_orig = np.mean(X_train_orig, axis=0)
        R_orig = max(float(np.mean(np.linalg.norm(X_train_orig - mu_orig, axis=1))), 1e-10)
        d_orig_anom = np.mean(np.linalg.norm(X_test_orig[idx_anomalies] - mu_orig, axis=1))
        offset_orig = max(((d_orig_anom - R_orig) / R_orig), 1e-5)
        offset_subspace = max(((d_anomaly_mean - R_normal) / R_safe), 1e-5)
        amplification = float(offset_subspace / offset_orig)

    return {
        "normal_dispersion_radius": round(R_normal, 4),
        "anomaly_mean_dist_centroid": round(d_anomaly_mean, 4),
        "inlier_mean_dist_centroid": round(d_inlier_mean, 4),
        "anomaly_mean_rel_offset_pct": round(mean_anom_offset_pct, 2),
        "centroid_contrast_ratio": round(contrast_ratio, 4),
        "centroid_separation_margin": round(separation_margin, 4),
        "recall_near_5_15pct": round(recall_near_5_15, 4),
        "recall_near_15_30pct": round(recall_near_15_30, 4),
        "recall_medium_30_60pct": round(recall_medium_30_60, 4),
        "recall_far_60pct_plus": round(recall_far_60_plus, 4),
        "spectral_amplification_factor": round(amplification, 4),
    }
