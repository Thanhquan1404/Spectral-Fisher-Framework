"""
Stratified K-Fold Cross-Validation Trial Runner.
Executes multi-fold trials for a model on a dataset with preprocessing, timing,
metric evaluation, spectral distance calculation, and event broadcasting.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, Optional
import numpy as np
from sklearn.model_selection import StratifiedKFold

from domain.entities import DatasetItem, FoldTrialRecord
from domain.metrics import compute_metrics
from domain.spectral_calculator import compute_spectral_centroid_metrics
from models.registry import create_model, get_model
from utils.logger import setup_logger
from .exporter import ResultsExporter
from .preprocessor import DataPreprocessor


class KFoldRunner:
    """Manages Stratified K-Fold evaluation for a model on a dataset."""

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        seed: int = 42,
        scaler_name: str = "StandardScaler",
        variance_threshold: float = 1e-6,
        max_samples: int = 10000,
        results_dir: str = "results",
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.seed = seed
        self.scaler_name = scaler_name
        self.variance_threshold = variance_threshold
        self.max_samples = max_samples
        self.event_callback = event_callback

        self.preprocessor = DataPreprocessor(
            scaler_name=self.scaler_name,
            variance_threshold=self.variance_threshold,
            max_samples=self.max_samples,
            random_state=self.seed,
        )
        self.exporter = ResultsExporter(results_root=results_dir)
        self.logger = setup_logger("SFF_OD")

    def run_kfold(
        self,
        item: DatasetItem,
        model_name: str,
        rq_name: str = "RQ1_realworld",
        model_params: Optional[Dict[str, Any]] = None,
        noise_type: str = "none",
        noise_value: float = 0.0,
    ) -> list[FoldTrialRecord]:
        """
        Execute full Stratified K-Fold CV across all folds for the given dataset and model.
        """
        model_params = model_params or {}
        X, y = item.X, item.y

        # Downsample if exceeding sample threshold
        X, y = self.preprocessor.downsample_if_needed(X, y)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed)
        records: list[FoldTrialRecord] = []

        self.logger.info(f"Running {self.n_splits}-Fold CV: {model_name} on {item.name} ({item.domain}) [Samples: {len(y)}, Feats: {X.shape[1]}]")

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            X_train_fold, y_train_fold = X[train_idx], y[train_idx]
            X_test_fold, y_test_fold = X[test_idx], y[test_idx]

            # Fit preprocessor strictly on train fold
            X_tr_clean, y_tr_clean, X_te_scaled, y_te = self.preprocessor.fit_transform_fold(
                X_train_fold, y_train_fold, X_test_fold, y_test_fold
            )

            # Instantiate and fit model
            model = get_model(model_name, **model_params)

            t0 = time.time()
            model.fit(X_tr_clean)
            t1 = time.time()
            time_train = float(t1 - t0)

            t2 = time.time()
            y_pred, y_scores = model.predict(X_te_scaled)
            t3 = time.time()
            time_test = float(t3 - t2)

            # Compute standard classification metrics
            perf_metrics = compute_metrics(y_te, y_pred, y_scores)

            # Extract spectral subspace coordinates if available (for SFF_OD or DVM)
            if hasattr(model, "transform"):
                try:
                    Z_tr = model.transform(X_tr_clean)
                    Z_te = model.transform(X_te_scaled)
                except Exception:
                    Z_tr, Z_te = X_tr_clean, X_te_scaled
            else:
                Z_tr, Z_te = X_tr_clean, X_te_scaled

            # Compute spectral centroid metrics & distance-banded recalls
            spectral_metrics = compute_spectral_centroid_metrics(
                Z_train_normal=Z_tr,
                Z_test=Z_te,
                y_test=y_te,
                y_predict=y_pred,
                X_train_orig=X_tr_clean,
                X_test_orig=X_te_scaled,
            )

            record = FoldTrialRecord(
                experiment_id=str(uuid.uuid4())[:8],
                timestamp=datetime.now().isoformat(),
                rq_name=rq_name,
                domain=item.domain,
                dataset=item.name,
                model=model_name,
                seed=self.seed,
                fold=fold,
                scaler=self.scaler_name,
                variance_threshold=self.variance_threshold,
                noise_type=noise_type,
                noise_value=noise_value,
                n_train_normal=int(len(X_tr_clean)),
                n_test_normal=int((y_te == 0).sum()),
                n_test_anomaly=int((y_te == 1).sum()),
                n_features_raw=int(X.shape[1]),
                n_features_proc=int(X_tr_clean.shape[1]),
                contamination_rate=round(float((y_te == 1).sum() / max(1, len(y_te))), 4),
                hyperparams=str(model_params),
                aucroc=perf_metrics["aucroc"],
                aucpr=perf_metrics["aucpr"],
                accuracy=perf_metrics["accuracy"],
                mcc=perf_metrics["mcc"],
                f1_score=perf_metrics["f1_score"],
                precision=perf_metrics["precision"],
                recall=perf_metrics["recall"],
                normal_dispersion_radius=spectral_metrics["normal_dispersion_radius"],
                anomaly_mean_dist_centroid=spectral_metrics["anomaly_mean_dist_centroid"],
                inlier_mean_dist_centroid=spectral_metrics["inlier_mean_dist_centroid"],
                anomaly_mean_rel_offset_pct=spectral_metrics["anomaly_mean_rel_offset_pct"],
                centroid_contrast_ratio=spectral_metrics["centroid_contrast_ratio"],
                centroid_separation_margin=spectral_metrics["centroid_separation_margin"],
                recall_near_5_15pct=spectral_metrics["recall_near_5_15pct"],
                recall_near_15_30pct=spectral_metrics["recall_near_15_30pct"],
                recall_medium_30_60pct=spectral_metrics["recall_medium_30_60pct"],
                recall_far_60pct_plus=spectral_metrics["recall_far_60pct_plus"],
                spectral_amplification_factor=spectral_metrics["spectral_amplification_factor"],
                time_train_sec=round(time_train, 4),
                time_test_sec=round(time_test, 4),
            )

            # Record into 3-tier results directory
            self.exporter.record_trial(record)
            records.append(record)

            self.logger.info(
                f"[{item.name} | Fold {fold}/{self.n_splits}] AUCROC: {record.aucroc:.4f} | "
                f"AUCPR: {record.aucpr:.4f} | MCC: {record.mcc:.4f} | Contrast: {record.centroid_contrast_ratio:.2f}x | "
                f"Subtle (5-15%): {record.recall_near_5_15pct*100:.1f}%"
            )

            # Dispatch live event to dashboard if callback registered
            if self.event_callback:
                self.event_callback({
                    "type": "trial_result",
                    "data": record.to_dict(),
                })

        return records
