"""Verification tests for RQ2 checkpoint streaming, resume support, and fit-reuse."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.domain.entities.experiment_results import (
    EvaluationMetrics,
    RQ2UnitResult,
    UnitResourceMetrics,
)
from src.infrastructure.persistence.rq2_checkpoint_store import RQ2CheckpointStore


def test_checkpoint_store_append_and_load(tmp_path: Path) -> None:
    store = RQ2CheckpointStore(checkpoints_dir=tmp_path / "checkpoints")

    unit1 = RQ2UnitResult(
        run_id="run_test",
        dataset_name="1_ALOI",
        model_name="DRLAD",
        model_family="deep",
        deterministic=False,
        stressor="duplicate_features",
        noise_level=1.0,
        fold_index=1,
        seed=42,
        threshold=0.85,
        metrics=EvaluationMetrics(
            aucpr=0.91,
            aucroc=0.95,
            accuracy=0.88,
            mcc=0.75,
            f1=0.82,
            precision=0.80,
            recall=0.84,
        ),
        resources=UnitResourceMetrics(
            time_train=0.25,
            time_test=0.05,
            time_total=0.30,
            peak_memory_mb=120.0,
            memory_delta_mb=5.0,
        ),
        status="OK",
    )

    store.record_unit(unit1)

    completed = store.load_completed_units("duplicate_features")
    assert len(completed) == 1
    key = ("1_ALOI", "DRLAD", 1.0, 1, 42)
    assert key in completed
    loaded_unit = completed[key]
    assert loaded_unit.dataset_name == "1_ALOI"
    assert loaded_unit.metrics is not None
    assert loaded_unit.metrics.aucpr == pytest.approx(0.91)
    assert loaded_unit.resources is not None
    assert loaded_unit.resources.time_train == pytest.approx(0.25)


def test_rq2_resume_fast_skips_completed_datasets_without_loading(tmp_path: Path) -> None:
    import numpy as np

    from src.application.scenarios.rq2_robustness import RQ2RobustnessUseCase
    from src.domain.entities.experiment_config import (
        DataPoolConfig,
        ExperimentBundle,
        HardwareProfile,
        ModelSpec,
        MonitoringConfig,
        PathsConfig,
        PreprocessingConfig,
        ProtocolConfig,
        ScenarioConfig,
    )
    from src.domain.entities.experiment_results import DataFold, LoadedDataset
    from src.domain.entities.model_runtime import ModelCapabilities
    from src.infrastructure.data.noise_injector import AdbenchNoiseInjector

    class _CountingRepo:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
            return ("ds_done", "ds_todo")

        def load_dataset(self, subdir: str, dataset_name: str, *, max_samples=None, seed: int = 42) -> LoadedDataset:
            self.calls.append(dataset_name)
            X = np.random.RandomState(42).randn(20, 4).astype(np.float32)
            y = np.array([0] * 16 + [1] * 4, dtype=np.int32)
            return LoadedDataset(
                name=dataset_name,
                subdir=subdir,
                X=X,
                y=y,
                n_samples=20,
                n_features=4,
                outlier_count=4,
            )

    class _Splitter:
        def split_stratified(self, X, y, *, n_splits: int, shuffle: bool = True, seed: int = 42):
            return [
                DataFold(fold_index=1, X_train=X[:10], y_train=y[:10], X_test=X[10:], y_test=y[10:]),
                DataFold(fold_index=2, X_train=X[10:], y_train=y[10:], X_test=X[:10], y_test=y[:10]),
            ]

    class _Prep:
        def fit_transform_fold(self, X_train, X_test, *, scaler_name: str, seed: int = 42, drop_constant: bool = True):
            return X_train, X_test, 0

    class _Det:
        def __init__(self) -> None:
            self.offloaded = False
            self.released = False

        @property
        def model_name(self) -> str:
            return "DetA"

        @property
        def model_family(self) -> str:
            return "classical"

        @property
        def resolved_device(self) -> str:
            return "cpu"

        @property
        def capabilities(self) -> ModelCapabilities:
            return ModelCapabilities(deterministic=True, device_policy="cpu")

        def fit(self, X, y=None):
            return self

        def decision_function(self, X):
            return np.zeros(len(X), dtype=np.float32)

        def offload_to_cpu(self) -> None:
            self.offloaded = True

        def release_resources(self) -> None:
            self.released = True

    class _Factory:
        def __init__(self) -> None:
            self.created: list[_Det] = []

        def create_detector(self, spec, *, hardware=None, seed=None, params_override=None):
            d = _Det()
            self.created.append(d)
            return d

    class _ResTracker:
        def measure_call(self, fn):
            return fn(), 0.01, 10.0, 0.1

    class _MetricEval:
        def evaluate(self, y_true, scores, *, threshold=None):
            return EvaluationMetrics(aucpr=0.5, aucroc=0.5, accuracy=0.5, mcc=0.0, f1=0.5, precision=0.5, recall=0.5)

    class _StatTest:
        def analyze(self, *args, **kwargs):
            return []

    class _Store:
        def save_rq2_results(self, **kwargs):
            return {}

    ckpt_store = RQ2CheckpointStore(checkpoints_dir=tmp_path / "outputs" / "RQ2" / "r1" / "checkpoints")
    for fold_idx in (1, 2):
        ckpt_store.record_unit(
            RQ2UnitResult(
                run_id="r1",
                dataset_name="ds_done",
                model_name="DetA",
                model_family="classical",
                deterministic=True,
                stressor="duplicate_features",
                noise_level=1.0,
                fold_index=fold_idx,
                seed=42,
                threshold=0.0,
                metrics=EvaluationMetrics(aucpr=0.8, aucroc=0.9, accuracy=0.8, mcc=0.5, f1=0.7, precision=0.7, recall=0.7),
                resources=UnitResourceMetrics(time_train=0.1, time_test=0.01, time_total=0.11, peak_memory_mb=10.0, memory_delta_mb=0.1),
                status="OK",
            )
        )

    repo = _CountingRepo()
    factory = _Factory()
    use_case = RQ2RobustnessUseCase(
        data_repository=repo,
        cv_splitter=_Splitter(),
        preprocessor=_Prep(),
        noise_injector=AdbenchNoiseInjector(),
        model_factory=factory,
        resource_tracker=_ResTracker(),
        metric_evaluator=_MetricEval(),
        statistical_tester=_StatTest(),
        result_store=_Store(),
        checkpoint_store=ckpt_store,
        use_fit_reuse=True,
        resume=True,
    )

    bundle = ExperimentBundle(
        preset_name="test",
        hardware=HardwareProfile(name="cpu_only", device="cpu"),
        protocol=ProtocolConfig(n_splits=2, stochastic_seeds=(42,)),
        paths=PathsConfig(outputs_experiments_dir=str(tmp_path / "outputs")),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(pool_name="p", subdir="Classical", datasets=("ds_done", "ds_todo")),
        models={
            "DetA": ModelSpec(name="DetA", group="g", family="classical", adapter="a", deterministic=True, device_policy="cpu")
        },
        scenario=ScenarioConfig(
            scenario_name="rq2",
            rq_id="RQ2",
            stressors={"duplicate_features": {"enabled": True, "factors": [1, 2]}},
        ),
    )

    summary = use_case.execute(bundle, run_id="r1", render_figures=False)
    assert summary.succeeded_units == 8
    # ds_done was completely skipped at noise_level=1.0 (only loaded at noise_level=2.0)
    assert repo.calls == ["ds_todo", "ds_done", "ds_todo"]
    # Detectors cached during duplicate_features were offloaded and released at run end
    assert any(d.offloaded for d in factory.created)
    assert all(d.released for d in factory.created)
