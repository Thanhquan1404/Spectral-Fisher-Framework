"""Application unit tests for RQ3SyntheticUseCase using mocked Domain ports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.application.scenarios.rq3_synthetic import RQ3SyntheticUseCase
from src.application.services.fold_preparation import compute_rq3_model_unit_totals
from src.application.services.progress_tracker import (
    ProgressTracker,
    build_setup_summary_from_experiment,
)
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
from src.domain.entities.experiment_results import (
    DataFold,
    EvaluationMetrics,
    LoadedDataset,
    StatisticalTestReport,
)
from src.domain.entities.observability import ProgressState
from src.infrastructure.persistence.rq3_checkpoint_store import RQ3CheckpointStore


class _FakeRepo:
    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        return ("ds1", "ds2")

    def load_dataset(
        self, subdir: str, dataset_name: str, *, max_samples: int | None = None, seed: int = 42
    ) -> LoadedDataset:
        rng = np.random.default_rng(42)
        X = rng.standard_normal((30, 4)).astype(np.float32)
        y = np.array([0] * 24 + [1] * 6, dtype=np.int32)
        return LoadedDataset(
            name=dataset_name,
            subdir=subdir,
            X=X,
            y=y,
            n_samples=30,
            n_features=4,
            outlier_count=6,
        )


class _FakeSplitter:
    def split_stratified(self, X: Any, y: Any, *, n_splits: int, shuffle: bool = True, seed: int = 42):
        folds = []
        for idx in range(1, n_splits + 1):
            folds.append(
                DataFold(
                    fold_index=idx,
                    X_train=X[:20],
                    y_train=y[:20],
                    X_test=X[20:],
                    y_test=y[20:],
                )
            )
        return folds


class _FakePreprocessor:
    def fit_transform_fold(self, X_train: Any, X_test: Any, *, scaler_name: str, seed: int = 42, drop_constant: bool = True):
        return X_train, X_test, 0


class _FakeDetector:
    def __init__(self, bias: float) -> None:
        self.bias = bias

    def fit(self, X_train: Any, y_train: Any | None = None) -> None:
        return None

    def decision_function(self, X: Any) -> np.ndarray:
        return np.linalg.norm(X, axis=1) + self.bias


class _FakeModelFactory:
    def create_detector(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ):
        return _FakeDetector(bias=0.5 if spec.name == "SFF_OD" else 0.0)


class _FakeResourceTracker:
    def measure_call(self, fn):
        return fn(), 0.01, 64.0, 1.0


class _FakeEvaluator:
    def evaluate(self, y_true: Any, scores: Any, *, threshold: float) -> EvaluationMetrics:
        return EvaluationMetrics(
            aucroc=0.92,
            aucpr=0.85,
            accuracy=0.90,
            mcc=0.70,
            f1=0.80,
            precision=0.82,
            recall=0.78,
        )


class _FakeStatTester:
    def analyze(self, dataset_summaries, *, reference_model="SFF_OD", metrics=("aucpr",), alpha=0.05, tests=("friedman",)):
        return (
            StatisticalTestReport(
                metric="aucpr",
                n_datasets=2,
                n_models=2,
                friedman_stat=2.0,
                friedman_p=0.15,
                nemenyi_cd=1.2,
                avg_ranks={"SFF_OD": 1.0, "IForest": 2.0},
            ),
        )


class _FakeResultStore:
    def __init__(self) -> None:
        self.saved_archetypes: list[str] = []
        self.saved_cross: bool = False

    def resolve_run_dir(self, base_output_dir: str, rq_id: str, run_id: str) -> str:
        return f"{base_output_dir}/{rq_id}/{run_id}"

    def save_rq3_results(self, *, run_dir, archetype, setup_metadata, unit_results, kfold_summaries, total_summaries, statistical_reports):
        self.saved_archetypes.append(archetype)
        return {f"{archetype}_summary": f"{run_dir}/statistic/models_total_summary.csv"}

    def save_rq3_cross_archetype_summary(self, *, run_dir, setup_metadata, archetype_summaries):
        self.saved_cross = True
        return {"cross_summary": f"{run_dir}/summary/archetype_model_summary.csv"}


class _FakeMonitor:
    def __init__(self) -> None:
        self.states: list[ProgressState] = []

    def on_run_start(self, setup, state):
        self.states.append(state)

    def emit_log(self, event):
        return None

    def update_progress(self, state):
        self.states.append(state)

    def on_run_finish(self, state):
        self.states.append(state)


def _make_bundle(tmp_path: Path) -> ExperimentBundle:
    return ExperimentBundle(
        preset_name="test_preset",
        hardware=HardwareProfile(name="cpu_only", device="cpu"),
        protocol=ProtocolConfig(
            n_splits=2,
            stochastic_seeds=(42, 43),
            preprocessing=PreprocessingConfig(scaler="StandardScaler"),
        ),
        paths=PathsConfig(outputs_experiments_dir=str(tmp_path)),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(
            pool_name="synthetic",
            subdir="Synthetic_datasets",
            datasets=("ds1", "ds2"),
        ),
        models={
            "SFF_OD": ModelSpec(
                name="SFF_OD", group="sff", family="spectral", adapter="sff", deterministic=True, device_policy="cpu"
            ),
            "IForest": ModelSpec(
                name="IForest", group="classical", family="tree", adapter="pyod", deterministic=False, device_policy="cpu"
            ),
        },
        scenario=ScenarioConfig(
            scenario_name="rq3_synthetic",
            rq_id="RQ3",
            options={"archetypes": ["global", "local"]},
        ),
    )


def test_rq3_use_case_executes_and_resumes_cleanly(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    ckpt = RQ3CheckpointStore(tmp_path / "RQ3" / "r1" / "checkpoints")
    store = _FakeResultStore()
    monitor = _FakeMonitor()

    unit_totals = compute_rq3_model_unit_totals(bundle.models, 2, 2, bundle.protocol)
    # 2 archetypes * 2 datasets * 2 folds * (1 seed SFF_OD + 2 seeds IForest) = 8 + 16 = 24
    assert unit_totals == {"SFF_OD": 8, "IForest": 16}

    tracker = ProgressTracker(
        setup=build_setup_summary_from_experiment(bundle, run_id="r1"),
        model_total_units=unit_totals,
        monitor=monitor,
    )
    use_case = RQ3SyntheticUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        model_factory=_FakeModelFactory(),
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeEvaluator(),
        statistical_tester=_FakeStatTester(),
        result_store=store,
        checkpoint_store=ckpt,
        resume=False,
    )

    summary = use_case.execute(bundle, run_id="r1", tracker=tracker, render_figures=False)
    assert summary.total_units == 24
    assert summary.succeeded_units == 24
    assert summary.failed_units == 0
    assert store.saved_archetypes == ["global", "local"]
    assert store.saved_cross is True
    assert len(summary.archetype_summaries) == 4
    assert monitor.states[-1].status == "COMPLETED"

    # Resume run should fast-skip all units from checkpoint
    store_resume = _FakeResultStore()
    use_case_resume = RQ3SyntheticUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        model_factory=_FakeModelFactory(),
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeEvaluator(),
        statistical_tester=_FakeStatTester(),
        result_store=store_resume,
        checkpoint_store=ckpt,
        resume=True,
    )
    summary_resumed = use_case_resume.execute(bundle, run_id="r1", render_figures=False)
    assert summary_resumed.total_units == 24
    assert summary_resumed.succeeded_units == 24


def test_rq3_use_case_batched_gpu_deep_path(tmp_path: Path) -> None:
    from src.domain.entities.model_runtime import BatchedUnitResult

    class _FakeBatchedRunner:
        def __init__(self) -> None:
            self.slice_sizes: list[int] = []

        def run_slice(self, specs):
            self.slice_sizes.append(len(specs))
            return [
                BatchedUnitResult(
                    unit_id=s.unit_id,
                    model_name=s.model_name,
                    seed=s.seed,
                    train_scores=np.linspace(0.1, 1.0, len(s.X_train)),
                    test_scores=np.linspace(0.2, 1.5, len(s.X_test)),
                    threshold=0.9,
                )
                for s in specs
            ]

    bundle = ExperimentBundle(
        preset_name="test_gpu",
        hardware=HardwareProfile(name="nvidia_cuda_t4", device="cuda:0", max_batched_models=40),
        protocol=ProtocolConfig(
            n_splits=2,
            stochastic_seeds=(42, 43),
            preprocessing=PreprocessingConfig(scaler="StandardScaler"),
        ),
        paths=PathsConfig(outputs_experiments_dir=str(tmp_path)),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(pool_name="synthetic", subdir="Synthetic_datasets", datasets=("ds1",)),
        models={
            "DRLAD": ModelSpec(
                name="DRLAD", group="deep", family="deep", adapter="author_drlad", deterministic=False, device_policy="profile"
            ),
        },
        scenario=ScenarioConfig(scenario_name="rq3_synthetic", rq_id="RQ3", options={"archetypes": ["global"]}),
    )

    runner = _FakeBatchedRunner()
    use_case = RQ3SyntheticUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        model_factory=_FakeModelFactory(),
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeEvaluator(),
        statistical_tester=_FakeStatTester(),
        result_store=_FakeResultStore(),
        batched_runner=runner,
    )
    summary = use_case.execute(bundle, run_id="r_gpu", render_figures=False)
    assert summary.total_units == 4
    assert summary.succeeded_units == 4
    assert runner.slice_sizes == [4]
