"""Application unit tests for fold preparation and RQ1EffectivenessUseCase orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from src.application.scenarios.rq1_effectiveness import RQ1EffectivenessUseCase
from src.application.services.fold_preparation import (
    compute_model_unit_totals,
    filter_normal_inliers,
    normalize_stat_metric_names,
)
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
    DatasetModelSummary,
    EvaluationMetrics,
    LoadedDataset,
    StatisticalTestReport,
)
from src.domain.entities.model_runtime import ModelCapabilities
from src.domain.entities.observability import ExperimentSetupSummary, LogEvent, ProgressState


class _FakeDataRepo:
    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        return ("toy_a",)

    def load_dataset(
        self, subdir: str, dataset_name: str, *, max_samples: int | None = None, seed: int = 42
    ) -> LoadedDataset:
        X = [[float(i), float(i * 2)] for i in range(10)]
        y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
        return LoadedDataset(
            name=dataset_name,
            subdir=subdir,
            X=X,
            y=y,
            n_samples=10,
            n_features=2,
            outlier_count=2,
        )


class _FakeSplitter:
    def split_stratified(
        self, X: Any, y: Any, *, n_splits: int, shuffle: bool = True, seed: int = 42
    ) -> list[DataFold]:
        return [
            DataFold(
                fold_index=1,
                X_train=X[:6] + [X[8]],  # contains one outlier at index 6!
                y_train=y[:6] + [y[8]],
                X_test=X[6:8] + [X[9]],
                y_test=y[6:8] + [y[9]],
            ),
            DataFold(
                fold_index=2,
                X_train=X[:6] + [X[9]],
                y_train=y[:6] + [y[9]],
                X_test=X[6:9],
                y_test=y[6:9],
            ),
        ]


class _FakePreprocessor:
    def __init__(self) -> None:
        self.train_lengths_seen: list[int] = []

    def fit_transform_fold(
        self,
        X_train: Any,
        X_test: Any,
        *,
        scaler_name: str,
        seed: int = 42,
        drop_constant: bool = True,
    ) -> tuple[Any, Any, int]:
        self.train_lengths_seen.append(len(X_train))
        return X_train, X_test, 0


class _FakeDetector:
    def __init__(self, spec: ModelSpec, *, seed: int | None, fail_if_broken: bool) -> None:
        self._spec = spec
        self._seed = seed
        self._fail = fail_if_broken
        self._fitted = False
        self.fit_samples: int = 0

    @property
    def model_name(self) -> str:
        return self._spec.name

    @property
    def model_family(self) -> str:
        return self._spec.family

    @property
    def resolved_device(self) -> str:
        return "cpu"

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(model_name=self._spec.name, deterministic=self._spec.deterministic)

    def fit(self, X_train: Any, y_train: Any | None = None) -> "_FakeDetector":
        if self._fail:
            raise RuntimeError("boom during fit")
        self.fit_samples = len(X_train)
        self._fitted = True
        return self

    def decision_function(self, X: Any) -> list[float]:
        return [float(row[0]) + (0.01 * (self._seed or 0)) for row in X]

    def predict_scores(self, X: Any, threshold: float | None = None) -> tuple[list[int], list[float]]:
        scores = self.decision_function(X)
        preds = [1 if threshold is not None and s > threshold else 0 for s in scores]
        return preds, scores

    def transform(self, X: Any) -> Any:
        return X

    def get_params(self) -> dict[str, Any]:
        return {}


class _FakeModelFactory:
    def __init__(self, fail_models: set[str] | None = None) -> None:
        self.fail_models = fail_models or set()
        self.calls: list[tuple[str, int | None]] = []

    def create_detector(
        self,
        spec: ModelSpec,
        *,
        hardware: HardwareProfile | None = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> _FakeDetector:
        self.calls.append((spec.name, seed))
        return _FakeDetector(spec, seed=seed, fail_if_broken=(spec.name in self.fail_models))


class _FakeResourceTracker:
    def measure_call(self, fn: Any) -> tuple[Any, float, float, float]:
        return fn(), 0.02, 128.0, 2.5


class _FakeMetricEvaluator:
    def evaluate(self, y_true: Any, scores: Any, *, threshold: float) -> EvaluationMetrics:
        return EvaluationMetrics(
            aucroc=0.90,
            aucpr=0.80,
            accuracy=0.85,
            mcc=0.60,
            f1=0.75,
            precision=0.78,
            recall=0.72,
        )


class _FakeStatAnalyzer:
    def __init__(self) -> None:
        self.analyzed_metrics: tuple[str, ...] = ()

    def analyze(
        self,
        dataset_summaries: Sequence[DatasetModelSummary],
        *,
        reference_model: str = "SFF_OD",
        metrics: Sequence[str] = ("aucpr", "aucroc", "f1"),
        alpha: float = 0.05,
        tests: Sequence[str] = ("friedman", "nemenyi", "wilcoxon"),
    ) -> tuple[StatisticalTestReport, ...]:
        self.analyzed_metrics = tuple(metrics)
        return (
            StatisticalTestReport(
                metric=metrics[0],
                n_datasets=1,
                n_models=1,
                friedman_stat=None,
                friedman_p=None,
                nemenyi_cd=None,
                alpha=alpha,
            ),
        )


class _FakePersistence:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.saved_payload: dict[str, Any] = {}

    def resolve_run_dir(self, base_output_dir: str, rq_id: str, run_id: str) -> str:
        return str(self.base_dir / rq_id / run_id)

    def save_rq1_results(
        self,
        *,
        run_dir: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[Any],
        kfold_summaries: Sequence[Any],
        seed_summaries: Sequence[Any],
        total_summaries: Sequence[Any],
        statistical_reports: Sequence[Any],
    ) -> dict[str, str]:
        self.saved_payload = {
            "run_dir": run_dir,
            "units": list(unit_results),
            "kfold": list(kfold_summaries),
            "seed": list(seed_summaries),
            "total": list(total_summaries),
            "stats": list(statistical_reports),
        }
        return {"total_summary": str(Path(run_dir) / "statistic" / "models_total_summary.csv")}


class _FakeReporting:
    def __init__(self) -> None:
        self.figures_dir: str | None = None

    def render_rq1_figures(
        self,
        *,
        figures_dir: str,
        total_summaries: Sequence[DatasetModelSummary],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        self.figures_dir = figures_dir
        return {"heatmap": str(Path(figures_dir) / "aucpr_heatmap.png")}


class _FakeMonitor:
    def __init__(self) -> None:
        self.started = False
        self.finished_state: ProgressState | None = None
        self.logs: list[LogEvent] = []

    def on_run_start(self, setup: ExperimentSetupSummary, initial_state: ProgressState) -> None:
        self.started = True

    def emit_log(self, event: LogEvent) -> None:
        self.logs.append(event)

    def update_progress(self, state: ProgressState) -> None:
        pass

    def on_run_finish(self, final_state: ProgressState) -> None:
        self.finished_state = final_state


def _make_bundle(tmp_path: Path) -> ExperimentBundle:
    return ExperimentBundle(
        preset_name="unit_test",
        hardware=HardwareProfile(name="cpu_dev", device="cpu"),
        protocol=ProtocolConfig(
            n_splits=2,
            base_seed=42,
            stochastic_seeds=(42, 43),
            calibration_nu=0.1,
            preprocessing=PreprocessingConfig(scaler="StandardScaler"),
        ),
        paths=PathsConfig(outputs_experiments_dir=str(tmp_path / "outputs")),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(pool_name="toy", subdir="classical", datasets=("toy_a",)),
        models={
            "SFF_OD": ModelSpec(
                name="SFF_OD",
                group="spectral",
                family="spectral",
                adapter="sff_od",
                deterministic=False,
                device_policy="cpu",
            ),
            "KNFST": ModelSpec(
                name="KNFST",
                group="spectral",
                family="spectral",
                adapter="knfst",
                deterministic=True,
                device_policy="cpu",
            ),
        },
        scenario=ScenarioConfig(
            scenario_name="rq1_effectiveness",
            rq_id="RQ1",
            metrics=("roc_auc", "pr_auc", "f1"),
            statistical_tests=("friedman", "nemenyi", "wilcoxon"),
        ),
    )


def test_fold_preparation_helpers() -> None:
    filtered = filter_normal_inliers([[1.0], [2.0], [3.0]], [0, 1, 0])
    assert filtered == [[1.0], [3.0]]
    with pytest.raises(ValueError, match="zero normal"):
        filter_normal_inliers([[1.0]], [1])
    assert normalize_stat_metric_names(["roc_auc", "pr_auc", "roc_auc", "mcc"]) == (
        "aucroc",
        "aucpr",
        "mcc",
    )


def test_rq1_use_case_orchestration_and_failure_resilience(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    preproc = _FakePreprocessor()
    factory = _FakeModelFactory(fail_models={"KNFST"})
    stats = _FakeStatAnalyzer()
    store = _FakePersistence(tmp_path / "outputs")
    reporting = _FakeReporting()
    monitor = _FakeMonitor()

    totals = compute_model_unit_totals(bundle.models, 1, bundle.protocol)
    assert totals == {"SFF_OD": 4, "KNFST": 2}

    setup = build_setup_summary_from_experiment(bundle, run_id="20260101_000000")
    tracker = ProgressTracker(setup=setup, monitor=monitor, model_total_units=totals)

    use_case = RQ1EffectivenessUseCase(
        data_repository=_FakeDataRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=preproc,
        model_factory=factory,
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeMetricEvaluator(),
        statistical_tester=stats,
        result_store=store,
        reporting=reporting,
    )

    summary = use_case.execute(bundle, run_id="20260101_000000", tracker=tracker)

    # Normal-only filtering removed outlier in y_train (7 -> 6 inliers per fold)
    assert preproc.train_lengths_seen == [6, 6]
    # Deterministic KNFST called 2 times (seed 42); stochastic SFF_OD called 4 times (seeds 42, 43)
    assert [c for c in factory.calls if c[0] == "KNFST"] == [("KNFST", 42), ("KNFST", 42)]
    assert [c for c in factory.calls if c[0] == "SFF_OD"] == [
        ("SFF_OD", 42),
        ("SFF_OD", 43),
        ("SFF_OD", 42),
        ("SFF_OD", 43),
    ]

    assert summary.total_units == 6
    assert summary.succeeded_units == 4
    assert summary.failed_units == 2
    assert stats.analyzed_metrics == ("aucroc", "aucpr", "f1")
    assert len(store.saved_payload["kfold"]) == 2
    # seed summaries: 2 per_dataset seeds + 2 overall seeds = 4 for SFF_OD
    assert len(store.saved_payload["seed"]) == 4
    assert len(store.saved_payload["total"]) == 1
    assert reporting.figures_dir is not None and reporting.figures_dir.endswith("statistic/figures")
    assert monitor.finished_state is not None and monitor.finished_state.status == "COMPLETED"


def test_adaptive_processor_policy_and_hardware_telemetry(tmp_path: Path) -> None:
    import dataclasses
    from src.domain.entities.hardware_exceptions import MemoryPressureExceededException
    from src.domain.ports.hardware_telemetry_ports import HardwareTelemetryPort
    from src.domain.entities.observability import HardwareTelemetry

    class _MockHardwareTracker:
        def __init__(self, should_trip: bool = False) -> None:
            self.should_trip = should_trip
            self.captured: list[HardwareTelemetry] = []

        def capture_telemetry(self, *, allocated_processors: int, policy_label: str, data_loading_rss_mb: float = 0.0, model_runtime_rss_mb: float = 0.0) -> HardwareTelemetry:
            t = HardwareTelemetry(
                allocated_processors=allocated_processors,
                policy_label=policy_label,
                data_loading_rss_mb=data_loading_rss_mb,
                model_runtime_rss_mb=model_runtime_rss_mb,
            )
            self.captured.append(t)
            return t

        def check_safety_tripwires(self, *, ram_limit_pct: float = 90.0, thermal_limit_c: float = 90.0) -> None:
            if self.should_trip:
                raise MemoryPressureExceededException("RAM >= 90%")

    class _CustomFakeRepo:
        def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
            return ("small_ds", "huge_ds")

        def load_dataset(self, subdir: str, dataset_name: str, *, max_samples: int | None = None, seed: int = 42) -> LoadedDataset:
            n_samples = 160000 if dataset_name == "huge_ds" else 100
            n_features = 10
            X = [[float(i), float(i * 2)] for i in range(10)]
            y = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
            return LoadedDataset(
                name=dataset_name,
                subdir=subdir,
                X=X,
                y=y,
                n_samples=n_samples,
                n_features=n_features,
                outlier_count=2,
            )

    factory = _FakeModelFactory()
    repo = _CustomFakeRepo()
    bundle = _make_bundle(tmp_path)
    bundle = dataclasses.replace(
        bundle,
        data_pool=DataPoolConfig(pool_name="toy", subdir="classical", datasets=("small_ds", "huge_ds")),
        models={
            "SFF_OD": ModelSpec(
                name="SFF_OD",
                group="spectral",
                family="spectral",
                adapter="sff_od",
                deterministic=False,
                device_policy="cpu",
            )
        },
    )

    hw_tracker = _MockHardwareTracker()
    reporting = _FakeReporting()
    use_case = RQ1EffectivenessUseCase(
        data_repository=repo,
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        model_factory=factory,
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeMetricEvaluator(),
        statistical_tester=_FakeStatAnalyzer(),
        result_store=_FakePersistence(tmp_path / "outputs"),
        reporting=reporting,
        hardware_tracker=hw_tracker,
    )

    summary = use_case.execute(bundle, run_id="hw_test_001")
    assert summary.succeeded_units > 0
    # small_ds got STANDARD_MAX_3, huge_ds got CRITICAL_MAX_2
    assert any(t.policy_label == "STANDARD_MAX_3" for t in hw_tracker.captured)
    assert any(t.policy_label == "CRITICAL_MAX_2" for t in hw_tracker.captured)

    # Test safety tripwire stops execution
    tripping_tracker = _MockHardwareTracker(should_trip=True)
    failing_use_case = RQ1EffectivenessUseCase(
        data_repository=repo,
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        model_factory=factory,
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeMetricEvaluator(),
        statistical_tester=_FakeStatAnalyzer(),
        result_store=_FakePersistence(tmp_path / "outputs"),
        reporting=reporting,
        hardware_tracker=tripping_tracker,
    )
    with pytest.raises(MemoryPressureExceededException):
        failing_use_case.execute(bundle, run_id="hw_fail_001", fail_fast=True)
