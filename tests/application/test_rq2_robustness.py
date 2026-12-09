"""Application unit tests for RQ2RobustnessUseCase orchestration and failure resilience."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from src.application.scenarios.rq2_robustness import RQ2RobustnessUseCase
from src.application.services.fold_preparation import (
    aggregate_rq2_noise_summaries,
    compute_rq2_degradation_summaries,
    compute_rq2_model_unit_totals,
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
    RQ2UnitResult,
    StatisticalTestReport,
)
from src.domain.entities.model_runtime import ModelCapabilities
from src.infrastructure.data.noise_injector import AdbenchNoiseInjector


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
                X_train=X[:6] + [X[8]],  # contains 1 anomaly
                y_train=y[:6] + [y[8]],
                X_test=X[6:8] + [X[9]],  # contains 1 anomaly
                y_test=y[6:8] + [y[9]],
            ),
            DataFold(
                fold_index=2,
                X_train=X[:6] + [X[9]],
                y_train=y[:6] + [y[9]],
                X_test=X[6:8] + [X[8]],
                y_test=y[6:8] + [y[8]],
            ),
        ]


class _FakePreprocessor:
    def fit_transform_fold(
        self,
        X_train: Any,
        X_test: Any,
        *,
        scaler_name: str,
        seed: int = 42,
        drop_constant: bool = True,
    ) -> tuple[Any, Any, int]:
        return X_train, X_test, 0


class _FakeDetector:
    def __init__(self, spec: ModelSpec, *, seed: int | None, fail_if_broken: bool) -> None:
        self._spec = spec
        self._seed = seed
        self._fail = fail_if_broken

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
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(deterministic=self._spec.deterministic, device="cpu")

    def fit(self, X: Any, y: Any = None) -> _FakeDetector:
        if self._fail:
            raise RuntimeError(f"Simulated failure in fit for {self._spec.name}")
        return self

    def decision_function(self, X: Any) -> list[float]:
        if self._fail:
            raise RuntimeError(f"Simulated failure in decision_function for {self._spec.name}")
        return [0.1 * float(i % 5) for i in range(len(X))]

    def predict_scores(self, X: Any) -> list[float]:
        if self._fail:
            raise RuntimeError(f"Simulated failure in predict for {self._spec.name}")
        return [0.1 * float(i % 5) for i in range(len(X))]


class _FakeModelFactory:
    def __init__(self, failing_models: set[str] | None = None) -> None:
        self.failing_models = failing_models or set()

    def create_detector(
        self,
        spec: ModelSpec,
        *,
        hardware: Any = None,
        seed: int | None = None,
        params_override: dict[str, Any] | None = None,
    ) -> Any:
        return _FakeDetector(spec, seed=seed, fail_if_broken=(spec.name in self.failing_models))


class _FakeResourceTracker:
    def measure_call(self, fn: Any) -> tuple[Any, float, float, float]:
        res = fn()
        return res, 0.05, 100.0, 10.0


class _FakeMetricEvaluator:
    def evaluate(self, y_true: Any, scores: Any, *, threshold: float) -> EvaluationMetrics:
        return EvaluationMetrics(
            aucroc=0.90,
            aucpr=0.60,
            accuracy=0.92,
            mcc=0.50,
            f1=0.65,
            precision=0.70,
            recall=0.61,
        )


class _FakeStatisticalTester:
    def analyze(
        self,
        dataset_summaries: Sequence[DatasetModelSummary],
        *,
        reference_model: str = "SFF_OD",
        metrics: Sequence[str] = ("aucpr", "aucroc", "f1"),
        alpha: float = 0.05,
        tests: Sequence[str] = ("friedman", "nemenyi", "wilcoxon"),
    ) -> tuple[StatisticalTestReport, ...]:
        return (
            StatisticalTestReport(
                metric="aucroc",
                n_datasets=1,
                n_models=len({s.model_name for s in dataset_summaries}) or 1,
                friedman_stat=0.0,
                friedman_p=1.0,
                nemenyi_cd=0.5,
                avg_ranks={reference_model: 1.0},
            ),
        )


class _FakeResultStore:
    def __init__(self) -> None:
        self.saved_calls: list[dict[str, Any]] = []

    def resolve_run_dir(self, base_output_dir: str, rq_id: str, run_id: str) -> str:
        return str(Path(base_output_dir) / rq_id / run_id)

    def save_rq2_results(
        self,
        *,
        run_dir: str,
        stressor_name: str,
        setup_metadata: dict[str, Any],
        unit_results: Sequence[RQ2UnitResult],
        noise_summaries: Sequence[Any],
        degradation_summaries: Sequence[Any],
        statistical_reports: Sequence[StatisticalTestReport],
    ) -> dict[str, str]:
        self.saved_calls.append({"stressor": stressor_name, "units": len(unit_results), "run_dir": run_dir})
        return {f"{stressor_name}_csv": f"{run_dir}/statistic/{stressor_name}.csv"}


def _build_test_rq2_bundle() -> ExperimentBundle:
    return ExperimentBundle(
        preset_name="test_rq2",
        hardware=HardwareProfile(name="test_cpu", device="cpu", num_workers=1),
        protocol=ProtocolConfig(
            n_splits=2,
            stratified=True,
            base_seed=42,
            stochastic_seeds=(42,),
            calibration_nu=0.1,
            preprocessing=PreprocessingConfig(scaler="StandardScaler"),
        ),
        paths=PathsConfig(
            data_root="adbench",
            models_dir="models",
            outputs_experiments_dir="outputs",
            logs_dir="logs",
        ),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(
            pool_name="toy_pool",
            subdir="Classical",
            datasets=("toy_a",),
            selected_datasets=("toy_a",),
        ),
        models={
            "SFF_OD": ModelSpec(
                name="SFF_OD",
                group="spectral",
                family="spectral",
                adapter="sff_od_adapter",
                deterministic=True,
                device_policy="cpu",
            ),
        },
        scenario=ScenarioConfig(
            scenario_name="rq2_robustness",
            rq_id="RQ2",
            stressors={
                "irrelevant_features": {"enabled": True, "ratios": [0.0, 0.25]},
                "duplicate_features": {"enabled": True, "factors": [1, 2]},
            },
        ),
    )


def test_compute_rq2_model_unit_totals() -> None:
    bundle = _build_test_rq2_bundle()
    # 2 stressors * 2 levels each = 4 total levels.
    # 1 dataset * 2 folds * 1 seed = 2 units per level -> 8 total units.
    totals = compute_rq2_model_unit_totals(
        bundle.models,
        n_datasets=1,
        protocol=bundle.protocol,
        stressors=bundle.scenario.stressors,
    )
    assert totals["SFF_OD"] == 8

    # Filtered by stressor
    totals_irrel = compute_rq2_model_unit_totals(
        bundle.models,
        n_datasets=1,
        protocol=bundle.protocol,
        stressors=bundle.scenario.stressors,
        selected_stressor="irrelevant_features",
    )
    assert totals_irrel["SFF_OD"] == 4


def test_rq2_use_case_orchestration_and_summaries() -> None:
    bundle = _build_test_rq2_bundle()
    result_store = _FakeResultStore()

    use_case = RQ2RobustnessUseCase(
        data_repository=_FakeDataRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        noise_injector=AdbenchNoiseInjector(),
        model_factory=_FakeModelFactory(),
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeMetricEvaluator(),
        statistical_tester=_FakeStatisticalTester(),
        result_store=result_store,
    )

    summary = use_case.execute(
        bundle=bundle,
        run_id="run_rq2_test",
        render_figures=False,
    )

    assert summary.total_units == 8
    assert summary.succeeded_units == 8
    assert summary.failed_units == 0
    assert summary.output_dir == "outputs/RQ2/run_rq2_test"
    assert len(summary.noise_summaries) == 4  # 2 stressors * 2 levels
    assert len(summary.degradation_summaries) == 4
    assert len(result_store.saved_calls) == 2  # 2 stressors saved
    assert result_store.saved_calls[0]["run_dir"] == "outputs/RQ2/run_rq2_test/irrelevant_features"
    assert result_store.saved_calls[1]["run_dir"] == "outputs/RQ2/run_rq2_test/duplicate_features"


def test_rq2_use_case_resilience_and_fail_fast() -> None:
    bundle = _build_test_rq2_bundle()
    result_store = _FakeResultStore()

    use_case = RQ2RobustnessUseCase(
        data_repository=_FakeDataRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        noise_injector=AdbenchNoiseInjector(),
        model_factory=_FakeModelFactory(failing_models={"SFF_OD"}),
        resource_tracker=_FakeResourceTracker(),
        metric_evaluator=_FakeMetricEvaluator(),
        statistical_tester=_FakeStatisticalTester(),
        result_store=result_store,
    )

    # Without fail_fast: records failed units without raising
    summary = use_case.execute(
        bundle=bundle,
        run_id="run_rq2_resilience",
        render_figures=False,
        fail_fast=False,
    )
    assert summary.failed_units == 8
    assert summary.succeeded_units == 0

    # With fail_fast: raises RuntimeError
    with pytest.raises(RuntimeError, match="Fail-fast triggered"):
        use_case.execute(
            bundle=bundle,
            run_id="run_rq2_fail_fast",
            render_figures=False,
            fail_fast=True,
        )
